"""Run independent view cells for IPRT E1, E3 or E4."""
import argparse
import csv
from contextlib import nullcontext
from functools import partial
import hashlib
from itertools import groupby, product
import json
from multiprocessing import Pool
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gmc import build, estimator, optics
from gmc.geometry import Shells
from gmc.sampling import roulette_reference
from gmc.scene import line_of_sight, meridian_rotation

E3_SEED = 0x78c42607  # First entropy word of the archived E3 benchmark.
E4_SEED = 0x5e4a91c3
BATCH = 20000  # E1 and E3 archive, and the default for E4
# Seed root, sensor height in km and aerosol boxes (table, bottom, top, optical depth) of each case.
DUST, SULFATE = ('desert', 0., 3., .5), ('sulfate', 20., 21., .05)
CASES = {'e1': (E3_SEED, 0., ()), 'e3': (E3_SEED, 0., (DUST,)), 'e4': (E4_SEED, 0., (DUST, SULFATE)),
         'e4_toa': (E4_SEED, 120., (DUST, SULFATE))}
TABLES = {'desert': 'aerosol_table', 'sulfate': 'sulfate_table'}
STOKES = 'IQUV'
RUN_FIELDS = ('batch', 'estimator')  # further CSV columns for E4; the E1 and E3 cells have one setting
CELL_KEY = ('case', 'sza', 'vza', 'vaa', 'stream')
MEANS = tuple(f'mean_{k}' for k in STOKES)
ERRORS = tuple(f'se_{k}' for k in STOKES)
CSV_FIELDS = (*CELL_KEY, 'paths', *MEANS, *ERRORS, 'max_share', 'top_sq_share',
              'batch_median_over_mean', 'batch_median_over_mean_s0_to_stream')


def configuration(a, vza, vaa):
    _, height, aerosols = CASES[a.case]
    if not aerosols:
        opt = optics.rayleigh(a.tau_sca, wavelength_nm=450.0)
    else:
        boxes = [optics.AerosolBox(getattr(a, TABLES[name]), bottom, top, tau) for name, bottom, top, tau in aerosols]
        opt = optics.layers(a.tau_sca, a.tau_abs, aerosol=boxes,
                            albedo=0.0, depol=0.03, radius=6371.0, wavelength_nm=450.0)
    # From the top the reference view at azimuth VAA looks down, away from the ground view of the same azimuth.
    el, az = (vza - 90.0, 180.0 - vaa) if height else (90.0 - vza, -vaa)
    shells = Shells(opt.z, opt.radius)
    shells.trace_chunk = 1024
    sun, x0, d0 = line_of_sight(opt, a.sza, height, el, az)
    ref, floor, guide = 0.25, 0., None
    if a.estimator != 'unguided':
        guide = build.build(opt, a.estimator)
        ref = roulette_reference(guide, x0, d0, sun)
        floor = 1e-3 * ref
    cfg = estimator.Config(opt, sun, x0, d0, guide=guide, ref=ref, floor=floor, stokes=True,
                           reference_rotation_deg=meridian_rotation(el, az), shells=shells,
                           components=4, aerosol_direct=bool(aerosols))
    return cfg, list(opt.aer_sphere_mean) if aerosols else []


def reuse(path, settings):
    if not path.exists():
        return False
    try:
        old = json.loads(path.read_text())
    except ValueError as exc:
        raise ValueError(f'E_CELL_MISMATCH {path}: invalid JSON') from exc
    if not isinstance(old, dict):
        raise ValueError(f'E_CELL_MISMATCH {path}: expected an object')
    if old.get('seed_root') == E3_SEED:
        old['seed_root'] = hex(E3_SEED)
    for key, value in settings.items():
        if old.get(key) != value:
            raise ValueError(f'E_CELL_MISMATCH {path}: {key}')
    try:
        mean, se = (np.asarray(old[k], dtype=float) for k in ('mean', 'se'))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'E_CELL_MISMATCH {path}: incomplete result') from exc
    if mean.shape != (4,) or se.shape != (4,) or not np.isfinite([mean, se]).all() or np.any(se < 0):
        raise ValueError(f'E_CELL_MISMATCH {path}: incomplete result')
    return True


def publish(path, result, settings):
    # A hard link publishes a complete file only if the destination is still free.
    tmp = NamedTemporaryFile(mode='w', dir=path.parent, delete=False)
    scratch = Path(tmp.name)
    try:
        with tmp:
            json.dump(result, tmp, allow_nan=False)
            tmp.write('\n')
        try:
            os.link(scratch, path)
        except FileExistsError:
            reuse(path, settings)
    finally:
        scratch.unlink(missing_ok=True)


def cell(job, a):
    vza, vaa, paths = job
    path = a.out / f'{a.case}_sza{a.sza:g}' / f'vza{vza:g}_vaa{vaa:g}_s{a.stream}.json'
    seed, height, aerosols = CASES[a.case]
    settings = dict(case=a.case, sza=a.sza, vza=vza, vaa=vaa, seed_root=hex(seed),
                    stream=a.stream, requested=paths, paths=paths, components=4,
                    dust_tau=0.5, batch=a.batch, input_sha256=a.digests, unit='X/E0')
    if SULFATE in aerosols:
        settings.update(sulfate_tau=SULFATE[-1], sensor_km=height, estimator=a.estimator)
    if reuse(path, settings):
        return
    cfg, sphere_mean = configuration(a, vza, vaa)
    key = [seed, int(a.sza), int(vza), int(vaa), a.stream]
    rng = np.random.default_rng([*key, int(height)] if height else key)
    total = np.zeros(4)
    second = np.zeros_like(total)
    order_sum = np.zeros(len(estimator.ORDERS))
    order_sq = np.zeros_like(order_sum)
    dust_sum, dust_sq, cross = np.zeros((3, 4))
    batch_means = []
    events, peak, peak_sq = 0, 0., 0.
    for offset in range(0, paths, a.batch):
        scores, stats = estimator.run(cfg, min(a.batch, paths - offset), rng)
        x = scores[:, 0, :]
        i = scores[:, :, 0]
        total += x.sum(0)
        second += (x*x).sum(0)
        order_sum += i.sum(0)
        order_sq += (i*i).sum(0)
        batch_means.append(float(x[:, 0].mean()))
        peak = max(peak, x[:, 0].max())
        peak_sq = max(peak_sq, np.square(x[:, 0]).max())
        events += stats['events']
        if aerosols:
            dust = stats['aerosol_direct']
            dust_sum += dust.sum(0)
            dust_sq += (dust*dust).sum(0)
            cross += (x*dust).sum(0)
    mean = total / paths
    var = np.maximum(second / paths - mean**2, 0.) / (paths - 1)
    order_mean = order_sum / paths
    order_se = np.sqrt(np.maximum(order_sq / paths - order_mean**2, 0.) / (paths - 1))
    result = dict(settings, events=events, aer_sphere_mean=sphere_mean,
                  orders=list(estimator.ORDERS), mean=mean.tolist(), se=np.sqrt(var).tolist(),
                  order_i_mean=order_mean.tolist(), order_i_se=order_se.tolist(), batch_means=batch_means,
                  max_share=peak / total[0] if total[0] else 0.,
                  top_sq_share=peak_sq / second[0] if second[0] else 0.)
    if aerosols:
        # dust_direct_mean and cov_mean hold the direct light of all aerosols together, in E4 dust and sulfate.
        d = dust_sum / paths
        dvar = np.maximum(dust_sq / paths - d**2, 0.) / (paths - 1)
        cov = (cross / paths - mean*d) / (paths - 1)
        result.update(dust_direct_mean=d.tolist(), cov_mean=np.stack((var, cov, cov, dvar), axis=1)
                      .reshape(4, 2, 2).tolist())
    path.parent.mkdir(parents=True, exist_ok=True)
    publish(path, result, settings)


def batch_ratio(batches):
    mean = np.mean(batches)
    return float(np.median(batches) / mean) if mean > 0 else None


def collect_rows(folder, pattern='e[134]*_sza*'):
    """Summarize four-component run JSONs in coordinate and stream order."""
    records = {}
    inputs = {}
    for path in folder.glob(f'{pattern}/vza*_vaa*_s*.json'):
        c = json.loads(path.read_text())
        key = tuple(c[k] for k in CELL_KEY)
        case, sza, vza, vaa, stream = key
        relative = f'{case}_sza{sza:g}/vza{vza:g}_vaa{vaa:g}_s{stream}.json'
        if path.relative_to(folder).as_posix() != relative or key in records:
            raise ValueError(f'E_CELLS duplicate or inconsistent coordinates in {path}')
        paths = c['paths']
        if (case not in CASES or type(stream) is not int or stream < 0
                or type(paths) is not int or paths < 2 or paths != c['requested']
                or c['unit'] != 'X/E0' or c['components'] != 4 or c['dust_tau'] != 0.5
                or c['seed_root'] not in (CASES[case][0], hex(CASES[case][0]))
                or type(c['batch']) is not int or c['batch'] < 1 or (case in ('e1', 'e3') and c['batch'] != BATCH)):
            raise ValueError(f'E_CELLS incompatible settings in {path}')
        digests = c['input_sha256']
        names = {'tau_sca', *(TABLES[box[0]] for box in CASES[case][2])} | ({'tau_abs'} if CASES[case][2] else set())
        if (set(digests) != names or not all(re.fullmatch('[0-9a-f]{64}', h) for h in digests.values())
                or inputs.setdefault(case, digests) != digests):
            raise ValueError(f'E_CELLS incompatible inputs in {path}')
        mean, se = (np.asarray(c[k], dtype=float) for k in ('mean', 'se'))
        batches = np.asarray(c['batch_means'], dtype=float)
        if (mean.shape != (4,) or se.shape != (4,) or not np.isfinite([mean, se]).all() or np.any(se < 0)
                or batches.shape != ((paths + c['batch'] - 1) // c['batch'],) or not np.isfinite(batches).all()
                or any(not 0 <= c[k] <= 1 for k in ('max_share', 'top_sq_share'))):
            raise ValueError(f'E_CELLS invalid estimates in {path}')
        row = {k: c[k] for k in (*CELL_KEY, 'paths', 'max_share', 'top_sq_share')}
        row.update(zip(MEANS, mean))
        row.update(zip(ERRORS, se))
        row['batch_median_over_mean'] = batch_ratio(batches)
        row.update(batch=c['batch'], estimator=c.get('estimator', 'unguided'))
        records[key] = row, batches
    if not records:
        raise ValueError(f'E_CELLS no cell files under {folder}')
    for _, keys in groupby(sorted(records), key=lambda key: key[:-1]):
        prefix = []
        for key in keys:
            row, batches = records[key]
            row['batch_median_over_mean_s0_to_stream'] = None
            if key[-1] == len(prefix):
                prefix.append(batches)
                row['batch_median_over_mean_s0_to_stream'] = batch_ratio(np.concatenate(prefix))
            yield row


def collect(folder, output):
    rows = list(collect_rows(folder))
    with output.open('w', newline='') as f:
        extra = RUN_FIELDS if any(row['case'] not in ('e1', 'e3') for row in rows) else ()
        writer = csv.DictWriter(f, CSV_FIELDS + extra, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collect', type=Path, help='Summarize cell JSON files under this run directory')
    p.add_argument('--csv', type=Path, help='Destination for --collect')
    p.add_argument('--case', choices=CASES, help='e1: Rayleigh only; e3: with molecular absorption and desert dust; '
                   'e4: e3 with stratospheric sulfate; e4_toa: e4 seen from 120 km')
    p.add_argument('--sza', type=int, help='Solar zenith angle in degrees, on the reference grid')
    grid = p.add_mutually_exclusive_group()
    grid.add_argument('--grid', choices=('full', 'day57'),
                      help='full: all 361 reference directions; day57: the 57 at viewing azimuths 10, 90 and 170')
    grid.add_argument('--view', type=int, nargs=2, metavar=('VZA', 'VAA'), help='Run one reference direction')
    p.add_argument('--paths', type=int, help='Paths per cell')
    p.add_argument('--stream', type=int, help='Stream index, the last word of the random key (default: 0)')
    p.add_argument('--out', type=Path, help='Run directory; receives one JSON per cell and stream')
    p.add_argument('--inputs', type=Path, help='Directory written by e3_inputs.py with --set e4 for e4')
    p.add_argument('--batch', type=int, default=BATCH, help='Paths traced at once; part of the random sequence (default: 20000)')
    p.add_argument('--estimator', choices=('unguided', *build.PASSES), default='unguided',
                   help='unguided (default), or for e4 a guide projected the indicated number of times')
    p.add_argument('--jobs', type=int, default=1, help='Worker processes (default: 1)')
    a = p.parse_args()
    try:
        if a.collect or a.csv:
            if not (a.collect and a.csv):
                p.error('--collect requires --csv')
            if (any(x is not None for x in (a.case, a.sza, a.view, a.grid, a.out, a.inputs, a.paths, a.stream))
                    or a.batch != BATCH or a.estimator != 'unguided'):
                p.error('choose cell collection, which reads every stream, or a transport run')
            collect(a.collect, a.csv)
            return
        if None in (a.case, a.sza, a.inputs, a.out, a.paths) or not (a.grid or a.view):
            p.error('provide --case, --sza, --inputs, --out, --paths and --grid or --view')
        a.stream = 0 if a.stream is None else a.stream
        if a.jobs < 1 or a.stream < 0 or a.paths < 2 or a.batch < 1:
            p.error('expected positive jobs and batch, nonnegative stream and at least two paths')
        if a.case in ('e1', 'e3') and (a.batch != BATCH or a.estimator != 'unguided'):
            p.error(f'{a.case} cells use unguided batches of {BATCH} paths')
        with np.load(a.inputs / 'smartg_ground.npz') as ref:
            if a.sza not in ref['sza']:
                p.error('SZA outside the reference grid')
            z, az = ref['vza'], ref['vaa']
            if a.view and (a.view[0] not in z or a.view[1] not in az):
                p.error('view outside the reference grid')
            views = [a.view] if a.view else product(z, [10, 90, 170] if a.grid == 'day57' else az)
            jobs = [(float(vza), float(vaa), a.paths) for vza, vaa in views]
        a.tau_sca = a.inputs / 'tau_rayleigh_450nm_usstd.dat'
        files = {'tau_sca': a.tau_sca}
        if CASES[a.case][2]:
            a.tau_abs = files['tau_abs'] = a.inputs / 'tau_absorption_450nm_usstd.dat'
        for name, *_ in CASES[a.case][2]:
            files[TABLES[name]] = a.inputs / f'{name}_450nm.dat'
            setattr(a, TABLES[name], files[TABLES[name]])
        a.digests = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
        if a.estimator != 'unguided':
            configuration(a, *jobs[0][:2])  # builds the guide once, before the workers read it from the cache
        work = partial(cell, a=a)
        with Pool(a.jobs) if a.jobs > 1 else nullcontext() as pool:
            for _ in (pool.imap_unordered(work, jobs) if pool else map(work, jobs)):
                pass
        print(f'{a.case.upper()} SZA {a.sza} stream {a.stream}: {len(jobs)} cells')
    except (KeyError, OSError, ValueError, TypeError) as exc:
        p.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
