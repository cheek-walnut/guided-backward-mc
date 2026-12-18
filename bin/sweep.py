"""Sweep cells (wavelength x solar zenith angle x view) of one input tree with one estimator; one JSON per cell, resumable.

    sweep.py --tree DIR --albedo A --wl 0-29 --sza 93,96,99 --view 20.25:0.5 --estimator guided-5pass --paths 93:1000000,2000000
             --out DIR [--variant 11] [--z-obs 0.1] [--alpha 0.3] [--nodes 16] [--batch 4000] [--seed 1] [--jobs N]
             [--guide-orders K] [--floor-mult 1] [--stream S] [--tag SUFFIX]

Use unguided, guided-1pass, guided-3pass, guided-5pass or guided-10pass.
Guided estimators project the field the indicated number of times. Path counts are fixed per cell before the run (--paths N, or per SZA as sza:N pairs with an optional default
N); a run never stops on reaching a target error, which would favour small low samples in heavy-tailed cells.
Random streams are keyed by (seed, wavelength, SZA, view, estimator[, --stream]), so every cell is independent and a rerun of a cell
reproduces it. Guides are built once per wavelength that still has a cell to run (content-addressed cache, gmc/build.py);
each build prints a 'guide wl' line. Arguments are checked before any cell starts. Input files, the observer height and
existing cell files are checked when their cell runs, by which time earlier cells may have been written and guides built.
A rejected argument, an unreadable file or an input rejected with an E_ code ends the run with exit status 2 and the cause
on the last line of standard error.
Output: <out>/<estimator>/wl<k>_sza<s>_el<e>_az<a>_s<seed>.json with mean and SE per order (estimator.ORDERS plus
'high' = a3p + g3p), path count, events, CPU and wall seconds, and tail diagnostics (non-zero share, top 1 % share,
largest path share, batch-mean SE).
"""
import argparse
import json
import math
import os
import struct
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gmc import build, estimator, optics
from gmc.methods import estimator_name, run_files
from gmc.sampling import roulette_reference, validate_sampling
from gmc.scene import line_of_sight

# Fixed final entropy words used by the recorded sweeps.
STREAM_CODES = {'unguided': 1, 'guided-1pass': 2, 'guided-5pass': 3, 'guided-3pass': 4, 'guided-10pass': 5}
_settings = None
_optics_by_wavelength, _guides_by_wavelength = {}, {}


def parse_list(s, cast=float):
    """Comma-separated values. With cast=int a part lo-hi is an inclusive range."""
    out = []
    for part in s.split(','):
        try:
            if '-' in part and cast is int:
                lo, hi = map(int, part.split('-'))
                values = list(range(lo, hi + 1))
            else:
                values = [cast(part)]
        except ValueError:
            values = []
        if not values or not all(math.isfinite(v) for v in values):
            expected = 'an integer or an ascending lo-hi range' if cast is int else 'a finite number'
            raise ValueError(f'E_LIST: {part!r} is not {expected}')
        out += values
    return out


def parse_paths(s):
    """Path counts as sza:N pairs. A bare N or default:N applies to every other SZA."""
    out = {}
    for part in s.split(','):
        k, pair, v = part.partition(':')
        if not pair:
            k, v = 'default', part
        try:
            key = k if k == 'default' else float(k)
            n = float(v)
        except ValueError:
            raise ValueError(f'E_PATHS: {part!r} is not N, default:N or sza:N') from None
        if key in out or (key != 'default' and not math.isfinite(key)):
            raise ValueError(f'E_PATHS: duplicate or non-finite SZA in {part!r}')
        if not (math.isfinite(n) and n >= 2 and n.is_integer()):
            raise ValueError(f'E_PATHS: the path count in {part!r} must be an integer of at least 2')
        out[key] = int(n)
    return out


def parse_views(s):
    """Comma-separated elevation:azimuth pairs in degrees."""
    views = []
    for part in s.split(','):
        try:
            el, az = map(float, part.split(':'))
        except ValueError:
            el = az = math.nan
        if not (math.isfinite(el) and math.isfinite(az)):
            raise ValueError(f'E_LIST: view {part!r} is not a finite elevation:azimuth pair')
        views.append((el, az))
    return views


def exact_words(angle):
    """The binary64 angle behind a marker that no centidegree word of the archived keys equals."""
    return [1, *struct.unpack('>II', struct.pack('>d', angle))]


def on_centidegrees(angle):
    return round(angle * 100) / 100 == angle


def rng_key(seed, wl, sza, el, az, method, stream=None):
    """Archived runs key integer solar angles and views on a 0.01 degree grid. Other angles enter exactly."""
    key = [int(seed), int(wl), *([round(sza * 100)] if float(sza).is_integer() else exact_words(sza))]
    for angle in (el, az):
        key += [round(angle * 100) + 100000] if on_centidegrees(angle) else exact_words(angle)
    key.append(STREAM_CODES[estimator_name(method)])
    return key if stream is None else key + [int(stream)]


def cell_filename(wl, sza, el, az, seed):
    angle = str(int(sza)) if float(sza).is_integer() else repr(float(sza))
    el, az = (f'{v:g}' if float(f'{v:g}') == v else repr(float(v)) for v in (el, az))
    return f'wl{wl:02d}_sza{angle}_el{el}_az{az}_s{seed}.json'


def clear_cache():
    _optics_by_wavelength.clear()
    _guides_by_wavelength.clear()


def optics_key(wl):
    return Path(_settings.tree).resolve(), wl, _settings.albedo, _settings.variant


def get_optics(wl):
    key = optics_key(wl)
    if key not in _optics_by_wavelength:
        _optics_by_wavelength[key] = optics.load(_settings.tree, wl, _settings.albedo, variant=_settings.variant)
    return _optics_by_wavelength[key]


def get_guide(wl):
    if _settings.estimator == 'unguided':
        return None
    key = optics_key(wl), _settings.estimator
    if key not in _guides_by_wavelength:
        _guides_by_wavelength[key] = build.build(get_optics(wl), _settings.estimator)
    return _guides_by_wavelength[key]


def prebake(wl):
    t = time.monotonic()
    get_guide(wl)
    return wl, time.monotonic() - t


def cell(key):
    wl, sza, el, az = key
    filename = cell_filename(wl, sza, el, az, _settings.seed)
    root = Path(_settings.out)
    path = root / (_settings.estimator + _settings.tag) / filename
    target_paths = _settings.paths.get(sza, _settings.paths.get('default'))
    if target_paths is None:
        raise ValueError(f'E_PATHS: no path count for SZA {sza:g}')
    if target_paths < 2 or _settings.batch < 1:
        raise ValueError('E_PATHS: at least two paths and a positive batch size are required')
    metadata = {
        'tree': Path(_settings.tree).name, 'variant': _settings.variant, 'albedo': _settings.albedo,
        'wl_index': wl, 'sza': sza, 'view_el': el, 'view_az': az, 'z_obs': _settings.z_obs,
        'estimator': _settings.estimator, 'alpha': _settings.alpha, 'nodes': _settings.nodes,
        'guide_orders': _settings.guide_orders, 'floor_mult': _settings.floor_mult, 'tag': _settings.tag,
        'stream': _settings.stream, 'seed': _settings.seed, 'paths': target_paths, 'batch': _settings.batch,
    }
    entropy = rng_key(_settings.seed, wl, sza, el, az, _settings.estimator, _settings.stream)
    if not (float(sza).is_integer() and on_centidegrees(el) and on_centidegrees(az)):
        # Older runs rounded these angles in the key.
        metadata['rng_key'] = entropy
    existing = run_files(root, _settings.estimator, filename, _settings.tag)
    if existing:
        record = json.loads(existing[0].read_text())
        for field, requested in metadata.items():
            if field not in record:
                if field in ('batch', 'rng_key'):
                    raise ValueError(f'E_RESUME_SETTINGS: {field} unrecorded in {existing[0]}; use a fresh output directory')
                continue
            saved = estimator_name(record[field]) if field == 'estimator' else record[field]
            if saved != requested:
                raise ValueError(f'E_RESUME_SETTINGS: {field} differs in {existing[0]}; use a fresh output directory')
        return record
    opt, guide = get_optics(wl), get_guide(wl)
    sun, x0, d0 = line_of_sight(opt, sza, z_obs=_settings.z_obs, view_el=el, view_az=az)
    ref = roulette_reference(guide, x0, d0, sun)
    floor = 1e-3 * ref * _settings.floor_mult if guide is not None else 0.
    cfg = estimator.Config(opt=opt, sun=sun, x0=x0, d0=d0, mode='segment', guide=guide, nodes=_settings.nodes, alpha_s=_settings.alpha,
                           alpha_d=_settings.alpha, ref=ref, floor=floor, guide_orders=_settings.guide_orders)
    rng = np.random.default_rng(entropy)
    n_ord = len(estimator.ORDERS)
    score_sum, score_square_sum, n = np.zeros(n_ord + 1), np.zeros(n_ord + 1), 0
    totals, batch_means, batch_sizes, stats = [], [], [], {'events': 0, 'segments': 0}
    t0, c0 = time.monotonic(), time.process_time()
    while n < target_paths:
        s, st = estimator.run(cfg, min(_settings.batch, target_paths - n), rng)
        s = np.concatenate([s, (s[:, 3] + s[:, 5])[:, None]], axis=1)
        score_sum += s.sum(0)
        score_square_sum += (s * s).sum(0)
        n += len(s)
        batch_means.append(s[:, 0].mean())
        batch_sizes.append(len(s))
        totals.append(s[:, 0])
        for k in stats:
            stats[k] += st[k]
    total_scores = np.concatenate(totals)
    mean = score_sum / n
    se = np.sqrt(np.maximum(score_square_sum / n - mean ** 2, 0) / (n - 1))
    whole = max(float(total_scores.sum()), 1e-300)
    batch_mean_array, batch_size_array = np.array(batch_means), np.array(batch_sizes)
    # batch-means standard error with size weights; equal batches give std(ddof=1)/sqrt(B)
    batch_se = (float(np.sqrt((batch_size_array * (batch_mean_array - batch_size_array @ batch_mean_array / n) ** 2).sum()
                              / ((len(batch_mean_array) - 1) * n))) if len(batch_mean_array) > 1 else None)
    out = dict(**metadata, wavelength_nm=opt.wavelength_nm,
               orders=list(estimator.ORDERS) + ['high'], mean=mean.tolist(), se=se.tolist(),
               rse=float(se[0] / mean[0]) if mean[0] else None, nonzero=float((total_scores != 0).mean()),
               top1_share=float(np.sort(total_scores)[-max(n // 100, 1):].sum() / whole), max_share=float(total_scores.max() / whole),
               batch_se=batch_se, ref=ref,
               guide_key=build.key(opt, _settings.estimator) if guide is not None else None,
               cpu_seconds=time.process_time() - c0, wall_seconds=time.monotonic() - t0, **stats)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(out) + '\n')
    tmp.replace(path)
    return out


def init(args):
    global _settings
    args.estimator = estimator_name(args.estimator)
    _settings = args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tree', required=True, help='optical input directory, laid out like examples/layers')
    parser.add_argument('--albedo', type=float, required=True, help='Lambertian surface albedo')
    parser.add_argument('--variant', default='11', help='absorber set: reads abs_<variant>/wl_NN.dat when the tree has it (default: 11)')
    parser.add_argument('--wl', required=True, help='wavelength indices, as a list with inclusive ranges: 0-29 or 0,12,29')
    parser.add_argument('--sza', required=True, help='solar zenith angles in degrees: 93,96,99')
    parser.add_argument('--view', default='20.25:0.5',
                        help='views as elevation:azimuth pairs in degrees, azimuth relative to the sun: 20.25:0.5,1.35:0.5 (default: 20.25:0.5)')
    parser.add_argument('--z-obs', type=float, default=0.1, help='observer height above the surface in km (default: 0.1)')
    parser.add_argument('--estimator', type=estimator_name, choices=sorted(STREAM_CODES), required=True,
                        help='unguided, or a guide projected the indicated number of times')
    parser.add_argument('--alpha', type=float, default=0.3,
                        help='analogue share of the guided distance and direction mixtures (default: 0.3)')
    parser.add_argument('--nodes', type=int, default=16, help='score intervals on each path segment (default: 16)')
    parser.add_argument('--paths', required=True,
                        help='paths per cell: N for every cell, or sza:N pairs with an optional default N, as in 93:1000000,2000000')
    parser.add_argument('--batch', type=int, default=4000,
                        help='paths per batch; a replay of a cell needs the same value (default: 4000)')
    parser.add_argument('--seed', type=int, default=1, help='first word of the random key (default: 1)')
    parser.add_argument('--out', required=True, help='output root; existing cell files are kept, and one recorded with other settings is an error')
    parser.add_argument('--guide-orders', type=int, default=None, help='guide event and direction sampling below this scattering order; roulette still uses the guide')
    parser.add_argument('--floor-mult', type=float, default=1.0, help='roulette floor = 1e-3 x guide view radiance x this')
    parser.add_argument('--stream', type=int, default=None,
                    help='extra word of the random key, e.g. a state number: the key holds no tree, so two trees swept '
                         'with the same seed would otherwise share their random numbers')
    parser.add_argument('--tag', default='', help='suffix of the output folder <estimator><tag>')
    parser.add_argument('--jobs', type=int, default=1, help='worker processes (default: 1)')
    args = parser.parse_args(argv)
    try:
        args.paths = parse_paths(args.paths)
        wls = parse_list(args.wl, int)
        szas = parse_list(args.sza)
        views = parse_views(args.view)
    except ValueError as exc:
        parser.error(str(exc))
    if args.jobs < 1:
        parser.error('E_JOBS: --jobs must be a positive integer')
    if args.batch < 1:
        parser.error('E_PATHS: --batch must be a positive integer')
    if args.seed < 0 or (args.stream is not None and args.stream < 0):
        parser.error('E_RNG_KEY: --seed and --stream must be nonnegative')
    if any(not 0 <= s <= 180 for s in szas):
        parser.error('E_LIST: --sza must lie in [0, 180] degrees')
    # The sampling settings every cell passes to estimator.Config, checked here before any guide is built.
    guided = args.estimator != 'unguided'
    try:
        validate_sampling(SimpleNamespace(guide=object() if guided else None, alpha_s=args.alpha, alpha_d=args.alpha,
                                          r_min=estimator.Config.r_min, ref=1.0, floor=1e-3 * args.floor_mult if guided else 0.,
                                          mode='segment', nodes=args.nodes))
    except ValueError as exc:
        parser.error(str(exc))
    if 'default' not in args.paths and any(s not in args.paths for s in szas):
        missing = ', '.join(f'{s:g}' for s in szas if s not in args.paths)
        parser.error(f'E_PATHS: no path count for SZA {missing}; add sza:N pairs or a default N')
    keys = [(w, s, e, z) for w in wls for s in szas for e, z in views]
    if len({cell_filename(*key, args.seed) for key in keys}) != len(keys):
        parser.error('E_LIST: --wl, --sza and --view name the same cell more than once')
    init(args)
    t = time.monotonic()

    def report(results):
        for i, r in enumerate(results, 1):
            print(f"cell {i}/{len(keys)} wl {r['wl_index']:02d} sza {r['sza']:g} "
                  f"I {r['mean'][0]:.10e} SE {r['se'][0]:.4e} cpu {r['cpu_seconds']:.1f}s", flush=True)

    def guide_line(wl, seconds):
        print(f'guide wl {wl:02d} {seconds:.0f}s', flush=True)

    def serial(todo):
        built = set()
        for key in keys:
            if key in todo and key[0] not in built:
                guide_line(*prebake(key[0]))
                built.add(key[0])
            yield cell(key)

    try:
        # Only wavelengths with a cell still to run need a guide; finished cells are read back and compared.
        todo = set()
        if args.estimator != 'unguided':
            todo = {key for key in keys
                    if not run_files(Path(args.out), args.estimator, cell_filename(*key, args.seed), args.tag)}
        if args.jobs == 1:
            report(serial(todo))
        else:
            with Pool(args.jobs, initializer=init, initargs=(args,)) as pool:
                for wl, seconds in pool.imap_unordered(prebake, sorted({key[0] for key in todo})):
                    guide_line(wl, seconds)
                report(pool.imap_unordered(cell, keys))
    except (OSError, ValueError) as exc:
        if isinstance(exc, ValueError) and not str(exc).startswith('E_'):
            raise
        parser.exit(2, f'{exc}\n')
    print(f'SWEEP_DONE {args.estimator} cells {len(keys)} seconds {time.monotonic() - t:.0f}', flush=True)


if __name__ == '__main__':
    main()
