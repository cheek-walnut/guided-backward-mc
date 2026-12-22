"""Judge Stokes cells against SMART-G with the registered E1, E3 and E4 settings."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from e3 import BATCH, CASES, STOKES, MEANS, ERRORS, collect_rows


SETTINGS = Path(__file__).resolve().parents[1] / 'runs/e3_settings.json'
DAY = (30, 60, 80)  # judged at viewing azimuths 10, 90 and 170 only
LIMITS = ('bias_z', 'chi2_low', 'chi2_high', 'z_p95_max')
VZA = (0, 9, 18, 26, 34, 41, 48, 54, 60, 65, 70, 74, 78, 81, 84, 86, 88, 89, 90)  # IPRT phase III ground grid


def settings(case, sza):
    key = f'{case}_day' if sza in DAY else f'{case}_sza{sza:g}'
    groups = json.loads(SETTINGS.read_text())
    if key not in groups:
        raise ValueError(f'E_SETTINGS no registered settings for {case} SZA {sza:g}')
    return groups[key]


def departures(cells, a):
    """Differences between the judged cells and the registered run; an empty list makes the verdict the registered one."""
    plan = json.loads(SETTINGS.read_text())['runs'].get(a.case, {}).get(f'{a.sza:g}')
    if plan is None:
        return ['no registered run']
    found = [] if a.stream in plan['streams'] else [
        f'streams {a.stream} instead of ' + ' or '.join(map(str, plan['streams']))]
    for name in ('paths', 'batch', 'estimator'):
        values = {cell[name] for row in cells for cell in row['cells']}
        if values != {plan[name]}:
            found.append(f'{name} {", ".join(map(str, sorted(values)))} instead of {plan[name]}')
    return found


def selected(records, a):
    cells = {}
    for row in records:
        if row['case'] != a.case or float(row['sza']) != a.sza or int(row['stream']) not in a.stream:
            continue
        key = float(row['vza']), float(row['vaa']), int(row['stream'])
        if key in cells:
            raise ValueError(f'E_CELLS duplicate {key}')
        mean, se = (np.array([float(row[k]) for k in keys]) for keys in (MEANS, ERRORS))
        paths = int(row['paths'])
        share = float(row['max_share'])
        if (paths < 2 or not np.isfinite([mean, se]).all() or np.any(se < 0) or not 0 <= share <= 1):
            raise ValueError(f'E_CELLS invalid estimate at {key}')
        cells[key] = dict(paths=paths, mean=mean, se=se, max_share=share, batch=int(row.get('batch') or BATCH),
                          estimator=row.get('estimator') or 'unguided', **{
            k: None if row[k] in ('', None) else float(row[k])
            for k in ('batch_median_over_mean', 'batch_median_over_mean_s0_to_stream')})
    return cells


def read_cells(a, ref, s):
    if a.cells.is_dir():
        cells = selected(collect_rows(a.cells, f'{a.case}_sza{a.sza:g}'), a)
    else:
        with a.cells.open(newline='') as f:
            cells = selected(csv.DictReader(f), a)
    indices = np.flatnonzero(np.asarray(ref['sza']) == a.sza)
    if indices.size != 1:
        raise ValueError('E_REF_GRID SZA absent or ambiguous in reference')
    sz = indices.item()
    reference, sd = ref[a.case][sz], ref[a.case + '_std'][sz]
    rows = []
    z_axis, az_axis = ref['vza'], ref['vaa']
    if not np.array_equal(z_axis, VZA) or not np.array_equal(az_axis, np.arange(0, 181, 10)):
        raise ValueError('E_REF_GRID expected the full ground viewing grid')
    for j, z in enumerate(z_axis):
        for k, az in enumerate(az_axis):
            if a.sza in DAY and az not in (10, 90, 170):
                continue
            group = []
            for stream in a.stream:
                key = (z, az, stream)
                if key not in cells:
                    raise ValueError(f'E_CELLS missing VZA {z:g} VAA {az:g} stream {stream}')
                group.append(cells[key])
            rows.append(dict(vza=z, vaa=az, cells=group, excluded=z in s['exclude_vza'],
                             aureole=s['aureole_deg'] > 0 and scattering_angle(a.sza, z, az) <= s['aureole_deg'],
                             reference=reference[j, k].astype(float), std=sd[j, k].astype(float)))
    return rows


def pooled(cells):
    n = sum(c['paths'] for c in cells)
    weights = np.array([c['paths'] / n for c in cells])[:, None]
    x, se = (np.stack([c[key] for c in cells]) for key in ('mean', 'se'))
    return (x * weights).sum(0), np.sqrt(((se * weights)**2).sum(0))


def tails(rows, streams):
    shares, ratios = [], []
    for row in rows:
        cells = row['cells']
        sums = [c['paths'] * c['mean'][0] for c in cells]
        if sum(sums) > 0:
            shares.append(max(c['max_share'] * total for c, total in zip(cells, sums)) / sum(sums))
        # Exact batch medians are stored for each stream and each contiguous prefix starting at zero.
        ratio = None
        if len(streams) == 1:
            ratio = cells[0]['batch_median_over_mean']
        elif streams == list(range(len(streams))):
            ratio = cells[-1]['batch_median_over_mean_s0_to_stream']
        if ratio is not None:
            ratios.append(ratio)
    return dict(max_share=max(shares, default=None), min_batch_median_over_mean=min(ratios, default=None))


def scattering_angle(sza, vza, vaa):
    s, z, a = np.deg2rad([sza, vza, vaa])
    # Difference of the viewing and solar directions, stable even at zero angle.
    h = np.sin((z-s) / 2)**2 + np.sin(z) * np.sin(s) * np.sin(a / 2)**2
    return np.rad2deg(2 * np.arcsin(np.sqrt(np.clip(h, 0., 1.))))


def summarize(rows, i, s, exact, judge):
    if not rows:
        return dict(n=0, verdict='INCONCLUSIVE' if judge else None)
    name = STOKES[i]
    if not judge:  # groups set apart can hold directions the reference leaves without light or an error
        kept = [r for r in rows if exact or (r['reference'][0] > 0 and r['std'][i] > 0)]
        if len(kept) < len(rows):
            return dict(summarize(kept, i, s, exact, judge), without_reference=len(rows) - len(kept))
    mc = np.array([r['mc'][i] for r in rows])
    se = np.array([r['se'][i] for r in rows])
    ref = np.array([r['reference'][i] for r in rows])
    sd = np.array([r['std'][i] for r in rows])
    intensity = np.array([r['reference'][0] for r in rows])
    if not np.isfinite([mc, se, ref, sd, intensity]).all() or np.any(intensity <= 0):
        raise ValueError('E_REF_STD nonfinite data or nonpositive reference intensity')
    delta = mc - ref
    rel = delta / intensity
    worst = int(np.argmax(abs(rel)))
    row = rows[worst]
    st = dict(n=len(rows), rel_median=np.median(abs(rel)), rel_p95=np.percentile(abs(rel), 95),
              rel_max=abs(rel[worst]), max_at=[float(row['vza']), float(row['vaa'])],
              precision_p95=np.percentile(se / intensity, 95))
    if exact and np.all(ref == 0) and np.all(sd == 0):
        # Check every stream: opposite nonzero values must not cancel in the pooled mean.
        passed = bool(np.all(mc == 0) and np.all(se == 0) and all(
            c['mean'][i] == 0 and c['se'][i] == 0 for r in rows for c in r['cells']))
        st.update(exact_zero=passed)
        if judge:
            st.update(checks={'exact_zero': passed}, verdict='PASS' if passed else 'FAIL')
        return st
    if np.any(sd <= 0):
        bad = rows[np.flatnonzero(sd <= 0)[0]]
        raise ValueError(f'E_REF_STD {name} VZA {bad["vza"]:g} VAA {bad["vaa"]:g}')
    combined = np.hypot(se, sd)
    z = delta / combined
    st.update(chi2_per_cell=np.mean(z*z), abs_z_median=np.median(abs(z)), abs_z_p95=np.percentile(abs(z), 95),
              mean_z=z.mean(), mean_z_se=1/np.sqrt(len(rows)))
    if name == 'I':
        weights = (intensity / combined)**2
        st.update(weighted_rel=np.average(rel, weights=weights), weighted_rel_se=1/np.sqrt(weights.sum()),
                  positive=int(np.sum(rel > 0)))
    if judge:
        observed = [abs(st['mean_z']) / st['mean_z_se'], st['chi2_per_cell'], st['chi2_per_cell'], st['abs_z_p95']]
        checks = {k: None if s[k] is None else bool(x >= s[k] if k == 'chi2_low' else x <= s[k])
                  for k, x in zip(LIMITS, observed)}
        checks['precision'] = bool(st['precision_p95'] <= s['precision'][name])
        st.update(checks=checks, verdict=('INCONCLUSIVE' if not checks['precision'] else
                                          'FAIL' if False in checks.values() else 'PASS'))
    return st


def statistics(rows, s, case=None):
    """E1 is Rayleigh only, so its MC V must be exactly zero against an exactly zero reference."""
    signs = np.array([1, 1, s['sign']['U'], s['sign']['V']])
    for r in rows:
        x, se = pooled(r['cells'])
        r.update(mc=signs[:len(x)] * np.pi * x, se=np.pi * se)
    main = [r for r in rows if not (r['excluded'] or r['aureole'])]
    groups = {'judged': main, 'aureole': [r for r in rows if r['aureole']]}
    for z in s['exclude_vza']:
        groups[f'excluded_vza_{z:g}'] = [r for r in rows if r['vza'] == z]
    stats = {g: {} for g in groups}
    for name in s['components']:
        i = STOKES.index(name)
        exact = all(r['reference'][i] == r['std'][i] == 0 for r in (main or rows))
        if case == 'e1' and name == 'V' and not all(r['reference'][i] == r['std'][i] == 0 for r in rows):
            raise ValueError('E_REF_GRID E1 reference V must be exactly zero')
        for g, subset in groups.items():
            stats[g][name] = summarize(subset, i, s, exact, g == 'judged')
    verdicts = [st['verdict'] for st in stats['judged'].values()]
    verdict = next((v for v in ('INCONCLUSIVE', 'FAIL') if v in verdicts), 'PASS')
    # Agreement checks that fail stay visible when a precision shortfall makes the verdict INCONCLUSIVE.
    failed = [name for name, st in stats['judged'].items()
              if any(ok is False for check, ok in st.get('checks', {}).items() if check != 'precision')]
    return dict(direct_scale=s['direct_scale'], groups=stats, verdict=verdict, failed_components=failed)


def markdown(r):
    settings = r['settings']
    judged = r['evaluation']['groups']['judged']
    precision = ', '.join(f'{name} {settings["precision"][name]:g}' for name in settings['components'])
    failed = r['evaluation']['failed_components']
    note = f' (agreement checks fail for {", ".join(failed)}: no pass can be declared)' if failed else ''
    lines = [f'# {r["case"].upper().replace("_TOA", "")} {"120 km" if r["case"].endswith("_toa") else "ground"} comparison at SZA {r["sza"]:g}°', '',
             f'**{r["verdict"]}**{note}. Compared {r["cells"]} directions and judged {judged["I"]["n"]}, '
             f'using streams {r["streams"]}.', '',
             f'Limits: absolute bias ≤ {settings["bias_z"]:g} SE, χ²/cell {settings["chi2_low"]:g} to '
             f'{settings["chi2_high"]:g}, and p95 abs(z) ≤ {settings["z_p95_max"]:g}. '
             f'Precision is the Monte Carlo standard error divided by SMART-G intensity '
             f'(p95 limits: {precision}).', '',
             '| Group | Stokes | Cells | Bias (SE) | χ²/cell | Median abs(z) | p95 abs(z) | Precision p95 | Verdict |',
             '|---|---|---:|---:|---:|---:|---:|---:|---|']

    if r['departures']:
        lines[2:2] = [f'**Diagnostic, not the registered verdict**: {"; ".join(r["departures"])}.', '']

    def fmt(x):
        return '—' if x is None else f'{x:.6g}'

    for group, components in r['evaluation']['groups'].items():
        for name, st in components.items():
            if not st['n']:
                continue
            bias = st['mean_z'] / st['mean_z_se'] if 'mean_z' in st else None
            vals = [bias, *(st.get(k) for k in ('chi2_per_cell', 'abs_z_median', 'abs_z_p95', 'precision_p95'))]
            verdict = st.get('verdict', '—')
            if 'exact_zero' in st:
                verdict += ' (exact zero check)'
            lines.append(f'| {group} | {name} | {st["n"]} | ' + ' | '.join(map(fmt, vals)) + f' | {verdict} |')
    t = r['tails']
    lines.extend(['', f'Maximum single-path share {fmt(t["max_share"])}. '
                  f'Minimum batch median/mean {fmt(t["min_batch_median_over_mean"])}.'])
    if len(r['streams']) > 1 and r['streams'] != list(range(len(r['streams']))):
        lines.append('The batch median/mean is available for single streams and consecutive streams starting at zero.')
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cells', type=Path, required=True, help='Cell summary CSV or run directory')
    p.add_argument('--ref', type=Path, required=True, help='smartg_ground.npz written by e3_inputs.py')
    p.add_argument('--case', choices=CASES, required=True, help='Case to judge')
    p.add_argument('--sza', type=int, required=True, help='Solar zenith angle in degrees')
    p.add_argument('--stream', type=int, nargs='+', default=[0], help='Streams to pool by path count (default: 0)')
    p.add_argument('--json', type=Path, help='Write the full report to this JSON file')
    p.add_argument('--md', type=Path, help='Write the printed Markdown summary to this file')
    a = p.parse_args()
    if min(a.stream) < 0 or len(set(a.stream)) != len(a.stream):
        p.error('E_CELLS expected distinct nonnegative streams')
    a.stream.sort()
    try:
        s = settings(a.case, a.sza)
        with np.load(a.ref) as ref:
            rows = read_cells(a, ref, s)
        evaluation = statistics(rows, s, a.case)
        report = dict(case=a.case, sza=a.sza, streams=a.stream, departures=departures(rows, a), settings=s, cells=len(rows), missing=[],
                      tails=tails(rows, a.stream), evaluation=evaluation, verdict=evaluation['verdict'])
        md = markdown(report)
        if a.json:
            a.json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        if a.md:
            a.md.write_text(md)
        print(md, end='')
        # A diagnostic keeps its verdict in the report, but never exits as a registered one.
        return 4 if report['departures'] else {'PASS': 0, 'FAIL': 1, 'INCONCLUSIVE': 3}[report['verdict']]
    except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
        p.exit(2, f'{exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
