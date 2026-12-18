"""Time the NumPy estimator and the Dr.Jit zones tracer on one case, and summarise the timings with bootstrap intervals.

    speed.py measure --tree DIR --wl K --albedo A --sza S --estimator guided-5pass --case NAME --label TEXT
                     --paths numpy=131072,llvm:1=1048576,llvm:10=4194304,metal=16777216 --out FILE.csv
                     [--reps 12] [--seed 1] [--view 20.25:0.5] [--z-obs 0.1] [--numpy-batch 16384] [--chunk 4194304]
    speed.py summarize FILE.csv [FILE.csv ...] [--boot 10000] [--seed 0]

Backends are numpy, llvm:T (the Dr.Jit LLVM backend with T threads), cuda and metal. NumPy runs on one thread:
the script sets the BLAS thread variables to 1 before NumPy loads. Both estimators use the sweep.py sampling
defaults (segment scoring with 16 intervals, analogue share 0.3, roulette floor 1e-3 of the guide view radiance).

measure builds or reads the guide through the cache in gmc/build.py. Set SPHERICAL_MC_CACHE to an empty directory
to time a fresh build. It then makes one untimed warm-up call per backend; for Dr.Jit this call includes kernel
compilation or a kernel cache read. Each replicate runs every backend once, with its own random stream, in the
order of one row of a Williams design: over a multiple of its row count every backend takes every position equally
often and follows every other backend equally often. The timer covers only the public calls, estimator.run for
NumPy (--numpy-batch paths per call) and Tracer.run for Dr.Jit (--chunk paths per call, which return the scores in
host memory); the score sums are taken outside it. Each run appends one CSV row with its path count, the Dr.Jit
thread count in effect, wall and CPU seconds, and the sum, sum of squares and largest value of the total intensity
scores. The guide build and every warm-up call also get a row. The label column carries the machine description
given with --label; the script itself records only the platform, the CPU affinity count where the system reports
one, and package versions.

summarize checks that all rows of one label and case share their settings, that every backend named in --paths
holds every replicate from 0 to --reps - 1 exactly once with the same path count, thread count and call size and
finite values, then prints two Markdown tables per label and case. The first gives, for each backend:
- paths per wall second, pooled over replicates
- speedup against numpy, as the ratio of pooled throughputs
- per-path variance ratio, as the pooled relative variance of the total score divided by that of numpy
  (without a guide the underlying ratio is one apart from rounding; a guide is sampled in two stages by the
  tracer, which changes the variance but not the mean)
- equal-precision speedup: the speedup divided by the variance ratio, i.e. the ratio of times to reach the
  same relative standard error
- z score of the pooled mean against numpy
Intervals are 95 % percentile bootstrap intervals that resample replicates as blocks, so every draw keeps the
backends of one replicate together. The equal-precision speedup is shown only where the variance ratio is
stable: no single path holds 5 % of the summed squares in that backend or in numpy, and leaving out any one
replicate moves the ratio by at most 30 %. A z score is starred when the combined relative standard error of the
two means exceeds 1.5 %. The second table gives the range of the speedup and variance ratio when one replicate is
left out, the largest single path's share of the summed squares, the stability verdict and the equal-precision
speedup before that check. Incomplete or inconsistent rows end summarize with status 2; a z score of 4 or more
prints the tables and ends it with status 3.
"""
import os

for _variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_variable] = '1'

import argparse  # noqa: E402
import csv  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gmc import build, estimator, optics  # noqa: E402
from gmc.sampling import roulette_reference  # noqa: E402
from gmc.scene import line_of_sight  # noqa: E402

# The variance ratio, and with it the equal-precision speedup, counts as stable when no single path holds
# SHARE_LIMIT of the summed squares in the backend or in numpy and leaving out any one replicate moves the
# ratio by at most SPREAD_LIMIT.
SHARE_LIMIT, SPREAD_LIMIT = 0.05, 0.30
# A z score of the pooled mean against numpy at or above Z_LIMIT ends summarize with status 3; above POWER_LIMIT
# combined relative standard error the z score is marked as having little power.
Z_LIMIT, POWER_LIMIT = 4.0, 0.015
# Columns that must agree across all rows of one label and case.
SETTINGS = ('platform', 'python', 'numpy', 'drjit', 'tree', 'wl', 'albedo', 'sza', 'view', 'z_obs', 'estimator',
            'guide_key', 'plan', 'reps', 'seed')
ESTIMATORS = ('unguided', 'guided-1pass', 'guided-3pass', 'guided-5pass', 'guided-10pass')
COLUMNS = ('label', 'platform', 'python', 'numpy', 'drjit', 'cpus', 'case', 'tree', 'wl', 'albedo', 'sza', 'view',
           'z_obs', 'estimator', 'guide_key', 'plan', 'reps', 'seed', 'kind', 'backend', 'threads', 'rep', 'position',
           'paths', 'call', 'wall_s', 'cpu_s', 'total_sum', 'total_sumsq', 'total_max')


def parse_backend(spec):
    """'numpy', 'cuda', 'metal' or 'llvm:T' -> (name, threads or None)."""
    if spec in ('numpy', 'cuda', 'metal'):
        return spec, None
    name, _, threads = spec.partition(':')
    if name == 'llvm' and threads.isdigit() and int(threads) > 0:
        return name, int(threads)
    raise ValueError(f"E_BACKEND: {spec!r} is not numpy, cuda, metal or llvm:T with T >= 1")


def parse_paths(text):
    """'numpy=131072,llvm:1=1048576' -> ordered {backend spec: path count}."""
    out = {}
    for part in text.split(','):
        spec, sep, count = part.partition('=')
        if not sep or not count.isdigit() or int(count) < 2:
            raise ValueError(f'E_PATHS: {part!r} is not BACKEND=N with an integer N >= 2')
        parse_backend(spec)
        if spec in out:
            raise ValueError(f'E_PATHS: backend {spec!r} is listed twice')
        out[spec] = int(count)
    return out


def stream_seed(*words):
    """A 64-bit Philox seed derived from integer words."""
    return int(np.random.SeedSequence(words).generate_state(1, np.uint64)[0])


def config(opt, sza, view, z_obs, kind):
    sun, x0, d0 = line_of_sight(opt, sza, z_obs=z_obs, view_el=view[0], view_az=view[1])
    guide = None if kind == 'unguided' else build.build(opt, kind)
    ref = roulette_reference(guide, x0, d0, sun)
    floor = 1e-3 * ref if guide is not None else 0.
    return estimator.Config(opt=opt, sun=sun, x0=x0, d0=d0, guide=guide, ref=ref, floor=floor)


def williams(n):
    """Williams design rows: every backend once per position, every ordered neighbour pair equally often."""
    first = [0]
    for k in range(1, n):
        first.append((first[-1] + (k if k % 2 else n - k)) % n)
    rows = [[(x + i) % n for x in first] for i in range(n)]
    return rows if n % 2 == 0 else rows + [row[::-1] for row in rows]


def measure(args):
    paths = parse_paths(args.paths)
    view = tuple(float(v) for v in args.view.split(':'))
    drjit_version = ''
    if any(parse_backend(spec)[0] != 'numpy' for spec in paths):
        import drjit as dr
        from gmc_drjit.zones.estimator import Tracer
        drjit_version = dr.__version__
    affinity = getattr(os, 'sched_getaffinity', None)
    common = dict(label=args.label, platform=f'{platform.system()} {platform.machine()}',
                  python=platform.python_version(), numpy=np.__version__, drjit=drjit_version, case=args.case,
                  tree=Path(args.tree).name, wl=args.wl, albedo=args.albedo, sza=args.sza, view=args.view,
                  z_obs=args.z_obs, estimator=args.estimator, cpus=len(affinity(0)) if affinity else '',
                  plan=' '.join(paths), reps=args.reps, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists() or out.stat().st_size == 0
    if not new:
        with out.open(newline='') as stream:
            if next(csv.reader(stream), None) != list(COLUMNS):
                raise ValueError(f'E_CSV_HEADER: {out} has other columns than this script writes; use a new file')
    with out.open('a', newline='') as stream:
        writer = csv.DictWriter(stream, COLUMNS)
        if new:
            writer.writeheader()

        def write(**row):
            writer.writerow({**common, **row})
            stream.flush()

        opt = optics.load(args.tree, args.wl, args.albedo)
        guided = args.estimator != 'unguided'
        cached = guided and (build.cache_dir() / f'{build.key(opt, args.estimator)}.npz').is_file()
        t, c = time.perf_counter(), time.process_time()
        cfg = config(opt, args.sza, view, args.z_obs, args.estimator)
        common['guide_key'] = build.key(opt, args.estimator) if guided else ''
        if guided:
            write(kind='guide-cached' if cached else 'guide', backend='numpy', wall_s=time.perf_counter() - t,
                  cpu_s=time.process_time() - c)
        tracers = {}

        def sample(spec, count, words):
            """Run count paths. Only the public run calls are timed; the score sums are taken outside the timer."""
            name, threads = parse_backend(spec)
            wall = cpu = total = square = 0.
            largest = 0.
            if name == 'numpy':
                rng = np.random.default_rng(words)
                calls = [(min(args.numpy_batch, count - start), start) for start in range(0, count, args.numpy_batch)]
                used = 1
            else:
                if name not in tracers:
                    tracers[name] = Tracer(cfg, name)
                if threads is not None:
                    dr.set_thread_count(threads)
                used = dr.thread_count() if name == 'llvm' else ''
                seed = stream_seed(*words)
                calls = [(min(args.chunk, count - start), start) for start in range(0, count, args.chunk)]
            for size, start in calls:
                t, c = time.perf_counter(), time.process_time()
                if name == 'numpy':
                    score = estimator.run(cfg, size, rng)[0]
                else:
                    score = tracers[name].run(size, seed, start)[0]
                wall += time.perf_counter() - t
                cpu += time.process_time() - c
                x = score[:, 0].astype(np.float64)
                total += float(x.sum())
                square += float(x @ x)
                largest = max(largest, float(np.abs(x).max()))
            return dict(paths=count, threads=used, call=max(size for size, _ in calls), wall_s=wall, cpu_s=cpu,
                        total_sum=repr(total), total_sumsq=repr(square), total_max=repr(largest))

        specs = list(paths)
        case_word = [args.seed, args.wl, round(args.sza * 1000)]
        for index, spec in enumerate(specs):
            count = min(paths[spec], args.chunk if spec != 'numpy' else args.numpy_batch)
            write(kind='warmup', backend=spec, **sample(spec, count, case_word + [1_000_000, index]))
        orders = williams(len(specs))
        for rep in range(args.reps):
            for position, index in enumerate(orders[rep % len(orders)]):
                spec = specs[index]
                row = sample(spec, paths[spec], case_word + [rep, index])
                write(kind='sample', backend=spec, rep=rep, position=position, **row)
                print(f"{args.case} rep {rep} {spec:9s} {row['paths'] / row['wall_s']:12.0f} paths/s", flush=True)


def blocks(group):
    """Sample rows as {backend: arrays over replicates (paths, wall, sum, sum of squares, largest)}, sorted by
    replicate. The run must be complete: every planned backend holds every planned replicate once, with finite
    values."""
    missing = sorted({k for r in group for k in SETTINGS if r.get(k) is None})
    if missing:
        raise ValueError(f"E_SUMMARY_ROWS: column {', '.join(missing)} is missing; the file was not written by measure")
    if len({tuple(r[k] for k in SETTINGS) for r in group}) != 1:
        raise ValueError('E_SUMMARY_ROWS: rows of one label and case come from different measure settings')
    plan, reps = group[0]['plan'], group[0]['reps']
    if int(reps) < 2:
        raise ValueError('E_SUMMARY_ROWS: at least two replicates are needed for intervals')
    samples = {spec: {} for spec in plan.split()}
    for r in group:
        if r['kind'] == 'sample':
            if r['backend'] not in samples:
                raise ValueError(f"E_SUMMARY_ROWS: backend {r['backend']} is not in the plan {plan!r}")
            if r['rep'] in samples[r['backend']]:
                raise ValueError(f"E_SUMMARY_ROWS: replicate {r['rep']} of {r['backend']} appears twice")
            samples[r['backend']][r['rep']] = r
    expected = {str(k) for k in range(int(reps))}
    for spec, by_rep in samples.items():
        if len({(r['paths'], r.get('threads', ''), r.get('call', '')) for r in by_rep.values()}) > 1:
            raise ValueError(f'E_SUMMARY_ROWS: {spec} replicates differ in paths, threads or paths per call')
        if set(by_rep) != expected:
            raise ValueError(f'E_SUMMARY_ROWS: {spec} holds {len(by_rep)} of the {reps} planned replicates')
    out = {}
    for spec, by_rep in samples.items():
        ordered = [by_rep[k] for k in sorted(by_rep, key=int)]
        arrays = tuple(np.array([float(r[k]) for r in ordered])
                       for k in ('paths', 'wall_s', 'total_sum', 'total_sumsq', 'total_max'))
        if not all(np.isfinite(a).all() for a in arrays) or (arrays[0] < 2).any() or (arrays[1] <= 0).any():
            raise ValueError(f'E_SUMMARY_ROWS: {spec} has a non-finite value, fewer than two paths or no time')
        out[spec] = arrays
    return out


def statistics(n, w, s, q):
    """Throughput, mean, relative per-path variance and variance of the mean, pooled over the last axis."""
    n, w, s, q = (a.sum(-1) for a in (n, w, s, q))
    mean = s / n
    variance = q / n - mean ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        return n / w, mean, variance / mean ** 2, variance / n


def summarize(args):
    rows = []
    for path in args.files:
        with open(path, newline='') as stream:
            read = list(csv.DictReader(stream))
        if not read:
            raise ValueError(f'E_SUMMARY_ROWS: {path} holds no rows')
        rows += read
    rng = np.random.default_rng(args.seed)
    groups = {}
    for r in rows:
        groups.setdefault((r['label'], r['case']), []).append(r)
    disagreements = []
    for (label, case), group in groups.items():
        data = blocks(group)
        if 'numpy' not in data:
            raise ValueError(f'E_SUMMARY_ROWS: {case} ({label}) has no numpy rows, so no speedup can be formed')
        first = group[0]
        print(f"### {case} ({label}): {first['estimator']}, SZA {float(first['sza']):g}, "
              f"tree {first['tree']}, wavelength index {first['wl']}\n")
        for r in group:
            if r['kind'] in ('guide', 'guide-cached'):
                what = 'Guide build' if r['kind'] == 'guide' else 'Guide read from the cache'
                print(f"{what}: {float(r['wall_s']):.1f} s wall, {float(r['cpu_s']):.1f} CPU-s.\n")
        warm = {r['backend']: float(r['wall_s']) for r in group if r['kind'] == 'warmup'}
        threads = {r['backend']: r['threads'] for r in group if r['kind'] == 'sample'}
        batch = {r['backend']: r['call'] for r in group if r['kind'] == 'sample'}
        count = len(data['numpy'][0])
        # Replicates are blocks that hold every backend: resample them jointly.
        pick = rng.integers(0, count, (args.boot, count))
        stats = {spec: statistics(*a[:4]) for spec, a in data.items()}
        draws = {spec: statistics(*(x[pick] for x in a[:4])) for spec, a in data.items()}
        keep = ~np.eye(count, dtype=bool)
        jack = {spec: statistics(*(np.broadcast_to(x, (count, count))[keep].reshape(count, count - 1)
                                   for x in a[:4])) for spec, a in data.items()}
        shares = {spec: float((a[4] ** 2).max() / a[3].sum()) for spec, a in data.items()}

        def interval(point, values):
            lo, hi = np.percentile(values, [2.5, 97.5])
            return f'{point:.3g} [{lo:.3g}, {hi:.3g}]'

        table, notes, lines = [], set(), []
        for spec, a in data.items():
            rate, mean, rel, var_mean = stats[spec]
            speed, ratio = rate / stats['numpy'][0], rel / stats['numpy'][2]
            boot_speed = draws[spec][0] / draws['numpy'][0]
            boot_ratio = draws[spec][2] / draws['numpy'][2]
            jack_speed = jack[spec][0] / jack['numpy'][0]
            jack_ratio = jack[spec][2] / jack['numpy'][2]
            stable = (max(shares[spec], shares['numpy']) < SHARE_LIMIT
                      and bool(np.all(np.abs(jack_ratio / ratio - 1) <= SPREAD_LIMIT)))
            if spec == 'numpy':
                z, equal = '–', '1'
            else:
                score = (mean - stats['numpy'][1]) / np.sqrt(var_mean + stats['numpy'][3])
                power = np.sqrt(var_mean + stats['numpy'][3]) / abs(stats['numpy'][1])
                if not np.isfinite(score) or abs(score) >= Z_LIMIT:
                    disagreements.append(f'{case} ({label}) {spec}: z = {score:+.2f}')
                z = f'{score:+.2f}' + ('*' if power > POWER_LIMIT else '')
                if power > POWER_LIMIT:
                    notes.add(f'\\* The combined relative standard error of the two means is above '
                              f'{POWER_LIMIT:.1%}, so this z score has little power.')
                equal = interval(speed / ratio, boot_speed / boot_ratio) if stable else 'not stable'
            sizes = ', '.join(f'{int(c):,}' for c in sorted(set(a[0])))
            table.append(f'| {spec} | {threads.get(spec) or "–"} | {sizes} | {batch.get(spec, "")} | {rate:,.0f} | '
                         f'{interval(speed, boot_speed)} | {interval(ratio, boot_ratio)} | {equal} | {z} |')
            lines.append(f'| {spec} | {count} | {jack_speed.min():.3g}–{jack_speed.max():.3g} | '
                         f'{jack_ratio.min():.3g}–{jack_ratio.max():.3g} | {shares[spec]:.2g} | '
                         f'{"–" if spec == "numpy" else "yes" if stable else "no"} | {speed / ratio:.3g} | '
                         f'{warm.get(spec, float("nan")):.2f} |')
        print('| Backend | Threads | Paths per replicate | Paths per call | Paths per wall second | Speedup | '
              'Variance ratio | Equal-precision speedup | z vs numpy |')
        print('|---|---:|---:|---:|---:|---|---|---|---:|')
        print('\n'.join(table) + '\n')
        if notes:
            print('\n'.join(sorted(notes)) + '\n')
        print('| Backend | Replicates | Speedup without one replicate | Variance ratio without one replicate | '
              'Largest path share of summed squares | Variance ratio stable | Equal-precision speedup before the '
              'stability check | Warm-up call (s) |')
        print('|---|---:|---|---|---:|---|---:|---:|')
        print('\n'.join(lines) + '\n')
    if disagreements:
        raise MeanMismatch('E_SUMMARY_MEAN: |z| >= 4 against numpy for ' + '; '.join(disagreements))


class MeanMismatch(Exception):
    """A pooled mean disagrees with numpy; the tables are printed, the exit status is 3."""


def main(argv=None):
    parser = argparse.ArgumentParser(prog='speed.py', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    m = sub.add_parser('measure', help='time the estimators on one case and append rows to a CSV file')
    m.add_argument('--tree', required=True, help='optical input tree')
    m.add_argument('--wl', type=int, required=True, help='wavelength index')
    m.add_argument('--albedo', type=float, required=True, help='surface albedo')
    m.add_argument('--sza', type=float, required=True, help='solar zenith angle in degrees')
    m.add_argument('--estimator', choices=ESTIMATORS, required=True, help='unguided, or a guide projected N times')
    m.add_argument('--case', required=True, help='case name written to every row')
    m.add_argument('--label', required=True, help='machine description written to every row')
    m.add_argument('--paths', required=True, help='paths per replicate for each backend, as numpy=131072,llvm:1=1048576')
    m.add_argument('--out', required=True, help='CSV file; rows are appended')
    m.add_argument('--reps', type=int, default=12, help='replicates (default: 12)')
    m.add_argument('--seed', type=int, default=1, help='first word of every random key (default: 1)')
    m.add_argument('--view', default='20.25:0.5', help='elevation:azimuth in degrees, azimuth from the sun (default: 20.25:0.5)')
    m.add_argument('--z-obs', type=float, default=0.1, help='observer height above the surface in km (default: 0.1)')
    m.add_argument('--numpy-batch', type=int, default=16384, help='paths per NumPy call (default: 16384)')
    m.add_argument('--chunk', type=int, default=1 << 22, help='paths per Dr.Jit call (default: 4194304)')
    s = sub.add_parser('summarize', help='print bootstrap tables from measured CSV files')
    s.add_argument('files', nargs='+', help='CSV files written by measure')
    s.add_argument('--boot', type=int, default=10000, help='bootstrap resamples (default: 10000)')
    s.add_argument('--seed', type=int, default=0, help='bootstrap random seed (default: 0)')
    args = parser.parse_args(argv)
    if args.command == 'summarize':
        if args.boot < 1:
            parser.error('E_BOOT: --boot must be a positive integer')
        try:
            return summarize(args)
        except MeanMismatch as exc:
            print(f'speed.py: error: {exc}', file=sys.stderr)
            return 3
        except (ValueError, OSError) as exc:
            print(f'speed.py: error: {exc}', file=sys.stderr)
            return 2
        except KeyError as exc:
            print(f'speed.py: error: E_SUMMARY_ROWS: missing column {exc}', file=sys.stderr)
            return 2
    try:
        parse_paths(args.paths)
        view = args.view.split(':')
        if len(view) != 2 or not all(np.isfinite(float(v)) for v in view):
            raise ValueError(f'E_VIEW: {args.view!r} is not a finite elevation:azimuth pair')
    except ValueError as exc:
        parser.error(str(exc) if str(exc).startswith('E_') else f'E_VIEW: {args.view!r} is not elevation:azimuth')
    if args.reps < 2 or args.numpy_batch < 1 or args.chunk < 1:
        parser.error('E_PATHS: --reps must be at least 2, --numpy-batch and --chunk positive integers')
    if args.seed < 0:
        parser.error('E_RNG_KEY: --seed must be nonnegative')
    if not 0 <= args.sza <= 180:
        parser.error('E_SZA: --sza must lie in [0, 180] degrees')
    try:
        measure(args)
    except (ValueError, OSError) as exc:
        print(f'speed.py: error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
