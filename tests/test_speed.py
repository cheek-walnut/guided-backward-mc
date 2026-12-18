"""bin/speed.py: CSV rows from measure and the ratios printed by summarize."""
import csv
import subprocess
import sys
from pathlib import Path

from conftest import ALBEDO, TREE, WL

ROOT = Path(__file__).resolve().parents[1]
SPEED = ROOT / 'bin' / 'speed.py'
CASE = ['--tree', str(TREE), '--wl', str(WL), '--albedo', str(ALBEDO), '--sza', '96', '--estimator', 'unguided',
        '--case', 'C', '--label', 'test']


def speed(*args, env=None):
    return subprocess.run([sys.executable, '-B', str(SPEED), *args], capture_output=True, text=True, env=env)


def rows(path):
    with open(path, newline='') as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows, reps=4):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, ['label', 'platform', 'python', 'numpy', 'drjit', 'case', 'tree', 'wl', 'albedo',
                                         'sza', 'view', 'z_obs', 'estimator', 'guide_key', 'plan', 'reps', 'seed',
                                         'kind', 'backend', 'threads', 'rep', 'paths', 'call', 'wall_s', 'cpu_s',
                                         'total_sum', 'total_sumsq', 'total_max'])
        writer.writeheader()
        common = dict(label='m', platform='p', python='3', numpy='2', drjit='1', case='C', tree='t', wl='0',
                      albedo='0.3', sza='96', view='20.25:0.5', z_obs='0.1', estimator='unguided', guide_key='',
                      plan='numpy llvm:2', reps=reps, seed=1, kind='sample')
        for row in rows:
            writer.writerow({**common, **row})


def paired_rows(reps=4):
    """numpy: mean 1, variance 1 per path. llvm:2: mean 1, variance 4 per path and 20 times the throughput.
    Replicate k is k + 1 times slower for both backends, so only a paired resample keeps the ratio fixed."""
    rows = []
    for rep in range(reps):
        rows.append(dict(backend='numpy', threads=1, rep=rep, paths=100, call=100, wall_s=1.0 * (rep + 1),
                         cpu_s=1.0, total_sum=100.0, total_sumsq=200.0, total_max=2.0))
        rows.append(dict(backend='llvm:2', threads=2, rep=rep, paths=1000, call=1000, wall_s=0.5 * (rep + 1),
                         cpu_s=1.0, total_sum=1000.0, total_sumsq=5000.0, total_max=10.0))
    return rows


def test_summarize_ratios(tmp_path):
    """Pooled throughput and relative variance ratios; replicates are resampled as blocks."""
    path = tmp_path / 'speed.csv'
    write_rows(path, paired_rows())
    r = speed('summarize', str(path), '--boot', '200')
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    line = next(x for x in lines if x.startswith('| llvm:2 | 2 '))
    assert line == '| llvm:2 | 2 | 1,000 | 1000 | 800 | 20 [20, 20] | 4 [4, 4] | 5 [5, 5] | +0.00* |'
    jack = next(x for x in lines if x.startswith('| llvm:2 | 4 '))
    assert jack == '| llvm:2 | 4 | 20–20 | 4–4 | 0.005 | yes | 5 | nan |'


def test_summarize_screens_unstable_and_disagreeing_means(tmp_path):
    """One path holding most of the squares hides the equal-precision speedup; |z| >= 4 ends with status 3."""
    rows = paired_rows(12)
    rows[1] = {**rows[1], 'total_sumsq': 1e6, 'total_max': 990.0}
    path = tmp_path / 'speed.csv'
    write_rows(path, rows, reps=12)
    r = speed('summarize', str(path), '--boot', '200')
    assert r.returncode == 0, r.stderr
    assert '| not stable |' in next(x for x in r.stdout.splitlines() if x.startswith('| llvm:2 | 2 '))
    rows = paired_rows(12)
    for row in rows:
        if row['backend'] == 'llvm:2':
            row['total_sum'] = 1200.0
    write_rows(path, rows, reps=12)
    r = speed('summarize', str(path), '--boot', '200')
    assert r.returncode == 3 and 'E_SUMMARY_MEAN' in r.stderr.splitlines()[-1], r.stderr
    assert '| llvm:2 | 2 ' in r.stdout


def test_summarize_rejects_incomplete_rows(tmp_path):
    """An interrupted file without rows, a missing, repeated or extra replicate, a missing backend, mixed settings or path counts and a single replicate
    end with status 2."""
    rows = paired_rows()
    numpy_only = [x for x in rows if x['backend'] == 'numpy']
    mixed = [dict(row, sza='102') if row['rep'] == 3 else row for row in rows]
    resized = [dict(row, paths=200) if row['rep'] == 3 and row['backend'] == 'numpy' else row for row in rows]
    single = [row for row in rows if row['rep'] == 0]
    reseeded = [dict(row, seed=2) if row['rep'] == 3 else row for row in rows]
    for broken, reps in (([], 4), (rows[:-1], 4), (rows + rows[-1:], 4), (rows, 5), (numpy_only, 4), (mixed, 4),
                         (resized, 4), (single, 1), (reseeded, 4)):
        path = tmp_path / 'speed.csv'
        write_rows(path, broken, reps)
        r = speed('summarize', str(path))
        assert r.returncode == 2 and 'E_SUMMARY_ROWS' in r.stderr.splitlines()[-1], r.stderr


def test_measure_rows_and_streams(tmp_path):
    """One warm-up row and one row per replicate; the same seed reproduces the sums, another seed does not."""
    out = [tmp_path / f'{k}.csv' for k in 'abc']
    for path, seed in zip(out, ('1', '1', '2')):
        r = speed('measure', *CASE, '--paths', 'numpy=48', '--reps', '2', '--numpy-batch', '32', '--seed', seed,
                  '--out', str(path))
        assert r.returncode == 0, r.stderr
    a, b, c = (rows(path) for path in out)
    assert [x['kind'] for x in a] == ['warmup', 'sample', 'sample']
    assert [x['rep'] for x in a[1:]] == ['0', '1'] and {x['paths'] for x in a[1:]} == {'48'}
    sums = [[x['total_sum'] for x in rs[1:]] for rs in (a, b, c)]
    assert sums[0] == sums[1] and sums[0] != sums[2] and sums[0][0] != sums[0][1]
    assert all(float(x['wall_s']) > 0 and float(x['total_sumsq']) > 0 for x in a[1:])


def test_measure_refuses_other_header(tmp_path):
    """Rows are never appended under a header with other columns."""
    path = tmp_path / 'old.csv'
    path.write_text('label,case\nm,C\n')
    r = speed('measure', *CASE, '--paths', 'numpy=48', '--reps', '2', '--out', str(path))
    assert r.returncode == 2 and 'E_CSV_HEADER' in r.stderr.splitlines()[-1], r.stderr
    assert path.read_text() == 'label,case\nm,C\n'


def test_rejections(tmp_path):
    """Bad backend lists end with status 2 and an E_ code before any transport starts."""
    for paths, code, reps in (('gpu=64', 'E_BACKEND', '2'), ('numpy=1', 'E_PATHS', '2'),
                              ('numpy=64,numpy=64', 'E_PATHS', '2'), ('llvm:0=64', 'E_BACKEND', '2'),
                              ('numpy=64', 'E_PATHS', '1')):
        r = speed('measure', *CASE, '--paths', paths, '--reps', reps, '--out', str(tmp_path / 'x.csv'))
        assert r.returncode == 2 and code in r.stderr.splitlines()[-1], (paths, r.stderr)
    assert not (tmp_path / 'x.csv').exists()
