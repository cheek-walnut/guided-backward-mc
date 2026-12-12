"""bin/speed.py with the Dr.Jit LLVM backend next to NumPy."""
import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

if os.environ.get('GMC_REQUIRE_DRJIT') == '1':
    import drjit as dr
else:
    dr = pytest.importorskip('drjit')

# ruff: noqa: E402
from conftest import ALBEDO, TREE, WL

SPEED = Path(__file__).resolve().parents[1] / 'bin' / 'speed.py'


def test_llvm_rows_and_summary(tmp_path):
    if not dr.has_backend(dr.JitBackend.LLVM):
        if os.environ.get('GMC_REQUIRE_DRJIT') == '1':
            pytest.fail('LLVM unavailable')
        pytest.skip('LLVM unavailable')
    out = tmp_path / 'speed.csv'
    r = subprocess.run([sys.executable, '-B', str(SPEED), 'measure', '--tree', str(TREE), '--wl', str(WL),
                        '--albedo', str(ALBEDO), '--sza', '96', '--estimator', 'unguided', '--case', 'C',
                        '--label', 'test', '--paths', 'numpy=64,llvm:1=256', '--reps', '2', '--chunk', '128',
                        '--out', str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with out.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [(x['kind'], x['backend']) for x in rows] == [
        ('warmup', 'numpy'), ('warmup', 'llvm:1'),
        ('sample', 'numpy'), ('sample', 'llvm:1'), ('sample', 'llvm:1'), ('sample', 'numpy')]
    assert {x['drjit'] for x in rows} == {dr.__version__}
    s = subprocess.run([sys.executable, '-B', str(SPEED), 'summarize', str(out), '--boot', '100'],
                       capture_output=True, text=True)
    assert s.returncode == 0, s.stderr
    assert any(line.startswith('| llvm:1 | 1 | 256 |') for line in s.stdout.splitlines())
