"""Synthetic checks for the ground-cell comparison and resumable output."""
from argparse import Namespace
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'bin'))
import e3
import judge_e3 as judge


def test_pool_by_path_count():
    cells = [dict(paths=100, mean=[1, -2, 0, .1], se=[.2]*4),
             dict(paths=300, mean=[2, -2, 0, .1], se=[.1]*4)]
    mean, error = judge.pooled(cells)
    np.testing.assert_allclose(mean, [1.75, -2, 0, .1])
    np.testing.assert_allclose(error, np.hypot(.25*.2, .75*.1))


def test_registered_verdicts():
    s = judge.settings('e1', 60)
    # Equal numbers of +1 and -1 standardized residuals. E1 V is identically zero.
    rows = []
    for n in range(54):
        reference = np.array([1., .02, .01, 0.])
        sd = np.array([.0001]*3 + [0.])
        mc = reference + (-1)**n * np.sqrt(2.) * sd
        cell = dict(paths=100, mean=mc/np.pi, se=sd/np.pi)
        rows.append(dict(vza=0, vaa=0, cells=[cell], reference=reference, std=sd, excluded=False, aureole=False))
    result = judge.statistics(rows, s, 'e1')
    assert result['verdict'] == 'PASS'
    assert result['groups']['judged']['V']['exact_zero']
    rows[0]['cells'][0]['mean'][3] = 1e-12
    assert judge.statistics(rows, s, 'e1')['verdict'] == 'FAIL'
    rows[0]['cells'].append(dict(rows[0]['cells'][0], mean=rows[0]['cells'][0]['mean'] * [1, 1, 1, -1]))
    assert judge.statistics(rows, s, 'e1')['verdict'] == 'FAIL'  # streams must not cancel
    rows[0]['cells'] = rows[0]['cells'][:1]
    rows[0]['cells'][0]['mean'][3] = 0.
    for row in rows:
        row['cells'][0]['mean'][1] += .001
    result = judge.statistics(rows, s)
    assert result['verdict'] == 'FAIL'
    assert result['groups']['judged']['Q']['checks']['bias_z'] is False
    for row in rows:
        row['cells'][0]['se'][2] = .01
    result = judge.statistics(rows, s)
    assert result['verdict'] == 'INCONCLUSIVE'
    assert result['groups']['judged']['U']['checks']['precision'] is False


def test_missing_allocated_stream(tmp_path):
    from argparse import Namespace

    csv_path = tmp_path / 'cells.csv'
    csv_path.write_text(','.join(e3.CSV_FIELDS) + '\n')
    args = Namespace(case='e3', sza=60, stream=[1], cells=csv_path)
    estimates = np.ones((1, 19, 19, 4))
    ref = dict(sza=[60], vza=np.array(judge.VZA), vaa=np.arange(0, 181, 10),
               e3=estimates, e3_std=estimates)
    with pytest.raises(ValueError, match='E_CELLS missing VZA 0 VAA 10 stream 1'):
        judge.read_cells(args, ref, judge.settings('e3', 60))


def test_reuse_and_conflicting_publication(tmp_path):
    path = tmp_path / 'cell.json'
    settings = dict(stream=0, paths=20, seed_root=hex(e3.E3_SEED))
    result = dict(settings, mean=[1., 0., 0., 0.], se=[.1]*4)
    assert not e3.reuse(path, settings)
    e3.publish(path, result, settings)
    first = path.stat().st_mtime_ns
    e3.publish(path, result | dict(mean=[2.]*4), settings)
    assert e3.reuse(path, settings) and path.stat().st_mtime_ns == first
    with pytest.raises(ValueError, match='E_CELL_MISMATCH.*paths'):
        e3.publish(path, dict(result, paths=40), dict(settings, paths=40))
    assert json.loads(path.read_text()) == result


def test_archived_cells_use_the_runner_columns_and_complete_grids():
    """Every archived case, angle and stream must be readable by the judgment script on its full direction grid."""
    with (Path(__file__).resolve().parents[1] / 'runs' / 'e3_cells.csv').open(newline='') as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == e3.CSV_FIELDS
        records = list(reader)
    groups = Counter((r['case'], float(r['sza']), int(r['stream'])) for r in records)
    assert len(groups) == 9 and sum(groups.values()) == len(records)
    for (case, sza, stream), count in groups.items():
        judge.settings(case, sza)
        azimuths = (10, 90, 170) if sza in (60, 80) else range(0, 181, 10)
        cells = judge.selected(records, Namespace(case=case, sza=sza, stream=[stream]))
        assert cells.keys() == {(vza, vaa, stream) for vza, vaa in product(judge.VZA, azimuths)}
        assert count == len(cells) == (57 if sza in (60, 80) else 361)
