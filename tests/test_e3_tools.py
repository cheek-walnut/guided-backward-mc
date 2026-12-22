"""Synthetic checks for the ground-cell comparison and resumable output."""
from argparse import Namespace
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

from gmc import estimator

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
    assert groups.keys() == {('e3', 93, 0), ('e3', 96, 0), ('e3', 96, 1), ('e3', 96, 2), ('e3', 60, 0), ('e3', 80, 0),
                             ('e3', 80, 1), ('e1', 60, 0), ('e1', 80, 0)}
    assert all(int(r['paths']) == (2000000 if float(r['sza']) == 93 else 4000000) for r in records)
    for (case, sza, stream), count in groups.items():
        judge.settings(case, sza)
        azimuths = (10, 90, 170) if sza in (60, 80) else range(0, 181, 10)
        cells = judge.selected(records, Namespace(case=case, sza=sza, stream=[stream]))
        assert cells.keys() == {(vza, vaa, stream) for vza, vaa in product(judge.VZA, azimuths)}
        assert count == len(cells) == (57 if sza in (60, 80) else 361)
        if case == 'e1':  # Rayleigh scattering alone gives exactly zero V
            assert all(cell['mean'][3] == 0 and cell['se'][3] == 0 for cell in cells.values())


def test_archived_e4_cells_are_the_registered_runs():
    """Each archived E4 group must be a whole registered run on its direction grid, the four registered ones included."""
    with (Path(__file__).resolve().parents[1] / 'runs' / 'e4_cells.csv').open(newline='') as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == e3.CSV_FIELDS + e3.RUN_FIELDS
        records = list(reader)
    groups = Counter((r['case'], float(r['sza'])) for r in records)
    assert groups.keys() >= {('e4', 60), ('e4', 80), ('e4', 93), ('e4', 96)}
    runs = json.loads(judge.SETTINGS.read_text())['runs']
    for (case, sza), count in groups.items():
        judge.settings(case, sza)
        streams, = runs[case][f'{sza:g}']['streams']
        args = Namespace(case=case, sza=sza, stream=streams)
        cells = judge.selected(records, args)
        azimuths = (10, 90, 170) if sza in judge.DAY else range(0, 181, 10)
        assert cells.keys() == set(product(judge.VZA, azimuths, streams))
        extra = 4 if (case, sza) == ('e4', 60) else 0  # the diagnostic streams described in REPRODUCE.md
        assert count == len(cells) + extra * len(judge.VZA) * len(azimuths)
        assert judge.departures([dict(cells=list(cells.values()))], args) == []


def judged_rows(shift=0., spread=1., outliers=0, reference=(1., .02, .01, .005)):
    """54 daytime cells whose standardized residuals are +-spread, optionally shifted, with some replaced by +-3."""
    rows = []
    sd = np.array([1e-4] * 3 + [1e-5])
    for n in range(54):
        z = spread if n % 2 else -spread
        if n < outliers:
            z = 3. if n % 2 else -3.
        mc = np.array(reference) + (z + shift) * np.sqrt(2.) * sd
        mc[3] *= -1.  # V is stored with the sign the Monte Carlo has before the registered flip
        cell = dict(paths=100, mean=mc / np.pi, se=sd / np.pi)
        rows.append(dict(vza=0, vaa=0, cells=[cell], reference=np.array(reference), std=sd, excluded=False,
                         aureole=False))
    return rows


@pytest.mark.parametrize('rows, failing', [
    (judged_rows(), []),
    (judged_rows(shift=.5), ['bias_z']),
    (judged_rows(spread=1.5), ['chi2_high']),
    (judged_rows(spread=.5), ['chi2_low']),
    (judged_rows(spread=.9, outliers=4), ['z_p95_max']),
])
def test_each_registered_criterion_can_fail_on_its_own(rows, failing):
    """Every limit in the judge must be the one that fails when only its statistic is out of range."""
    s = judge.settings('e3', 60)
    result = judge.statistics(rows, s)['groups']['judged']
    for name in 'IQUV':
        checks = result[name]['checks']
        assert [k for k in ('bias_z', 'chi2_low', 'chi2_high', 'z_p95_max') if not checks[k]] == failing, name
        assert result[name]['verdict'] == ('FAIL' if failing else 'PASS')


def test_verdict_ranks_inconclusive_above_fail_and_fail_above_pass():
    s = judge.settings('e3', 60)
    rows = judged_rows(shift=.5)
    assert judge.statistics(rows, s)['verdict'] == 'FAIL'
    for row in rows:
        row['cells'][0]['se'][0] = .01  # the intensity precision is now insufficient
    assert judge.statistics(rows, s)['verdict'] == 'INCONCLUSIVE'


def test_a_failing_component_is_named_when_another_lacks_precision():
    """A wrong V sign must stay visible although Q alone already makes the verdict INCONCLUSIVE."""
    rows = judged_rows(reference=(1., .02, .01, .005))
    for row in rows:
        row['cells'][0]['se'][1] = .01
        row['cells'][0]['mean'][3] *= -1.
    s = judge.settings('e4', 60)
    result = judge.statistics(rows, s)
    assert result['verdict'] == 'INCONCLUSIVE' and 'V' in result['failed_components']
    assert result['groups']['judged']['V']['verdict'] == 'FAIL'
    report = dict(case='e4', sza=60, streams=[0], departures=[], settings=s, cells=54, evaluation=result,
                  verdict=result['verdict'], tails=dict(max_share=None, min_batch_median_over_mean=None))
    assert 'agreement checks fail for' in judge.markdown(report)


def test_only_the_registered_streams_paths_batch_and_estimator_give_the_registered_verdict():
    def found(case, sza, streams, **changes):
        plan = json.loads(judge.SETTINGS.read_text())['runs'][case][str(sza)]
        cell = {k: plan[k] for k in ('paths', 'batch', 'estimator')} | changes
        return judge.departures([dict(cells=[cell] * len(streams))], Namespace(case=case, sza=sza, stream=streams))

    assert found('e4', 96, [0, 1]) == found('e4', 80, [0, 1, 2, 3, 4]) == found('e3', 80, [0]) == found('e3', 80, [0, 1]) == []
    for case, sza, streams, changes, word in (
            ('e4', 96, [0], {}, 'streams'), ('e4', 96, [0, 1, 2], {}, 'streams'), ('e3', 96, [0, 1, 2], {}, 'streams'),
            ('e4', 93, [0, 1, 2], dict(paths=10), 'paths'), ('e4', 93, [0, 1, 2], dict(batch=2000), 'batch'),
            ('e4', 93, [0, 1, 2], dict(estimator='unguided'), 'estimator')):
        difference, = found(case, sza, streams, **changes)
        assert difference.startswith(word)


def test_registered_runs_are_those_of_the_documentation():
    document = Path(__file__).resolve().parents[1] / 'REPRODUCE.md'
    if not document.exists():
        pytest.skip('the installed package carries no documentation')
    text = document.read_text()
    runs = json.loads(judge.SETTINGS.read_text())['runs']
    rows = re.findall(r'^\| (\d+)° \| (\S+) \| (\d+) \| (\d) × ([\d,]+) \| (\d) × ([\d,]+) \|$', text, re.MULTILINE)
    assert {row[0] for row in rows} == runs['e4'].keys() == runs['e4_toa'].keys()
    for sza, estimator, cells, ground, paths, top, top_paths in rows:
        assert int(cells) == (57 if int(sza) in judge.DAY else 361)
        for case, streams, count in (('e4', ground, paths), ('e4_toa', top, top_paths)):
            assert runs[case][sza] == dict(streams=[list(range(int(streams)))], paths=int(count.replace(',', '')),
                                           batch=1000 if estimator == 'guided-3pass' else 2000, estimator=estimator)


def test_circular_polarisation_is_compared_with_the_opposite_sign():
    """The registered convention compares -V of the Monte Carlo with the reference V (and +U with U)."""
    s = judge.settings('e3', 60)
    reference = (1., .02, .01, .005)
    rows = judged_rows(reference=reference)
    judged = judge.statistics(rows, s)['groups']['judged']
    assert judged['V']['verdict'] == 'PASS' and judged['U']['verdict'] == 'PASS'
    for row in rows:  # the opposite signs of U and V must be refused
        row['cells'][0]['mean'][2] *= -1.
        row['cells'][0]['mean'][3] *= -1.
    judged = judge.statistics(rows, s)['groups']['judged']
    assert judged['V']['verdict'] == 'FAIL' and judged['U']['verdict'] == 'FAIL'


def test_documented_limits_are_the_registered_limits():
    """REPRODUCE.md lists these limits; the judge must read the same numbers."""
    twilight = dict(chi2_low=.764, chi2_high=1.236, z_p95_max=2.27)
    day = dict(chi2_low=.41, chi2_high=1.59, z_p95_max=2.74)
    precision = {('e3', 93): (.003, .0015, .0015, .0001), ('e3', 96): (.006, .0035, .003, .0002),
                 ('e3', 60): (.0025, .0005, .0005, .00002), ('e3', 80): (.0025, .0005, .0005, .00002),
                 ('e1', 60): (.0025, .0005, .0005, .00002), ('e1', 80): (.0025, .0005, .0005, .00002)}
    for (case, sza), limits in precision.items():
        s = judge.settings(case, sza)
        assert s['bias_z'] == 3.08 and s['sign'] == {'U': 1, 'V': -1} and s['exclude_vza'] == [90]
        assert {k: s[k] for k in day} == (twilight if sza > 90 or sza == 93 else day)
        assert tuple(s['precision'][c] for c in 'IQUV') == limits


def test_e4_is_judged_with_the_e3_limits():
    for sza in (60, 80, 93, 96):
        assert judge.settings('e4', sza) == judge.settings('e3', sza)
    for sza, limits in ((30, 60), (87, 93), (90, 93), (99, 96)):
        assert judge.settings('e4', sza) == judge.settings('e3', limits)
    for sza in (30, 60, 80, 87, 90, 93, 96, 99):  # from 120 km the views above 84 km are set apart
        ground, top = judge.settings('e4', sza), judge.settings('e4_toa', sza)
        n = (14 * 3 if sza in judge.DAY else 14 * 19)
        assert top['exclude_vza'] == [84, 86, 88, 89, 90]
        spread = 3.08 * np.sqrt(2 / n)
        np.testing.assert_allclose([top['chi2_low'], top['chi2_high']], [1 - spread, 1 + spread], atol=6e-4)
        assert top['z_p95_max'] == pytest.approx(1.96 + .308 * np.sqrt(342 / n), abs=6e-3)
        assert {k: top[k] for k in ('bias_z', 'sign', 'precision')} == {k: ground[k] for k in ('bias_z', 'sign', 'precision')}


def test_groups_set_apart_skip_directions_without_a_reference():
    rows = judged_rows()
    for row in rows[:10]:
        row.update(excluded=True, vza=90)
    rows[0]['std'] = rows[0]['std'] * [1., 1., 1., 0.]
    rows[1]['reference'] = np.zeros(4)
    s = dict(judge.settings('e3', 60), chi2_low=0.)
    groups = judge.statistics(rows, s)['groups']
    assert [groups['excluded_vza_90'][k]['n'] for k in 'IQUV'] == [9, 9, 9, 8]
    assert groups['excluded_vza_90']['V']['without_reference'] == 2


def write_inputs(tmp_path, case):
    """Synthetic IPRT-style inputs: profiles, a dust table and a stand-in reference on the registered grid."""
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    (inputs / 'tau_rayleigh_450nm_usstd.dat').write_text('0 0.1\n3 0.05\n20 0.02\n21 0.01\n120 0\n')
    (inputs / 'tau_absorption_450nm_usstd.dat').write_text('0 0.01\n3 0.005\n20 0\n21 0\n120 0\n')
    theta = np.linspace(0., 180., 19)
    c, s = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
    for name, ssa in (('desert', .9), ('sulfate', 1.)):
        np.savetxt(inputs / f'{name}_450nm.dat',
                   np.column_stack((theta, 1. + ssa * c, -.1 * s, .5 * c, .05 * s, 1. + c ** 2, .4 * c)),
                   header=f'ssa {ssa}\nwavelength_um 0.45')
    vaa = np.arange(0, 181, 10)
    circular = 0. if case == 'e1' else .001  # E1 is Rayleigh only: its reference V and error are exactly zero
    reference = np.ones((1, len(judge.VZA), len(vaa), 4)) * [1., .02, .01, circular]
    error = reference * .01 + [1e-6, 1e-6, 1e-6, 0. if case == 'e1' else 1e-6]
    np.savez(inputs / 'smartg_ground.npz', sza=[60], vza=judge.VZA, vaa=vaa, **{case: reference, case + '_std': error})
    return inputs


def run_e3(monkeypatch, *args):
    monkeypatch.setattr(sys, 'argv', ['e3.py', *map(str, args)])
    e3.main()


@pytest.fixture
def ground_run(tmp_path, monkeypatch):
    def make(case):
        inputs = write_inputs(tmp_path, case)
        out = tmp_path / 'out'
        run_e3(monkeypatch, '--case', case, '--sza', 60, '--grid', 'day57', '--paths', 20, '--inputs', inputs, '--out', out)
        run_e3(monkeypatch, '--collect', out, '--csv', tmp_path / 'cells.csv')
        monkeypatch.setattr(sys, 'argv', ['judge_e3.py', '--cells', str(tmp_path / 'cells.csv'), '--ref',
                                         str(inputs / 'smartg_ground.npz'), '--case', case, '--sza', '60'])
        return out
    return make


@pytest.mark.parametrize('case', ['e1', 'e3', 'e4'])
def test_ground_cell_runner_collector_and_judge_work_together(tmp_path, capsys, ground_run, case):
    """Run the daytime grid with a handful of paths per cell, collect it and judge it against a stand-in reference."""
    out = ground_run(case)
    assert len(list((out / f'{case}_sza60').glob('vza*_vaa*_s0.json'))) == 57
    lines = (tmp_path / 'cells.csv').read_text().splitlines()
    assert lines[0].split(',') == list(e3.CSV_FIELDS + (e3.RUN_FIELDS if case == 'e4' else ())) and len(lines) == 58
    rows = [dict(zip(lines[0].split(','), line.split(','))) for line in lines[1:]]
    assert {r['batch_median_over_mean'] for r in rows} == {'1.0'}  # one batch per cell
    assert {r['batch_median_over_mean_s0_to_stream'] for r in rows} == {'1.0'}
    assert judge.main() == 4  # twenty paths per cell are not the registered run
    text = capsys.readouterr().out
    assert '**Diagnostic, not the registered verdict**' in text and 'paths 20 instead of' in text
    assert '**INCONCLUSIVE**' in text  # and cannot meet the registered precision
    assert 'Compared 57 directions and judged 54' in text  # the horizon column is set apart


@pytest.mark.parametrize('option', [('--stream', 1), ('--batch', 7), ('--estimator', 'guided-3pass')])
def test_collection_refuses_run_options(tmp_path, monkeypatch, capsys, option):
    """Collection reads every cell, so an option of a transport run must not be dropped silently."""
    with pytest.raises(SystemExit) as stop:
        run_e3(monkeypatch, '--collect', tmp_path, '--csv', tmp_path / 'cells.csv', *option)
    assert stop.value.code == 2 and 'choose cell collection' in capsys.readouterr().err


@pytest.mark.parametrize('verdict, status', [('PASS', 0), ('FAIL', 1), ('INCONCLUSIVE', 3)])
def test_judge_exit_status_follows_the_verdict(ground_run, monkeypatch, verdict, status):
    ground_run('e1')
    statistics = judge.statistics
    monkeypatch.setattr(judge, 'statistics', lambda *args, **kwargs: dict(statistics(*args, **kwargs), verdict=verdict))
    assert judge.main() == 4  # twenty paths per cell are a diagnostic whatever their verdict
    monkeypatch.setattr(judge, 'departures', lambda *args: [])
    assert judge.main() == status


def test_cell_streams_are_independent_and_reproducible(tmp_path, monkeypatch):
    inputs = write_inputs(tmp_path, 'e3')
    means = {}
    for name, stream in (('a', 0), ('b', 0), ('c', 1)):
        run_e3(monkeypatch, '--case', 'e3', '--sza', 60, '--view', 34, 10, '--paths', 40, '--stream', stream,
               '--inputs', inputs, '--out', tmp_path / name)
        means[name] = json.loads(next((tmp_path / name).rglob('vza34_vaa10_s*.json')).read_text())['mean']
    assert means['a'] == means['b'] and means['a'] != means['c']


def test_cell_error_is_the_sample_error_of_the_mean(tmp_path, monkeypatch):
    """With scores 0, 1, 0, 1, ... the Stokes I error of the mean is sqrt(p (1 - p) / (n - 1))."""
    inputs = write_inputs(tmp_path, 'e1')
    n = 40

    def scores(cfg, count, rng):
        out = np.zeros((count, len(estimator.ORDERS), 4))
        out[::2, 0, 0] = 1.
        return out, {'events': count}

    monkeypatch.setattr(e3.estimator, 'run', scores)
    run_e3(monkeypatch, '--case', 'e1', '--sza', 60, '--view', 34, 10, '--paths', n, '--inputs', inputs, '--out', tmp_path / 'o')
    cell = json.loads(next((tmp_path / 'o').rglob('vza34_vaa10_s0.json')).read_text())
    assert cell['mean'][0] == .5 and cell['se'][0] == pytest.approx(np.sqrt(.25 / (n - 1)), rel=1e-12)


def test_configuration_uses_the_registered_view_convention_and_inputs(tmp_path):
    inputs = write_inputs(tmp_path, 'e3')
    args = Namespace(case='e3', sza=60, estimator='unguided', tau_sca=inputs / 'tau_rayleigh_450nm_usstd.dat',
                     tau_abs=inputs / 'tau_absorption_450nm_usstd.dat', aerosol_table=inputs / 'desert_450nm.dat')
    cfg, sphere_mean = e3.configuration(args, 34, 10)
    zenith, azimuth = np.deg2rad([34., 10.])
    np.testing.assert_allclose(cfg.d0, [np.sin(zenith) * np.cos(azimuth), -np.sin(zenith) * np.sin(azimuth), np.cos(zenith)],
                               atol=1e-12)
    assert cfg.components == 4 and cfg.stokes and cfg.aerosol_direct and len(sphere_mean) == 2
    o = cfg.opt
    assert (o.albedo, o.depol, o.radius, o.wavelength_nm) == (0., .03, 6371., 450.)
    dz = np.diff(o.z)
    assert (o.ext * dz).sum() == pytest.approx(.18 + .015 + .5, rel=1e-12)  # Rayleigh, absorption, dust of optical depth 0.5
    assert not e3.configuration(Namespace(**{**vars(args), 'case': 'e1'}), 34, 10)[0].aerosol_direct
    args.sulfate_table = inputs / 'sulfate_450nm.dat'
    for case, height, look in (('e4', 0., cfg.d0), ('e4_toa', 120., -cfg.d0)):
        four = e3.configuration(Namespace(**{**vars(args), 'case': case}), 34, 10)[0]
        o = four.opt
        np.testing.assert_allclose((o.ext * np.diff(o.z)), [.1 + .01 + .5, .05 + .005, .02 + .05, .01], rtol=1e-12)
        np.testing.assert_allclose((o.sca * np.diff(o.z)[:, None])[:, 1:], [[.45, 0.], [0., 0.], [0., .05], [0., 0.]], atol=1e-14)
        np.testing.assert_allclose(four.x0, [0., 0., 6371. + height])
        # From the top the azimuth is that of the light reaching the sensor, so the view turns with the zenith angle.
        np.testing.assert_allclose(four.d0, look, atol=1e-12)


def test_e4_batch_size_is_part_of_the_cell_and_fixed_for_the_archived_cases(tmp_path, monkeypatch, capsys):
    inputs = write_inputs(tmp_path, 'e4')
    common = ('--sza', 60, '--view', 34, 10, '--paths', 40, '--inputs', inputs, '--out', tmp_path / 'o')
    run_e3(monkeypatch, '--case', 'e4', *common, '--batch', 15)
    row, = e3.collect_rows(tmp_path / 'o')
    assert row['case'] == 'e4' and row['paths'] == 40
    cell = json.loads(next((tmp_path / 'o').rglob('*.json')).read_text())
    assert len(cell['batch_means']) == 3 and cell['sulfate_tau'] == .05
    for case, batch, message in (('e4', 20, 'E_CELL_MISMATCH'), ('e3', 15, 'cells use unguided batches of 20000')):
        with pytest.raises(SystemExit):
            run_e3(monkeypatch, '--case', case, *common, '--batch', batch)
        assert message in capsys.readouterr().err


def test_e4_cells_record_their_guide_and_e3_refuses_one(tmp_path, monkeypatch, capsys, small_guide_grid):
    monkeypatch.setenv('SPHERICAL_MC_CACHE', str(tmp_path / 'cache'))
    inputs = write_inputs(tmp_path, 'e4')
    for case in ('e4', 'e4_toa'):
        common = ('--case', case, '--sza', 60, '--view', 34, 10, '--paths', 40, '--inputs', inputs, '--out', tmp_path / 'o')
        run_e3(monkeypatch, *common, '--estimator', 'guided-1pass')
        cell = json.loads(next((tmp_path / 'o').rglob(f'{case}_sza60/*.json')).read_text())
        assert cell['estimator'] == 'guided-1pass' and cell['mean'][0] > 0
        with pytest.raises(SystemExit):
            run_e3(monkeypatch, *common)
        assert 'E_CELL_MISMATCH' in capsys.readouterr().err
    assert {row['case'] for row in e3.collect_rows(tmp_path / 'o')} == {'e4', 'e4_toa'}
    with pytest.raises(SystemExit):
        run_e3(monkeypatch, '--case', 'e3', *common[2:], '--estimator', 'guided-1pass')
    assert 'cells use unguided batches' in capsys.readouterr().err


def test_reuse_refuses_every_changed_setting_and_damaged_results(tmp_path):
    path = tmp_path / 'cell.json'
    settings = dict(stream=0, paths=20, seed_root=hex(e3.E3_SEED), components=4, dust_tau=.5)
    result = dict(settings, mean=[1., 0., 0., 0.], se=[.1] * 4)
    e3.publish(path, result, settings)
    assert e3.reuse(path, settings)
    for key, value in (('components', 3), ('dust_tau', .6), ('stream', 1)):
        with pytest.raises(ValueError, match=f'E_CELL_MISMATCH.*{key}'):
            e3.reuse(path, dict(settings, **{key: value}))
    for damaged in (dict(result, se=[.1, .1, .1, float('nan')]), dict(result, se=[.1, .1, .1, -1.]), dict(result, mean=[1., 0.])):
        path.write_text(json.dumps(damaged))
        with pytest.raises(ValueError, match='E_CELL_MISMATCH.*incomplete result'):
            e3.reuse(path, settings)


def test_collector_refuses_cells_with_the_wrong_number_of_batches(tmp_path, monkeypatch, ground_run):
    out = ground_run('e1')
    victim = next((out / 'e1_sza60').glob('vza*_vaa*_s0.json'))
    cell = json.loads(victim.read_text())
    cell['batch_means'] = cell['batch_means'] * 2
    victim.write_text(json.dumps(cell))
    with pytest.raises(ValueError, match='E_CELLS invalid estimates'):
        e3.collect(out, tmp_path / 'again.csv')
