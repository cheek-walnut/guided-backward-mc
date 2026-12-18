"""Inputs outside the modelled atmosphere or outside physical ranges are errors, not silent radiances."""
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import TREE

from gmc.scene import line_of_sight

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('z_obs, ok', [(0.0, True), (80.0, True), (-1.0, False), (100.0, False)])
def test_observer_must_be_inside_the_atmosphere(opt, z_obs, ok):
    assert opt.z[0] == 0.0 and opt.z[-1] == 80.0
    if ok:
        line_of_sight(opt, 93, z_obs=z_obs)
    else:
        with pytest.raises(ValueError, match='E_OBSERVER'):
            line_of_sight(opt, 93, z_obs=z_obs)


@pytest.mark.parametrize('angles', [(float('nan'), 20., 0.), (93., float('inf'), 0.), (93., 20., float('nan'))])
def test_view_angles_must_be_finite(opt, angles):
    sza, el, az = angles
    with pytest.raises(ValueError, match='E_VIEW'):
        line_of_sight(opt, sza, view_el=el, view_az=az)


@pytest.mark.parametrize('field, value', [('albedo', -0.5), ('albedo', 1.5), ('depol', 1.2),
                                          ('radius', 0.), ('radius', -6371.), ('radius', float('nan'))])
def test_scalar_ranges(opt, field, value):
    with pytest.raises(ValueError, match='E_OPTICS'):
        dataclasses.replace(opt, **{field: value})


def test_scattering_above_extinction_is_rejected(opt):
    with pytest.raises(ValueError, match='E_OPTICS'):
        dataclasses.replace(opt, ext=0.5 * opt.sca_total)


def test_state_without_allocation_rows_is_an_error(tmp_path):
    export = tmp_path / 'optics.json'
    export.write_text(json.dumps({'states': {'not_in_states_csv': {'weights': [[0.0, 1.0]], 'solar': [1.0]}}}))
    r = subprocess.run([sys.executable, '-B', str(ROOT / 'bin' / 'state_case.py'), '--state', 'not_in_states_csv',
                        '--tree', str(TREE), '--export', str(export), '--sza', '93', '--view', '20.25', '0.5',
                        '--out', str(tmp_path / 'out')], capture_output=True, text=True)
    assert r.returncode != 0 and 'E_STATE' in r.stderr


STATE_PLAN = ('state,stream,albedo,wl,n93,n99,n102,n105,n108\n'
              'sample,3,0.2,0,10,20,30,40,50\n'
              'sample,3,0.25,1,11,21,31,41,51\n')


def _state_case(monkeypatch, tmp_path, export, *extra):
    monkeypatch.syspath_prepend(str(ROOT / 'bin'))
    import state_case
    runs = tmp_path / 'runs'
    runs.mkdir(exist_ok=True)
    (runs / 'states.csv').write_text(STATE_PLAN)
    monkeypatch.setattr(state_case, 'RUNS', runs)
    monkeypatch.setattr(sys, 'argv', ['state_case.py', '--state', 'sample', '--tree', str(TREE), '--export', str(export),
                                     '--sza', '99', '--view', '1.35', '0.5', '--out', str(tmp_path / 'out'), *extra])
    return state_case


def test_state_luminance_weights_each_seed_spectrum_and_reports_progress(tmp_path, monkeypatch, capsys):
    """Each seed sums weight x irradiance x intensity over wavelengths at the allocated path counts."""
    export = tmp_path / 'optics.json'
    export.write_text(json.dumps({'states': {'sample': {'weights': [[0, 2.0], [0, 3.0]], 'solar': [1.5, 0.5]}}}))
    state_case = _state_case(monkeypatch, tmp_path, export)
    settings, cells = [], []

    def cell(key):
        cells.append((key, settings[-1]['seed'], settings[-1]['paths']['default'], settings[-1]['albedo']))
        total = (key[0] + 1) * (settings[-1]['seed'] - 100)
        return {'orders': ['total', 'high'], 'mean': [total, 0.25 * total]}

    monkeypatch.setattr(state_case.sweep, 'init', lambda cfg: settings.append(dict(vars(cfg))))
    monkeypatch.setattr(state_case.sweep, 'cell', cell)
    state_case.main()
    out, err = capsys.readouterr()
    assert cells == [((wl, 99, 1.35, 0.5), seed, paths, albedo)
                     for wl, paths, albedo in ((0, 20, 0.2), (1, 21, 0.25)) for seed in range(101, 109)]
    assert {(s['stream'], s['estimator'], s['out'].name) for s in settings} == {(3, 'guided-10pass', 'sample')}
    # Seed j gives 3 j + 1.5 (2 j) = 6 j for j = 1..8: mean 27, sample variance 36 x 6.
    result = out.splitlines()[-1].split()
    assert result[:5] == ['sample', '99', '1.35', '0.5', 'guided-10pass']
    assert [float(x) for x in result[5:]] == pytest.approx([27, (36 * 6 / 8) ** 0.5, 0.25])
    assert [line.split()[:3] for line in err.splitlines()] == [['wl', '00', '1/2'], ['wl', '01', '2/2']]

    monkeypatch.setattr(sys, 'argv', [*sys.argv, '--estimator', 'unguided'])
    state_case.main()
    assert {paths for _, _, paths, _ in cells[16:]} == {20000}


@pytest.mark.parametrize('content', [None, 'not json', {}, {'states': {'sample': {'weights': [[0, 1.0], [0, 1.0]]}}},
                                     {'states': {'sample': {'weights': [[0, 1.0]], 'solar': [1.0]}}},
                                     {'states': {'sample': {'weights': [[0, 1.0], [0, 1.0]], 'solar': [1.0]}}},
                                     {'states': {'sample': {'weights': [[[1, 1], [1, 1]]] * 2, 'solar': [[1, 1]] * 2}}},
                                     {'states': {'sample': {'weights': [[0, 1.0], [0, 1.0]], 'solar': [1.0, float('nan')]}}}])
def test_unusable_state_export_is_reported_before_transport(tmp_path, monkeypatch, capsys, content):
    """A missing, malformed or short export must stop with E_EXPORT before any cell runs."""
    export = tmp_path / 'optics.json'
    if content is not None:
        export.write_text(content if isinstance(content, str) else json.dumps(content))
    state_case = _state_case(monkeypatch, tmp_path, export)
    monkeypatch.setattr(state_case.sweep, 'cell', lambda key: pytest.fail('transport started'))
    with pytest.raises(SystemExit) as stop:
        state_case.main()
    assert stop.value.code == 2 and 'E_EXPORT' in capsys.readouterr().err
