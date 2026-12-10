"""Check which samples and denominators enter the release comparisons."""
import csv
import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

BIN = Path(__file__).resolve().parents[1] / 'bin'


def table(root, name, rows):
    with (root / (name + '.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def record(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values))


def audit(monkeypatch, capsys, *args):
    monkeypatch.syspath_prepend(str(BIN))
    import audit as script
    monkeypatch.setattr(sys, 'argv', ['audit.py', *map(str, args)])
    script.main()
    return capsys.readouterr().out


def test_missing_validation_lists_files_and_finishes(tmp_path, monkeypatch, capsys):
    """Missing release tables must be named while the archived deep check still runs."""
    out = audit(monkeypatch, capsys, '--validation', tmp_path / 'missing')
    assert 'Validation tables read: 0/8' in out
    assert 'backward_mc_states_grid.csv' in out and 'mystic_compare_105.csv' in out
    assert '108 a3p -4.963' in out


def test_archive_audit_keeps_the_documented_counts(monkeypatch, capsys):
    """The pooled counts and the closing deep-check line quoted in REPRODUCE.md come from the archive."""
    out = audit(monkeypatch, capsys).splitlines()
    first = out.index('Figure 1: SZA wavelength_nm runs paths I SE high_I high_SE') + 1
    last = out.index('Deep check: SZA order unguided/guided-1 (%) SE (%)')
    pairs = [line.split() for line in out[first:last]]
    assert len(pairs) == 180 and sum(int(pair[2]) for pair in pairs) == 330
    assert {pair[0] for pair in pairs} == {'93', '96', '99', '102', '105', '108'}
    assert out[-3] == '108 I -1.680 1.097'
    import audit as script
    assert len(script.read(script.RUNS / 'deep_check.csv')) == 215


def test_archived_efficiency_gains_round_to_the_quoted_factors(monkeypatch):
    """Five-pass over unguided efficiency at two significant figures, as annotated in the efficiency figure."""
    monkeypatch.syspath_prepend(str(BIN))
    import audit as script
    import figures
    efficiency = figures.sampling_efficiency(script.read(script.RUNS / 'deep_check.csv'))
    gains = [efficiency[sza]['guided-5pass'] / efficiency[sza]['unguided'] for sza in (105, 108)]
    assert [float(format(gain, '.2g')) for gain in gains] == [2900, 6600]


def test_fresh_spectrum_uses_path_weights_and_available_matches(tmp_path, monkeypatch, capsys):
    """Pool by path count across both directory spellings and reject duplicate runs."""
    for seed, paths, total, se in [(1, 100, 1, 0.1), (2, 300, 3, 0.2)]:
        record(tmp_path / ('guided-5pass' if seed == 1 else 'T2s') / f'wl12_sza99_el20.25_az0.5_s{seed}.json',
               wl_index=12, sza=99, wavelength_nm=555.8333, orders=['high', 'total'],
               mean=[0.5, total], se=[0.01, se], paths=paths)
    for angle in (93.1, 93.9):
        record(tmp_path / 'T2s' / f'wl12_sza{angle}_el20.25_az0.5_s1.json',
               wl_index=12, sza=angle, wavelength_nm=555.8333, orders=['total', 'high'],
               mean=[angle, 0.], se=[0., 0.], paths=100)
    base = {'sza_deg': 99, 'engine_I': 2, 'mc_I': 5, 'mc_paths': 400, 'mc_runs': 2}
    table(tmp_path, 'backward_mc_spectra', [dict(base, wavelength_nm=wl) for wl in [555.8333, 600]])
    table(tmp_path, 'engine_grid_mc_556nm', [{'sza_deg': 99, 'grid': 'default', 'engine_I': 2}])
    out = audit(monkeypatch, capsys, '--figure1', tmp_path, '--validation', tmp_path)
    for angle in (93.1, 93.9):
        assert f'{angle} 555.833 1 100 {angle} ' in out
    assert '1/2 wavelengths, 1 with published counts' in out
    assert 'MC/engine-1 +25.000%, max relative MC column difference 0.5' in out
    assert 'Table 21 99 default +25.000%' in out
    assert 'Deep check:' not in out
    line = next(line for line in out.splitlines() if line.startswith('99 555.833 '))
    assert float(line.split()[5]) == pytest.approx(sqrt(10**2 + 60**2)/400)
    first = next((tmp_path / 'guided-5pass').glob('*.json'))
    (tmp_path / 'T2s' / first.name).write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match='E_DUPLICATE_RUN'):
        audit(monkeypatch, capsys, '--figure1', tmp_path)


def test_fresh_luminance_sums_each_seed_then_compares_both_grids(tmp_path, monkeypatch, capsys):
    """Only complete spectra may enter the per-seed luminance and its two grid comparisons."""
    opt = tmp_path / 'optics.json'
    record(opt, states={'sample': {'solar': [2, 1], 'weights': [[0, 1], [0, 3]]}})
    for seed, spectrum in [(101, [1., 2.]), (102, [2., 4.]), (103, [80.])]:
        for wl, intensity in enumerate(spectrum):
            record(tmp_path / 'sample' / 'T2p10' / f'wl{wl}_s{seed}.json',
                   sza=99.125, view_el=1.35, view_az=0.5, orders=['total'], mean=[intensity],
                   wl_index=wl, seed=seed)
    base = {'sza_deg': 99.125, 'view_elevation_deg': 1.35, 'relative_azimuth_deg': 0.5,
                'state': 'sample', 'mc_Y': 72, 'engine_Y': 6}
    table(tmp_path, 'backward_mc_states', [base])
    table(tmp_path, 'backward_mc_states_grid', [dict(base, engine_grid_Y=8)])
    out = audit(monkeypatch, capsys, '--states', tmp_path, '--optics', opt, '--validation', tmp_path)
    assert '2 complete seed spectra, 1 incomplete' in out
    line = next(line for line in out.splitlines() if line.startswith('sample 99.125 '))
    assert [float(x) for x in line.split()[-3:]] == pytest.approx([2, 12, 4])
    assert 'Table 20 99.125 (1/1 cases) +100.000%' in out
    assert 'Table 22 99.125 (1/1 cases) +50.000%' in out


def test_e1_writes_the_normalised_console_result_as_transport_units(tmp_path, monkeypatch, capsys):
    """The E1 record must store transport units and the console must apply the factor of pi."""
    monkeypatch.syspath_prepend(str(BIN))
    import e1
    monkeypatch.setattr(e1.optics, 'rayleigh', lambda *args, **kwargs: None)
    monkeypatch.setattr(e1, 'line_of_sight', lambda *args: (None, None, None))
    def scores(cfg, count, rng):
        return np.broadcast_to([1., 0., 0., 0., 0., 0.], (count, 6)), {'events': count}

    monkeypatch.setattr(e1.estimator, 'run', scores)
    monkeypatch.setattr(sys, 'argv', ['e1.py', '--tau', 'profile', '--sza', '93', '--view', '0', '0',
                                     '--out', str(tmp_path)])
    e1.main()
    result = json.loads((tmp_path / 'unguided/sza93/vza0_vaa0.json').read_text())
    assert result['mean'] == [1.] and result['se'] == [0.] and result['paths'] == 1000000
    assert float(capsys.readouterr().out.splitlines()[-1].split()[3]) == pytest.approx(np.pi)


def test_e1_weights_and_chi_square(monkeypatch):
    """Check the weighted ratio uncertainty and chi-square against a two-point calculation."""
    monkeypatch.syspath_prepend(str(BIN))
    from audit_e1 import compare
    result = compare([(2., 0.2, 1., 0.1), (2., 0.4, 2., 0.2)])
    assert result == pytest.approx((50 / 70, 1 / sqrt(70), 10.))


def test_e1_reads_ground_stokes_i_and_excludes_horizon(tmp_path, monkeypatch, capsys):
    """Select ground-level intensity and count horizontal and unmatched directions separately."""
    netcdf = pytest.importorskip('netCDF4')
    monkeypatch.syspath_prepend(str(BIN))
    import audit_e1
    path = tmp_path / 'e1.nc'
    dims = {'e1_zout': [120, 0], 'e1_sza': [93], 'e1_saa': [0], 'e1_vza': [0, 90], 'e1_vaa': [0], 'stokes': [1, 2]}
    with netcdf.Dataset(path, 'w') as ref:
        for name, vals in dims.items():
            ref.createDimension(name, len(vals))
            ref.createVariable(name, 'f8', (name,))[:] = vals
        for name, ground in [('radiance_e1', 2.), ('std_e1', 0.1)]:
            var = ref.createVariable(name, 'f8', tuple(dims))
            var[:] = 99.
            var[1, 0, 0, :, 0, 0] = ground
    for vza in [0, 45, 90]:
        record(tmp_path / ('T1' if vza == 0 else 'unguided') / 'sza93' / f'vza{vza}_vaa0.json', sza=93, vza=vza, vaa=0,
               orders=['total'], mean=[2/np.pi], se=[0.1/np.pi])
    monkeypatch.setattr(sys, 'argv', ['audit_e1.py', '--runs', str(tmp_path / 'T1'), '--smartg', str(path)])
    audit_e1.main()
    out = capsys.readouterr().out
    assert '1 directions below 90, 1 horizon directions excluded' in out
    assert '1 directions outside the reference grid' in out
    assert 'MC/SMART-G-1 +0.000 ± 7.071%, chi2/direction 0.00' in out


def test_readers_name_netcdf4_when_it_is_missing(tmp_path, monkeypatch, capsys):
    """Without netCDF4 the scripts still print their help and end a run by naming the package to install."""
    monkeypatch.syspath_prepend(str(BIN))
    monkeypatch.setitem(sys.modules, 'netCDF4', None)
    monkeypatch.delitem(sys.modules, 'e3_inputs', raising=False)
    import audit_e1
    import e3_inputs
    record(tmp_path / 'unguided' / 'sza93' / 'vza0_vaa0.json', sza=93, vza=0, vaa=0, orders=['total'], mean=[1.], se=[0.1])
    reference = tmp_path / 'e1.nc'
    reference.write_bytes(b'')
    for script, args, status in [(e3_inputs, ['--help'], 0),
                                 (e3_inputs, ['--iprt', tmp_path, '--out', tmp_path / 'out'], 2),
                                 (audit_e1, ['--runs', tmp_path / 'unguided', '--smartg', reference], 2)]:
        monkeypatch.setattr(sys, 'argv', [script.__name__ + '.py', *map(str, args)])
        with pytest.raises(SystemExit) as stop:
            script.main()
        assert stop.value.code == status
        message = capsys.readouterr().err
        assert ('netCDF4 is required' in message and '[test]' in message) == (status == 2)
    assert not (tmp_path / 'out').exists()
