"""Guide cache keys, guide assembly and the sweep runner (bin/sweep.py)."""
import dataclasses
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import ALBEDO, TREE, WL

ROOT = Path(__file__).resolve().parents[1]


def _sweep():
    spec = importlib.util.spec_from_file_location('sweep', ROOT / 'bin' / 'sweep.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_key_tracks_optics_and_guide_kind(opt):
    """Changing optical inputs or projection count must select another cache file."""
    from gmc import build
    k = build.key(opt, 'first')
    assert k == build.key(opt, 'guided-1pass')
    assert k != build.key(opt, 'self')
    assert k != build.key(dataclasses.replace(opt, albedo=opt.albedo + 1e-9), 'first')
    assert k != build.key(dataclasses.replace(opt, ext=opt.ext * (1 + 1e-12)), 'first')
    assert k != build.key(dataclasses.replace(opt, wavelength_nm=opt.wavelength_nm + 1), 'first')
    with pytest.raises(ValueError, match='E_GUIDE_KIND'):
        build.key(opt, 'engine')


def test_rng_keys_and_names_are_per_cell():
    """Cell coordinates and stream selection must reproduce the archived keys and filenames."""
    sw = _sweep()
    keys = {tuple(sw.rng_key(1, w, s, e, a, est)) for w in (0, 12) for s in (93, 108) for e, a in ((20.25, 0.5), (10, 179.5))
            for est in ('T1', 'T2s')}
    assert len(keys) == 2 * 2 * 2 * 2
    assert all(min(k) >= 0 for k in keys)
    angles = [93, 93.001, 93.002, np.nextafter(93.002, 94)]
    assert len({tuple(sw.rng_key(7, 0, angle, 20.25, .5, 'T1')) for angle in angles}) == len(angles)
    assert len({sw.cell_filename(0, angle, 20.25, .5, 7) for angle in angles}) == len(angles)
    # views between the 0.01 degree steps of the archived keys have their own streams and files
    views = [(20.25, .5), (20.251, .5), (20.25001, .5), (20.25, .50001), (np.nextafter(20.25, 21), .5)]
    assert len({tuple(sw.rng_key(7, 0, 93, *view, 'T1')) for view in views}) == len(views)
    assert len({sw.cell_filename(0, 93, *view, 7) for view in views}) == len(views)
    # without a stream word the key is the one earlier runs used; a stream or another guide arm gives another key
    assert sw.rng_key(1, 12, 108, 20.25, 0.5, 'T2s') == [1, 12, 10800, 102025, 100050, 3]
    assert sw.rng_key(1, 12, 108, 20.25, 0.5, 'T2s', 4) == [1, 12, 10800, 102025, 100050, 3, 4]
    assert sw.rng_key(1, 12, 108, 20.25, 0.5, 'T2p3') != sw.rng_key(1, 12, 108, 20.25, 0.5, 'T2s')
    assert sw.cell_filename(3, 105.0, 20.25, 0.5, 2) == 'wl03_sza105_el20.25_az0.5_s2.json'
    assert sw.parse_paths('93:1e6,108:4000000,default:5') == {93.0: 1000000, 108.0: 4000000, 'default': 5}
    assert sw.parse_paths('2000') == {'default': 2000}
    assert sw.parse_list('0-2,5', int) == [0, 1, 2, 5]


@pytest.mark.parametrize('est', ['T1', 'T2a'])
def test_sweep_cell_is_fixed_size_and_reproducible(tmp_path, monkeypatch, small_guide_grid, est):
    """Check the requested path budget, deterministic replay and resume from an archived directory."""
    sw = _sweep()

    monkeypatch.setenv('GUIDED_MC_CACHE', str(tmp_path / 'cache'))
    settings = SimpleNamespace(tree=TREE, albedo=ALBEDO, variant='11', z_obs=0.1, estimator=est,
                               alpha=0.3, nodes=16, batch=700, seed=7, out=tmp_path, paths={93.: 1500},
                               guide_orders=None, floor_mult=1., tag='', stream=None)
    sw.init(settings)
    r1 = sw.cell((WL, 93.0, 20.25, 0.5))
    assert r1['paths'] == 1500 and r1['estimator'] == sw.estimator_name(est) and r1['mean'][0] > 0
    assert abs(sum(r1['mean'][1:6]) - r1['mean'][0]) <= 1e-12 * r1['mean'][0]  # orders add up to the total
    p = tmp_path / sw.estimator_name(est) / sw.cell_filename(WL, 93.0, 20.25, 0.5, 7)
    assert json.loads(p.read_text()) == r1
    legacy = tmp_path / est / p.name
    legacy.parent.mkdir()
    p.rename(legacy)
    old_record = {**r1, 'estimator': est}
    legacy.write_text(json.dumps(old_record))
    assert sw.cell((WL, 93., 20.25, 0.5)) == old_record
    settings.paths = {93.: 3000}
    with pytest.raises(ValueError, match='E_RESUME_SETTINGS: paths'):
        sw.cell((WL, 93., 20.25, 0.5))
    settings.paths = {93.: 1500}
    assert r1['batch'] == 700
    settings.batch = 400
    with pytest.raises(ValueError, match='E_RESUME_SETTINGS: batch differs'):
        sw.cell((WL, 93., 20.25, 0.5))
    del old_record['batch']
    legacy.write_text(json.dumps(old_record))
    with pytest.raises(ValueError, match='batch unrecorded'):
        sw.cell((WL, 93., 20.25, 0.5))
    settings.batch = 700
    legacy.unlink()
    sw.clear_cache()
    r2 = sw.cell((WL, 93.0, 20.25, 0.5))
    assert r2['mean'] == r1['mean'] and r2['se'] == r1['se']
    settings.albedo = 0.9
    sw.init(settings)
    assert sw.get_optics(WL).albedo == 0.9
    if est == 'T2a':
        assert sw.get_guide(WL).opt is sw.get_optics(WL)


def test_bundled_example_gives_the_documented_intensity(tmp_path, capsys):
    """The example command in README.md and REPRODUCE.md: unguided, seed 7, one batch of 4000 paths at 93 degrees."""
    _sweep().main(['--tree', str(TREE), '--albedo', '0.3', '--wl', '0', '--sza', '93', '--view', '20.25:0.5',
                   '--estimator', 'unguided', '--paths', '4000', '--seed', '7', '--out', str(tmp_path)])
    assert capsys.readouterr().out.startswith('cell 1/1 wl 00 sza 93 I 1.52488')
    result = json.loads((tmp_path / 'unguided' / 'wl00_sza93_el20.25_az0.5_s7.json').read_text())
    assert result['mean'][0] == pytest.approx(1.5248875617e-03, rel=1e-6)
    assert result['se'][0] == pytest.approx(1.2181e-05, rel=1e-4)
    assert result['paths'] == result['batch'] == 4000


def test_sweep_lists_reject_malformed_values():
    """Malformed lists must fail with a stable code instead of being skipped or truncated."""
    sw = _sweep()
    assert sw.parse_paths('93:4000,2000') == {93.0: 4000, 'default': 2000}
    assert sw.parse_views('20.25:0.5,10:179.5') == [(20.25, 0.5), (10.0, 179.5)]
    for parse, text, code in [(sw.parse_list, '93-96', 'E_LIST'), (sw.parse_list, '93,96,', 'E_LIST'),
                              (sw.parse_list, 'inf', 'E_LIST'), (sw.parse_views, '20.25', 'E_LIST'),
                              (sw.parse_views, '20.25:nan', 'E_LIST'), (sw.parse_paths, '4000.7', 'E_PATHS'),
                              (sw.parse_paths, '93:1', 'E_PATHS'), (sw.parse_paths, '93:5,93.0:6', 'E_PATHS'),
                              (sw.parse_paths, '93:4000:2', 'E_PATHS'), (sw.parse_paths, '93:', 'E_PATHS')]:
        with pytest.raises(ValueError, match=code):
            parse(text)
    with pytest.raises(ValueError, match='E_LIST'):
        sw.parse_list('3-1', int)


def _sweep_args(out, *extra):
    return ['--tree', str(TREE), '--albedo', str(ALBEDO), '--wl', str(WL), '--seed', '7', '--out', str(out), *extra]


def test_sweep_stops_before_the_pool_when_an_angle_has_no_path_count(tmp_path):
    """A parallel run with an unusable argument must end at once with a usage error and no output."""
    r = subprocess.run([sys.executable, '-B', str(ROOT / 'bin' / 'sweep.py'), *_sweep_args(tmp_path / 'out'),
                        '--estimator', 'unguided', '--sza', '93,96', '--paths', '93:4000', '--jobs', '2'],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and 'E_PATHS: no path count for SZA 96' in r.stderr
    assert 'Traceback' not in r.stderr and not (tmp_path / 'out').exists()


@pytest.mark.parametrize('extra, message', [
    (['--sza', '93', '--paths', '4000', '--jobs', '0'], 'E_JOBS'),
    (['--sza', '93', '--paths', '4000', '--batch', '0'], 'E_PATHS'),
    (['--sza', '93,93.0', '--paths', '4000'], 'E_LIST'),
    (['--sza', '93', '--paths', '4000', '--tree', 'missing-tree'], 'missing-tree'),
    (['--sza', '-5', '--paths', '4000'], 'E_LIST'),
    (['--sza', '93', '--paths', '4000', '--nodes', '3'], 'E_STRATA'),
])
def test_sweep_reports_rejected_arguments_and_inputs_on_the_last_line(tmp_path, capsys, extra, message):
    """Argument errors and unreadable inputs must exit with status 2 and name the cause."""
    sw = _sweep()
    with pytest.raises(SystemExit) as stop:
        sw.main([*_sweep_args(tmp_path / 'out'), '--estimator', 'unguided', *extra])
    assert stop.value.code == 2 and message in capsys.readouterr().err.splitlines()[-1]
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('extra, message', [
    (['--alpha', '1.5'], 'E_MIXTURE'),
    (['--floor-mult', 'nan'], 'E_ROULETTE'),
])
def test_guided_sweep_rejects_sampling_settings_before_building_guides(tmp_path, monkeypatch, capsys, extra, message):
    sw = _sweep()
    monkeypatch.setenv('GUIDED_MC_CACHE', str(tmp_path / 'cache'))
    with pytest.raises(SystemExit) as stop:
        sw.main([*_sweep_args(tmp_path / 'out'), '--estimator', 'guided-1pass', '--sza', '93', '--paths', '100', *extra])
    captured = capsys.readouterr()
    assert stop.value.code == 2 and message in captured.err.splitlines()[-1]
    assert 'guide wl' not in captured.out and not (tmp_path / 'cache').exists()


def test_serial_sweep_announces_guides_and_skips_them_for_finished_cells(tmp_path, monkeypatch, capsys, small_guide_grid):
    """A guide is built and reported before the first unfinished cell of its wavelength, and not for finished cells."""
    sw = _sweep()
    monkeypatch.setenv('GUIDED_MC_CACHE', str(tmp_path / 'cache'))
    args = [*_sweep_args(tmp_path / 'out'), '--estimator', 'guided-1pass', '--paths', '1500', '--batch', '700']
    sw.main([*args, '--sza', '93'])
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[:3] for line in lines] == [['guide', 'wl', '00'], ['cell', '1/1', 'wl'], ['SWEEP_DONE', 'guided-1pass', 'cells']]
    cell_file = tmp_path / 'out' / 'guided-1pass' / sw.cell_filename(WL, 93.0, 20.25, 0.5, 7)
    first = cell_file.read_text()

    # A finished sweep needs no guide, even when the guide cache is empty.
    sw.clear_cache()
    monkeypatch.setenv('GUIDED_MC_CACHE', str(tmp_path / 'empty'))
    sw.main([*args, '--sza', '93'])
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == ['cell', 'SWEEP_DONE'] and lines[0].startswith('cell 1/1 wl 00 sza 93 I ')
    assert cell_file.read_text() == first and not (tmp_path / 'empty').exists()

    # The finished cell is read back first; the guide is built once for the remaining cell.
    sw.main([*args, '--sza', '93,96'])
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == ['cell', 'guide', 'cell', 'SWEEP_DONE']
    assert cell_file.read_text() == first


@pytest.mark.parametrize('script', sorted(path.name for path in (ROOT / 'bin').glob('*.py')))
def test_every_script_describes_itself(script):
    """--help must work without optional packages or input files and start with a description."""
    r = subprocess.run([sys.executable, '-B', str(ROOT / 'bin' / script), '--help'], capture_output=True, text=True)
    assert r.returncode == 0
    usage, _, rest = r.stdout.partition('\n\n')
    assert usage.startswith('usage: ' + script)
    assert rest and not rest.startswith(('options:', 'optional arguments:'))


def test_cache_reloads_intermediate_projection(opt, tmp_path, monkeypatch, small_guide_grid):
    """A 'p3' build passes through pass 1, so it stores the 'first' guide too, equal to a direct 'first' build."""
    from gmc import build
    monkeypatch.setenv('GUIDED_MC_CACHE', str(tmp_path / 'a'))
    build.build(opt, 'p3', nodes=8)
    first = build.cache_dir() / f"{build.key(opt, 'first', 8)}.npz"
    p3 = build.cache_dir() / f"{build.key(opt, 'p3', 8)}.npz"
    assert first.is_file() and p3.is_file()
    assert not (build.cache_dir() / f"{build.key(opt, 'self', 8)}.npz").exists()
    cached = build.build(opt, 'guided-1pass', nodes=8)
    direct = build.build(opt, 'guided-1pass', nodes=8, cache=False)
    assert np.isfinite(cached.L).all() and cached.L.min() >= 0 and cached.L.max() > 0
    assert np.array_equal(cached.L, direct.L) and np.array_equal(cached.C, direct.C)
    for invalid in (-1., 1e308):
        cached.L.fill(invalid)
        np.savez(first, L=cached.L, C=cached.C)
        with pytest.raises(ValueError, match='E_GUIDE_FIELD'):
            build.build(opt, 'guided-1pass', nodes=8)
    with np.load(p3) as field:
        assert not np.array_equal(field['L'], direct.L)


def test_load_reads_the_absorption_file_of_either_layout(opt, tmp_path):
    """Both absorption layouts must give the same coefficients and identify a missing source."""
    import shutil

    from gmc import optics
    t = tmp_path / 'tree'
    shutil.copytree(TREE, t)
    (t / 'abs_11' / f'wl_{WL:02d}.dat').rename(t / f'wl_{WL:02d}' / 'tau_abs.dat')
    o = optics.load(t, WL, ALBEDO)
    assert np.array_equal(o.ext, opt.ext) and np.array_equal(o.sca, opt.sca) and np.array_equal(o.z, opt.z)
    (t / f'wl_{WL:02d}' / 'tau_abs.dat').unlink()
    with pytest.raises(ValueError, match='E_ABS_FILE'):
        optics.load(t, WL, ALBEDO)


def test_phase_table_covers_the_sampled_sphere(tmp_path, monkeypatch):
    """Reject angular gaps and positive phase intervals that disappear from the sampler CDF."""
    import shutil

    from gmc import optics
    tree = tmp_path / 'layers'
    shutil.copytree(TREE, tree)
    for table in (tree / 'speclib').glob('*.cdl'):
        table.write_text(table.read_text().replace(', 180;', ', 179;'))
    with pytest.raises(ValueError, match='E_PHASE_SUPPORT'):
        optics.load(tree, WL, ALBEDO)

    # A positive, tiny tail following a bright interval can vanish in the cumulative sum.
    mu = np.array([-1., 0., 0.5, 1.])
    phase = np.array([1., 1e-17, 1e-17, 1e-17])
    monkeypatch.setattr(optics, '_species', lambda *args: (1., 1., mu, phase))
    with pytest.raises(ValueError, match='positive phase mass lost'):
        optics.load(TREE, WL, ALBEDO)


def test_negative_depth_and_extinction_are_rejected(opt, tmp_path):
    """Reject negative optical components even when other scatterers mask them in the total."""
    import shutil

    from gmc import optics
    tree = tmp_path / 'layers'
    shutil.copytree(TREE, tree)
    profile = tree / 'wl_00/tau_sca.dat'
    rows = np.loadtxt(profile)
    rows[0, 1] = -1e-6
    np.savetxt(profile, rows)
    with pytest.raises(ValueError, match='E_OPTICS'):
        optics.load(tree, WL, ALBEDO)
    with pytest.raises(ValueError, match='E_OPTICS'):
        optics.rayleigh(profile)
    with pytest.raises(ValueError, match='E_OPTICS'):
        dataclasses.replace(opt, ext=-opt.ext)


def test_old_cache_variable_still_works_with_a_warning(tmp_path, monkeypatch):
    from gmc import build
    monkeypatch.delenv('GUIDED_MC_CACHE', raising=False)
    monkeypatch.setenv('SPHERICAL_MC_CACHE', str(tmp_path / 'old'))
    with pytest.warns(FutureWarning, match='GUIDED_MC_CACHE'):
        assert build.cache_dir() == tmp_path / 'old' / 'guides'
    monkeypatch.setenv('GUIDED_MC_CACHE', str(tmp_path / 'new'))
    assert build.cache_dir() == tmp_path / 'new' / 'guides'
