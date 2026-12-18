"""Closed-form answers and pinned values for the default transport path.

The statistical tests elsewhere compare estimators with each other. These tests compare them with values that do not
come from the estimator: closed forms for a vertical view with the sun overhead, a Lambert ground seen from above, the
polarisation of single Rayleigh scattering, and the example output quoted in REPRODUCE.md.
"""
import dataclasses
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import ALBEDO, TREE

from gmc import estimator, optics, phase
from gmc.scene import line_of_sight, meridian_rotation

ROOT = Path(__file__).resolve().parents[1]
DEPOL = 0.03


def profile(path, rows):
    path.write_text(''.join(f'{z} {tau}\n' for z, tau in rows))
    return path


def run(opt, sza, view_el, view_az, paths, seed=5, z_obs=0.0, **options):
    cfg = estimator.Config(opt, *line_of_sight(opt, sza, z_obs, view_el, view_az), ref=0.25, **options)
    return estimator.run(cfg, paths, np.random.default_rng(seed))[0]


def test_vertical_view_with_the_sun_overhead_is_single_scattering_in_closed_form(tmp_path):
    """With the sun overhead and a vertical view both beams cross the whole column, so a1 = p(0) tau_s exp(-tau_e)/4pi."""
    scattering = profile(tmp_path / 'sca.dat', [(0, .1), (3, .05), (6, 0)])
    absorption = profile(tmp_path / 'abs.dat', [(0, .04), (3, .02), (6, 0)])
    opt = optics.layers(scattering, absorption, albedo=0.)
    scores = run(opt, 0., 90., 0., 2000)
    expected = phase.rayleigh_p11(1., DEPOL) / (4 * np.pi) * .15 * np.exp(-.21)
    np.testing.assert_allclose(scores[:, 1], expected, rtol=1e-9)
    assert not scores[:, 4:].any()  # no ground reflection without albedo
    assert scores[:, 2].mean() > scores[:, 3].mean() > 0  # a2 above a3p, both present
    np.testing.assert_allclose(scores[:, 1:4].sum(1), scores[:, 0], rtol=1e-12)


def test_order_columns_separate_scatterings_and_reflections(tmp_path):
    """Every order column must be populated and ranked as the scattering series is: a1 > a2 > a3p and g12 > g3p."""
    opt = optics.rayleigh(profile(tmp_path / 'sca.dat', [(0, .3), (3, .15), (6, 0)]), albedo=.5)
    means = run(opt, 30., 60., 20., 20000).mean(0)
    assert means[1] > means[2] > means[3] > 0
    assert means[4] > means[5] > 0
    assert means[0] == pytest.approx(means[1:].sum(), rel=1e-12)


def test_ground_seen_from_above_is_the_lambert_value_without_an_atmosphere(tmp_path):
    """A downward view of a Lambert ground lit at 60 degrees gives A cos(sza)/pi in the one-reflection column."""
    vacuum = optics.layers(profile(tmp_path / 'sca.dat', [(0, 0), (6, 0)]), albedo=.3)
    scores = run(vacuum, 60., -90., 0., 200, z_obs=.1)
    np.testing.assert_allclose(scores[:, 4], .3 * .5 / np.pi, rtol=1e-12)
    np.testing.assert_array_equal(scores[:, 0], scores[:, 4])
    assert not scores[:, [1, 2, 3, 5]].any()


def test_ground_light_is_attenuated_by_absorption_on_the_way_in(tmp_path):
    """With absorption only, the reflected light is the Lambert value times the slant transmittance of the sun path."""
    absorber = optics.layers(profile(tmp_path / 'sca.dat', [(0, 0), (6, 0)]),
                             profile(tmp_path / 'abs.dat', [(0, .2), (6, 0)]), albedo=.3)
    scores = run(absorber, 60., -90., 0., 50, z_obs=.1)
    # plane-parallel slant factor 1/cos(60 deg); the spherical correction is below 0.1 % of the exponent
    expected = .3 * .5 / np.pi * np.exp(-.2 / .5) * np.exp(-.2 / 6 * .1)
    np.testing.assert_allclose(scores[:, 4], expected, rtol=3e-3)
    np.testing.assert_array_equal(scores[:, 0], scores[:, 4])


def test_view_frame_is_the_documented_one(opt):
    """Observer on the z axis, sun in the x-z plane, view azimuth measured from the sun towards +y."""
    sun, x0, d0 = line_of_sight(opt, 70., 0.1, 30., 50.)
    s, e, a = np.deg2rad([70., 30., 50.])
    np.testing.assert_allclose(sun, [np.sin(s), 0., np.cos(s)], atol=1e-15)
    np.testing.assert_allclose(x0, [0., 0., opt.radius + .1], atol=1e-12)
    np.testing.assert_allclose(d0, [np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], atol=1e-15)
    assert meridian_rotation(90., 31.) == 31. and meridian_rotation(-90., 31.) == -31.
    assert meridian_rotation(45., 31.) == 0. and meridian_rotation(0., 31.) == 0.


def single_scattering_stokes(opt, sza, view_el, view_az):
    """Q/I and U/I of once-scattered Rayleigh light, from the vectors alone: perpendicular to the scattering plane,
    with the positive Q axis in the plane that holds the zenith and the viewing direction."""
    sun, x0, d0 = line_of_sight(opt, sza, 0., view_el, view_az)
    zenith, u_in, u_out = x0 / np.linalg.norm(x0), -sun, -d0
    mu = u_in @ u_out
    e_vector = np.cross(u_in, u_out)
    e_vector /= np.linalg.norm(e_vector)
    meridian = zenith - (zenith @ u_out) * u_out
    meridian /= np.linalg.norm(meridian)
    cos2, sin2 = np.cos(2 * np.arccos(e_vector @ meridian)), 2 * (e_vector @ meridian) * (e_vector @ np.cross(u_out, meridian))
    d = phase.rayleigh_delta(DEPOL)
    polarisation = d * .75 * (1 - mu * mu) / (d * .75 * (1 + mu * mu) + 1 - d)
    return polarisation * cos2, -polarisation * sin2  # U is positive from the l axis towards the r axis


def stokes_ratios(opt, sza, view_el, view_az, paths=4000):
    cfg = estimator.Config(opt, *line_of_sight(opt, sza, 0., view_el, view_az), stokes=True, ref=.25,
                           reference_rotation_deg=meridian_rotation(view_el, view_az))
    total = estimator.run(cfg, paths, np.random.default_rng(3))[0][:, 0].mean(0)
    return total[1] / total[0], total[2] / total[0]


@pytest.fixture
def thin(tmp_path):
    return optics.rayleigh(profile(tmp_path / 'sca.dat', [(0, .001), (3, .0005), (6, 0)]))


@pytest.mark.parametrize('view', [(70., 30., 50.), (80., 10., 120.), (60., 45., 20.), (90., 0., 90.)])
def test_polarisation_of_a_thin_rayleigh_sky_follows_the_scattering_plane(thin, view):
    q, u = stokes_ratios(thin, *view)
    want_q, want_u = single_scattering_stokes(thin, *view)
    assert q == pytest.approx(want_q, abs=4e-3) and u == pytest.approx(want_u, abs=4e-3)


@pytest.mark.parametrize('azimuth', [0., 31., 200.])
def test_zenith_view_continues_the_view_just_off_the_zenith(thin, azimuth):
    """The meridian rotation at the zenith must give the polarisation of a view a hundredth of a degree away."""
    at_zenith = stokes_ratios(thin, 70., 90., azimuth)
    nearby = stokes_ratios(thin, 70., 89.99, azimuth)
    assert at_zenith == pytest.approx(nearby, abs=3e-3)


def sweep_module():
    spec = importlib.util.spec_from_file_location('sweep_pinned', ROOT / 'bin' / 'sweep.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pinned_cell(tmp_path, **settings):
    sweep = sweep_module()
    base = dict(tree=TREE, albedo=ALBEDO, variant='11', z_obs=0.1, alpha=0.3, nodes=16, batch=4000, seed=7,
                out=tmp_path, guide_orders=None, floor_mult=1., tag='', stream=None)
    sweep.init(SimpleNamespace(**{**base, **settings}))
    return sweep.cell


def test_reproduce_example_matches_the_quoted_output(tmp_path):
    """The offline example of REPRODUCE.md (4000 unguided paths, seed 7) gives the quoted radiance and its error.
    The full vector is pinned too: it changes only when the default intensity calculation changes."""
    record = pinned_cell(tmp_path, estimator='unguided', paths={'default': 4000})((0, 93.0, 20.25, 0.5))
    assert record['mean'][0] == pytest.approx(1.52488756e-3, rel=1e-8)
    assert record['se'][0] == pytest.approx(1.2181e-5, rel=1e-4)
    np.testing.assert_allclose(record['mean'], [0.0015248875616582142, 0.0011698359739019117, 0.00024154396094754296,
                                                7.773173422107198e-05, 2.0594099476133697e-05, 1.5181793111554153e-05,
                                                9.291352733262608e-05], rtol=1e-8)
    np.testing.assert_allclose(record['se'], [1.2180528715425918e-05, 4.528170380474965e-06, 8.121484562914203e-06,
                                              5.897065063535568e-06, 9.456736302063916e-07, 1.4521438044623643e-06,
                                              6.140689306042243e-06], rtol=1e-8)
    assert record['events'] == 10551


def test_guided_sweep_cell_is_pinned_on_the_quick_guide_grid(tmp_path, monkeypatch, small_guide_grid):
    """Three guide projections on the reduced grid: any change to the guide or its sampling laws moves these values."""
    monkeypatch.setenv('SPHERICAL_MC_CACHE', str(tmp_path / 'cache'))
    record = pinned_cell(tmp_path, estimator='guided-3pass', paths={'default': 3000})((0, 99.0, 20.25, 0.5))
    np.testing.assert_allclose(record['mean'], [1.863970213222563e-06, 2.654791054015416e-07, 1.0257416494974328e-06,
                                                5.074304596333349e-07, 2.2692415797569122e-09, 6.304975711049764e-08,
                                                5.704802167438321e-07], rtol=1e-6)
    np.testing.assert_allclose(record['se'][:4], [9.180051229443901e-08, 4.131024299789217e-09, 5.832319820920612e-08,
                                                  5.213525196698325e-08], rtol=1e-6)
    assert record['events'] == 4907


def test_documented_sampling_defaults(opt):
    """METHOD.md: survival probability clipped to [0.05, 1], 400 events, 16 strata, shares 0.3, unguided scale 0.25."""
    from gmc.sampling import roulette_reference
    sun, x0, d0 = line_of_sight(opt, 93)
    cfg = estimator.Config(opt, sun, x0, d0)
    assert (cfg.r_min, cfg.max_events, cfg.nodes, cfg.alpha_s, cfg.alpha_d) == (0.05, 400, 16, 0.3, 0.3)
    assert cfg.mode == 'segment' and cfg.guide is None and cfg.components == 3 and not cfg.stokes
    assert roulette_reference(None, x0, d0, sun) == 0.25
    from gmc.guide import Guide
    assert roulette_reference(Guide(opt), x0, d0, sun) == 0.25  # a dark guide falls back to the unguided scale


def test_diagnostics_of_the_pinned_example_cell(tmp_path):
    record = pinned_cell(tmp_path, estimator='unguided', paths={'default': 4000})((0, 93.0, 20.25, 0.5))
    assert record['rse'] == pytest.approx(0.007987820887056353, rel=1e-8)
    assert record['nonzero'] == 1. and record['batch_se'] is None and record['ref'] == .25
    assert record['top1_share'] == pytest.approx(0.04383044656399762, rel=1e-8)
    assert record['max_share'] == pytest.approx(0.0025323682585333416, rel=1e-8)


def test_guided_cell_with_every_option_changed_is_pinned(tmp_path, monkeypatch, small_guide_grid):
    """Non-default shares, strata, observer height, guide_orders, floor, stream and batch size all reach the estimator."""
    monkeypatch.setenv('SPHERICAL_MC_CACHE', str(tmp_path / 'cache'))
    cell = pinned_cell(tmp_path, estimator='guided-1pass', paths={'default': 2500}, alpha=.5, nodes=8, z_obs=.2, seed=3,
                       batch=1000, guide_orders=2, floor_mult=2., stream=4)
    record = cell((0, 99.0, 20.25, 0.5))
    np.testing.assert_allclose(record['mean'], [1.9417860995341532e-06, 2.6165381633452183e-07, 9.186869092121561e-07,
                                                6.90024696722805e-07, 8.787819498014255e-09, 6.263285776665643e-08,
                                                7.526575544894614e-07], rtol=1e-6)
    np.testing.assert_allclose(record['se'], [1.3985762852416517e-07, 6.637953668128002e-09, 5.290904694611297e-08,
                                              1.1367566390603196e-07, 8.210928813896946e-09, 2.980472453970293e-08,
                                              1.2576604612627157e-07], rtol=1e-6)
    assert record['events'] == 3956 and record['batch_se'] == pytest.approx(1.6389162868639174e-07, rel=1e-6)
    assert record['ref'] == pytest.approx(2.4487327972612387e-06, rel=1e-6)


def test_stream_codes_and_estimator_names_are_fixed():
    """Random keys of the recorded sweeps: each estimator has its own final entropy word."""
    sweep = sweep_module()
    assert sweep.STREAM_CODES == {'unguided': 1, 'guided-1pass': 2, 'guided-5pass': 3, 'guided-3pass': 4,
                                  'guided-10pass': 5}
    from gmc.methods import LEGACY_NAMES
    assert LEGACY_NAMES == {'unguided': 'T1', 'guided-1pass': 'T2a', 'guided-3pass': 'T2p3', 'guided-5pass': 'T2s',
                            'guided-10pass': 'T2p10', 'engine-moments': 'T2b'}


@pytest.mark.parametrize('field, value', [('albedo', .31), ('alpha', .4), ('nodes', 8), ('z_obs', .2), ('floor_mult', 2.),
                                          ('guide_orders', 2), ('stream', 1), ('variant', '12')])
def test_sweep_refuses_to_resume_a_cell_recorded_with_other_settings(tmp_path, field, value):
    first = pinned_cell(tmp_path, estimator='unguided', paths={'default': 50})((0, 93.0, 20.25, 0.5))
    again = pinned_cell(tmp_path, estimator='unguided', paths={'default': 50})
    assert again((0, 93.0, 20.25, 0.5)) == first
    changed = pinned_cell(tmp_path, estimator='unguided', paths={'default': 50}, **{field: value})
    with pytest.raises(ValueError, match=f'E_RESUME_SETTINGS: {field} differs'):
        changed((0, 93.0, 20.25, 0.5))


def test_sweep_needs_at_least_two_paths_and_a_batch(tmp_path):
    with pytest.raises(ValueError, match='E_PATHS'):
        pinned_cell(tmp_path, estimator='unguided', paths={'default': 1})((0, 93.0, 20.25, 0.5))
    with pytest.raises(ValueError, match='E_PATHS'):
        pinned_cell(tmp_path, estimator='unguided', paths={'default': 10}, batch=0)((0, 93.0, 20.25, 0.5))


def test_reflection_directions_follow_the_cosine_law(tmp_path):
    """After a reflection the new direction has cos(angle to the normal) with mean 2/3 for a Lambert surface."""
    vacuum = optics.layers(profile(tmp_path / 'sca.dat', [(0, 0), (6, 0)]), albedo=1.)
    cfg = estimator.Config(vacuum, *line_of_sight(vacuum, 60., .1, -90., 0.), ref=.25)
    m = 40000
    survivors = estimator.advance(cfg, estimator.start(cfg, m), np.random.default_rng(8),
                                  np.zeros((m, len(estimator.ORDERS))), {'events': 0, 'segments': 0})
    assert len(survivors.idx) == m  # every path is reflected with weight one and kept
    cosine = np.einsum('ij,ij->i', survivors.d, survivors.x) / np.linalg.norm(survivors.x, axis=1)
    assert cosine.min() >= 0 and cosine.mean() == pytest.approx(2 / 3, abs=5 * np.sqrt(1 / 18 / m))
    np.testing.assert_allclose(survivors.a[:, 0], 1., rtol=1e-12)


def test_example_tree_column_optical_depths():
    """Column extinction and scattering of the shipped synthetic atmosphere, from its files."""
    opt = optics.load(TREE, 0, ALBEDO)
    dz = np.diff(opt.z)
    assert (opt.ext * dz).sum() == pytest.approx(0.17744479321240705, rel=1e-9)
    np.testing.assert_allclose((opt.sca * dz[:, None]).sum(0), [0.09370419, 0.01521728, 0.05458305], rtol=1e-6)
    assert opt.wavelength_nm == 550. and len(opt.z) == 10


@pytest.mark.parametrize('bad', ['tau_sca', 'tau_abs'])
def test_nonzero_top_row_of_a_level_file_is_refused(tmp_path, bad):
    scattering = profile(tmp_path / 'sca.dat', [(0, .1), (6, .05 if bad == 'tau_sca' else 0)])
    absorption = profile(tmp_path / 'abs.dat', [(0, .1), (6, .05 if bad == 'tau_abs' else 0)])
    with pytest.raises(ValueError, match='E_TOP_ROW'):
        optics.layers(scattering, absorption)
    import shutil
    tree = tmp_path / 'tree'
    shutil.copytree(TREE, tree)
    target = tree / 'wl_00' / 'tau_sca.dat' if bad == 'tau_sca' else tree / 'abs_11' / 'wl_00.dat'
    rows = np.loadtxt(target)
    rows[-1, 1] = .01
    np.savetxt(target, rows)
    with pytest.raises(ValueError, match='E_TOP_ROW'):
        optics.load(tree, 0, ALBEDO)


def test_albedo_and_depolarisation_may_equal_one(opt):
    assert dataclasses.replace(opt, albedo=1.).albedo == 1. and dataclasses.replace(opt, depol=1.).depol == 1.
