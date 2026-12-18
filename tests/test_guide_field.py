"""Guide field, cache identity and the guide_orders switch.

The guide only changes sampling probabilities, so an error in it leaves means unbiased and shows up as lost efficiency.
These tests therefore compare the baked field and its moments with closed forms, and check the switches directly.
"""
import dataclasses

import numpy as np
import pytest

from gmc import build, estimator, guide as guide_module, optics, phase
from gmc.geometry import Shells
from gmc.guide import Guide
from gmc.scene import line_of_sight

from test_estimator import wrong_guide


def test_cache_key_covers_every_input_of_the_bake(opt):
    """Two guides built from different inputs must never share a cache file."""
    base = build.key(opt, 'first')
    changed = [dataclasses.replace(opt, depol=opt.depol + .01), dataclasses.replace(opt, radius=opt.radius + 1.),
               dataclasses.replace(opt, sca=opt.sca * 1.01), dataclasses.replace(opt, z=opt.z * 1.001),
               dataclasses.replace(opt, mu=opt.mu * .999), dataclasses.replace(opt, p11=opt.p11 * 1.001),
               dataclasses.replace(opt, cdf=opt.cdf * .999)]
    keys = {build.key(variant, 'first') for variant in changed}
    assert base not in keys and len(keys) == len(changed)
    assert len({build.key(opt, kind) for kind in build.PASSES}) == len(build.PASSES)
    assert build.key(opt, 'first', nodes=8) != base


def test_cache_key_separates_atmospheres_whose_shadow_moved():
    """Fields baked by 0.3.1 stay valid from level zero up. Below it their solar shadow was wrong."""
    simple = optics.Optics(z=np.array([0., 1., 4.]), ext=np.array([.5, .25]), sca=np.array([[.25, .125, 0.], [.125, 0., 0.]]),
                           mu=np.array([-1., 0., 1.]), p11=np.ones((2, 3)), cdf=np.tile([0., .5, 1.], (2, 1)),
                           albedo=.25, depol=.03125, radius=6371., wavelength_nm=550.)
    assert build.key(simple, 'guided-5pass') == '1731eb2221cfc3e7ac8768b47f52789162b1143588d29accf4514eec12c9cd61'
    lowered = dataclasses.replace(simple, z=np.array([-1., 1., 4.]))
    assert build.key(lowered, 'guided-5pass') != 'ca511144c6960ba820260a5e6c46eab3b187a3b395205c63f6c9f63af2995acb'


def test_cache_key_changes_with_the_guide_grid(opt, monkeypatch):
    base = build.key(opt, 'first')
    monkeypatch.setattr(guide_module, 'N_AZ', guide_module.N_AZ + 1)
    assert build.key(opt, 'first') != base
    monkeypatch.undo()
    monkeypatch.setattr(guide_module, 'CHI_NODES', guide_module.CHI_NODES[:-1])
    assert build.key(opt, 'first') != base


def test_archived_guide_names_and_version_are_unchanged():
    """The pass counts, hash tokens and version number are written into archived guide fingerprints."""
    assert build.PASSES == {'guided-1pass': 1, 'guided-3pass': 3, 'guided-5pass': 5, 'guided-10pass': 10}
    assert build._HASH_TOKENS == {'guided-1pass': 'first', 'guided-3pass': 'p3', 'guided-5pass': 'self',
                                  'guided-10pass': 'p10'}
    assert build.VERSION == 1


@pytest.mark.parametrize('kind', ['guided-1pass', 'guided-5pass', 'guided-10pass'])
def test_each_guide_kind_projects_as_often_as_it_is_named(opt, tmp_path, monkeypatch, small_guide_grid, kind):
    monkeypatch.setenv('SPHERICAL_MC_CACHE', str(tmp_path))
    calls = []
    project = Guide.project
    monkeypatch.setattr(Guide, 'project', lambda self: calls.append(1) or project(self))
    build.build(opt, kind, nodes=4, cache=False)
    assert len(calls) == build.PASSES[kind]


def test_cached_field_with_non_finite_moments_is_rejected(opt, tmp_path, monkeypatch, small_guide_grid):
    monkeypatch.setenv('SPHERICAL_MC_CACHE', str(tmp_path))
    field = build.build(opt, 'guided-1pass', nodes=4)
    path = build.cache_dir() / f"{build.key(opt, 'guided-1pass', 4)}.npz"
    moments = field.C.copy()
    moments[0, 0, 0] = np.nan
    np.savez(path, L=field.L, C=moments)
    with pytest.raises(ValueError, match='E_GUIDE_FIELD'):
        build.build(opt, 'guided-1pass', nodes=4)
    np.savez(path, L=field.L, C=field.C[:, :-1])
    with pytest.raises(ValueError, match='E_GUIDE_GRID'):
        build.build(opt, 'guided-1pass', nodes=4)


def test_isotropic_field_gives_an_isotropic_source(opt):
    """A uniform radiance L0 projects to the moment L0 sqrt(4 pi) and every source direction sees L0."""
    guide = Guide(opt)
    guide.L[:] = 2.5
    guide.C = guide.project()
    np.testing.assert_allclose(guide.C[..., 0], 2.5 * np.sqrt(4 * np.pi), rtol=1e-12)
    assert np.abs(guide.C[..., 1:3]).max() < 1e-12
    position = (opt.radius + 10.) * np.array([np.sin(1.5), 0., np.cos(1.5)])
    for direction in ([0., 0., 1.], [1., 0., 0.], [.3, .4, np.sqrt(.75)]):
        source, mean = guide.source(position[None], np.array(direction)[None], np.array([0., 0., 1.]))
        assert source[0] == pytest.approx(2.5, rel=.02) and mean[0] == pytest.approx(2.5, rel=1e-12)


def test_degree_two_field_enters_the_source_with_the_rayleigh_factor(opt):
    """A zonal second-degree field L0 (1 + e P2) is scattered by the Rayleigh phase function into L0 (1 + e P2/10)."""
    guide = Guide(opt)

    def zonal(s):
        return .5 * (3 * s * s - 1)

    guide.L[:] = (2.5 * (1 + .8 * zonal(guide.sin_c)))[None, None, :, None]
    guide.C = guide.project()
    sun = np.array([0., 0., 1.])
    position = (opt.radius + 10.) * np.array([np.sin(1.5), 0., np.cos(1.5)])
    up = position / np.linalg.norm(position)
    toward_sun = sun - (up @ sun) * up
    toward_sun /= np.linalg.norm(toward_sun)
    for elevation in (0., 30., 60., 90.):
        s = np.sin(np.deg2rad(elevation))
        direction = s * up + np.cos(np.deg2rad(elevation)) * toward_sun
        want = 2.5 * (1 + .1 * .8 * zonal(s))
        assert guide.source(position[None], direction[None], sun)[0][0] == pytest.approx(want, abs=.1)


@pytest.fixture
def thin_optics(tmp_path):
    path = tmp_path / 'sca.dat'
    path.write_text('0 0.001\n3 0.0005\n6 0\n')
    return optics.rayleigh(path), optics.rayleigh(path, albedo=.4)


@pytest.fixture
def overhead_grid(monkeypatch):
    monkeypatch.setattr(guide_module, 'EL_EDGES', np.array([-90., -30., 0., 5., 30., 90.]))
    monkeypatch.setattr(guide_module, 'N_AZ', 2)
    monkeypatch.setattr(guide_module, 'H_NODES', np.array([0., 3., 6.]))
    monkeypatch.setattr(guide_module, 'CHI_NODES', np.deg2rad([0., 10., 20.]))


def test_first_bake_is_single_scattering_with_the_sun_overhead(thin_optics, overhead_grid):
    """At chi = 0 the beam crosses the thin column unchanged: L = p(mu) tau_above / (4 pi sin el) with mu = sin el."""
    guide = Guide(thin_optics[0]).bake(nodes=8)
    for ih, tau_above in ((0, .0015), (1, .0005)):
        for ie in (3, 4):  # elevation cells 5-30 and 30-90 degrees
            elevation = np.deg2rad(.5 * (guide_module.EL_EDGES[ie] + guide_module.EL_EDGES[ie + 1]))
            want = phase.rayleigh_p11(np.sin(elevation), .03) / (4 * np.pi) * tau_above / np.sin(elevation)
            np.testing.assert_allclose(guide.L[ih, 0, ie], want, rtol=.02)


def test_moment_source_adds_the_isotropic_source_to_the_bake(thin_optics, overhead_grid):
    """An isotropic source J adds J tau / sin el to every upward cell, and the albedo share J to a downward cell."""
    for atmosphere, albedo in zip(thin_optics, (0., .4)):
        guide = Guide(atmosphere).bake(nodes=8)
        plain = guide.L.copy()
        guide.C[..., 0] = 3. * np.sqrt(4 * np.pi)
        guide.bake(nodes=8)
        np.testing.assert_allclose((guide.L - plain)[0, 0, 4], 3. * .0015 / np.sin(np.deg2rad(60.)), rtol=.02)
        assert (guide.L - plain)[0, 0, 0].mean() == pytest.approx(albedo * 3., rel=.02, abs=1e-8)


def test_guide_orders_switches_the_guide_off_after_the_given_number_of_scatterings(opt, small_guide_grid, monkeypatch):
    sun, x0, d0 = line_of_sight(opt, 96)
    seen = []
    masses = estimator.event_masses

    def spy_masses(*args, off=None, **kwargs):
        seen.append(None if off is None else off.copy())
        return masses(*args, off=off, **kwargs)

    monkeypatch.setattr(estimator, 'event_masses', spy_masses)
    cfg = estimator.Config(opt, sun, x0, d0, guide=wrong_guide(opt, 3), ref=1e-5, floor=1e-8, guide_orders=2)
    paths = estimator.start(cfg, 6)
    paths.na[:] = [0, 1, 2, 3, 4, 5]
    estimator.advance(cfg, paths, np.random.default_rng(1), np.zeros((6, len(estimator.ORDERS))),
                      {'events': 0, 'segments': 0})
    np.testing.assert_array_equal(seen[0], [False, False, True, True, True, True])
    unguided = estimator.Config(opt, sun, x0, d0, guide=wrong_guide(opt, 3), ref=1e-5, floor=1e-8)
    estimator.advance(unguided, estimator.start(unguided, 6), np.random.default_rng(1),
                      np.zeros((6, len(estimator.ORDERS))), {'events': 0, 'segments': 0})
    assert seen[1] is None


def test_paths_past_guide_orders_use_the_analogue_laws_exactly(opt, small_guide_grid):
    """Past the limit the event probabilities are the analogue ones and the direction density is the phase density."""
    sun, x0, d0 = line_of_sight(opt, 96)
    guided = estimator.Config(opt, sun, x0, d0, guide=wrong_guide(opt, 3), ref=1e-5, floor=1e-8)
    plain = estimator.Config(opt, sun, x0, d0, ref=.25)
    m = 40
    p, d = np.broadcast_to(x0, (m, 3)).astype(float), np.broadcast_to(d0, (m, 3)).astype(float)
    guided.shells = plain.shells = Shells(opt.z, opt.radius)
    traced = guided.shells.trace(p, d)
    cum_e, c_e = traced.cumulative(opt.ext)
    cum_s, c_s = traced.cumulative(opt.sca_total)
    edges = guide_module.strata(traced, cum_s, c_s, guided.nodes)
    tau_edges, _ = traced.partial(cum_e, c_e, edges)
    t = .5 * (edges[:, 1:] + edges[:, :-1])
    tau, k = traced.partial(cum_e, c_e, t)
    off = np.ones(m, bool)
    _, scatter_off, ground_off = estimator.event_masses(guided, traced, edges, tau_edges, t, k, tau, p, d, off=off)
    _, scatter_plain, ground_plain = estimator.event_masses(plain, traced, edges, tau_edges, t, k, tau, p, d)
    np.testing.assert_array_equal(scatter_off, scatter_plain)
    np.testing.assert_array_equal(ground_off, ground_plain)
    frac = np.broadcast_to([1., 0., 0.], (m, 3)).astype(float)
    new, density = estimator.direction(guided, p, d, frac, np.random.default_rng(2), off=off)
    np.testing.assert_allclose(density, phase.sampling_pdf(opt, frac, np.einsum('ij,ij->i', new, d)), rtol=1e-14)
