from dataclasses import replace

import numpy as np
import pytest
from gmc import estimator
from gmc.guide import Guide
from gmc.scene import line_of_sight


def stats(cfg, m, seed, batch=4000):
    rng = np.random.default_rng(seed)
    s = np.concatenate([estimator.run(cfg, batch, rng)[0] for _ in range(m // batch)])
    return s.mean(0), s.std(0, ddof=1) / np.sqrt(len(s))


def wrong_guide(opt, seed):
    """A positive field unrelated to the physics: only efficiency may suffer."""
    rng = np.random.default_rng(seed)
    g = Guide(opt)
    g.L = np.exp(rng.normal(0, 2.0, g.L.shape)) * 1e-5
    g.C = np.zeros_like(g.C)
    g.C[..., 0] = np.exp(rng.normal(0, 2.0, g.C.shape[:2])) * 1e-5
    return g


def test_direction_density_is_the_one_used(opt, small_guide_grid):
    """Integrating three known angular moments detects a mismatch between samples and reported density."""
    sun, x0, d0 = line_of_sight(opt, 100)
    g = wrong_guide(opt, 1)
    cfg = estimator.Config(opt=opt, sun=sun, x0=x0, d0=d0, guide=g, alpha_d=0.3)
    m = 80000
    x = np.broadcast_to(np.array([300.0, 0.0, opt.radius + 30.0]), (m, 3))
    d_old = np.broadcast_to(d0, (m, 3))
    frac = np.broadcast_to(np.array([0.7, 0.2, 0.1]), (m, 3))
    rng = np.random.default_rng(3)
    out, q = [], []
    chunk = 2000
    for a in range(0, m, chunk):
        dn, qq = estimator.direction(cfg, x[a:a + chunk], d_old[a:a + chunk], frac[a:a + chunk], rng)
        out.append(dn)
        q.append(qq)
    dn, q = np.concatenate(out), np.concatenate(q)
    for f, want in ((np.ones(m), 4 * np.pi), (1 + dn[:, 2], 4 * np.pi), (dn[:, 0] ** 2, 4 * np.pi / 3)):
        est = f / q
        assert abs(est.mean() - want) < 4 * est.std() / np.sqrt(m)


def test_modes_and_wrong_guides_agree(opt, small_guide_grid):
    """Compare both wrong fields and point scoring in the twilight view shipped with the example."""
    sun, x0, d0 = line_of_sight(opt, 93)
    base = {'opt': opt, 'sun': sun, 'x0': x0, 'd0': d0}
    seg, seg_se = stats(estimator.Config(mode='segment', ref=0.25, **base), 24000, 11)
    res = [(seg, seg_se)]
    for seed, alpha in ((5, 0.3), (6, 0.6)):
        g = wrong_guide(opt, seed)
        res.append(stats(estimator.Config(guide=g, ref=1e-5, floor=1e-8, alpha_s=alpha, alpha_d=alpha, **base), 24000, 12 + seed))
    res.append(stats(estimator.Config(mode='point', ref=0.25, **base), 64000, 13))
    assert np.all(seg[:4] > 0) and np.all(seg_se[:4] > 0)  # zero scores would agree with each other
    for mean, se in res[1:]:
        assert np.all(mean[:4] > 0)
        z = (mean - seg) / np.sqrt(se ** 2 + seg_se ** 2 + 1e-300)
        assert np.all(np.abs(z[[0, 1, 2, 3]]) < 4), (mean, seg, z)
    # the order columns add up to the total
    assert np.allclose(seg[1:].sum(), seg[0], rtol=1e-12)


def test_event_cap_is_an_error(opt):
    """A capped live path must not silently lose its remaining scores."""
    sun, x0, d0 = line_of_sight(opt, 96)
    cfg = estimator.Config(opt=opt, sun=sun, x0=x0, d0=d0, ref=0.25, max_events=2)
    with pytest.raises(RuntimeError, match='max_events=2'):
        estimator.run(cfg, 2000, np.random.default_rng(1))


def second_segment_expectation(opt, p, d, n=400000):
    """Brute-force stepping along the ray from p: scattered weight below and above 20 km, and the ground term."""
    b, rr = p @ d, p @ p
    r0, r1 = opt.radius + opt.z[0], opt.radius + opt.z[-1]
    ground = b < 0 and b * b - (rr - r0 * r0) > 0
    length = -b - np.sqrt(b * b - (rr - r0 * r0)) if ground else -b + np.sqrt(b * b - (rr - r1 * r1))
    s = (np.arange(n) + 0.5) / n * length
    h = np.linalg.norm(p[None, :] + s[:, None] * d[None, :], axis=1) - opt.radius
    j = np.clip(np.searchsorted(opt.z, h, side='right') - 1, 0, len(opt.z) - 2)
    ds = length / n
    tau = np.cumsum(opt.ext[j]) * ds - 0.5 * opt.ext[j] * ds
    w = np.exp(-tau) * opt.sca_total[j] * ds
    t_end = np.exp(-opt.ext[j].sum() * ds)
    return np.array([w[h < 20].sum(), w[h >= 20].sum(), t_end * opt.albedo if ground else 0.0])


def test_weight_after_an_event_on_a_second_segment(opt, small_guide_grid):
    """Lit by an isotropic unpolarised field of unit intensity after the next event, the survivors' weights must sum to
    the scattered and reflected fractions of the segment. Checked where the 96 degree mean test is blind: a segment that
    starts high on the 108 degree line of sight and either rises again or meets the ground, with roulette active."""
    sun, x0, d0 = line_of_sight(opt, 108)
    p = x0 + 85.0 * d0
    up = p / np.linalg.norm(p)
    ex = sun - (sun @ up) * up
    ex /= np.linalg.norm(ex)
    m = 24000
    for el, hits_ground in ((-4.0, False), (-9.0, True)):
        d = np.sin(np.deg2rad(el)) * up + np.cos(np.deg2rad(el)) * ex
        want = second_segment_expectation(opt, p, d)
        assert (want[2] > 0) == hits_ground
        arms = (estimator.Config(opt=opt, sun=sun, x0=p, d0=d, ref=1.7),
                estimator.Config(opt=opt, sun=sun, x0=p, d0=d, guide=wrong_guide(opt, 5), ref=1e-5, floor=1e-8))
        for cfg in arms:
            paths = estimator.start(cfg, m)
            paths.na[:] = 1
            out = estimator.advance(cfg, paths, np.random.default_rng(2361), np.zeros((m, len(estimator.ORDERS))),
                                    {'events': 0, 'segments': 0})
            assert 0 < len(out.idx) < m  # roulette removed some paths; the survivors carry their weight
            h = np.linalg.norm(out.x, axis=1) - opt.radius
            on_ground = out.ng == 1
            assert np.all(np.abs(h[on_ground]) < 1e-9)  # reflected paths continue from the surface itself
            assert on_ground.any() == hits_ground
            for k, sel in enumerate((~on_ground & (h < 20), ~on_ground & (h >= 20), on_ground)):
                w = np.zeros(m)
                w[out.idx[sel]] = out.a[sel, 0]
                se = w.std(ddof=1) / np.sqrt(m)
                assert abs(w.mean() - want[k]) <= 4 * se, (el, cfg.guide is not None, k, w.mean(), want[k], se)


def test_invalid_sampling_laws_are_rejected(opt):
    """Reject settings that remove proposal support or silently disable direct scores."""
    from historical import estimator as historical
    sun, x, d = line_of_sight(opt, 93)
    guide = Guide(opt)
    for module in (estimator, historical):
        for settings, reason in [({'alpha_s': 1e-18}, 'E_MIXTURE'), ({'alpha_s': 0}, 'E_MIXTURE'), ({'alpha_d': 1.5}, 'E_MIXTURE'),
                                 ({'r_min': 0}, 'E_ROULETTE'), ({'ref': float('nan')}, 'E_ROULETTE'),
                                 ({'nodes': 3}, 'E_STRATA'), ({'mode': 'invalid'}, 'E_SCORE_MODE')]:
            with pytest.raises(ValueError, match=reason):
                module.Config(opt, sun, x, d, guide=guide, **settings)
        cfg = module.Config(opt, sun, x, d)
        cfg.mode = 'segmnt'
        with pytest.raises(ValueError, match='E_SCORE_MODE'):
            module.run(cfg, 1, np.random.default_rng(7))


def test_no_scattering_has_zero_atmospheric_score(opt):
    """Vacuum and absorbing layers give zero scattered radiance without undefined weights."""

    from gmc.sampling import roulette_reference
    sun, x, d = line_of_sight(opt, 93)
    for extinction in (np.zeros_like(opt.ext), opt.ext):
        atmosphere = replace(opt, ext=extinction, sca=np.zeros_like(opt.sca))
        for guide in (None, Guide(atmosphere)):
            ref = roulette_reference(guide, x, d, sun)
            cfg = estimator.Config(atmosphere, sun, x, d, guide=guide, ref=ref)
            with np.errstate(invalid='raise', divide='raise'):
                scores, _ = estimator.run(cfg, 32, np.random.default_rng(1))
            assert not scores.any()


def test_collision_depth_preserves_thin_and_opaque_intervals():
    """Rounded transmissions must preserve positive collision mass and interior optical depths."""
    from gmc.sampling import collision_depth, collision_masses
    # For the thin interval, transmission rounds to one at both ends.
    lower = np.array([0., 710.])
    upper = lower + [1e-18, 1.]
    mass, _ = collision_masses(np.column_stack((lower, upper)))
    assert mass[0, 0] == pytest.approx(1e-18, rel=1e-14, abs=0)
    depth = collision_depth(lower, upper, mass[:, 0], np.full(2, 0.5))
    expected = [5e-19, 710. - np.log((1 + np.exp(-1.)) * 0.5)]
    np.testing.assert_allclose(depth, expected, rtol=1e-14, atol=0)


def test_integer_zenith_matches_float_paths(opt):
    """Integer zenith input must preserve every scattered direction and path score."""
    from historical import estimator as historical
    sun, x, _ = line_of_sight(opt, 93)
    zenith = np.array([0, 0, 1])
    for module in (estimator, historical):
        scores = []
        for direction in (zenith, zenith.astype(float)):
            cfg = module.Config(opt, sun, x, direction, ref=0.25)
            scores.append(module.run(cfg, 256, np.random.default_rng(7))[0])
        np.testing.assert_array_equal(*scores)


def test_run_does_not_tie_settings_to_the_first_optics(opt):
    """Settings reused with other levels must give the result of fresh settings."""
    view = line_of_sight(opt, 60)
    cfg = estimator.Config(opt, *view, ref=0.25)
    estimator.run(cfg, 8, np.random.default_rng(5))
    taller = replace(opt, z=2 * opt.z)
    reused, _ = estimator.run(replace(cfg, opt=taller), 64, np.random.default_rng(5))
    fresh, _ = estimator.run(estimator.Config(taller, *view, ref=0.25), 64, np.random.default_rng(5))
    np.testing.assert_array_equal(reused, fresh)
    assert cfg.shells is None


@pytest.mark.parametrize('shift', [0.5, -0.5])
@pytest.mark.parametrize('mode', ['segment', 'point'])
def test_height_datum_does_not_matter(opt, shift, mode):
    """Moving the height origin while every shell keeps its radius must not change a score."""
    moved = replace(opt, z=opt.z + shift, radius=opt.radius - shift)
    scores = [estimator.run(estimator.Config(o, *line_of_sight(o, 93, z_obs=z_obs), ref=0.25, mode=mode), 2000,
                            np.random.default_rng(3))[0] for o, z_obs in ((opt, 0.1), (moved, 0.1 + shift))]
    np.testing.assert_allclose(*scores, rtol=1e-6)


def historical_stats(config, m, seed, batch=4000):
    from historical import estimator as historical
    rng = np.random.default_rng(seed)
    runs = [historical.run(config, batch, rng)[0] for _ in range(m // batch)]
    s = np.concatenate(runs)
    return s.mean(0), s.std(0, ddof=1) / np.sqrt(len(s))


@pytest.mark.parametrize('mode', ['segment', 'point'])
def test_historical_runner_agrees_with_the_current_unguided_estimator(opt, small_guide_grid, mode):
    """The archived deep-angle runs used historical/; its unguided and wrongly guided means must match gmc."""
    from historical import estimator as historical
    from historical.guide import Guide as HistoricalGuide
    sun, x0, d0 = line_of_sight(opt, 93)
    base = {'opt': opt, 'sun': sun, 'x0': x0, 'd0': d0, 'mode': mode}
    m = 64000 if mode == 'point' else 24000  # point scores are noisier
    current, current_se = stats(estimator.Config(ref=0.25, **base), m, 21)
    candidates = [historical_stats(historical.Config(ref=0.25, **base), m, 22)]
    rng = np.random.default_rng(4)
    guide = HistoricalGuide(opt)
    guide.L = np.exp(rng.normal(0, 2.0, guide.L.shape)) * 1e-5
    guide.C = np.zeros_like(guide.C)
    guide.C[..., 0] = np.exp(rng.normal(0, 2.0, guide.C.shape[:2])) * 1e-5
    candidates.append(historical_stats(historical.Config(guide=guide, ref=1e-5, floor=1e-8, **base), m, 23))
    assert np.all(current[:4] > 0)
    for mean, se in candidates:
        assert np.all(mean[:4] > 0)
        z = (mean - current) / np.sqrt(se ** 2 + current_se ** 2 + 1e-300)
        assert np.all(np.abs(z[:4]) < 4), (mean, current, z)


def test_historical_runner_reports_capped_paths(opt):
    from historical import estimator as historical
    sun, x0, d0 = line_of_sight(opt, 96)
    capped = historical.run(historical.Config(opt, sun, x0, d0, ref=0.25, max_events=2), 2000, np.random.default_rng(1))[1]
    assert capped['capped'] > 0
    assert historical.run(historical.Config(opt, sun, x0, d0, ref=0.25), 2000, np.random.default_rng(1))[1]['capped'] == 0


def test_sampling_laws_accept_their_limits_and_refuse_beyond_them(opt):
    """alpha = 1 (analogue law only) and r_min = 1 are allowed; no roulette above 1, no zero scale, no infinite floor."""
    sun, x, d = line_of_sight(opt, 93)
    guide = Guide(opt)
    estimator.Config(opt, sun, x, d, guide=guide, alpha_s=1., alpha_d=1.)
    estimator.Config(opt, sun, x, d, r_min=1., nodes=2)
    for settings in ({'r_min': 2.}, {'ref': 0.}, {'ref': float('inf')}, {'floor': float('inf')}, {'floor': float('nan')},
                     {'nodes': 0}, {'nodes': -2}):
        with pytest.raises(ValueError, match='E_ROULETTE|E_STRATA'):
            estimator.Config(opt, sun, x, d, **settings)


def test_thin_interval_collision_mass_keeps_second_order_accuracy():
    """Below the cancellation limit the mass is T0 (1 - exp(-w)), not the first-order T0 w."""
    from gmc.sampling import collision_masses
    mass, _ = collision_masses(np.array([[0., 1e-9]]))
    assert mass[0, 0] == pytest.approx(-np.expm1(-1e-9), rel=1e-14, abs=0)
