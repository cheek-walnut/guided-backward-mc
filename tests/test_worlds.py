"""Saddle and Ridge worlds: ray geometry, the NumPy estimator on them and the single-scattering reference."""
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gmc import estimator, phase
from gmc.guide import strata, sun_transmittance
from gmc.guide_patch import PatchGuide
from gmc.ridge_ref import AxisSun, World, layer_lengths, single_scatter
from gmc.scene import patch_line_of_sight
from gmc.surface import Ridge, Saddle

R, S, L = 6371., 1200., 4800.
LEVELS = np.array([0., 0.5, 4., 20., 80.])


def positive_table(opt, world, sun, seed):
    """A positive guide field unrelated to the physics."""
    rng = np.random.default_rng(seed)
    g = PatchGuide(opt, world, sun, *2*(np.linspace(-world.L, world.L, 5),))
    g.L = np.exp(rng.normal(0, 2., g.L.shape))*1e-5
    g.C[..., 0] = np.exp(rng.normal(0, 2., g.C.shape[:3]))*1e-5
    return g


@pytest.mark.parametrize('patch', [Saddle, Ridge])
def test_tangent_launch_enters_ground(patch):
    geom = patch([0., 80.])
    p, d = np.zeros((1, 3)), np.array([1., 0., 0.])
    ray = geom.trace(p, d)
    assert ray.ground.item() and ray.length.item() == 0.
    assert ray.column([1.]).item() == 0. and not geom.lit(p, d).item()
    assert geom.lit(p, np.array([0., 1., 0.])).item()
    for x, y, dx, dy in ((237., 31., 1., 0.1), (27., 155., 0.5, 1.)):
        p = np.array([[x, y, (x*x - y*y)/geom.a2]])
        d = np.array([dx, dy, (2*x*dx - 2*y*dy)/geom.a2])
        d /= np.linalg.norm(d)
        ray = geom.trace(p, d)
        assert ray.ground.item() == (dx > dy)
        if dx > dy:
            assert ray.length.item() == 0.
        assert geom.lit(p, d).item() == (dx < dy)


@pytest.mark.parametrize('patch', [Saddle, Ridge])
def test_buried_patch_entry(patch, opt):
    extra = dict(seam=1., Rc=1.) if patch is Ridge else {}
    geom = patch([0., 1.], a=1., b=1., L=2., **extra)
    d = np.array([0., 1., 0.])
    # One side entry is inside the bounding box, the other is below it.
    p = np.array([[1., -3., -3.25], [1., -3., -10.]])
    ray = geom.trace(p, d)
    assert not geom.lit(p, d).any()
    np.testing.assert_array_equal(ray.length, [1., 1.])
    np.testing.assert_array_equal(ray.column([1.]), [0., 0.])
    # Only the terrain surface reflects. A buried side entry terminates even
    # with unit albedo, and immediately blocks a direct beam from outside.
    np.testing.assert_array_equal(sun_transmittance(geom, [1.], p, d, np.ones(2, bool)), [0., 0.])
    one_layer = replace(opt, z=geom.z, sca=opt.sca[:1], ext=opt.ext[:1], albedo=1.)
    cfg = estimator.Config(one_layer, np.array([0., 0., 1.]), p[0], d, geometry=geom, max_events=3, ref=0.25)
    scores, stats = estimator.run(cfg, 1, np.random.default_rng(1))
    assert not scores.any() and stats['events'] == 1


def test_saddle_crossings():
    levels = np.array([0, 0.5, 4, 20, 80])
    coef = np.array([2., 0.3, 0.7, 1.])
    geom = Saddle(levels)
    for x, y in ((0, 0), (700, 350), (100, -990)):
        base = (x*x - y*y) / 12742
        for start, dz in ((0., 1.), (80., -1.)):
            ray = geom.trace([[x, y, base + start]], [0, 0, dz])
            np.testing.assert_allclose(ray.column(coef), coef @ np.diff(levels), rtol=1e-10)
            np.testing.assert_allclose(ray.brk[0], np.sort(abs(start - levels)), atol=1e-9, rtol=0)
            assert ray.ground[0] == (dz < 0)
    for axis, start, heights in (([0, 1, 0], 0., levels), ([1, 0, 0], 20., levels[:4][::-1])):
        ray = geom.trace([[0, 0, start]], axis)
        np.testing.assert_allclose(ray.brk[0], np.sqrt(12742 * abs(heights - start)), atol=1e-9, rtol=0)

    rng = np.random.default_rng(317)
    xy = rng.uniform(-1150, 1150, (256, 2))
    base = (xy[:, 0]**2 - xy[:, 1]**2) / 12742
    h = rng.uniform(0, 80, len(xy))
    h[::3] = 0
    xy[1::3], base[1::3], h[1::3] = 0., 0., 0.1
    p = np.column_stack((xy, base + h))
    d = rng.normal(size=p.shape)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ray = geom.trace(p, d)
    column = ray.column(coef)
    for i in range(len(p)):
        t = ray.length[i] * (np.arange(20000) + 0.5) / 20000
        x, y, z = (p[i] + t[:, None] * d[i]).T
        height = z - (x*x - y*y) / 12742
        expected = np.maximum(0, np.searchsorted(levels, height, side='right') - 1)
        away = np.min(np.abs(height[:, None] - levels), axis=1) > 1e-6
        k = np.searchsorted(ray.brk[i, 1:-1], t, side='right')
        np.testing.assert_array_equal(ray.layer[i, k[away]], expected[away])
        np.testing.assert_allclose(column[i], ray.length[i] * np.append(coef, 0.)[expected].mean(), rtol=1e-3)


def test_reentry_and_vacuum(opt):
    # Horizontal ray at z=96 intersects the roof at x=+-sqrt(16 R2), then ground at +sqrt(96 R2).
    geom = Saddle(opt.z)
    x0, z = -600., 96.
    p, d = np.array([[x0, 0, z]]), np.array([[1., 0, 0]])
    ray = geom.trace(p, d)
    lo, hi = np.array([-1, 1]) * np.sqrt(16 * 12742) - x0
    np.testing.assert_allclose(ray.length, np.sqrt(96 * 12742) - x0, atol=1e-9, rtol=0)
    assert ray.ground.all()
    vac = (ray.layer[0] == geom.n) & (ray.len[0] > 0)
    np.testing.assert_allclose(ray.brk[0, :-1][vac], lo, atol=1e-9, rtol=0)
    np.testing.assert_allclose(ray.brk[0, 1:][vac], hi, atol=1e-9, rtol=0)
    cum, c = ray.cumulative(opt.ext)
    flat, _ = ray.partial(cum, c, np.array([[lo, (lo + hi)/2, hi]]))
    np.testing.assert_array_equal(flat, np.full_like(flat, flat[0, 0]))
    t, k = ray.invert(cum, c, flat)
    np.testing.assert_allclose(t, lo, atol=1e-9, rtol=0)
    assert (c[0, k] > 0).all()
    top = geom.trace([[300, 0, 300**2 / 12742]], [0, 0, 1])
    np.testing.assert_allclose(top.length, 80.)

    guide = positive_table(opt, geom, np.array([0., 1., 0.]), 3)
    guide.check_sun = lambda sun: None  # the overhead sun makes the solar columns simple; tables start at 90 degrees
    guide.C[..., 0] = 1.
    sun = np.array([0., 0., 1.])
    cfg = estimator.Config(opt, sun, p[0], d[0], geometry=geom, guide=guide)
    cs, sc = ray.cumulative(opt.sca_total)
    edges = strata(ray, cs, sc, cfg.nodes)
    tau_edges, _ = ray.partial(cum, c, edges)
    rng_seed = 913
    t = edges[:, :-1] + np.random.default_rng(rng_seed).random((1, cfg.nodes)) * np.diff(edges)
    tau, k = ray.partial(cum, c, t)
    pos = p[:, None] + t[..., None] * d[:, None]
    h = z - pos[0, :, 0]**2 / 12742
    layer = np.searchsorted(opt.z, h, side='right') - 1
    air = layer < geom.n
    assert air.any() and (~air).any()
    cfg.alpha_s = 0.3
    analog, ps, pg = estimator.event_masses(cfg, ray, edges, tau_edges, t, k, tau, p, d)
    pg_analog = np.exp(-cum[0, -1])
    guide_mass_vac = ps[0, ~air] - cfg.alpha_s * analog[0, ~air] / (analog.sum() + pg_analog)
    np.testing.assert_allclose(guide_mass_vac, 0., atol=1e-15)
    # Independent vertical sun column at each air node; a1 counts only volume scores.
    j = layer[air]
    above = np.cumsum((np.diff(opt.z) * opt.ext)[::-1])[::-1]
    solar = above[j] - (h[air] - opt.z[j]) * opt.ext[j]
    frac = opt.sca[j] / opt.sca_total[j, None]
    want = (np.diff(edges)[0, air] * opt.sca_total[j] * np.exp(-tau[0, air] - solar)
            * phase.p11(opt, frac, np.zeros(len(j))) / phase.FOUR_PI).sum()
    score = np.zeros((1, 6))
    estimator.advance(cfg, estimator.start(cfg, 1), np.random.default_rng(rng_seed), score, dict(events=0, segments=0))
    np.testing.assert_allclose(score[0, 1], want, rtol=1e-12, atol=0)


def test_ground_launch_and_degeneracies():
    geom = Saddle([0., 0.5, 80.])
    rng = np.random.default_rng(521)
    xy = rng.uniform(-1000, 1000, (10000, 2))
    p = np.column_stack((xy, (xy[:, 0]**2 - xy[:, 1]**2)/12742))
    normal = geom.up(p)
    d = phase.rotate_about(normal, np.cos(np.deg2rad(rng.uniform(0, 89.9, len(p)))), rng.uniform(0, 2*np.pi, len(p)))
    ray = geom.trace(p, d)
    # Factoring the zero root yields the sole possible second crossing.
    curvature = (d[:, 0]**2 - d[:, 1]**2)/12742
    t = (d[:, 2] - 2*(xy[:, 0]*d[:, 0] - xy[:, 1]*d[:, 1])/12742) / curvature
    hits = (t > 0) & (abs(xy + t[:, None]*d[:, :2]) <= 1200).all(axis=1)
    assert hits.any() and (~hits).any()
    np.testing.assert_array_equal(ray.ground, hits)
    np.testing.assert_allclose(ray.length[hits], t[hits], rtol=1e-12)
    assert (ray.length > 1e-6).all()
    d = np.array([1., 0., -0.1]) / np.sqrt(1.01)
    for h in (0, -5e-10):
        down = geom.trace([[0, 0, h]], d)
        assert down.ground[0] and down.length[0] == 0
    diagonal = np.array([1., 1., 0.]) / np.sqrt(2)
    level = geom.trace([[0, 0, 0.5]], diagonal)
    np.testing.assert_allclose(level.length, 1200*np.sqrt(2), atol=1e-9, rtol=0)
    np.testing.assert_array_equal(level.layer[level.len > 0], [1])
    for offset in (0., 1e-8, -1e-8):
        tangent = geom.trace([[0., -100., offset]], [0., 1., 0.])
        assert tangent.ground[0] == (offset < 0)
    corner = geom.trace([[0, 0, 1.]], np.array([1200, 1200, -1]) / np.sqrt(2*1200**2 + 1))
    assert corner.ground[0]
    np.testing.assert_allclose(corner.length, np.sqrt(2*1200**2 + 1), atol=1e-9, rtol=0)
    # A chunk boundary can separate a long ray from a zero-length ray.
    geom.trace_chunk = 1
    chunked = geom.trace([[0, 0, 0], [0, 0, 0]], [[0, 0, -1], [0, 0, 1]])
    np.testing.assert_allclose(chunked.column([1, 2]), [0., 159.5])


def floor_z(x, y):
    return (x*x - y*y - 2 * np.maximum(abs(x) - S, 0.)**2) / (2 * R)


def test_ridge_seams():
    g = Ridge(LEVELS, a=100., b=80., Rc=400.)
    for s in (-S, S):
        y = 70.
        x = s + np.arange(-2., 3.)
        p = np.stack((x, np.full_like(x, y), np.zeros_like(x)), axis=-1)
        f, normals = -g.height(p), g.up(p)
        np.testing.assert_array_equal(normals, g.ground_normal(p))
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1., rtol=0, atol=1e-15)
        fx, fy = (-normals[:, :2] / normals[:, 2:]).T
        np.testing.assert_allclose(fy, -2*y/g.b2, rtol=0, atol=1e-12)
        # Extrapolate the height and slope on each open piece back to the seam.
        for i, j in ((0, 1), (4, 3)):
            curvature = (fx[j] - fx[i]) / (x[j] - x[i])
            expected = -1/g.Rc if abs(x[j]) > S else 2/g.a2
            np.testing.assert_allclose(curvature, expected, rtol=0, atol=1e-12)
            slope = fx[j] + (s - x[j]) * curvature
            value = f[j] + (s - x[j]) * (slope + fx[j]) / 2
            np.testing.assert_allclose([slope, fx[2]], 2*s/g.a2, rtol=0, atol=1e-12)
            np.testing.assert_allclose([value, f[2]], s*s/g.a2 - y*y/g.b2, rtol=0, atol=1e-12)
    for kwargs in (dict(seam=-1), dict(Rc=0), dict(a=np.nan), dict(L=np.inf), dict(b=1e-200)):
        with pytest.raises(ValueError, match='^E_RIDGE_PARAM:'):
            Ridge(LEVELS, **kwargs)
    with pytest.raises(ValueError, match='^E_RIDGE_PARAM:'):
        Ridge([0, 1, 1])


def test_ridge_crossings():
    g = Ridge(LEVELS)
    coef = np.array([2., 0.3, 0.7, 1.])
    # These extrema follow from the corner and the dome crest, independently of trace.
    low = np.array([-L, -L, floor_z(L, L)])
    high = np.array([L, L, floor_z(2*S, 0.) + LEVELS[-1]])
    np.testing.assert_allclose(g.box_lo, low, rtol=0, atol=1e-12)
    np.testing.assert_allclose(g.box_hi, high, rtol=0, atol=1e-12)
    corner = g.trace([L, L, low[2]+1.], [0, 0, 1])
    np.testing.assert_allclose(corner.length, 79., rtol=0, atol=1e-12)

    rng = np.random.default_rng(701)
    m = 256
    x, y = rng.choice([-S, S], m), rng.uniform(-2000, 2000, m)
    dx, dy = rng.choice([-1., 1.], m), rng.uniform(-0.5, 0.5, m)
    dz = (x*dx - y*dy)/R + rng.uniform(-0.12, 0.12, m)
    d = np.column_stack((dx, dy, dz))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    # Aim each ray through an air point on one of the seams.
    p = np.column_stack((x, y, floor_z(x, y) + rng.uniform(2., 78., m)))
    p -= rng.uniform(1., 7., (m, 1)) * d
    ray = g.trace(p, d)
    columns = ray.column(coef)
    box_end = np.min(np.where(d > 0, (high - p)/d, (low - p)/d), axis=1)
    padded = np.append(coef, 0.)
    for i in range(m):
        dt = box_end[i] / 32768
        t = (np.arange(32768) + 0.5) * dt
        x, y, z = (p[i] + t[:, None] * d[i]).T
        h = z - floor_z(x, y)
        buried = np.flatnonzero(h < 0)
        assert ray.ground[i] == bool(len(buried))
        expected = np.searchsorted(LEVELS, h, side='right') - 1
        if len(buried):
            expected[buried[0]:] = g.n
        air = np.flatnonzero(expected < g.n)
        np.testing.assert_allclose(ray.length[i], (air[-1] + 1)*dt, rtol=0, atol=dt)
        k = np.searchsorted(ray.brk[i, 1:-1], t, side='right')
        actual = np.where(t < ray.length[i], ray.layer[i, k], g.n)
        np.testing.assert_array_equal(actual, expected)
        weights = padded[expected]
        # Each sampled transition locates its edge to within one mesh step.
        variation = np.abs(np.diff(weights)).sum()
        np.testing.assert_allclose(columns[i], dt * weights.sum(), rtol=0, atol=dt*(1 + variation))

    for sign in (-1, 1):
        seam = sign * S
        f = floor_z(seam, 0.)
        d = np.array([-sign, 0., -S/R]) / np.hypot(1., S/R)
        t_seam = 100./abs(d[0])
        p = np.array([seam, 0., f]) - t_seam*d
        tangent = g.trace(p, d)
        assert tangent.ground[0] and not g.lit(p, d)
        np.testing.assert_allclose(tangent.length, t_seam, rtol=0, atol=1e-11)
        launch = g.trace([seam, 0., f], d)
        assert launch.ground[0] and launch.length[0] == 0
        assert g.lit([seam, 0., f], -d)
        # A real 5e-10 km clearance at the seam must survive the launch-only snap.
        p[2] += 5e-10
        above = g.trace(p, d)
        assert above.ground[0]
        np.testing.assert_allclose(above.length - t_seam, np.sqrt(2*R*5e-10)/abs(d[0]), rtol=1e-4)
        layer_hit = g.trace([seam - 100*sign, 0., f + 20.], [sign, 0., 0.])
        seam_cuts = np.flatnonzero(abs(layer_hit.brk[0] - 100.) < 1e-8)
        np.testing.assert_equal(len(seam_cuts), 1)
        j = seam_cuts[0]
        np.testing.assert_array_equal(layer_hit.layer[0, j-1:j+1], [3, 2])
        along = g.trace([seam, 0., f], [0., 1., 0.])
        np.testing.assert_allclose(along.brk[0], np.sqrt(2*R*LEVELS), atol=1e-11, rtol=0)
        assert not along.ground[0]

    # The shifted diagonal lies in the 4-km level until it leaves the central piece.
    x, y = 325., -600.
    d = np.array([1., 1., (x-y)/R])
    d /= np.linalg.norm(d)
    ruled = g.trace([x, y, floor_z(x, y) + 4.], d)
    assert ruled.layer[0, 0] == 2
    np.testing.assert_allclose(ruled.brk[0, 1], (S-x)/d[0], rtol=0, atol=1e-10)

    # A double root within one cap is a graze, even close to the crest.
    for x in (S, 2300., 2399.):
        assert g.lit([x, 0., floor_z(2*S, 0.)], [1., 0., 0.])
        grazes_top = g.trace([x, 0., floor_z(2*S, 0.) + 80.], [1., 0., 0.])
        assert not grazes_top.ground[0] and grazes_top.length[0] == 0.

    # The top, unlike the box, permits reentry.
    ray = g.trace([-2*S, 0., 250.], [1., 0., 0.])
    delta = np.sqrt(2*R*(floor_z(2*S, 0.) + 80. - 250.))
    edges = np.array([0., delta, 4*S - delta, 4*S + delta])
    assert not ray.ground[0]
    np.testing.assert_allclose(ray.brk[0], edges, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(ray.layer[0], [3, g.n, 3])
    cum, c = ray.cumulative(coef)
    flat, _ = ray.partial(cum, c, np.array([[edges[1]+1, 2*S, edges[2]-1]]))
    np.testing.assert_array_equal(flat, np.full_like(flat, cum[0, 0]))
    t, k = ray.invert(cum, c, flat)
    np.testing.assert_allclose(t, edges[1], rtol=0, atol=1e-9)
    assert (ray.layer_of(k) == 3).all()
    # From outside the box the same ray sees four distinct roots of a single level.
    start = -L - 1000.
    both_caps = g.trace([start, 0., 250.], [1., 0., 0.])
    air = both_caps.layer[0] < g.n
    spans = np.stack((both_caps.brk[0, :-1][air], both_caps.brk[0, 1:][air]), axis=1)
    np.testing.assert_allclose(start + spans, [[-2*S-delta, -2*S+delta], [2*S-delta, 2*S+delta]],
                               rtol=0, atol=1e-9)


def test_ridge_saddle_limit():
    s = Saddle(LEVELS, L=L)
    rng = np.random.default_rng(1007)
    p = rng.uniform(-1.1*L, 1.1*L, (320, 3))
    p[:, 2] = -s.height(np.column_stack((p[:, :2], np.zeros(len(p))))) + rng.uniform(0, 95, len(p))
    d = rng.normal(size=p.shape)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ref = s.trace(p, d)
    for seam in (L, L + 1):
        g = Ridge(LEVELS, L=L, seam=seam)
        g.trace_chunk = 41
        ray = g.trace(p, d)
        np.testing.assert_array_equal(ray.brk, ref.brk)
        np.testing.assert_array_equal(ray.layer, ref.layer)
        np.testing.assert_array_equal(ray.ground, ref.ground)
        pp = p.reshape(16, 20, 3)
        np.testing.assert_array_equal(g.height(pp), s.height(pp))
        np.testing.assert_array_equal(g.lit(pp, d[0]), s.lit(pp, d[0]))
    a = np.float32(np.sqrt(2*R))
    s, g = Saddle(LEVELS, a=a, L=L), Ridge(LEVELS, a=a, L=L, seam=L)
    p32, d32 = p.astype(np.float32), d.astype(np.float32)
    np.testing.assert_array_equal(g.height(p32), s.height(p32))
    np.testing.assert_array_equal(g.lit(p32, d32[0]), s.lit(p32, d32[0]))
    np.testing.assert_array_equal(g.trace(p32, d32).brk, s.trace(p32, d32).brk)


def test_ridge_seam_shadow():
    y = np.array([-1200., 0., 1700.])
    for rc in (R, 400.):
        g = Ridge(LEVELS, Rc=rc)
        for depression in (3., 6., 12., 18.):
            m = np.tan(np.deg2rad(depression))
            sun = np.array([1., 0., -m]) / np.hypot(1., m)
            want = rc*(m + S/R)**2/2
            assert S + rc*(m + S/R) < L
            base = np.column_stack((np.full_like(y, S), y, floor_z(S, y)))
            lo, hi = np.zeros_like(y), np.full_like(y, 1200.)
            assert not g.lit(base, sun).any() and g.lit(base + hi[:, None]*[0, 0, 1], sun).all()
            for _ in range(34):
                mid = (lo + hi)/2
                lit = g.lit(base + mid[:, None]*[0, 0, 1], sun)
                lo, hi = np.where(lit, lo, mid), np.where(lit, mid, hi)
            np.testing.assert_allclose((lo + hi)/2, want, rtol=0, atol=1e-6)


def test_ridge_y_sun_transmittance(opt):
    s, g = Saddle(opt.z, L=L), Ridge(opt.z)
    x, y, h = np.meshgrid([-S, -170., 0., S], [-1200., 200., 800., 2000., L-1], [0.1, 15., 70.])
    p = np.stack((x, y, floor_z(x, y) + h), axis=-1)
    for depression in (3., 6., 12.):
        m = np.tan(np.deg2rad(depression))
        sun = np.array([0., 1., -m]) / np.hypot(1., m)
        lit = s.lit(p, sun)
        np.testing.assert_array_equal(g.lit(p, sun), lit)
        ref = sun_transmittance(s, opt.ext, p, sun, lit)
        assert (ref == 0).any() and ((ref > 0) & (ref < 1)).any()
        np.testing.assert_allclose(sun_transmittance(g, opt.ext, p, sun, lit), ref, rtol=1e-11, atol=0)


def stepped(opt, p, d, length, ground, n):
    """Independent vertical heights and midpoint quadrature along a known segment."""
    ds = length / n
    x, y, z = (p + ((np.arange(n) + 0.5) * ds)[:, None] * d).T
    h = z - (x*x - y*y) / 12742
    j = np.searchsorted(opt.z, h, side='right') - 1
    assert (j >= 0).all()
    tau = np.append(opt.ext, 0.)[j] * ds
    w = np.exp(-np.cumsum(tau) + 0.5*tau) * np.append(opt.sca_total, 0.)[j] * ds
    return np.array([w[h < 20].sum(), w[h >= 20].sum(), np.exp(-tau.sum()) * opt.albedo if ground else 0.])


def test_second_segment(opt):
    geom = Saddle(opt.z)
    p = np.array([-600., 0., 96.])
    sun = patch_line_of_sight(108, 90)[0]
    guide = positive_table(opt, geom, sun, 5)
    for d, length, hits in ((np.array([1., 0., 0.]), np.sqrt(96 * 12742) + 600, True),
                            (np.array([0., 1., -0.13]) / np.hypot(1, 0.13), 1200*np.hypot(1, 0.13), False)):
        want = stepped(opt, p, d, length, hits, 400000)
        coarse = stepped(opt, p, d, length, hits, 100000)
        for g in (None, guide):
            cfg = estimator.Config(opt, sun, p, d, geometry=geom, guide=g, ref=1.7 if g is None else 1e-5, floor=1e-8)
            rng = np.random.default_rng(2361)
            samples = []
            for _ in range(8):
                m = 2000
                paths = estimator.start(cfg, m)
                paths.na[:] = 1
                out = estimator.advance(cfg, paths, rng, np.zeros((m, 6)), dict(events=0, segments=0))
                assert 0 < len(out.idx) < m
                ground = out.ng == 1
                h = geom.height(out.x)
                assert np.all(abs(h[ground]) < 1e-9)
                w = np.zeros((m, 3))
                group = np.where(ground, 2, (h >= 20).astype(int))
                w[out.idx, group] = out.a[:, 0]
                samples.append(w)
            w = np.concatenate(samples)
            se = w.std(axis=0, ddof=1) / np.sqrt(len(w))
            assert (w[:, 2] > 0).any() == hits
            assert np.all(abs(want - coarse) <= 0.1*se)
            assert np.all(abs(w.mean(axis=0) - want) <= 4*se), (w.mean(axis=0), want, se)


def test_event_cap(opt):
    sun, x, d = patch_line_of_sight(96)
    cfg = estimator.Config(opt, sun, x, d, geometry=Saddle(opt.z), max_events=2, ref=0.25)
    with pytest.raises(RuntimeError, match='max_events=2'):
        estimator.run(cfg, 300, np.random.default_rng(1))


def test_ruled_top_has_no_air_column_or_single_scattering(opt):
    from dataclasses import replace

    world = World(a=11., b=11., L=2., seam=1., Rc=1.)
    levels = np.array([0., 0.001])
    p, d = [0., 0., levels[-1]], [1., 1., 0.]
    np.testing.assert_array_equal(layer_lengths(p, d, levels, world), [0.])
    one_layer = replace(opt, z=levels, ext=opt.ext[:1], sca=opt.sca[:1])
    assert single_scatter(p, d, 0, 0., world, one_layer) == 0.


def test_cardinal_horizons_and_clipped_beam(opt):
    # Sample the defining max of F(x+u*e)-F(x)+u*tan(d) directly in global
    # coordinates, covering both domes, each sign, and maxima at patch edges.
    for world in (World(), World(Rc=400., L=1350.)):
        for az, ex, ey in ((0, 1, 0), (90, 0, 1), (180, -1, 0), (270, 0, -1)):
            for x, y in ((-0.8*world.L, 162.), (317., 0.9*world.L), (1200., -980.)):
                u = np.linspace(0., world.L - (ex*x + ey*y), 65537)
                xx, yy = x + ex*u, y + ey*u
                g = ((xx/world.a)**2 - (yy/world.b)**2
                     - (1/world.a**2 + 0.5/world.Rc)*np.maximum(0., abs(xx) - world.seam)**2)
                sampled = np.max(g - g[0] + u*np.tan(np.deg2rad(6.)))
                exact = AxisSun(world, az, 6).shadow_height(x, y)
                np.testing.assert_allclose(exact, sampled, rtol=0., atol=1e-5)

    narrow, wide = World(), World(L=9600.)
    p = [4799., 0., narrow.ground(4799., 0.) + 10.]
    sun = AxisSun(narrow, 0, 6)
    # The narrow beam travels 1/cos(6°) km, all in the [10, 10.5) km layer.
    j = np.searchsorted(opt.z, 10., side='right') - 1
    tau_4800 = opt.ext[j] / np.cos(np.deg2rad(6.))
    tau_9600 = layer_lengths(p, sun.direction, opt.z, wide) @ opt.ext
    t_short = sun.transmittance(p, opt)
    t_long = AxisSun(wide, 0, 6).transmittance(p, opt)
    np.testing.assert_allclose([t_short, t_long], np.exp([-tau_4800, -tau_9600]), rtol=2e-12)
    assert t_long < t_short


def test_dark_zenith_and_illuminated_dome_after_reentry(opt):
    w = World()
    for depression in (3, 6, 12, 18):
        assert single_scatter([0., 0., 0.1], [0., 0., 1.], 0, depression, w, opt) == 0.

    d = [1., 0., 0.]
    whole = single_scatter([-2400., 0., 250.], d, 0, 3, w, opt)
    assert whole > 0.
    # Starting in the vacuum gap removes only left-dome extinction. On its
    # departing half-dome h = h_min + (x+2400)^2/(2R), up to the first exit.
    h_min = 250. - 1200.**2 / 6371.
    left_lengths = np.diff(np.sqrt(2*6371. * np.maximum(0., opt.z - h_min)))
    right = single_scatter([0., 0., 250.], d, 0, 3, w, opt)
    np.testing.assert_allclose(whole, np.exp(-left_lengths @ opt.ext) * right, rtol=2e-12, atol=0.)

    # At crest height the ray grazes the ground and still traverses three half-domes.
    grazing = layer_lengths([-2400., 0., w.ground(2400., 0.)], d, opt.z, w)
    np.testing.assert_allclose(grazing, 3*np.diff(np.sqrt(2*w.Rc*opt.z)), rtol=2e-12, atol=0.)


A1_CELLS = [  # Rc, origin above the ground, view, sun azimuth, solar depressions
    (400., (1200., 0., 0.1), (0., 0., 1.), 0, (6, 12, 18)),
    (6371., (0., 0., 0.1), (0., 0., 1.), 0, (6,)),
    (6371., (-2400., 0., 250.), (1., 0., 0.), 0, (3,)),  # leaves the air and enters it again
    (6371., (0., 0., 0.1), (0., -np.cos(np.radians(20.25)), np.sin(np.radians(20.25))), 90, (3, 6)),
]


@pytest.mark.parametrize('Rc, origin, view, azimuth, depression',
                         [(c[0], c[1], c[2], c[3], d) for c in A1_CELLS for d in c[4]])
def test_single_scattering_matches_the_separate_quadrature(opt, Rc, origin, view, azimuth, depression):
    world = World(Rc=Rc)
    x0 = np.array(origin)
    if x0[2] < 1:
        x0[2] += world.ground(x0[0], x0[1])
    coarse, want = (single_scatter(x0, view, azimuth, depression, world, opt, order) for order in (16, 32))
    assert abs(coarse - want) <= 1e-3*want
    sun = patch_line_of_sight(90 + depression, azimuth)[0]
    cfg = estimator.Config(opt, sun, x0, np.array(view), geometry=Ridge(opt.z, Rc=Rc), ref=0.25)
    rng = np.random.default_rng(6100 + depression)
    a1 = np.concatenate([estimator.run(cfg, 512, rng)[0][:, 1] for _ in range(12)])
    if want == 0:
        assert not a1.any()
        return
    assert np.count_nonzero(a1) > 100
    assert abs(a1.mean() - want) < 4*a1.std(ddof=1)/np.sqrt(len(a1))


def test_invalid_worlds_and_observers_are_refused():
    for levels in ([1., 2.], [0., 2., 1.], [0., np.nan], [0.]):
        with pytest.raises(ValueError, match='E_SADDLE_LEVELS'):
            Saddle(levels)
    for z_obs in (-5., np.nan):
        with pytest.raises(ValueError, match='E_OBSERVER'):
            patch_line_of_sight(96, z_obs=z_obs)
    with pytest.raises(ValueError, match='E_VIEW'):
        patch_line_of_sight(np.inf)


def test_unsupported_settings_are_refused(opt):
    sun, x, d = patch_line_of_sight(96)
    args = dict(opt=opt, sun=sun, x0=x, d0=d, geometry=Ridge(opt.z))
    for extra in (dict(stokes=True), dict(components=4), dict(mode='point'), dict(aerosol_direct=True)):
        with pytest.raises(ValueError, match='E_GEOMETRY: not implemented'):
            estimator.Config(**args, **extra)
    with pytest.raises(ValueError, match='E_GEOMETRY.*levels'):
        estimator.Config(**{**args, 'geometry': Ridge(opt.z*2)})
    with pytest.raises(ValueError, match='E_ALPHA_G'):
        estimator.run(estimator.Config(**args, alpha_g=0.3), 1, np.random.default_rng(1))


def test_archived_comparison_matches_the_documentation():
    """The table in LIMITATIONS.md follows from runs/worlds_cells.csv."""
    root = Path(__file__).resolve().parents[1]
    groups = {}
    with (root/'runs/worlds_cells.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            key = row['world'], row['sun_elevation_deg'], row['wavelength_nm']
            groups.setdefault(key, []).append([float(row[k]) for k in ('ridge_kernel', 'ridge_kernel_se', 'comparison', 'comparison_se')])
    assert len(groups) == 8 and {len(v) for v in groups.values()} == {240}
    lines = []
    for (world, sun, nm), values in groups.items():
        a, b, c, d = np.array(values).T
        z = (a-c)/np.hypot(b, d)
        name = {'open': 'Open saddle', 'ridge': 'Ridge'}[world]
        lines.append(f"| {name} | {sun.replace('-', '−')}° | {nm} nm | {(z**2).mean():.2f} | {abs(z).max():.1f} | "
                     f"{100*np.median(np.hypot(b/a, d/c)):.2f}% |")
    if not (root/'LIMITATIONS.md').exists():
        pytest.skip('the installed package carries no documentation')
    text = (root/'LIMITATIONS.md').read_text(encoding='utf-8')
    assert all(line in text for line in lines), lines
