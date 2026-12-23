"""FP32 ridge rays against the FP64 NumPy geometry."""
import numpy as np
import pytest

from gmc.surface import Ridge as NumpyRidge, Saddle

dr = pytest.importorskip('drjit')
from gmc_drjit.ridge.geometry import Ridge


R, S, L = 6371., 1200., 4800.


@pytest.fixture(scope='module')
def B():
    threads = dr.thread_count()
    dr.set_thread_count(1)
    yield dr.llvm
    dr.set_thread_count(threads)


def vec(B, xyz):
    return B.Array3f(np.ascontiguousarray(np.asarray(xyz, np.float32).T))


def xyz(ref, x, y, h):
    x, y, h = np.broadcast_arrays(x, y, h)
    p = np.stack((x, y, np.zeros_like(x)), axis=-1)
    p[..., 2] = h - ref.height(p)
    return p


def trace_pair(B, world, ref, p, d):
    # Round the Cartesian inputs exactly once, then promote the same bit patterns.
    p, d = np.broadcast_arrays(np.atleast_2d(p), np.atleast_2d(d))
    p, d = (v.astype(np.float32).astype(float) for v in (p, d))
    h = ref.height(p).astype(np.float32)
    ray = world.trace(vec(B, p), B.Float(h), vec(B, d))
    return ray, ref.trace(p, d), p, d


def random_rays(ref):
    rng = np.random.default_rng(82371)
    size = 768
    x, y = rng.uniform(-1.10 * L, 1.10 * L, (2, size))
    h = rng.uniform(0.04, 112., size)
    d = rng.normal(size=(size, 3))
    # Both seams, pointed across the join, including terrain entry on either side.
    s = slice(0, 192)
    sign = rng.choice([-1., 1.], len(x[s]))
    x[s] = sign * S + rng.uniform(-65., 65., len(sign))
    d[s, 0] = np.sign(sign * S - x[s])
    d[s, 2] *= .13
    # All four corners, including the small atmospheric box below -L²/b².
    s = slice(192, 320)
    x[s], y[s] = rng.choice([-1., 1.], (2, 128)) * rng.uniform(L - 190., L + 90., (2, 128))
    p = xyz(ref, x, y, h)
    # Long flights between caps across the evacuated valley.
    s = slice(320, 416)
    p[s, 0], p[s, 1], p[s, 2] = (rng.uniform(-2600., -2150., 96), rng.uniform(-30., 30., 96),
                                  rng.uniform(242., 276., 96))
    d[s] = np.column_stack((np.ones(96), rng.uniform(-.009, .009, 96), rng.uniform(-.003, .003, 96)))
    # Near-ground grazes on both sides of the same stationary minimum.
    s = slice(416, 512)
    p[s, 0], p[s, 1] = rng.uniform(1850., 2070., 96), 0.
    p[s, 2] = -ref.height(np.array([2400., 0., 0.])) + rng.choice([-1, 1], 96) * rng.uniform(.02, .4, 96)
    d[s] = [1., 0., 0.]
    d /= np.linalg.norm(d, axis=1)[:, None]
    return p, d


def test_random_full_box(B, opt):
    world, ref = Ridge(B, opt.z), NumpyRidge(opt.z)
    ray, reference, p, d = trace_pair(B, world, ref, *random_rays(ref))
    n, size = ref.n, len(p)
    coef = opt.ext.astype(np.float32)
    expected = reference.column(coef)
    result = np.asarray(ray.column(coef))
    positive = expected > 0
    rel = abs(result[positive] / expected[positive] - 1)
    # Empty rays integrate zero exactly (no additive tolerance needed).
    np.testing.assert_array_equal(result[~positive], 0.)
    assert len(rel) > 500 and (~positive).any()
    assert rel.max() < 1.e-3
    ground = np.asarray(ray.ground)
    distance_err = abs(np.asarray(ray.length) - reference.length)
    print(f'광선 {size}, 양수 {len(rel)}, 기둥 상대 중앙값 {np.median(rel):.8g}, 최대 {rel.max():.8g}, '
          f'지면 거리 최대 {distance_err[ground].max():.8g} km, 이탈 거리 최대 '
          f'{distance_err[~reference.blocked].max():.8g} km, 지면 불일치 {np.sum(ground != reference.ground)}')
    np.testing.assert_array_equal(ground, reference.ground)
    np.testing.assert_array_equal(np.asarray(ray.blocked), reference.blocked)
    assert distance_err.max() < .005
    np.testing.assert_array_equal(np.isinf(np.asarray(ray.ground_distance)), ~ground)

    # Resolve unit columns separately for *every* layer on *every* ray.
    ids = dr.arange(B.UInt, size)
    thickness = dr.zeros(B.Float, size * n)

    def deposit(count, lo, hi, j):
        dr.scatter_reduce(dr.ReduceOp.Add, thickness, hi - lo, ids * n + j,
                          active=(j < n) & (hi > lo))
        return count + dr.select(hi > lo, 1, 0)

    dr.eval(ray.fold_segments(B.UInt(0), deposit), thickness)
    measured = np.asarray(thickness).reshape(size, n)
    wanted = np.zeros((size, n + 1))
    np.add.at(wanted, (np.arange(size)[:, None], reference.layer), reference.len)
    wanted = wanted[:, :n]
    used = wanted > 0
    err = abs(measured[used] / wanted[used] - 1.)
    print(f'광선×층 양수 {used.sum()}, 단위 기둥 상대 중앙값 {np.median(err):.8g}, 최대 {err.max():.8g}')
    assert err.max() < 1.e-3
    np.testing.assert_array_equal(measured[~used], 0.)

    # Sample independently of the reported termination, including the far box face.
    _, box, _ = ref._box_interval(p, d)
    last = np.max(np.where(reference.len > 0, np.arange(reference.len.shape[1]), 0), axis=1)
    last_layer = reference.layer_of(last)
    for fraction in np.linspace(0., 1., 33):
        t = (fraction * box).astype(np.float32)
        h = ref.height(p + t[:, None] * d)
        want = np.clip(np.searchsorted(ref.z, h, side='right') - 1, 0, n)
        inside = (np.abs(p[:, :2] + t[:, None] * d[:, :2]) <= L).all(axis=1)
        want[(~inside) | (t >= reference.length)] = n
        # If FP32 and FP64 round to opposite sides of a face, either adjacent
        # layer is valid at that sample. Also check the terminal and exterior points.
        unambiguous = (abs(t - reference.length) > 2 * np.spacing(t)) | (reference.length == 0)
        actual = np.asarray(ray.layer_at(B.Float(t)))
        np.testing.assert_array_equal(actual[unambiguous], want[unambiguous])
        assert np.all(unambiguous | (actual == n) | (actual == last_layer))
    np.testing.assert_array_equal(np.asarray(ray.layer_at(ray.length)), n)
    beyond = np.maximum(box, np.asarray(ray.length)).astype(np.float32)
    np.testing.assert_array_equal(np.asarray(ray.layer_at(B.Float(np.nextafter(beyond, np.float32(np.inf))))), n)


def test_partial_invert(B):
    levels = np.r_[0., .1, np.arange(1, 161)*.5]
    ref, world = NumpyRidge(levels), Ridge(B, levels)
    ray, reference, _, _ = trace_pair(B, world, ref, *random_rays(ref))
    coef = (.02*np.exp(-levels[:-1]/8) + .06*np.exp(-levels[:-1]/1.2)).astype(np.float32)
    coef[20:38] = 0.
    cum, rates = reference.cumulative(coef)
    for f0, f1 in ((0., .23), (.19, .83), (.73, 1.04)):
        lo, hi = ((reference.length * f).astype(np.float32) for f in (f0, f1))
        start, _ = reference.partial(cum, rates, lo[:, None])
        stop, _ = reference.partial(cum, rates, hi[:, None])
        delta = np.asarray(ray.partial(coef, B.Float(lo), B.Float(hi)))
        np.testing.assert_allclose(delta, (stop - start)[:, 0], rtol=1.e-3, atol=2.e-6)
    for f in (0., .37, .93):
        target = (f * cum[:, -1]).astype(np.float32)
        t, k = reference.invert(cum, rates, target[:, None])
        flight = ray.invert(coef, B.Float(target))
        np.testing.assert_allclose(np.asarray(flight.distance), t[:, 0], rtol=2.e-5, atol=.004)
        np.testing.assert_array_equal(np.asarray(flight.layer), reference.layer_of(k)[:, 0])
        np.testing.assert_array_equal(np.asarray(flight.collision), cum[:, -1] > 0)
    stop = ray.invert(coef, B.Float(cum[:, -1] * 1.1 + 1))
    np.testing.assert_array_equal(np.asarray(stop.distance), np.asarray(ray.length))
    assert not np.any(stop.collision) and np.all(np.asarray(stop.layer) == ref.n)


def test_fixed_seam_tangent_and_graze(B):
    levels = [0., .5, 4., 20., 80.]
    ref, world = NumpyRidge(levels), Ridge(B, levels)
    # Exact tangent carried height, independent of world-z rounding.
    d = np.array([-1., 0., -S / R]) / np.hypot(1., S / R)
    p = xyz(ref, 1300., 0., 100**2 / (2 * R))
    pv, dv = vec(B, p), vec(B, d)
    h = B.Float(100**2 / (2 * R))
    t = B.Float(100 / abs(np.float32(d[0])))
    ray = world.trace(pv, h, dv)
    assert ray.ground[0]
    np.testing.assert_allclose(ray.length[0], t[0], rtol=0., atol=.005)
    np.testing.assert_allclose(world.advance_height(pv, h, dv, t)[0], 0., atol=1.e-6)
    np.testing.assert_allclose(world.advance_height(pv, h, dv, 2 * t)[0], -h[0], atol=2.e-6)
    # FP32 Cartesian rounding perturbs this double root. Compare the actual rounded line too.
    actual, reference, _, _ = trace_pair(B, world, ref, p, d)
    np.testing.assert_array_equal(np.asarray(actual.ground), reference.ground)
    np.testing.assert_allclose(np.asarray(actual.length), reference.length, atol=.03, rtol=0.)
    launch = world.trace(vec(B, xyz(ref, S, 0., 0.)), B.Float(0.), dv)
    assert launch.ground[0] and launch.length[0] == 0.
    # Horizontal exact crest graze inside a single cap never enters ground.
    p = vec(B, xyz(ref, 2300., 0., 100**2 / (2 * R)))
    assert not world.trace(p, h, B.Array3f(1, 0, 0)).ground[0]


def test_fixed_reentry_and_plateaus(B):
    z = [0., .5, 4., 20., 80.]
    ref, world = NumpyRidge(z), Ridge(B, z)
    ray, reference, _, _ = trace_pair(B, world, ref, [-2400, 0, 250], [1, 0, 0])
    coef = np.array([2., .3, .7, 1.], np.float32)
    ends = reference.brk[0, 1:]
    np.testing.assert_allclose(ends - 2400., [-1555.098, 1555.098, 3244.902], atol=.001)
    assert not ray.ground[0]
    np.testing.assert_allclose(ray.length[0], ends[-1], atol=.002, rtol=0.)
    cum, c = reference.cumulative(coef)
    for edge, before, after in zip(ends, [3, ref.n, 3], [ref.n, 3, ref.n]):
        assert ray.layer_at(float(edge - .001))[0] == before
        assert ray.layer_at(float(edge + .001))[0] == after
    assert ray.partial(coef, ends[0] + 1., ends[1] - 1.)[0] == 0.
    for t in [300., ends[0], 2000., 4300., ends[-1]]:
        tau = ray.partial(coef, 0., np.float32(t))
        flight = ray.invert(coef, tau)
        depth, _ = reference.partial(cum, c, np.array([[t]]))
        want, k = reference.invert(cum, c, depth)
        np.testing.assert_allclose(tau[0], depth.item(), atol=.001, rtol=0.)
        np.testing.assert_allclose(flight.distance[0], want.item(), atol=.002, rtol=0.)
        assert flight.layer[0] == reference.layer_of(k).item()

    # Exactly representable edges distinguish both sides of an interior zero-rate run.
    vertical = world.trace(B.Array3f(0, 0, 0), B.Float(0), B.Array3f(0, 0, 1))
    coef = np.array([0, 1, 0, 1], np.float32)
    for t, want, layer in [(0., .5, 1), (4., 4., 1), (19., 4., 1), (21., 21., 3), (80., 80., 3)]:
        flight = vertical.invert(coef, vertical.partial(coef, 0., t))
        assert (flight.distance[0], flight.layer[0]) == (want, layer)
    zeros = vertical.invert(np.zeros(4, np.float32), 0.)
    assert (zeros.distance[0], zeros.layer[0], zeros.collision[0]) == (0., 0, False)
    # Leading *vacuum* before footprint entry, then two caps.
    ray, reference, _, _ = trace_pair(B, world, ref, [-5800., 0., 250.], [1., 0., 0.])
    cum, c = reference.cumulative(coef)
    want, _ = reference.invert(cum, c, np.zeros((1, 1)))
    np.testing.assert_allclose(ray.invert(coef, 0.).distance[0], want.item(), atol=.002, rtol=0.)


def test_fixed_seam_parallel_rebase_and_flat(B):
    z = [0., .5, 4., 20., 80.]
    ref, world = NumpyRidge(z), Ridge(B, z)
    p = xyz(ref, S, 0., 5.)
    ray, reference, _, _ = trace_pair(B, world, ref, p, [0., 1., 0.])
    np.testing.assert_allclose(ray.length[0], reference.length[0], atol=.0002)
    coef = np.array([.2, 3., .4, .7], np.float32)
    np.testing.assert_allclose(ray.column(coef)[0], reference.column(coef)[0], rtol=1.e-5)
    p = vec(B, xyz(ref, 1100., 0., 70.))
    h = world.advance_height(p, B.Float(70.), B.Array3f(1, 0, 0), B.Float(200.))
    expected = 70. + (1100.**2 - 1300.**2 + 2 * 100.**2) / (2 * R)
    np.testing.assert_allclose(h[0], expected, atol=3.e-6)
    open_h = 70. + (1100.**2 - 1300.**2) / (2 * R)
    assert 1.56 < h[0] - open_h < 1.58
    d = np.array([1., 1., 0.]) / np.sqrt(2.)
    ray, reference, _, _ = trace_pair(B, world, ref, [0., 0., 4.], d)
    assert world.advance_height(B.Array3f(0, 0, 4), B.Float(4), vec(B, d), B.Float(1500))[0] == 4.
    assert ray.layer_at(1400.)[0] == 2
    np.testing.assert_allclose(ray.column(coef)[0], reference.column(coef)[0], rtol=3.e-6)
    assert not ray.ground[0]


def test_carried_corner_height_and_half_open_seam(B):
    world = Ridge(B, [0., 80.])
    # At this corner a 1 mm height is far below a world-z ulp.
    ref = NumpyRidge([0., 80.])
    np.testing.assert_allclose([world.zmin, world.zmax], [ref.box_lo[2], ref.box_hi[2]],
                               rtol=np.finfo(np.float32).eps)
    p = B.Array3f(L, L, world.zmin)
    ray = world.trace(p, B.Float(1.e-6), B.Array3f(0, 0, -1))
    assert ray.ground[0] and ray.length[0] == np.float32(1.e-6)
    assert ray.column([1.])[0] == ray.length[0]
    assert ray.invert([1.], ray.length).layer[0] == 0

    # Dyadic terrain makes the two heights and the seam crossing exact in FP32.
    world = Ridge(B, [0., 3., 4., 8.], a2=16., b2=16., L=16., seam=4., Rc=8.)
    ray = world.trace(B.Array3f(2, 0, 5), B.Float(4.75), B.Array3f(1, 0, 0))
    assert ray.layer_at(2.)[0] == 1
    depth = ray.partial([1., 1., 1.], 0., 2.)
    flight = ray.invert([1., 1., 1.], depth)
    assert (flight.distance[0], flight.layer[0]) == (2., 2)


@pytest.mark.parametrize('seam', [L, L + 100])
def test_open_saddle(B, opt, seam):
    ref, world = Saddle(opt.z, L=L), Ridge(B, opt.z, seam=seam)
    rng = np.random.default_rng(705)
    x, y = rng.uniform(-1.1 * L, 1.1 * L, (2, 512))
    p = xyz(ref, x, y, rng.uniform(.02, 110., len(x)))
    d = rng.normal(size=p.shape)
    d /= np.linalg.norm(d, axis=1)[:, None]
    ray, reference, _, _ = trace_pair(B, world, ref, p, d)
    np.testing.assert_array_equal(np.asarray(ray.ground), reference.ground)
    np.testing.assert_array_equal(np.asarray(ray.blocked), reference.blocked)
    np.testing.assert_allclose(np.asarray(ray.length), reference.length, atol=.002, rtol=1.e-5)
    np.testing.assert_allclose(np.asarray(ray.column(opt.ext)), reference.column(opt.ext), rtol=1.e-3, atol=0.)


@pytest.mark.parametrize('rc', [R, 400.])
def test_sunlight_grid_and_shadow(B, opt, rc):
    ref, world = NumpyRidge(opt.z, Rc=rc), Ridge(B, opt.z, Rc=rc)
    x, y, h = np.meshgrid([-L + 5, -2*S, -S, 0., S, 2*S, L - 5],
                          [-1710., 0., 1390.], [.1, 8., 23., 55., 79., 190.])
    for az, depression in ((0., 0.), (0., 6.), (0., 12.), (90., 6.), (219., 13.)):
        az, dep = np.deg2rad([az, depression])
        sun = np.array([np.cos(az)*np.cos(dep), np.sin(az)*np.cos(dep), -np.sin(dep)], np.float32)
        p = xyz(ref, x.ravel(), y.ravel(), h.ravel()).astype(np.float32).astype(float)
        lit, tau = world.sunlight(vec(B, p), B.Float(ref.height(p)), vec(B, sun), opt.ext)
        np.testing.assert_array_equal(np.asarray(lit), ref.lit(p, sun.astype(float)))
        np.testing.assert_allclose(np.asarray(tau), ref.trace(p, sun).column(opt.ext), rtol=1.e-3, atol=1.e-7)
    # Bracket the analytic threshold from each side at multiple y and depressions.
    for dep in [0., 6., 18.]:
        m = np.tan(np.deg2rad(dep))
        threshold = rc * (m + S / R)**2 / 2
        assert S + rc * (m + S/R) < L
        y, h = np.meshgrid([-1700., 0., 1390.], threshold + np.array([-.001, .001]))
        p = xyz(ref, S, y.ravel(), h.ravel()).astype(np.float32).astype(float)
        sun = (np.array([1., 0., -m]) / np.hypot(1., m)).astype(np.float32)
        lit, _ = world.sunlight(vec(B, p), B.Float(ref.height(p)), vec(B, sun), opt.ext)
        np.testing.assert_array_equal(np.asarray(lit), h.ravel() > threshold)
        np.testing.assert_array_equal(np.asarray(lit), ref.lit(p, sun.astype(float)))
