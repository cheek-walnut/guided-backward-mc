"""LLVM checks of the optional spherical tracer. Coordinates are in km."""
from copy import copy
from dataclasses import replace
import os

import numpy as np
import pytest

if os.environ.get('GMC_REQUIRE_DRJIT') == '1':
    import drjit as dr
else:
    dr = pytest.importorskip('drjit')

# Load the optional dependency before importing tracer modules.
# ruff: noqa: E402
from gmc import estimator, phase
from gmc.geometry import Shells
from gmc.guide import CHI_NODES, H_NODES, Guide, N_AZ, strata
from gmc.scene import line_of_sight
from gmc_drjit.zones.estimator import Tracer
from gmc_drjit.zones.geometry import Atmosphere, LaneRay, Ray, below, move
from gmc_drjit.zones.guide import Guide as SectorGuide
from gmc_drjit.zones.guide import tangent_frame
from gmc_drjit.zones.phase import Phase
from gmc_drjit.zones.sampling import TICKS, choose, row_cdf, table_cdf
from gmc_drjit.zones.segment import Stream, collision_mass, event_cdf, node_edges, optical_step, segment


@pytest.fixture(scope='module')
def B():
    if not dr.has_backend(dr.JitBackend.LLVM):
        if os.environ.get('GMC_REQUIRE_DRJIT') == '1':
            pytest.fail('LLVM unavailable')
        pytest.skip('LLVM unavailable')
    threads = dr.thread_count()
    dr.set_thread_count(4)
    yield dr.llvm
    dr.set_thread_count(threads)


def test_shells_and_solar_shadow(B, opt):
    h = np.array([0., 0., .00001, .1, 79.9, 20., 2., 2., 20., 20.])
    tangent = -np.sqrt(h * (2 * opt.radius + h)) / (opt.radius + h)
    mu = np.array([1., 1.e-5, -.001, .3, -.8, -.03, tangent[6] - 2e-6,
                   tangent[7] + 2e-6, tangent[8] - 2e-6, tangent[9] + 2e-6])
    up = np.tile([0., 0., 1.], (len(h), 1))
    d = np.column_stack([np.sqrt(1 - mu**2), mu * 0, mu])
    sh = Shells(opt.z, opt.radius)
    ref = sh.trace(up * (opt.radius + h[:, None]), d)
    atm = Atmosphere(B, opt)
    dv = B.Array3f(d.T.copy())
    ray = Ray(atm, B.Array3f(0, 0, 1), B.Float(h), dv, len(h))
    ids = dr.arange(B.UInt, len(h))
    np.testing.assert_array_equal(np.asarray(ray.ground), ref.ground)
    ds = np.asarray(ray.ds).reshape(len(h), -1)
    dt = np.asarray(ray.length) - ref.length
    tau = np.asarray(ray.total(ray.tau, ids))
    tc, c = ref.cumulative(opt.ext)
    want_t = ref.invert(tc, c, .37 * tc[:, -1:])[0][:, 0] - ref.t0
    t, _ = ray.invert(ids, .37 * ray.total(ray.tau, ids), ray.tau, ray.ext)
    partial, _ = ray.partial(ids, .43 * ray.length)
    want_p, _ = ref.partial(tc, c, (ref.t0 + .43 * ref.length)[:, None])
    trans = np.asarray(atm.sunlight(B.Array3f(0, 0, 1), B.Float(h), dv))
    # Near grazing, an error in the discriminant is amplified by 1/(2 sqrt(D)).
    # For the near-tangent pairs allow 3 m in distance; compare absolute transmission.
    assert np.max(abs(ds - ref.len)) < .003
    assert np.max(abs(dt)) < .003
    assert np.max(abs(np.asarray(t) - want_t)) < .003
    np.testing.assert_allclose(tau, tc[:, -1], rtol=4e-5, atol=3e-6)
    np.testing.assert_allclose(np.asarray(partial), want_p[:, 0], rtol=4e-5, atol=3e-6)
    new_up, new_h = move(B.Array3f(0, 0, 1), B.Float(h), dv, .43 * ray.length, opt.radius)
    points = up * (opt.radius + h[:, None]) + (.43 * ref.length)[:, None] * d
    r = np.linalg.norm(points, axis=1)
    np.testing.assert_allclose(np.asarray(new_up).T, points / r[:, None], atol=2e-7)
    np.testing.assert_allclose(np.asarray(new_h), r - opt.radius, atol=3e-5)
    want = np.where(ref.ground, 0., np.exp(-tc[:, -1]))
    np.testing.assert_allclose(trans, want, rtol=0., atol=1e-5)
    print('shell maxima ds,length,invert,tau,trans', np.max(abs(ds-ref.len)), np.max(abs(dt)),
          np.max(abs(np.asarray(t)-want_t)), np.max(abs(tau-tc[:, -1])), np.max(abs(trans-want)))


def test_lane_flight_prefix_and_ordered_cuts(B, opt):
    # Include exact boundaries, a zero-length flight, tangencies, and both sides of the horizon.
    h = np.repeat(opt.z, 5)
    mu = np.tile([1., 0., -1., -.03, .42], len(opt.z))
    mu[3::5] = -np.sqrt(h[3::5] * (2 * opt.radius + h[3::5])) / (opt.radius + h[3::5])
    args = B.Array3f(0, 0, 1), B.Float(h), B.Array3f(B.Float(np.sqrt(1 - mu**2)), 0, B.Float(mu))
    # One scattering layer forces many equal-mass cuts into one shell.
    sparse = np.zeros_like(opt.sca)
    sparse[5] = opt.sca[5]
    for sca in (opt.sca, sparse):
        atm = Atmosphere(B, replace(opt, sca=sca))
        base = LaneRay(atm, *args)
        fast = LaneRay(atm, *args, skip_empty_prefix=True)
        assert np.asarray(fast.start).max() == base.width - 1
        (tau, mass), (tau2, mass2) = base.totals(), fast.totals()
        assert np.asarray(tau).tobytes() == np.asarray(tau2).tobytes()
        assert np.asarray(mass).tobytes() == np.asarray(mass2).tobytes()
        for half in (1, 3, 8, 20):
            ref = base.invert_masses(mass, half)
            cuts = fast.invert_masses(mass2, half, stream_masses=True)
            for a, b in zip(ref, cuts, strict=True):
                assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def test_packet_cursor_boundaries(B, opt):
    # Start at level boundaries and cross the tangent plateau from above.
    # Compare all five cursor fields, including the state reused at the next cut.
    h = np.repeat(opt.z, 4)
    mu = np.tile([1., 0., -.03, -1.], len(opt.z))
    args = B.Array3f(0, 0, 1), B.Float(h), B.Array3f(B.Float(np.sqrt(1 - mu**2)), 0., B.Float(mu))
    base, fast = (LaneRay(Atmosphere(B, opt, packet_cursor=flag), *args, skip_empty_prefix=True)
                  for flag in (False, True))
    zero = B.Float(0)
    ref = got = (base.start, base.edge(base.start), base.edge(base.start + 1), zero, zero)
    tangent = dr.clip(-base.b, 0., base.length)
    for target in (below(B, tangent), tangent, tangent, base.length):
        ref = base.advance_cursor_overlap(*ref, zero, base.length, target)
        got = fast.advance_cursor_overlap(*got, zero, base.length, target)
        for a, b in zip(ref, got, strict=True):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def wrong(opt, seed=913):
    g = Guide(opt)
    rng = np.random.default_rng(seed)
    g.L = np.exp(rng.normal(0, .9, g.L.shape)) * 1e-5
    g.C[..., 0] = np.exp(rng.normal(0, .9, g.C.shape[:2])) * 1e-5
    return g


def sampling_optics(opt):
    # Independent reference for the uploaded proposal in this fixture (all knots resolvable).
    positive = np.cumsum(np.diff(opt.cdf, axis=1, prepend=0) > 0, axis=1)
    bounds = positive + np.rint(opt.cdf * (TICKS - positive[:, -1:]))
    return replace(opt, mu=opt.mu.astype('f4').astype('f8'), cdf=bounds / TICKS)


@pytest.mark.parametrize('axis,alpha', [([0., 0., 1.], .3), ([.48, -.64, .6], 0.)])
def test_sector_histogram_and_pdf(B, opt, axis, alpha):
    # With a vertical incident ray, integrate the physical sampler in every
    # elevation ring analytically. Compute sector probabilities without Dr.Jit.
    g = wrong(opt)
    sun, x, _ = line_of_sight(opt, 96)
    h = 0.1
    chi = np.arccos(np.clip(np.dot(x, sun) / np.linalg.norm(x), -1., 1.))
    node = (np.abs(H_NODES - h).argmin(), np.abs(CHI_NODES - chi).argmin())
    g.L[node][2:5, :6] = 0
    field = SectorGuide(B, g)
    ph = Phase(B, opt)
    n = 131072
    rng = Stream(B, 7199, dr.arange(B.UInt, n), 0)
    up = B.Array3f(0, 0, 1)
    frac = np.array([.45, .45, .10])
    d, q = field.direction(ph, B.Float(h), up, B.Array3f(axis), B.Array3f(sun), B.Array3f(frac),
                           alpha, rng, n, B.Bool(False))
    dv, q = np.asarray(d).T, np.asarray(q).astype(float)
    ie, ia = g.cell_of(np.broadcast_to(x, (n, 3)), dv, sun)
    hist = np.bincount(ie * 2 * N_AZ + ia, minlength=g.ne * 2 * N_AZ).reshape(g.ne, 2 * N_AZ)
    mass = g.L[node][:, g.half] * g.omega
    dirs, _ = g.cells(x[None], sun)
    weighted = np.zeros_like(mass)
    cuts = [0, *np.searchsorted(g.sin_edges, np.sin(np.deg2rad([-10., 10.]))), g.ne]
    for start, end in zip(cuts, cuts[1:]):
        for j in range(4):
            block = np.s_[start:end, j * 6:(j + 1) * 6]
            centre = (mass[block][..., None] * dirs[0][block]).sum(axis=(0, 1))
            if np.linalg.norm(centre):
                # Stored conditional CDF runs in increasing unsigned azimuth on each half.
                weights = mass[block] if j >= 2 else mass[block][:, ::-1]
                cdf = np.cumsum(weights.ravel()) / weights.sum()
                ranks = np.cumsum(weights.ravel() > 0)
                ticks = ranks + np.rint(cdf * (TICKS - ranks[-1]))
                conditional = (np.diff(ticks, prepend=0) / TICKS).reshape(weights.shape)
                if j < 2:
                    conditional = conditional[:, ::-1]
                weighted[block] = (conditional * weights.sum() *
                                   phase.p11(opt, frac, np.dot(axis, centre) / np.linalg.norm(centre)))
    cell_prob = weighted / weighted.sum()
    mu = g.sin_edges
    delta = phase.rayleigh_delta(opt.depol)
    phase_cdf = frac[0] * (.375 * delta * (mu + mu**3 / 3) + .5 * (1 - delta) * mu)
    for k in (0, 1):
        phase_cdf += frac[k + 1] * np.interp(mu, opt.mu, opt.cdf[k])
    prob = alpha * np.diff(phase_cdf)[:, None] / (2 * N_AZ) + (1 - alpha) * cell_prob
    assert abs(prob.sum() - 1) < 2e-12
    expect = n * prob
    nonempty = expect > 0
    assert not hist[~nonempty].any()
    df = nonempty.sum() - 1
    chi = np.sum(((hist[nonempty] - expect[nonempty])**2) / expect[nonempty])
    np.testing.assert_allclose(q, (alpha * phase.sampling_pdf(sampling_optics(opt), frac, dv @ axis) +
                                   (1 - alpha) * (cell_prob / g.omega)[ie, ia]), rtol=1e-4, atol=2e-7)
    assert abs(chi - df) < 5 * np.sqrt(2 * df)
    z = ((1/q).mean() - g.omega[nonempty].sum()) / ((1/q).std(ddof=1) / np.sqrt(n))
    assert abs(z) < 4
    print('histogram n,chi²,df,area z', n, chi, df, z)


def test_zero_guide_and_mueller(B, opt):
    ph = Phase(B, opt)
    rng = np.random.default_rng(823)
    directions = rng.normal(size=(257, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    wo = np.tile([0., 0., 1.], (len(directions), 1))
    directions[:2] = [[0., 0., 1.], [0., 0., -1.]]
    rows = rng.normal(size=wo.shape)
    frac = np.broadcast_to([.6, .25, .15], wo.shape)
    out = ph.mueller(B.Array3f(rows.T.copy()), B.Array3f(frac.T.copy()), B.Array3f(directions.T.copy()),
                     B.Array3f(wo.T.copy()))
    np.testing.assert_allclose(np.asarray(out).T, phase.row_times_mueller(rows, opt, frac, directions, wo),
                               rtol=5e-5, atol=2e-5)
    sun = B.Array3f(line_of_sight(opt, 96)[0])
    up = B.Array3f(0., 0., 1.)
    field = SectorGuide(B, Guide(opt))
    n = 4096
    d, q = field.direction(ph, B.Float(.1), up, up, sun, B.Array3f(frac[0]), .3,
                           Stream(B, 148, dr.arange(B.UInt, n), 0), n, B.Bool(False))
    np.testing.assert_allclose(np.asarray(q), phase.sampling_pdf(sampling_optics(opt), frac[0], np.asarray(d.z)), rtol=1e-4)


def test_event_ticket_counts(B):
    # Rare volume, zero volume, rare ground, exact ties and empty rows.
    for weights in ([1e-15, 0, 1], [1, 0, 1e-15], [1, 0, 1], [0, 0, 0]):
        v, g = B.Float(weights[:2]), B.Float(weights[-1])
        for ticks in (16, TICKS):
            cdf = event_cdf(B, v, g, v, g, 2, ticks)
            ends = np.asarray(cdf)
            counts = np.diff(ends.astype(int), prepend=0)
            np.testing.assert_array_equal(counts > 0, np.array(weights) > 0)
            assert ends[-1] == (ticks if any(weights) else 0)
            if any(weights):
                tickets = (np.arange(ticks) if ticks == 16 else
                           np.unique(np.r_[ends[counts > 0] - 1, ends[counts > 0] - counts[counts > 0]]))
                j, numerator = choose(B, cdf, B.UInt(0), 3, B.UInt(tickets))
                np.testing.assert_array_equal(np.asarray(numerator), counts[np.asarray(j)])
                if ticks == 16:
                    np.testing.assert_array_equal(np.bincount(np.asarray(j), minlength=3), counts)
                else:
                    np.testing.assert_array_equal(np.unique(np.asarray(j)), np.flatnonzero(counts))
            if min(weights[0], weights[-1]) == 1e-15:
                assert min(counts[0], counts[-1]) == 1
    print('event enumeration: 16 tickets, rare volume/rare ground/tie/empty')


def test_grazing_event_support(B, opt):
    """Double the density so the last stratum needs its reserved ticket."""
    opt = replace(opt, ext=2 * opt.ext, sca=2 * opt.sca)
    h = 2.
    mu = -np.sqrt(h * (2 * opt.radius + h)) / (opt.radius + h) + 1e-6
    ray = Ray(Atmosphere(B, opt), B.Array3f(0, 0, 1), B.Float(h),
              B.Array3f(float(np.sqrt(1 - mu * mu)), 0, float(mu)), 1)
    _, _, _, _, tau, delta, _, _ = node_edges(ray, 1, 16)
    mass = dr.exp(-tau) * collision_mass(delta)
    cdf = event_cdf(B, mass, B.Float(0), mass, B.Float(0), 16)
    p = np.asarray(mass) / np.asarray(mass).sum()
    assert not np.asarray(ray.ground)[0]
    start = np.array([[0., 0., opt.radius + h]])
    direction = np.array([[np.sqrt(1 - mu * mu), 0., mu]])
    ref = Shells(opt.z, opt.radius).trace(start, direction)
    edges = strata(ref, *ref.cumulative(opt.sca_total), 16)
    tau_ref, _ = ref.partial(*ref.cumulative(opt.ext), edges)
    weights = np.exp(-tau_ref[0, :-1]) * -np.expm1(-np.diff(tau_ref[0]))
    np.testing.assert_allclose(p, weights / weights.sum(), rtol=.005)
    assert 0 < p[-1] * TICKS < .5
    j, numerator = choose(B, cdf, B.UInt(0), 17, B.UInt(TICKS - 1))
    assert j[0] == 15
    assert numerator[0] == 1
    print('grazing last physical mass, proposal', p[-1], numerator[0] / TICKS)


def test_conditional_distance_from_layer_boundary(B, opt):
    # After tau=1, the next whole kilometre adds exactly one FP32 ulp of optical depth.
    ext = np.array([1., 2.**-23, 0., 2.**-23])
    thin = replace(opt, z=np.arange(5.), ext=ext, sca=np.stack([ext, 0*ext, 0*ext], axis=1))
    up = B.Array3f(0, 0, 1)
    ray = Ray(Atmosphere(B, thin), up, B.Float(0), up, 1)
    u = B.Float([0, .25, .5, .75, 1 - 2.**-23])
    i = B.UInt(0)
    for hi, thickness in ((2., 2.**-23), (4., 2.**-22), (1.25, 2.**-25)):
        lo, hi = B.Float(1), B.Float(hi)
        delta, start, end = ray.interval_tau(i, lo, hi)
        assert delta[0] == thickness
        distance, layer = ray.invert_interval(i, lo, hi, start, end, optical_step(delta, u))
        t = np.asarray(distance)
        reference = 1 + (-np.log1p(-np.asarray(u, float) * (-np.expm1(-thickness)))) / ext[1]
        reference += (reference >= 2) & (hi[0] > 2)
        np.testing.assert_allclose(t, reference, atol=5e-7, rtol=0)
        assert np.all((t >= 1) & (t < hi[0])) and len(np.unique(t)) == len(t)
        np.testing.assert_array_equal(np.asarray(layer), np.searchsorted(thin.z, t, side='right') - 1)
        assert np.all(ext[np.asarray(layer)] > 0)


def test_guide_cell_corners(B, opt):
    field = SectorGuide(B, wrong(opt))
    indices = np.indices((field.ne, field.na, 2, 2, 2)).reshape(5, -1)
    el, az = (B.UInt(i) for i in indices[:2])
    neg = B.Bool(indices[2].astype(bool))
    u, v = (B.Float(i * (1 - 2.**-23)) for i in indices[3:])
    for up in (B.Array3f(0, 0, 1), B.Array3f(.48, -.64, .6)):
        ex, ey = tangent_frame(up, B.Array3f(.6, .8, 0))
        d = field.in_cell(up, ex, ey, el, az, neg, u, v)
        found = field.cell(up, ex, ey, d)
        for actual, expected in zip(found, (el, az, neg)):
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    print('guide cell/corner/frame comparisons', indices.shape[1] * 2)


def test_near_vertical_frame_and_shell_boundary(B, opt):
    """Check cell ownership near the frame pole and at a radial flight boundary."""
    field = SectorGuide(B, wrong(opt))
    # The Sun lies one FP32 step from the local vertical, so the frame comes from a tiny cross product.
    up = B.Array3f(.6, 0, .8)
    ex, ey = tangent_frame(up, B.Array3f(.59999996, 0, .8))
    assert abs(dr.dot(ex, up)[0]) < 1e-6
    signed = 2 * field.na
    el, az = np.divmod(np.arange(field.ne * signed), signed)
    negative = az < field.na
    folded = np.where(negative, field.na - 1 - az, az - field.na)
    edges = Guide(opt).sin_edges
    sine = B.Float((edges[1:] + edges[:-1])[el] / 2)
    sa, ca = dr.sincos((B.Float(az.astype(np.float32)) + .5) * (np.pi / field.na) - np.pi)
    centre = dr.normalize(sine * up + dr.safe_sqrt(1 - sine * sine) * (ca * ex + sa * ey))
    for actual, expected in zip(field.cell(up, ex, ey, centre), (el, folded, negative)):
        np.testing.assert_array_equal(np.asarray(actual), expected)
    # Lowest, middle and highest variates of both coordinates in every signed cell.
    cells, ky, kx = np.indices((field.ne * signed, 3, 3)).reshape(3, -1)
    e, a = np.divmod(cells, signed)
    neg = a < field.na
    half = np.where(neg, field.na - 1 - a, a - field.na)
    keys = np.array([0., .5, 1 - 2.**-23])
    d = field.in_cell(up, ex, ey, B.UInt(e), B.UInt(half), B.Bool(neg), B.Float(keys[ky]), B.Float(keys[kx]))
    for actual, expected in zip(field.cell(up, ex, ey, d), (e, half, neg)):
        np.testing.assert_array_equal(np.asarray(actual), expected)
    # The largest variate must stay in the shell below the upper integration limit.
    vertical = B.Array3f(0, 0, 1)
    ray = Ray(Atmosphere(B, opt), vertical, B.Float(.1), vertical, 1)
    boundary = len(opt.z) - 3
    distance = opt.z[boundary] - .1
    lo, hi = B.Float(distance - .25), B.Float(distance)
    delta, first, last = ray.interval_tau(B.UInt(0), lo, hi)
    s, layer = ray.invert_interval(B.UInt(0), lo, hi, first, last, optical_step(delta, B.Float(1 - 2.**-23)))
    assert s[0] == np.nextafter(np.float32(hi[0]), np.float32(0))
    assert layer[0] == ray.partial(B.UInt(0), s)[1][0] == boundary - 1
    assert ray.partial(B.UInt(0), hi)[1][0] == boundary

    # Span two layers. The optical depth left at the far end falls entirely in the last layer.
    lo = B.Float(opt.z[boundary - 2] - .1 + .25)
    delta, first, last = ray.interval_tau(B.UInt(0), lo, hi)
    s, layer = ray.invert_interval(B.UInt(0), lo, hi, first, last, optical_step(delta, B.Float(1 - 2.**-23)))
    lengths = np.diff(np.clip(opt.z - .1, lo[0], hi[0]))
    remaining = np.log1p(2.**-23 * np.expm1(lengths @ opt.ext))
    expected = hi[0] - remaining / opt.ext[boundary - 1]
    assert s[0] < hi[0] and layer[0] == boundary - 1
    assert s[0] == pytest.approx(expected, abs=1e-4, rel=0.)


class FixedStream:
    def __init__(self, tickets, floats):
        self.tickets, self.floats = iter(tickets), iter(floats)

    def ticket(self):
        return next(self.tickets)

    def next_float32(self):
        return next(self.floats)


def test_hierarchical_ticket_counts(B):
    # Enumerate the Cartesian product of the two draws. Both empty and sub-tick
    # cells occur inside supported sectors.
    t = 8
    weights = np.array([[1e-8, 1., 0.], [0., .25, .75]])
    inner = B.UInt(table_cdf(np.cumsum(weights, axis=1) / weights.sum(1)[:, None], t).ravel())
    sectors = B.Float([1e-8, 1.])
    outer = row_cdf(B, sectors, sectors > 0, 2, t)
    a, b = np.indices((t, t)).reshape(2, -1)
    group, ng = choose(B, outer, B.UInt(0), 2, B.UInt(a))
    cell, nc = choose(B, inner, group * 3, 3, B.UInt(b))
    bins = np.asarray(group * 3 + cell)
    freq = np.bincount(bins, minlength=6)
    np.testing.assert_array_equal(freq[bins], np.asarray(ng * nc))
    np.testing.assert_array_equal(freq, [1, 7, 0, 0, 21, 35])
    print('64 joint tickets, six cell counts', freq)


def test_direction_density_on_forced_branches(B, opt):
    g = Guide(opt)
    ie = np.searchsorted(g.sin_edges, np.sin(np.deg2rad(8.))) - 1
    ia = 2
    g.L[..., ie, ia] = 1.
    field, ph = SectorGuide(B, g), Phase(B, opt)
    up, sun = B.Array3f(0, 0, 1), B.Array3f(1, 0, 0)
    sign, branch, inside = np.indices((2, 2, 2)).reshape(3, -1)
    last = TICKS - 1
    alpha = .3
    share = np.ceil(np.float32(alpha) * TICKS) / TICKS
    mid = np.mean(g.sin_edges[ie:ie+2])
    rng = FixedStream(
        [B.UInt(sign*last), B.UInt(last), B.UInt(last), B.UInt(0), B.UInt(0), B.UInt(branch*last)],
        [B.Float(last/TICKS), B.Float(last/TICKS), B.Float((1 + inside*mid)/2),
         B.Float(np.where(sign, 1., 0.) + np.where(sign, -1., 1.) * (ia+.5)/(2*N_AZ))])
    d, q = field.direction(ph, B.Float(.1), up, up, sun, B.Array3f(1, 0, 0),
                           alpha, rng, len(sign), B.Bool(False))
    el, az, neg = field.cell(up, *tangent_frame(up, sun), d)
    hit = (np.asarray(el) == ie) & (np.asarray(az) == ia)
    np.testing.assert_array_equal(hit, (branch != 0) | (inside != 0))
    np.testing.assert_array_equal(np.asarray(neg), sign)
    delta = ph.rayleigh_ticks / TICKS
    qp = (.75 * delta * (1 + np.asarray(d.z)**2) + 1 - delta) / (4*np.pi)
    qg = .5 / (np.diff(g.sin_edges.astype('f4'))[ie] * np.pi / N_AZ)
    np.testing.assert_allclose(np.asarray(q), share * qp + (1-share) * hit*qg, rtol=5e-7)


def test_aerosol_cdf_and_direction_endpoints(B, opt):
    grid = [-1., -.8660254, .99999845, 1.]
    cdf = np.array([[0., 1e-8, .75, 1.], [0., .5, .5, 1.]])
    ph = Phase(B, replace(opt, mu=np.array(grid), cdf=cdf, p11=np.ones_like(cdf)))
    assert ph.cdf[0][1] == 1
    U = B.UInt
    for k, fractions in enumerate(([0., 1., 0.], [0., 0., 1.])):
        bounds = np.asarray(ph.cdf[k]).astype(int)
        positive = np.flatnonzero(np.diff(bounds) > 0)
        tickets = np.stack([bounds[positive], bounds[positive + 1] - 1]).ravel()
        selected = np.tile(positive, 2)
        for u in (0., 1 - 2.**-23):
            for axis in (B.Array3f(0, 0, 1), B.Array3f(.48, -.64, .6)):
                rng = FixedStream([U(0), U(TICKS-1), U(tickets)], [B.Float(u), B.Float(.72)])
                d, q = ph.sample(B.Array3f(fractions), axis, rng)
                j = ph.interval(ph.proposal_mu, dr.dot(axis, d))
                np.testing.assert_array_equal(np.asarray(j), selected)
                expect = (np.diff(bounds) / TICKS / np.diff(np.asarray(ph.proposal_mu)) / (2*np.pi))
                np.testing.assert_allclose(np.asarray(q), expect[selected], rtol=3e-7, atol=0)


@pytest.mark.parametrize('elevation', [-4., -9.])
def test_second_segment_weights(B, opt, elevation):
    from test_estimator import second_segment_expectation
    sun, x, old = line_of_sight(opt, 108)
    p = x + 85 * old
    up = p / np.linalg.norm(p)
    ex = sun - np.dot(sun, up) * up
    el = np.deg2rad(elevation)
    d = np.sin(el) * up + np.cos(el) * ex / np.linalg.norm(ex)
    expected = second_segment_expectation(opt, p, d)
    cfg = estimator.Config(opt, sun, p, d, guide=wrong(opt, 5), ref=1e-5, floor=1e-8)
    tr = Tracer(cfg)
    n = 16384
    _, _, ground, (_, h, _, row), keep = segment(tr, dr.arange(B.UInt, n), tr.up0, B.Float(tr.h0),
                                                 tr.d0, B.Array3f(1, 0, 0), B.UInt(1), 2361, 1)
    ground, h = np.asarray(ground), np.asarray(h)
    assert ground.any() == (elevation == -9.)
    assert not np.asarray(keep).all() and np.asarray(keep).any()
    for mask, target in zip((~ground & (h < 20), ~ground & (h >= 20), ground), expected):
        w = np.where(mask & np.asarray(keep), np.asarray(row.x), 0.).astype(float)
        assert abs(w.mean() - target) <= 4 * w.std(ddof=1) / np.sqrt(n)


def check_means(a, b, label):
    a, b = a.astype(float), b.astype(float)
    for scores in (a, b):
        np.testing.assert_allclose(scores[:, 0], scores[:, 1:].sum(1), rtol=9e-7)
        assert np.isfinite(scores).all()
    se = np.hypot(a.std(0, ddof=1)/np.sqrt(len(a)), b.std(0, ddof=1)/np.sqrt(len(b)))
    diff = a.mean(0) - b.mean(0)
    assert np.all(np.abs(diff) <= 4 * se), (label, diff, se)


def numpy_batch(cfg, count, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([estimator.run(cfg, min(1024, count - i), rng)[0] for i in range(0, count, 1024)])


def test_wrong_guide_and_numpy_default(B, opt):
    sun, x, d = line_of_sight(opt, 90)
    guided = estimator.Config(opt, sun, x, d, guide=wrong(opt), ref=1e-5, floor=1e-8)
    plain = estimator.Config(opt, sun, x, d, ref=.25)
    before = estimator.run(plain, 64, np.random.default_rng(729))[0]
    tr = Tracer(guided)
    a = tr.run(8192, 472)[0]
    b = numpy_batch(plain, 8192, 101)
    assert (np.count_nonzero(a, axis=0) > 0).all() and (np.count_nonzero(b, axis=0) > 0).all()
    check_means(a, b, 'wrong guide')
    after = estimator.run(plain, 64, np.random.default_rng(729))[0]
    np.testing.assert_array_equal(before, after)
    plain.max_events = 1
    with pytest.raises(RuntimeError, match='max_events=1'):
        Tracer(plain).run(128, 14)


@pytest.fixture(scope='module', params=[96., 102.])
def twilight_scores(B, opt, guide, request):
    sza = request.param
    sun, x0, d0 = line_of_sight(opt, sza)
    ref = float(guide.radiance(x0[None], d0[None], sun)[0])
    cfg = estimator.Config(opt, sun, x0, d0, guide=guide, ref=ref, floor=ref * 1e-3)
    n = 8192
    a = Tracer(cfg).run(n, 4099)[0]
    b = numpy_batch(cfg, n, 4100)
    return cfg, a, b, sza


def test_twilight_orders(opt, twilight_scores):
    cfg, a, b, sza = twilight_scores
    check_means(a, b, sza)
    # At 102° the entire primary segment is in the geometric shadow: check
    # both endpoints, whose sunward projections are negative. The squared
    # distance to the shadow axis is convex, so its maximum is an endpoint.
    if sza == 102:
        ray = Shells(opt.z, opt.radius).trace(cfg.x0[None], cfg.d0[None])
        ends = np.stack([cfg.x0, cfg.x0 + ray.length[0] * cfg.d0])
        assert np.all(ends @ cfg.sun < 0)
        assert np.max(np.linalg.norm(np.cross(ends, cfg.sun), axis=1)) < opt.radius
        assert not a[:, 1].any() and not b[:, 1].any()
    observable = [0, 2, 3, 5] if sza == 102 else range(6)
    assert np.all(a[:, observable].sum(0) > 0) and np.all(b[:, observable].sum(0) > 0)


def test_supported_config(B, opt):
    cfg = estimator.Config(opt, *line_of_sight(opt, 96))
    Tracer(cfg)
    Tracer(replace(cfg, shells=Shells(opt.z, opt.radius), reference_rotation_deg=45.))


@pytest.mark.parametrize('field,value', [
    ('mode', 'point'), ('nodes', 0), ('nodes', 3), ('shells', object()),
    ('stokes', True), ('components', 4), ('aerosol_direct', True), ('aer_matrix', np.zeros((2, 6, 2))),
    ('alpha_s', 0.), ('alpha_s', 1.1), ('alpha_d', 0.), ('alpha_d', 1.1),
    ('r_min', 0.), ('r_min', 1.1), ('r_min', 1e-50), ('ref', 0.), ('ref', np.inf), ('ref', 1e100), ('ref', 1e-45),
    ('floor', np.nan), ('floor', 1e100),
])
def test_unsupported_settings_rejected(B, opt, field, value):
    cfg = estimator.Config(opt, *line_of_sight(opt, 96))
    # Config is mutable. Exercise the tracer's own checks after construction.
    if field == 'aer_matrix':
        cfg.opt = replace(opt, aer_theta=np.array([0., np.pi]), aer_matrix=value)
    else:
        setattr(cfg, field, value)
    if field in ('mode', 'nodes', 'shells'):
        error = 'E_DRJIT_CONFIG'
    elif field in ('alpha_s', 'alpha_d', 'r_min', 'ref', 'floor'):
        error = 'E_DRJIT_PROBABILITY'
    else:
        error = f'E_ZONES_UNSUPPORTED.*{field}'
    with pytest.raises(ValueError, match=error):
        Tracer(cfg)


def test_edited_coefficients_are_checked(B, opt):
    own = replace(opt, ext=opt.ext.copy())
    cfg = estimator.Config(own, *line_of_sight(own, 96))
    own.ext[:] = 0.
    with pytest.raises(ValueError, match='E_OPTICS'):
        Tracer(cfg)


def test_shells_must_match_optics(B, opt):
    cfg = estimator.Config(opt, *line_of_sight(opt, 96))
    for shells in (Shells(opt.z * 2, opt.radius), Shells(opt.z, opt.radius + 1)):
        with pytest.raises(ValueError, match='E_DRJIT_CONFIG.*shells'):
            Tracer(replace(cfg, shells=shells))


def test_phase_grid_must_stay_increasing_in_float32(B, opt):
    mu = np.insert(opt.mu, len(opt.mu) - 1, 1 - 1e-9)  # rounds to 1 in float32
    bad = replace(opt, mu=mu, p11=np.array([np.interp(mu, opt.mu, v) for v in opt.p11]),
                  cdf=np.array([np.interp(mu, opt.mu, v) for v in opt.cdf]))
    with pytest.raises(ValueError, match='E_DRJIT_PHASE_GRID'):
        Tracer(estimator.Config(bad, *line_of_sight(bad, 96)))


def test_config_is_copied(B, opt):
    own = replace(opt)  # this test changes its optics; keep the shared fixture intact
    cfg = estimator.Config(own, *line_of_sight(own, 96))
    tracer = Tracer(cfg)
    reference, _ = tracer.run(64, 7)
    cfg.stokes, cfg.nodes = True, 4  # changes after construction do not reach the tracer
    cfg.opt.albedo = 0.9
    assert tracer.cfg is not cfg and not tracer.cfg.stokes and tracer.cfg.nodes == 16
    assert tracer.cfg.opt is not cfg.opt and tracer.cfg.opt.albedo == 0.3
    scores, _ = tracer.run(64, 7)
    assert scores.tobytes() == reference.tobytes()


@pytest.mark.parametrize('loop', ['wavefront', 'symbolic', 'chunked:4', 'refill:64'])
def test_zero_paths(B, opt, loop):
    tracer = Tracer(estimator.Config(opt, *line_of_sight(opt, 96)))
    scores, stats = tracer.run(0, 7, loop=loop)
    assert scores.shape == (0, 6) and scores.dtype == np.float32 and stats['segments'] == 0
    empty = B.Array3f(np.empty((3, 0), np.float32))
    assert tracer.run_rays(tracer.up0, tracer.h0, empty, 1., 7, count=0, loop=loop)[0].shape == (0, 6)


@pytest.mark.parametrize('invalid', ['type', 'frame', 'L', 'C', 'ne', 'overflow', 'large L', 'large C', 'negative L'])
def test_guide_grid_rejected(B, opt, guide, invalid):
    g = copy(guide)
    if invalid == 'type':
        g = object()
    elif invalid == 'frame':
        g.frame = 'global'
    elif invalid == 'L':
        g.L = g.L[..., :-1]
    elif invalid == 'C':
        g.C = g.C[:, :-1]
    elif invalid == 'overflow':
        g.C = g.C.copy()
        g.C[..., 0] = 1e100  # finite in float64, infinite in float32
    elif invalid == 'large L':
        g.L = np.full_like(g.L, 3e38)  # finite in float32, but sector sums overflow
    elif invalid == 'negative L':
        g.L = g.L.copy()
        g.L[0, 0, 0, 0] *= -1
    elif invalid == 'large C':
        g.C = g.C.copy()
        g.C[..., 0], g.C[..., 3] = 1e38, 2e38
    else:
        g.ne -= 1
    with pytest.raises(ValueError, match='E_DRJIT_GUIDE'):
        Tracer(estimator.Config(opt, *line_of_sight(opt, 96), guide=g))


def test_backend_and_seed_rejected(B, opt):
    cfg = estimator.Config(opt, *line_of_sight(opt, 96))
    for backend in ('bogus', [], None):
        with pytest.raises(ValueError, match='E_DRJIT_BACKEND'):
            Tracer(cfg, backend=backend)
    tracer = Tracer(cfg)
    for seed in (-1, 2**64, 1.5):
        with pytest.raises(ValueError, match='E_SEED'):
            tracer.run(8, seed)
    tracer.run(8, 2**64 - 1)
    for ref, floor in ((1e-45, None), (1., np.nan)):
        with pytest.raises(ValueError, match='E_REF' if floor is None else 'E_FLOOR'):
            tracer.run_rays(tracer.up0, tracer.h0, tracer.d0, ref, 7, floor=floor, count=8)


@pytest.mark.parametrize('scale', [0., 1.001, np.nan])
def test_directions_must_be_unit_vectors(B, opt, scale):
    tracer = Tracer(estimator.Config(opt, *line_of_sight(opt, 96)))
    for up, d in ((tracer.up0 * scale, tracer.d0), (tracer.up0, tracer.d0 * scale)):
        with pytest.raises(ValueError, match='E_DIRECTION'):
            tracer.run_rays(up, tracer.h0, d, 1., 7, count=8)


def test_path_id_range_guard(B, opt):
    tracer = Tracer(estimator.Config(opt, *line_of_sight(opt, 96)))

    def run(offset, count):
        return tracer.run_rays(tracer.up0, tracer.h0, tracer.d0, 1., 7, offset, count=count)

    for offset, count in ((2**32, 1), (2**32 - 1, 2), (2**32 - 5, 2**31 - 1), (-1, 1)):
        with pytest.raises(ValueError, match='E_ZONES_COUNT'):
            run(offset, count)
    with pytest.raises(ValueError, match='E_ZONES_COUNT'):
        run(np.uint32(2**32 - 1), 2)  # a uint32 sum would wrap to 1
    with pytest.raises(TypeError):
        run(.5, 2)
    scores, _ = run(2**32 - 1, 1)  # the last UInt32 path id is still allowed
    assert scores.shape[0] == 1
