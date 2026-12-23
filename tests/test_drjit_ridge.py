"""The guided ridge kernel on LLVM: cursor, lookups, sampling laws, loops, table files and the NumPy estimator."""
from copy import copy
from dataclasses import replace
import importlib.util
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gmc import estimator, phase
from gmc.guide_patch import PatchGuide, sh9
from gmc.ridge_ref import World, single_scatter
from gmc.scene import patch_line_of_sight
from gmc.surface import Ridge, Saddle

dr = pytest.importorskip('drjit')
from gmc_drjit.ridge import bake as device_bake
from gmc_drjit.ridge import geometry as device_geometry
from gmc_drjit.ridge.bake import Integrator, bake, load_table, save_table
from gmc_drjit.ridge.estimator import Tracer, event_cdf, roulette
from gmc_drjit.ridge.guide import DeviceGuide
from gmc_drjit.ridge.transport import Flight
from gmc_drjit.zones.sampling import TICKS, choose_lane
from gmc_drjit.zones.segment import Stream

B = dr.llvm


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    if not dr.has_backend(dr.JitBackend.LLVM):
        if os.environ.get('GMC_REQUIRE_DRJIT') == '1':
            pytest.fail('LLVM unavailable')
        pytest.skip('LLVM unavailable')
    previous = dr.thread_count()
    dr.set_thread_count(1)
    yield
    dr.set_thread_count(previous)


def vec(a):
    return B.Array3f(np.ascontiguousarray(np.asarray(a, np.float32).T))


def toy(opt):
    # A sunlit atmosphere with visible low and high orders in small samples.
    o = replace(opt, z=np.array([0., .5, 2.]), ext=np.array([.6, .4]),
                sca=np.array([[.32, .10, .02], [.21, .06, .01]]), albedo=.45)
    world = Ridge(o.z, L=5., seam=1., a=5., b=3., Rc=6.)
    sun = np.array([0., 1., 0.])
    p = np.array([0., 3., -.8])
    return estimator.Config(o, sun, p, np.array([.8, 0., .6]), geometry=world, ref=.35, floor=.02)


def project(g):
    """Cell sums of L against the nine harmonics."""
    dirs = np.stack(np.broadcast_arrays(g.cos_c[:, None]*g.az_cos, g.cos_c[:, None]*g.az_sin, g.sin_c[:, None]), -1)
    y = sh9(dirs[..., 0], dirs[..., 1], dirs[..., 2])
    return np.einsum('nea,eak,ea->nk', g.L[:, 0], y, g.omega).reshape(g.C.shape)


def field(cfg):
    w = cfg.geometry
    g = PatchGuide(cfg.opt, w, cfg.sun, [-w.L, -1., w.L], [-w.L, 2., w.L], [0., .5, 2.])
    g.L[:] = np.random.default_rng(14).uniform(.03, .8, g.L.shape)
    g.C[:] = project(g)
    return g


def check_means(a, b, label):
    a, b = np.asarray(a, float), np.asarray(b, float)
    error = np.sqrt(a.var(0, ddof=1)/len(a) + b.var(0, ddof=1)/len(b))
    assert (np.count_nonzero(a, axis=0) > 0).all() and (np.count_nonzero(b, axis=0) > 0).all()
    assert (error > 0).all()
    z = abs(a.mean(0)-b.mean(0))/error
    assert np.all(z <= 4), (label, dict(zip(estimator.ORDERS, z)))


def test_reject_inputs(opt):
    cfg = toy(opt)
    g = field(cfg)
    cfg.guide = g
    matrix = copy(cfg.opt)
    matrix.aer_theta, matrix.aer_matrix = np.array([0., np.pi]), np.array([1., 0., 1., 1., 0., 1.])[None, :, None]*np.ones((2, 6, 2))
    for name, value, code in [('geometry', None, 'E_RIDGE_CONFIG'), ('geometry', Saddle(cfg.opt.z), 'E_RIDGE_CONFIG'),
                              ('geometry', Ridge(cfg.opt.z), 'E_GUIDE_GEOMETRY'),
                              ('sun', np.array([1., 0., 0.]), 'E_GUIDE_SUN'),
                              ('opt', replace(cfg.opt, albedo=.2), 'E_GUIDE_OPTICS'),
                              ('opt', matrix, 'E_RIDGE_CONFIG'),
                              ('stokes', True, 'E_GEOMETRY'), ('components', 4, 'E_GEOMETRY'),
                              ('alpha_g', 0., 'E_DRJIT_PROBABILITY'), ('max_events', 0, 'E_RIDGE_DEPTH'),
                              ('guide', object(), 'E_DRJIT_GUIDE')]:
        bad = copy(cfg)
        setattr(bad, name, value)
        with pytest.raises(ValueError, match=code):
            Tracer(bad)
    with pytest.raises(ValueError, match='E_ALPHA_G'):
        Tracer(replace(cfg, guide=None, alpha_g=.3))
    for name, value, code in [('C', g.C*np.nan, 'E_GUIDE_FIELD'), ('L', -g.L, 'E_GUIDE_FIELD'),
                              ('L', g.L*np.nan, 'E_GUIDE_FIELD'), ('h_nodes', np.array([0., 1., 1.+1.e-12]), 'E_GUIDE_GRID')]:
        cfg.guide = copy(g)
        setattr(cfg.guide, name, value)
        with pytest.raises(ValueError, match=code):
            Tracer(cfg)


@pytest.mark.parametrize('change, code', [
    (dict(loop='wavefront'), 'E_LOOP'), (dict(metrics='yes'), 'E_METRICS'), (dict(count=-1), 'E_COUNT'),
    (dict(seed=-1), 'E_SEED'), (dict(offset=2**32), 'E_ZONES_COUNT'), (dict(count=7), 'E_RAY_SHAPE'),
    (dict(d=np.array([[1., 0., 0.], [1., 1., 0.]])), 'E_DIRECTION'), (dict(h=np.array([.1, -.1], 'f4')), 'E_OBSERVER'),
    (dict(ref=np.array([1., 0.], 'f4')), 'E_REF'),
])
def test_reject_rays(opt, change, code):
    ray = dict(p=np.zeros((2, 3)), h=np.array([.1, .2], 'f4'), d=np.array([[1., 0., 0.], [0., 1., 0.]]),
               ref=np.ones(2, 'f4'), seed=1)
    ray.update(change)
    ray.update(p=vec(ray['p']), d=vec(ray['d']))
    with pytest.raises(ValueError, match=code):
        Tracer(toy(opt)).run_rays(**ray)


def test_cursor(opt):
    cfg = replace(toy(opt), opt=opt, geometry=Ridge(opt.z))
    tr = Tracer(cfg)
    w = cfg.geometry
    # Gap between caps, leading vacuum, buried side, seam crossing and crest graze.
    p = np.array([[-2400, 0, 250], [-5800, 0, 250], [5000, 0, -1000],
                  [1190, 0, 123], [2300, 0, w._profile(2400.)], [0, 0, .125]])
    d = np.array([[1, 0, 0], [1, 0, 0], [-1, 0, 0], [1, 0, .04], [1, 0, 0], [0, 0, 1.]])
    d = (d/np.linalg.norm(d, axis=1)[:, None]).astype('f4').astype(float)
    h = B.Float(w.height(p))
    ray = tr.world.trace(vec(p), h, vec(d))
    flight = Flight(ray, tr.ext, tr.sca)
    ref = w.trace(p, d)
    np.testing.assert_allclose(ray.length, ref.length, rtol=0., atol=.003)
    for flag in ('ground', 'blocked'):
        np.testing.assert_array_equal(getattr(ray, flag), getattr(ref, flag))
    assert ray.blocked[2] and not ray.ground[2] and not ray.blocked[4]
    tau, mass = flight.totals()
    for col, rates in ((tau, opt.ext), (mass, opt.sca_total)):
        np.testing.assert_allclose(col, ref.column(rates), rtol=5e-5, atol=1e-7)
    last, tau_at = flight.start(), B.Float(0)
    for a, b in ((0., .29), (.29, .50), (.50, .83)):
        lo, hi = ray.length*a, ray.length*b
        last, delta = flight.advance(last, lo, hi)
        tau_at += delta
        np.testing.assert_allclose(tau_at, ray.partial(opt.ext, 0, hi), rtol=5e-5, atol=1e-7)
        np.testing.assert_array_equal(last[2], ray.layer_at(hi))
    cs, rates = ref.cumulative(opt.sca_total)
    air = np.asarray(mass) > 0
    for half in (6, 8):
        for k, t in enumerate(flight.mass_cuts(mass, half), 1):
            fraction = k/(half+1)
            native = ray.invert(opt.sca_total, mass*fraction)
            np.testing.assert_allclose(np.asarray(t)[air], np.asarray(native.distance)[air], rtol=0., atol=.003)
            target = cs[:, -1:]*fraction
            actual, _ = ref.partial(cs, rates, np.asarray(t)[:, None])
            np.testing.assert_allclose(actual, target, rtol=5e-5, atol=1e-7)
            # On the symmetric two-cap ray, exactly 1/3 falls on a vacuum
            # plateau. Its inverse jumps between endpoints across precisions.
            if half == 6:
                expected, _ = ref.invert(cs, rates, target)
                np.testing.assert_allclose(np.asarray(t)[air], expected[air, 0], rtol=2e-5, atol=.003)
    # Conditional target after a gap, using only interval-local depth.
    lo, hi = .41*ray.length, .91*ray.length
    start, _ = flight.advance(flight.start(), B.Float(0), lo)
    _, delta = flight.advance(start, lo, hi)
    t, layer = flight.invert(start[0], lo, hi, .35*delta)
    expected = ray.invert(opt.ext, ray.partial(opt.ext, 0, lo)+.35*delta)
    air = np.asarray(delta) > 0
    np.testing.assert_allclose(np.asarray(t)[air], np.asarray(expected.distance)[air], atol=.003, rtol=2e-5)
    np.testing.assert_array_equal(np.asarray(layer)[air], np.asarray(expected.layer)[air])


def test_lookups(opt):
    cfg = toy(opt)
    g = field(cfg)
    # Encode every node and signed cell uniquely; C is independently nonconstant.
    g.L[:] = np.arange(g.L.size).reshape(g.L.shape)
    g.C[..., 1:4] = 1e20
    device = DeviceGuide(B, g, cfg.opt, (-10., 10.))
    xy = np.array([[-7., -7.], [-3., -1.5], [2.5, 2.5], [2., 3.5], [8., 8.]])
    h = np.array([0., .25, 1.25, .5, 3.])
    p = np.column_stack([xy, np.zeros(len(h))])
    p[:, 2] = h-g.world.height(p)
    d = np.broadcast_to(np.array([.6, .8, 0.]), p.shape)
    np.testing.assert_array_equal(device.node(vec(p), B.Float(h)), g._node(p, g.sun)[0])
    np.testing.assert_array_equal(device.radiance(vec(p), B.Float(h), vec(d)), g.radiance(p, d, g.sun))
    src, mean = g.source(p, d, g.sun)
    np.testing.assert_allclose(device.source(vec(p), B.Float(h), vec(d)), src, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(device.mean(vec(p), B.Float(h)), mean, rtol=1e-5, atol=1e-7)


def test_tickets_and_rectangles(opt):
    cfg = toy(opt)
    tr = Tracer(cfg)
    g = field(cfg)
    g.L[0, 0, :3, :2] = 0
    tiny = 256
    tickets = dr.arange(B.UInt, tiny)
    for bands in ((-10., 10.), (-10., -3., 3., 10.)):
        dev = DeviceGuide(B, g, cfg.opt, bands)
        frame = dev.frame(B.Float(4), B.Float(1))
        frac = tr.phase.fractions(B.UInt(1))
        cdf = dev.sectors(tr.phase, B.UInt(0), frame, vec(cfg.d0), frac)
        event = [B.Float(x) for x in (1e-15, 0., .85, .15)]
        proposal = [B.Float(x) for x in (0, 0, .01, 1)]
        events = event_cdf(B, event, proposal, .3, B.Bool(False), ticks=tiny)
        assert events[0][0] >= 1  # rare physical event reserved
        for bounds, scale in ((events, 1), (cdf, TICKS//tiny)):
            picked, counts = choose_lane(B, bounds, tickets*scale)
            actual = np.bincount(np.asarray(picked), minlength=len(bounds))
            stops = np.array([v[0] for v in bounds])
            np.testing.assert_array_equal(actual, np.diff((stops+scale-1)//scale, prepend=0))
            np.testing.assert_array_equal(counts, np.diff(stops, prepend=0)[np.asarray(picked)])
        quadrant = dev.na//4
        for sec in range(dev.nsector):
            ie, ia = dev.pick_cell(B.UInt(0), B.UInt(sec), tickets*(TICKS//tiny))
            inner = (np.asarray(ie)-dev.rows[sec])*quadrant + np.asarray(ia)%quadrant
            start, width = dev.starts[sec], dev.widths[sec]
            stops = np.asarray(dev.within)[start:start+width].astype('int64')
            np.testing.assert_array_equal(np.bincount(inner, minlength=width),
                                          np.diff((stops+TICKS//tiny-1)//(TICKS//tiny), prepend=0))
        el, az = (B.UInt(v) for v in np.indices(g.omega.shape).reshape(2, -1))
        pdf = np.asarray(dev.cell_pdf(B.UInt(0), cdf, el, az), float)
        assert abs(np.dot(pdf, g.omega.ravel())-1) < 2e-6
        # A redrawn point always lies in its cell, for draws at the corners of the enlarged rectangle too.
        for u, v in ((0., 0.), (.9999999, 0.), (0., .9999999), (.5, .5)):
            stream = Stream(B, 5, dr.arange(B.UInt, g.omega.size), B.UInt(0), 9)
            d, ok = dev.reject_cell(frame, el, az, B.Float(u), B.Float(v), stream)
            ie, ia, _, _ = dev.angular(frame, d)
            assert np.all(np.asarray(ok))
            np.testing.assert_array_equal(ie, el)
            np.testing.assert_array_equal(ia, az)


def test_direction_density_integrates_to_one(opt):
    cfg = toy(opt)
    g = field(cfg)
    g.L[:, 0, :3, :2] = 0
    dev, ph = DeviceGuide(B, g, cfg.opt, ground=True), Tracer(cfg).phase
    n = 200000
    i = dr.arange(B.UInt, n)
    p, h = B.Array3f(4, 1, 0), B.Float(.5)
    d, q = dev.direction(ph, p, h, vec(cfg.d0), ph.fractions(B.UInt(1)), .3, Stream(B, 81, i, B.UInt(0)), B.Bool(False),
                         Stream(B, 81, i, B.UInt(0), 0xFFFFFFFE))
    inv = 1/np.asarray(q, float)
    assert abs(inv.mean()-4*math.pi) < 4*inv.std(ddof=1)/np.sqrt(n)
    # Ground reflection: the factor turns the drawn law back into the cosine law.
    normal = np.asarray(dev.frame(p.x, p.y)[0]).ravel()
    rng = Stream(B, 82, i, B.UInt(0))
    d, factor = dev.ground_direction(p, .3, (rng.next_float32(), rng.next_float32()), Stream(B, 82, i, B.UInt(0), 0xFFFFFFFF),
                                     B.Bool(False))
    cos, w = normal @ np.asarray(d, float), np.asarray(factor, float)
    assert cos.min() > -1e-6
    for value, want in ((w, 1.), (w*cos, 2/3), (w*cos**2, 1/2)):
        assert abs(value.mean()-want) < 4*value.std(ddof=1)/np.sqrt(n)


def test_phase_and_vacuum(opt):
    cfg = toy(opt)
    tr = Tracer(cfg)
    ph = tr.phase
    np.testing.assert_array_equal(np.asarray(ph.fractions(B.UInt(tr.world.n))), np.zeros((3, 1)))
    i = dr.arange(B.UInt, 768)
    frac = ph.fractions(i % 2)
    rng = Stream(B, 4871, i, B.UInt(0))
    axis = vec(cfg.d0)
    direction, q = ph.sample(frac, axis, rng)
    mu = dr.clip(dr.dot(axis, direction), -1., 1.)
    np.testing.assert_allclose(q, ph.density(frac, mu), rtol=1e-5, atol=2e-7)
    assert np.all(np.asarray(q) > 0)
    # Independent density using the quantized aerosol bin masses and species
    # tickets of the proposal. The physical Mueller matrix retains its own grid.
    x, xy = (np.asarray(v, float)/TICKS for v in ph.species_bounds(frac))
    grid = np.asarray(ph.proposal_mu, float)
    cosines = np.asarray(mu, float)
    intervals = (np.searchsorted(grid[1:-1], cosines, side='right'))
    ray = .75*(ph.rayleigh_ticks/TICKS)*(1+cosines**2)+1-(ph.rayleigh_ticks/TICKS)
    want = x*ray/(4*math.pi)
    for weight, cdf in zip((xy-x, 1-xy), ph.cdf):
        density = np.diff(np.asarray(cdf, float))/(TICKS*np.diff(grid)*2*math.pi)
        want += weight*density[intervals]
    np.testing.assert_allclose(q, want, rtol=1e-5, atol=2e-7)
    row = np.array([1., .2, -.1])
    wi, wo = -np.asarray(direction).T.astype(float), -np.broadcast_to(cfg.d0, (len(q), 3))
    expected = phase.row_times_mueller(row, cfg.opt, np.asarray(frac).T, wi, wo)
    got = np.asarray(ph.mueller(vec(row), frac, -direction, -axis)).T
    assert np.max(abs(expected-got)/np.max(abs(expected), axis=1)[:, None]) <= 2e-5


def test_analytic_direct(opt):
    ext, sca, thickness, mu = .7, .36, 1.9, .5
    o = replace(opt, z=np.array([0., 2.]), ext=np.array([ext]), sca=np.array([[sca, 0, 0]]), albedo=0.)
    cfg = estimator.Config(o, np.array([0., np.sqrt(1-mu*mu), mu]), np.array([0., 0., .1]),
                           np.array([0., 0., 1.]), geometry=Ridge(o.z, a=1e7, b=1e7, L=10, seam=10))
    rate = ext*(1/mu-1)
    exact = (sca*phase.rayleigh_p11(mu, o.depol)/(4*math.pi) *
             np.exp(-ext*thickness/mu)*np.expm1(rate*thickness)/rate)
    for nodes in (4, 16):
        samples = Tracer(replace(cfg, nodes=nodes)).run(2048, 7248)[0][:, 1].astype(float)
        assert abs(samples.mean()-exact) <= 4*samples.std(ddof=1)/np.sqrt(len(samples))


def test_ground_and_side(opt):
    cfg = toy(opt)
    o = replace(cfg.opt, ext=np.zeros(2), sca=np.zeros((2, 3)))
    p = np.array([[0., 3., -.8], [0., 6., -4.]])
    d = np.array([[0., 0., -1.], [0., -1., 0.]])
    for albedo in (0., .45):
        tr = Tracer(replace(cfg, opt=replace(o, albedo=albedo), r_min=1.))
        ids = dr.arange(B.UInt, 514)
        launch = dr.gather(B.Array3f, vec(p), ids%2)
        height = dr.gather(B.Float, B.Float(cfg.geometry.height(p)), ids%2)
        view = dr.gather(B.Array3f, vec(d), ids%2)
        vol, score, ground, (_, h, dn, row), keep = tr.segment_lane(
            ids, launch, height, view, B.Array3f(1, 0, 0), B.UInt(0), 2197, B.UInt(0), 1., 0.)
        normal = cfg.geometry.up(p[:1])[0]
        assert np.all(np.asarray(vol) == 0)
        np.testing.assert_allclose(np.asarray(score)[::2], albedo*np.dot(normal, cfg.sun)/math.pi, rtol=2e-6)
        assert np.all(np.asarray(score)[1::2] == 0) and not np.any(np.asarray(keep)[1::2])
        assert np.all(np.asarray(ground)[::2]) and not np.any(np.asarray(ground)[1::2])
        np.testing.assert_allclose(np.asarray(row.x)[::2], albedo, rtol=2e-6)
        assert np.all(np.asarray(h)[::2] == 0)
        cos = np.asarray(dn).T[::2] @ normal
        assert np.all(cos >= 0) and abs(cos.mean()-2/3) < 4*cos.std(ddof=1)/np.sqrt(len(cos))
        np.testing.assert_allclose(np.linalg.norm(np.asarray(dn).T, axis=1), 1., atol=2e-6, rtol=0.)


def test_roulette():
    row = B.Array3f(.7, .1, -.2)
    for imp in (0., .125, .126, .7, 2.):
        out, keep = roulette(B, row, B.Float(imp), .01, dr.arange(B.UInt, 256), ticks=256)
        assert np.count_nonzero(keep) == math.ceil(256*np.clip(imp, .01, 1.))
        np.testing.assert_allclose(np.asarray(dr.select(keep, out, 0.)).mean(1, dtype=float),
                                   np.asarray(row)[:, 0], rtol=2e-6)


def test_loops_offset_and_changed_cell(opt):
    cfg = toy(opt)
    g = field(cfg)
    cfg = replace(cfg, guide=g, alpha_d=1., ref=.5)
    tr = Tracer(cfg)
    n, seed, offset = 4096, 3901, 109
    a, sa = tr.run(n, seed, offset, loop='symbolic', validate=True)
    b, sb = tr.run(n, seed, offset, loop='refill:123')
    parts = [tr.run(size, seed, offset+lo, loop='refill:97', validate=True)
             for lo, size in ((0, 3107), (3107, n-3107))]
    assert a.tobytes() == b.tobytes() == np.concatenate([x for x, _ in parts]).tobytes()
    assert sa['segments'] == sb['segments'] == sum(s['segments'] for _, s in parts)

    # Refill must also reload each root's Cartesian launch and roulette scale.
    h = np.linspace(.05, 1.9, 63, dtype='f4')
    p = np.repeat(cfg.x0[None], len(h), axis=0)
    p[:, 2] = h-cfg.geometry.height(p)+p[:, 2]
    arguments = (vec(p), B.Float(h), vec(cfg.d0), B.Float(.25+h), seed, offset)
    wide, _ = tr.run_rays(*arguments, loop='symbolic')
    refill, _ = tr.run_rays(*arguments, loop='refill:13', validate=True)
    assert wide.tobytes() == refill.tobytes()

    # Record actual L lookups independently of the scores. With a pure phase
    # direction, one changed L entry can only affect roulette on visiting roots.
    class Observe(Tracer):
        def segment_lane(self, path_id, *args, **kwargs):
            self.root = path_id-offset
            return super().segment_lane(path_id, *args, **kwargs)

    obs = Observe(cfg)
    dev = obs.guide
    seen = dr.zeros(B.UInt, g.L.size)
    touched = dr.zeros(B.UInt, n)
    changed = None

    def record(p, h, d):
        el, az, _, _ = dev.angular(dev.frame(p.x, p.y), d)
        cell = (dev.node(p, h)*dev.ne+el)*dev.na+az
        if changed is None:
            dr.scatter_inc(seen, cell)
        else:
            dr.scatter_reduce(dr.ReduceOp.Add, touched, B.UInt(1), obs.root, active=cell == changed)
        return dr.gather(B.Float, dev.L, cell)

    dev.radiance = record
    obs.run(n, seed, offset, loop='symbolic')
    changed = int(np.asarray(seen).argmax())
    observed, _ = obs.run(n, seed, offset, loop='symbolic')
    assert observed.tobytes() == a.tobytes()
    g.L.ravel()[changed] *= .001
    mutant, _ = Tracer(cfg).run(n, seed, offset, loop='refill:97')
    clean = np.asarray(touched) == 0
    assert clean.any() and (~clean).any() and np.any(mutant[~clean] != a[~clean])
    assert mutant[clean].tobytes() == a[clean].tobytes()


def test_wrong_guides(opt):
    cfg = toy(opt)
    a, _ = Tracer(cfg).run(12288, 2761)
    for i, wrong in enumerate(('zero', 'reversed', 'single')):
        g = field(cfg)
        if wrong == 'zero':
            g.L.fill(0.)
        elif wrong == 'reversed':
            g.L[:] = np.roll(1+g.az_cos, len(g.az_cos)//2)
        else:
            g.L.fill(0.)
            g.L[:, :, 1, 7] = 2.
        g.C = project(g)
        proposal = replace(cfg, guide=g, ref=.35, floor=.1, r_min=.3)
        scores, _ = Tracer(proposal).run(12288, 6239+i)
        check_means(a, scores, wrong)


@pytest.fixture(scope='module')
def baked(opt):
    """A small table for a sunlit observer on the slope, where a short run reaches every order."""
    world = Ridge(opt.z)
    p = np.array([0., 1800., 0.])
    p[2] += .1-world.height(p)
    sun, _, d = patch_line_of_sight(102, 90., .1, 20.25, 180.)
    g = PatchGuide(opt, world, sun, [-world.L, 0., world.L], [-world.L, p[1], world.L], [0., 10., 80.])
    return bake(B, g), p, d


def test_numpy_and_kernel_agree_with_the_baked_table(opt, baked):
    g, p, d = baked
    ref = float(g.radiance(p[None], d[None], g.sun)[0])
    cfg = estimator.Config(opt, g.sun, p, d, geometry=g.world, guide=g, ref=ref, floor=ref*.001)
    rng = np.random.default_rng(6917)
    cpu = np.concatenate([estimator.run(cfg, 256, rng)[0] for _ in range(20)])
    for alpha_g in (None, .3):
        check_means(cpu, Tracer(replace(cfg, alpha_g=alpha_g)).run(6144, 9001)[0], f'alpha_g={alpha_g}')
    check_means(cpu, Tracer(replace(cfg, guide_orders=1)).run(20000, 9002)[0], 'guide_orders=1')
    check_means(cpu, Tracer(replace(cfg, guide=None, ref=.25, floor=0.)).run(40000, 77)[0], 'unguided')


def test_bake_starts_from_single_scattering(opt, monkeypatch):
    """The directly lit field converges to the separate quadrature as the strata per ray increase."""
    o = replace(opt, albedo=0.)
    world = Ridge(o.z)
    g = PatchGuide(o, world, patch_line_of_sight(96, 90)[0], h_nodes=[0., 1., 8., 25., 80.])
    ids = np.random.default_rng(12).integers(0, g.n_nodes*g.omega.size, 400)
    engine = Integrator(B, g)
    p, h, d = engine.rays(B.UInt(ids))
    x, view = np.asarray(p, float).T, np.asarray(d, float).T
    x[:, 2] += np.asarray(h, float) - world.height(x)
    want = np.array([single_scatter(a, b, 90, 6, World(), o) for a, b in zip(x, view)])
    bright = want > 1e-3*want.max()
    assert bright.sum() > 100
    for nodes, median, total in ((device_bake.BAKE_NODES, .04, .03), (512, .002, .002)):
        monkeypatch.setattr(device_bake, 'BAKE_NODES', nodes)
        got = np.asarray(engine.prepare(p, h, d).direct, float)
        assert np.median(abs(got[bright]/want[bright]-1)) < median
        assert abs(got.sum()/want.sum()-1) < total


def test_bake_projects_and_adds_orders(opt, baked):
    g, p, d = baked
    engine = Integrator(B, g)
    L = np.random.default_rng(41).random(g.L.shape, dtype='f4')
    other = copy(g)
    other.L = L
    np.testing.assert_allclose(np.asarray(engine.project(B.Float(L.ravel()))).reshape(g.C.shape), project(other),
                               rtol=0, atol=2e-6*L.max()*4*math.pi)
    # The deterministic radiance with the baked moments is close to the unguided Monte Carlo sum of all orders.
    launch, h, view = vec(p[None]), B.Float(.1), vec(d[None])
    total = float(engine.integrate(launch, h, view, engine.prepare(launch, h, view), B.Float(g.C.ravel()))[0])
    cfg = estimator.Config(opt, g.sun, p, d, geometry=g.world, ref=.25)
    score = Tracer(cfg).run(40000, 78)[0][:, 0]
    assert abs(total/score.mean()-1) < .15
    assert float(engine.prepare(launch, h, view).direct[0]) < total
    with pytest.raises(ValueError, match='E_GUIDE_BAKE'):
        bake(B, copy(g), 'self5')


def test_table_file_round_trip(opt, baked, tmp_path):
    g, p, d = baked
    path = tmp_path/'table.npz'
    save_table(path, g)
    back = load_table(path, opt, Ridge(opt.z), g.sun)
    assert back.L.tobytes() == g.L.tobytes() and back.C.tobytes() == g.C.tobytes() and back.kind == g.kind
    cfg = estimator.Config(opt, g.sun, p, d, geometry=g.world, guide=g, ref=1e-3, floor=1e-6)
    assert Tracer(cfg).run(500, 3)[0].tobytes() == Tracer(replace(cfg, guide=back)).run(500, 3)[0].tobytes()
    other_sun = patch_line_of_sight(103, 90)[0]
    for args, word in (((replace(opt, albedo=.1), Ridge(opt.z), g.sun), 'optics'),
                       ((opt, Ridge(opt.z, Rc=6000.), g.sun), 'world'), ((opt, Ridge(opt.z), other_sun), 'sun')):
        with pytest.raises(ValueError, match=f'E_GUIDE_FILE.*{word}'):
            load_table(path, *args)
    whole = path.read_bytes()
    for broken in (b'', whole[:1000], b'\x93NUMPY' + whole[6:]):
        path.write_bytes(broken)
        with pytest.raises(ValueError, match='E_GUIDE_FILE.*readable'):
            load_table(path, opt, Ridge(opt.z), g.sun)
    np.savez(path, L=g.L)
    with pytest.raises(ValueError, match='E_GUIDE_FILE.*readable'):
        load_table(path, opt, Ridge(opt.z), g.sun)
    with pytest.raises(ValueError, match='E_GUIDE_BAKE'):
        save_table(path, PatchGuide(opt, Ridge(opt.z), g.sun))


def test_completion_and_failure(opt, monkeypatch):
    cfg = toy(opt)
    tr = Tracer(cfg)
    first, _ = tr.run(279, 8396)
    cfg.opt.albedo, cfg.x0[2] = 0., 1.  # the tracer keeps its own copies
    scores, stats = tr.run(279, 8396, loop='refill:37', validate=True)
    assert scores.tobytes() == first.tobytes()
    cfg = toy(opt)
    assert stats['segments'] == stats['events'] >= len(scores)
    np.testing.assert_allclose(scores[:, 0], scores[:, 1:].sum(1), rtol=2e-6, atol=0.)
    tr = Tracer(replace(cfg, r_min=1., max_events=1))
    with pytest.raises(RuntimeError, match='max_events=1'):
        tr.run(12, 3950)
    tr = Tracer(cfg)
    original = tr.segment_lane

    def nonfinite(path_id, *args, **kwargs):
        v, g, hit, state, keep = original(path_id, *args, **kwargs)
        return dr.select(path_id == 5, float('nan'), v), g, hit, state, keep

    monkeypatch.setattr(tr, 'segment_lane', nonfinite)
    with pytest.raises(RuntimeError, match='E_RIDGE_NONFINITE'):
        tr.run(29, 1701)


def test_layer_table_equals_binary_search(opt):
    Ray, Ridge = device_geometry.Ray, device_geometry.Ridge
    uneven = np.r_[np.linspace(0, 30, 121), np.linspace(31, 80, 41)].astype('f4')
    for z in (uneven, np.asarray(opt.z, 'f4')):
        plain, table = Ridge(B, z), Ridge(B, z, layer_lut=True)
        assert table.lut is not None
        h = np.r_[z, np.nextafter(z, -1), np.nextafter(z, np.float32(1e9)), np.random.default_rng(3).uniform(-1, 90, 20000)]
        h = np.r_[h, np.arange(4097) / table.lut_scale].astype('f4')
        for left in (False, True):
            a, b = (np.asarray(Ray._layer(SimpleNamespace(world=w), B.Float(h), B.Bool(left))) for w in (plain, table))
            assert np.array_equal(a, b)


def test_picture_example(tmp_path, monkeypatch, capsys):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('ridge_example', root/'bin/ridge.py')
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    table = tmp_path/'table.npz'

    def run(*extra):
        monkeypatch.setattr('sys.argv', ['ridge.py', '--tree', str(root/'examples/layers'), '--out', str(tmp_path), '--table',
                                         str(table), '--guide', 'guided-1pass', '--shadow-step', '40', '--size', '12', '8', '--spp', '40', *extra])
        example.main()
        return (tmp_path/'ridge.csv').read_text()

    first = run()
    assert table.exists() and run() == first  # the stored table gives the same picture
    values = np.array([line.split(',')[2:] for line in first.splitlines()[1:]], float)
    assert values.shape == (96, 4) and (values[:, 2] > 0).all() and (values[:, 3] > 0).all()
    sky, down = values[values[:, 1] > 2], values[values[:, 1] < -5]
    assert sky[:, 2].mean() > 3*down[:, 2].mean()
    monkeypatch.setattr(example, 'PatchGuide', lambda opt, world, *a: seen.append(world) or PatchGuide(opt, world, *a))
    seen = []
    table.unlink()
    assert run('--world', 'saddle') != first and seen[0].L == seen[0].seam == 1200.
    assert (tmp_path/'ridge.png').read_bytes().startswith(b'\x89PNG\r\n')
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        run('--sza', '100')
    assert stop.value.code == 2 and 'E_GUIDE_FILE' in capsys.readouterr().err
