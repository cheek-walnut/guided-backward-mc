"""Guided Monte Carlo on a ridge world in one Dr.Jit kernel, with per-path scores."""
import copy
from dataclasses import replace
import math
import operator

import drjit as dr
import numpy as np

from gmc.guide_patch import PatchGuide, world_fields
from gmc.optics import validate_coefficients
from gmc.surface import Ridge as HostRidge
from ..zones.bookkeeping import parse_loop
from ..zones.estimator import DEFAULT_LOOP
from ..zones.geometry import below
from ..zones.loops import refill, symbolic
from ..zones.phase import FOUR_PI, Phase, rotate
from ..zones.sampling import TICKS, choose_lane, lane_block_sum, row_cdf_lane
from ..zones.segment import Stream, collision_mass, merge_cuts_lane, optical_step
from .bake import backend as get_backend, read
from .geometry import Ridge
from .guide import DeviceGuide
from .transport import Flight


CUDA_MAX_PATHS = 16_000_000


def select_register(index, registers):
    value = registers[0]
    for j, other in enumerate(registers[1:], 1):
        value = dr.select(index == j, other, value)
    return value


def event_cdf(B, physical, proposal, alpha, off, *, ticks=TICKS):
    masses = physical
    if proposal is not None:
        total, gsum = lane_block_sum(physical), lane_block_sum(proposal)
        use = (gsum > 0) & ~off
        # Computing the analogue share directly also preserves tiny positive alpha.
        a, w = dr.select(use, alpha, 1.), dr.select(use, 1-alpha, 0.)
        total, gsum = dr.select(total > 0, total, 1.), dr.select(gsum > 0, gsum, 1.)
        masses = [a*(x/total) + w*(y/gsum) for x, y in zip(physical, proposal)]
    support = [(x > 0) | (y > 0) for x, y in zip(physical, masses)]
    return row_cdf_lane(B, masses, support, ticks)


def roulette(B, row, importance, r_min, ticket, *, ticks=TICKS):
    stop = B.UInt(dr.ceil(dr.clip(importance, r_min, 1.)*ticks))
    return row / (B.Float(stop) / ticks), (row.x > 0) & (ticket < stop)


def ground_normal(B, world, p):
    r = abs(p.x)
    fx = dr.select(r <= world.seam, 2*p.x/world.a2, dr.sign(p.x)*(world.crest-r)/world.Rc)
    return dr.normalize(B.Array3f(-fx, 2*p.y/world.b2, 1))


def checked_config(cfg):
    """Return a private copy of the Config, or raise if the ridge kernel cannot honour it."""
    # Later changes to the caller's objects must not reach run(). The guide is uploaded once and needs no copy.
    cfg = replace(cfg, **{k: copy.deepcopy(getattr(cfg, k)) for k in ('opt', 'geometry', 'sun', 'x0', 'd0')})
    validate_coefficients(cfg.opt)
    if not isinstance(cfg.geometry, HostRidge):
        raise ValueError('E_RIDGE_CONFIG: expected Config.geometry to be a gmc.surface.Ridge '
                         '(an open saddle is a Ridge with seam >= L)')
    if cfg.opt.aer_matrix is not None:
        raise ValueError('E_RIDGE_CONFIG: aerosol scattering matrices are not implemented')
    if not 0 < cfg.max_events < 65536 or int(cfg.max_events) != cfg.max_events:
        raise ValueError('E_RIDGE_DEPTH: expected a 16-bit event limit')
    if (not all(0 < np.float32(x) <= 1 for x in (cfg.r_min, cfg.alpha_s, cfg.alpha_d))
            or cfg.alpha_g is not None and not 0 < np.float32(cfg.alpha_g) <= 1
            or not np.isfinite(np.float32(cfg.ref)) or np.float32(cfg.ref) <= 0
            or not np.isfinite(np.float32(cfg.floor)) or cfg.floor < 0):
        raise ValueError('E_DRJIT_PROBABILITY: expected mixture shares in (0, 1], a positive reference and a '
                         'nonnegative floor in float32')
    if np.shape(cfg.sun) != (3,) or not np.isclose(np.linalg.norm(cfg.sun), 1., atol=1e-7, rtol=0.):
        raise ValueError('E_DIRECTION: the sun must be a finite unit vector')
    if cfg.guide is None:
        if cfg.alpha_g is not None:
            raise ValueError('E_ALPHA_G: guided ground reflections need a table')
    else:
        if not isinstance(cfg.guide, PatchGuide):
            raise ValueError('E_DRJIT_GUIDE: expected a gmc.guide_patch.PatchGuide')
        cfg.guide.check_world(cfg.geometry)
        cfg.guide.check_sun(cfg.sun)
    return cfg


class Tracer:
    """Upload the optics, the world and the guide table once. Input is a gmc.estimator.Config with a Ridge geometry."""

    def __init__(self, cfg, backend='llvm', *, bands=(-10., 10.)):
        cfg = checked_config(cfg)
        self.cfg, self.backend = cfg, backend
        B = self.B = get_backend(backend)
        self.world = Ridge(B, cfg.opt.z, **world_fields(cfg.geometry), layer_lut=True)
        self.ext, self.sca = (B.Float(np.r_[v, 0]) for v in (cfg.opt.ext, cfg.opt.sca_total))
        self.solar_ext = B.Float(cfg.opt.ext)
        mu = np.asarray(cfg.opt.mu, dtype=np.float32)
        if (not all(np.isfinite(np.asarray(a)).all() for a in (self.ext, self.sca)) or not np.all(np.diff(mu) > 0)
                or not all(np.isfinite(np.asarray(v, dtype=np.float32)).all()
                           for v in (cfg.opt.p11, cfg.opt.cdf, cfg.opt.albedo, cfg.opt.depol))):
            raise ValueError('E_RIDGE_OPTICS: coefficients or phase tables do not fit float32')
        self.phase = Phase(B, cfg.opt)
        # A zero-width stratum and a missed ray can both own the vacuum sentinel.
        self.phase.f = [dr.concat([f, B.Float(0)]) for f in self.phase.f]
        self.guide = None
        if cfg.guide is not None:
            self.guide = DeviceGuide(B, cfg.guide, cfg.opt, bands, ground=cfg.alpha_g is not None)
        dr.eval(self.sca, self.ext, self.solar_ext, *self.phase.f)
        self._sun = tuple(map(float, cfg.sun))
        self._test_fault = None  # used by the loop tests

    @property
    def sun(self):
        return self.B.Array3f(*self._sun)

    def sunlight(self, p, h, active):
        B = self.B

        def trace(p, h):
            ray = self.world.trace(p, h, self.sun)
            return dr.if_stmt((), ~ray.blocked,
                              lambda: dr.exp(-ray.column(self.solar_ext, unroll=1)),
                              lambda: B.Float(0), mode='symbolic')

        return dr.if_stmt((p, h), active, trace, lambda p, h: B.Float(0), mode='symbolic')

    def segment_lane(self, path_id, p, h, d, row, na, seed, depth, ref, floor, *, skip_zero_shells=True):
        B, cfg, guide, phase = self.B, self.cfg, self.guide, self.phase
        # The upper half of this Philox word is reserved for a future branch ID.
        key_depth = (B.UInt(0) << 16) | depth
        rng = Stream(B, seed, path_id, key_depth)
        ray = self.world.trace(p, h, d)
        flight = Flight(ray, self.ext, self.sca)
        total_tau, mass = flight.totals()
        n = cfg.nodes
        half = n // 2
        by_length = tuple(ray.length * ((k+1)/half) for k in range(half-1)) + (ray.length,)
        edges = merge_cuts_lane(B, by_length, flight.mass_cuts(mass, half))

        def stratum(s, lo, tau_lo, cursor, volume, analog, deltas, starts, guided):
            hi = select_register(s, edges)
            u = Stream(B, seed, path_id, key_depth, s+1).next_float32()
            t = dr.clip(dr.lerp(lo, hi, u), lo, dr.maximum(lo, below(B, hi)))
            mid, first = flight.advance(cursor, lo, t)
            end, second = flight.advance(mid, t, hi)
            delta = first + second
            scatter = (hi-lo)*read(self.sca, mid[2])*dr.exp(-(tau_lo+first))
            node = dr.fma(t, d, p)
            nh = self.world.advance_height(p, h, d, t)
            direct = (scatter * self.sunlight(node, nh, scatter > 0) *
                      phase.mueller(row, phase.fractions(mid[2]), -self.sun, -d).x / FOUR_PI)
            if guide is not None:
                src = guide.source(node, nh, d)
                guided = (*guided[1:], scatter*src)
            return (s+1, hi, tau_lo+delta, end, volume+direct,
                    (*analog[1:], dr.exp(-tau_lo)*collision_mass(delta)),
                    (*deltas[1:], delta), (*starts[1:], cursor[0]), guided)

        zeros = (B.Float(0),)*n
        result = dr.while_loop((B.UInt(0), B.Float(0), B.Float(0), flight.start(),
                                B.Float(0), zeros, zeros, (B.UInt(0),)*n, zeros if guide else ()),
                               lambda s, *_: s < n, stratum, mode='symbolic', label='ridge strata')
        volume, analog, deltas, starts, guided = result[4:]
        end = dr.fma(d, ray.length, p)
        normal = ground_normal(B, self.world, end)
        ground_mass = dr.select(ray.ground, dr.exp(-total_tau), 0.)
        ground_kernel = cfg.opt.albedo*ground_mass
        mu = dr.maximum(dr.dot(normal, self.sun), 0.)
        ground_score = (row.x * ground_kernel * mu / math.pi *
                        self.sunlight(end, B.Float(0), (ground_kernel > 0) & (mu > 0)))

        physical = (*analog, ground_mass)
        off = na >= cfg.guide_orders if cfg.guide_orders is not None else B.Bool(False)
        proposal = (*guided, ground_kernel*guide.mean(end, B.Float(0))) if guide else None
        cdf = event_cdf(B, physical, proposal, cfg.alpha_s, off)
        event, tickets = choose_lane(B, cdf, rng.ticket())
        q = B.Float(dr.maximum(tickets, 1)) * (1/TICKS)
        ground = (event == n) & (tickets > 0)
        k = dr.minimum(event, n-1)
        lo = select_register(k, (B.Float(0), *edges[:-1]))
        hi = select_register(k, edges)
        dtau = optical_step(select_register(k, deltas), rng.next_float32())
        t, layer = flight.invert(select_register(k, starts), lo, hi, dtau)
        vertex = dr.select(ground, end, dr.fma(t, d, p))
        height = dr.select(ground, 0., self.world.advance_height(p, h, d, t))
        ext = read(self.ext, layer)
        weight = read(self.sca, layer) / dr.select(ext > 0, ext, 1.) * select_register(k, analog) / q
        frac = phase.fractions(layer)
        if guide:
            cs = Stream(B, seed, path_id, key_depth, 0xFFFFFFFE)
            dn, pdf = guide.direction(phase, vertex, height, d, frac, cfg.alpha_d, rng, off, cs)
            pdf = dr.select(ground | (tickets == 0), 1., pdf)
        else:
            dn, pdf = phase.sample(frac, d, rng)
        new_row = phase.mueller(row, frac, -dn, -d) * (weight / (FOUR_PI*dr.select(pdf > 0, pdf, 1.)))
        if cfg.alpha_g is None:
            cosine = rotate(normal, dr.sqrt(rng.next_float32()), 2*math.pi*rng.next_float32())
            dn = dr.select(ground, cosine, dn)
            new_row = dr.select(ground, B.Array3f(row.x*ground_kernel/q, 0, 0), new_row)
        else:
            uv = rng.next_float32(), rng.next_float32()
            gs = Stream(B, seed, path_id, key_depth, 0xFFFFFFFF)
            cosine, factor = guide.ground_direction(end, cfg.alpha_g, uv, gs, off)
            dn = dr.select(ground, cosine, dn)
            new_row = dr.select(ground, B.Array3f(row.x*ground_kernel/q*factor, 0, 0), new_row)
        importance = new_row.x / ref
        if guide:
            importance *= guide.radiance(vertex, height, dn) + floor
        new_row, keep = roulette(B, new_row, importance, cfg.r_min, rng.ticket())
        finite = dr.all(dr.isfinite(new_row)) & dr.isfinite(importance) & dr.isfinite(pdf)
        if cfg.alpha_g is not None:
            finite &= ~ground | dr.isfinite(factor)
        finite &= (pdf > 0) | ground | (weight == 0)
        finite &= dr.all(dr.isfinite(vertex)) & dr.isfinite(height) & dr.all(dr.isfinite(dn))
        return (dr.select(finite, volume, float('nan')), ground_score, ground,
                (vertex, height, dn, new_row), keep & (tickets > 0) & finite)

    def run(self, count, seed, offset=0, **options):
        """Trace count paths of the configured line of sight. Return (scores, stats) as run_rays does."""
        cfg = self.cfg
        p, d = (np.ascontiguousarray(np.asarray(a, float)) for a in (cfg.x0, cfg.d0))
        return self.run_rays(p, float(cfg.geometry.height(p)), d, cfg.ref, seed, offset,
                             floor=cfg.floor, count=count, **options)

    def run_rays(self, p, h, d, ref, seed, offset=0, *, floor=None, count=None,
                 loop=DEFAULT_LOOP, validate=False, metrics=True):
        """Trace rays from Cartesian positions p at heights h (km above the ground) along unit directions d.

        Width-one inputs broadcast. Path i uses Philox counter offset+i. Return a float32 array (count, 6) of scores by
        order and a statistics dict. With no explicit floor, keep the configuration's floor/ref ratio.
        """
        B = self.B
        mode, lanes = parse_loop(loop)
        if mode not in ('symbolic', 'refill'):
            raise ValueError('E_LOOP: the ridge tracer runs symbolic or refill[:L]')
        if metrics not in (True, False, 'deferred'):
            raise ValueError(f'E_METRICS: expected True, False, or "deferred", got {metrics!r}')
        p, h, d, ref = B.Array3f(p), B.Float(h), B.Array3f(d), B.Float(ref)
        floor = ref*(self.cfg.floor/self.cfg.ref) if floor is None else B.Float(floor)
        widths = [dr.width(x) for x in (p, h, d, ref, floor)]
        count, offset = operator.index(max(widths) if count is None else count), operator.index(offset)
        if count < 0 or count >= 2**31:
            raise ValueError(f'E_COUNT: expected 0 <= count < 2^31, got {count}')
        if self.backend == 'cuda' and count > CUDA_MAX_PATHS:
            raise ValueError(f'E_COUNT: use offset to split CUDA calls above {CUDA_MAX_PATHS} paths')
        if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**64:
            raise ValueError(f'E_SEED: expected an integer seed in [0, 2^64), got {seed!r}')
        if offset < 0 or offset+count > 2**32:
            raise ValueError('E_ZONES_COUNT: path ids offset..offset+count-1 must fit UInt32; use a new seed')
        if any(w not in (1, count) for w in widths):
            raise ValueError('E_RAY_SHAPE: inconsistent path counts')
        if not dr.all(abs(dr.squared_norm(d)-1) <= 2e-6):
            raise ValueError('E_DIRECTION: expected unit vectors in d')
        if not dr.all(dr.all(dr.isfinite(p)) & dr.isfinite(h) & (h >= 0)):
            raise ValueError('E_OBSERVER: expected finite positions on or above the ground')
        if not dr.all(dr.isfinite(ref) & (ref > 0)) or not dr.all(dr.isfinite(floor) & (floor >= 0)):
            raise ValueError('E_REF: expected positive references and nonnegative floors')
        # The loops hand p, h and d back to segment_lane without reading them.
        args = (self, p, h, d, ref, floor, count, seed, offset)
        if mode == 'symbolic':
            scores, stats = symbolic(*args, validate=validate, metrics=metrics)
        else:
            scores, stats = refill(*args, lanes, validate=validate, metrics=metrics)
        if not np.isfinite(scores).all():
            raise RuntimeError('E_RIDGE_NONFINITE: a path produced a non-finite result')
        return scores, stats
