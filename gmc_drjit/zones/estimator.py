"""One-wavelength guided vector Monte Carlo on the sphere, with per-path scores."""
import copy
import importlib
import math
import operator

import drjit as dr
import numpy as np

from gmc.geometry import Shells
from gmc.guide import Guide as SphericalGuide
from gmc.optics import validate_coefficients
from .bookkeeping import parse_loop
from .geometry import Atmosphere, LaneRay, Ray, below, first, lane, move, read
from .guide import Guide
from .loops import chunked, refill, symbolic, wavefront
from .phase import FOUR_PI, Phase, rotate
from .sampling import TICKS, boundary, choose, choose_lane, lane_block_sum, row_cdf, row_cdf_lane

# This refill width was fastest or within measurement noise on the backends tested.
# Each refill call uses one kernel launch. Size calls to fit device memory.
DEFAULT_LOOP = 'refill:65536'
FLOAT32_TINY = float(np.finfo(np.float32).tiny)  # smallest normal float32

UNIT_TOLERANCE = 1e-5  # of a squared length; float32 rounding of a unit vector stays below 1e-6


class Stream:
    """Counter-based random numbers keyed by path, depth and quadrature stratum."""
    def __init__(self, B, seed, path, depth, stratum=0):
        self.B = B
        self.rng = B.Philox4x32(seed, path, depth, stratum, iterations=10)
        self.remaining = []

    def ticket(self):
        if not self.remaining:
            self.remaining.extend(reversed(list(self.rng.next_uint32x4())))
        return self.remaining.pop() >> 9

    def next_float32(self):
        return self.B.Float(self.ticket()) * (1 / TICKS)


def collision_mass(delta):
    # 1-exp(-delta) with relative accuracy for optically thin intervals.
    return dr.select(delta < .001, delta * (1 - .5 * delta + delta * delta / 6), 1 - dr.exp(-delta))


def optical_step(delta, u):
    x = u * collision_mass(delta)
    return dr.select(x < .001, x * (1 + x * (.5 + x / 3)), -dr.log(1 - x))


def event_cdf(B, ps, pg, analog, ground_mass, n, ticks=TICKS):
    k = dr.arange(B.UInt, dr.width(ps) // n * (n + 1))
    i, j = k // (n + 1), k % (n + 1)
    cell = i * n + dr.minimum(j, n - 1)
    mass = dr.select(j < n, read(ps, cell), lane(pg, i))
    physical = dr.select(j < n, read(analog, cell), lane(ground_mass, i))
    return row_cdf(B, mass, (physical > 0) | (mass > 0), n + 1, ticks)


def node_edges(ray, m, n):
    B = ray.B
    k = dr.arange(B.UInt, m * n)
    i, j = k // n, k % n
    half = n // 2
    mass = ray.total(ray.mass, i) * ((B.Float(j % half) + 1) / (half + 1))
    by_mass, _ = ray.invert(i, mass, ray.mass, ray.sca)
    by_length = lane(ray.length, i) * ((B.Float(j) + 1) / half)
    # Merge the two sorted halves. A length cut precedes an equal mass cut,
    # so every entry owns exactly one destination even for transparent layers.
    length_cut = j < half
    cuts = dr.select(length_cut, by_length, by_mass)
    other = i * n + dr.select(length_cut, half, 0)

    def precedes(k):
        edge = read(cuts, other + k)
        return dr.select(length_cut, edge < cuts, edge <= cuts)

    rank = j % half + first(B.UInt, half, precedes)
    edges = dr.empty(B.Float, m * n)
    dr.scatter(edges, cuts, i * n + rank)
    hi = edges
    lo = dr.select(j == 0, 0., read(edges, dr.maximum(k, 1) - 1))
    tau_lo, _ = ray.partial(i, lo)
    delta, start, end = ray.interval_tau(i, lo, hi)
    return i, j, lo, hi, tau_lo, delta, start, end


class Tracer:
    """Upload immutable optics and guide once. Input is a gmc.estimator.Config.

    The lane loops start each flight at the first shell of nonzero length (skip_empty_prefix), find the
    equal-mass cuts one after another (stream_masses), advance the shell cursor of the strata in pairs
    (packet_cursor) and sum solar columns four shells at a time (packet_sun). Scores are byte-identical to the
    plain loops; pass False to get those. Wavefront ignores these options.
    """
    def __init__(self, cfg, backend='llvm', *, skip_empty_prefix=True, stream_masses=True,
                 packet_cursor=True, packet_sun=True):
        # Keep a deep copy (optics and guide included): the checks below and the uploaded tables describe these
        # settings, so later changes to the caller's objects must not reach run().
        cfg = copy.deepcopy(cfg)
        validate_coefficients(cfg.opt)  # the arrays may have changed since Optics checked them
        if (cfg.mode != 'segment' or cfg.nodes < 2 or cfg.nodes % 2 or
                cfg.shells is not None and type(cfg.shells) is not Shells):
            raise ValueError('E_DRJIT_CONFIG: spherical segment scoring with even strata required')
        # The tracer builds its shells from opt.z and opt.radius; other boundaries would be ignored.
        if cfg.shells is not None and not (cfg.shells.radius == float(cfg.opt.radius) and np.array_equal(
                cfg.shells.rho, cfg.opt.radius + np.asarray(cfg.opt.z, float))):
            raise ValueError('E_DRJIT_CONFIG: shells must match the optical levels opt.z and opt.radius')
        # The tracer scores unpolarised intensity with scalar aerosol phase functions.
        unsupported = [text for text, on in (
            (f'components={cfg.components!r}', cfg.components != 3),
            ('stokes', bool(cfg.stokes)),
            ('aerosol_direct', bool(cfg.aerosol_direct)),
            ('aer_matrix', getattr(cfg.opt, 'aer_matrix', None) is not None)) if on]
        if unsupported:
            raise ValueError('E_ZONES_UNSUPPORTED: not implemented in the zones tracer: ' + ', '.join(unsupported))
        if cfg.guide is not None and (not isinstance(cfg.guide, SphericalGuide) or cfg.guide.frame != 'local'):
            raise ValueError('E_DRJIT_GUIDE: expected local spherical guide')
        # The kernels use float32: the probabilities must stay positive and the scales finite after rounding.
        with np.errstate(over='ignore', under='ignore'):
            single = [np.float32(v) for v in (cfg.alpha_s, cfg.alpha_d, cfg.r_min, cfg.ref, cfg.floor)]
        if not (0 < cfg.alpha_s <= 1 and 0 < cfg.alpha_d <= 1 and 0 < cfg.r_min <= 1 and
                math.isfinite(cfg.ref) and cfg.ref > 0 and math.isfinite(cfg.floor) and
                all(v > 0 for v in single[:3]) and single[3] >= FLOAT32_TINY and all(np.isfinite(v) for v in single)):
            raise ValueError('E_DRJIT_PROBABILITY: expected mixture and survival probabilities, a reference scale '
                             'and a floor that stay positive (floor: finite) in float32')
        backends = {'llvm': dr.JitBackend.LLVM, 'cuda': dr.JitBackend.CUDA, 'metal': dr.JitBackend.Metal}
        jit = backends.get(backend) if isinstance(backend, str) else None
        if jit is None or not dr.has_backend(jit):
            raise ValueError(f"E_DRJIT_BACKEND: expected an available backend 'llvm', 'cuda' or 'metal', got {backend!r}")
        B = self.B = importlib.import_module('drjit.' + backend)
        self.backend = backend
        self.cfg = cfg
        self.skip_empty_prefix = skip_empty_prefix
        self.stream_masses = stream_masses
        self.atm = Atmosphere(B, cfg.opt, packet_cursor=packet_cursor, packet_sun=packet_sun)
        self.phase = Phase(B, cfg.opt)
        self.guide = Guide(B, cfg.guide) if cfg.guide is not None else None
        self.sun = B.Array3f(cfg.sun)
        self.h0 = float(np.linalg.norm(cfg.x0) - cfg.opt.radius)
        self.up0 = B.Array3f(cfg.x0 / np.linalg.norm(cfg.x0))
        self.d0 = B.Array3f(cfg.d0)
        self._test_fault = None

    def segment(self, idx, up, h, d, row, na, seed, depth, ref=None, floor=None):
        cfg, B, atm, phase, guide = self.cfg, self.B, self.atm, self.phase, self.guide
        m, n, sun = dr.width(idx), cfg.nodes, self.sun
        paths = dr.arange(B.UInt, m)
        rng = Stream(B, seed, idx, depth)
        ray = Ray(atm, up, h, d, m)
        i, j, lo, hi, tau_lo, delta, start, end = node_edges(ray, m, n)
        nodes = Stream(B, seed, read(idx, i), depth, j + 1)
        t = dr.clip(dr.lerp(lo, hi, nodes.next_float32()), lo, dr.maximum(lo, below(B, hi)))
        dt = hi - lo
        tau, layer = ray.partial(i, t)
        dr.eval(t, tau, layer, lo, hi, tau_lo, delta, start, end)
        direction = lane(d, i)
        node_up, node_h = move(lane(up, i), lane(h, i), direction, t, atm.radius)
        scattering = dt * read(atm.sca, layer) * dr.exp(-tau)
        direct = (scattering * atm.sunlight(node_up, node_h, sun) *
                  phase.mueller(lane(row, i), phase.fractions(layer), -sun, -direction).x / FOUR_PI)
        volume_score = dr.block_sum(direct, n)
        end_up, end_h = move(up, h, d, ray.length, atm.radius)
        end_h = dr.select(ray.ground, atm.bottom, end_h)
        trans = dr.exp(-ray.total(ray.tau, paths))
        ground_mass = dr.select(ray.ground, trans, 0.)
        ground_kernel = ground_mass * cfg.opt.albedo
        ground_score = (row.x * ground_kernel * dr.maximum(dr.dot(end_up, sun), 0.) *
                        atm.sunlight(end_up, end_h, sun) / math.pi)

        analog = dr.exp(-tau_lo) * collision_mass(delta)
        norm = dr.block_sum(analog, n) + ground_mass
        inv = dr.rcp(dr.select(norm > 0, norm, 1.))
        ps, pg = analog * read(inv, i), ground_mass * inv
        off = na >= cfg.guide_orders if cfg.guide_orders is not None else B.Bool(False)
        if guide is not None:
            src, _ = guide.source(node_h, node_up, direction, sun)
            _, mean = guide.source(end_h, end_up, d, sun)
            g, gg = scattering * src, ground_kernel * mean
            total = dr.block_sum(g, n) + gg
            w = dr.select((total > 0) & ~off, 1 - cfg.alpha_s, 0.)
            scale = w / dr.select(total > 0, total, 1.)
            ps = ps * read(1 - w, i) + g * read(scale, i)
            pg = pg * (1 - w) + gg * scale

        cdf = event_cdf(B, ps, pg, analog, ground_mass, n)
        picked, count = choose(B, cdf, paths * (n + 1), n + 1, rng.ticket())
        ground = picked == n
        cell = paths * n + dr.minimum(picked, n - 1)
        q = B.Float(count) * (1 / TICKS)
        dr.eval(cell, ground, q, analog)
        dtau = optical_step(read(delta, cell), rng.next_float32())
        distance, layer_v = ray.invert_interval(paths, read(lo, cell), read(hi, cell),
                                                read(start, cell), read(end, cell), dtau)
        new_up, new_h = move(up, h, d, distance, atm.radius)
        new_up, new_h = dr.select(ground, end_up, new_up), dr.select(ground, end_h, new_h)
        fv = (read(atm.sca, layer_v) / dr.select(read(atm.ext, layer_v) > 0, read(atm.ext, layer_v), 1.) *
              read(analog, cell) / dr.select(q > 0, q, 1.))
        fg = ground_kernel / dr.select(q > 0, q, 1.)
        dr.eval(new_up, new_h, fv, fg, layer_v)
        frac = phase.fractions(layer_v)
        if guide is None:
            dn, pdf = phase.sample(frac, d, rng)
        else:
            dn, pdf = guide.direction(phase, new_h, new_up, d, sun, frac, cfg.alpha_d, rng, m, off)
        new_row = phase.mueller(row, frac, -dn, -d) * (fv / (FOUR_PI * dr.select(pdf > 0, pdf, 1.)))
        cosine = rotate(end_up, dr.sqrt(rng.next_float32()), 2 * math.pi * rng.next_float32())
        dn = dr.select(ground, cosine, dn)
        new_row = dr.select(ground, B.Array3f(row.x * fg, 0, 0), new_row)
        imp = new_row.x / (cfg.ref if ref is None else ref)
        if guide is not None:
            imp *= guide.radiance(new_h, new_up, dn, sun) + (cfg.floor if floor is None else floor)
        survive_ticks = boundary(B, dr.clip(imp, cfg.r_min, 1.))
        survival = B.Float(survive_ticks) * (1 / TICKS)
        keep = (count > 0) & (new_row.x > 0) & (rng.ticket() < survive_ticks)
        return volume_score, ground_score, ground, (new_up, new_h, dn, new_row / survival), keep

    def _segment_lane(self, path_id, up, h, d, row, na, seed, depth, ref=None, floor=None,
                      *, skip_zero_shells=True):
        cfg, B, atm, phase, guide = self.cfg, self.B, self.atm, self.phase, self.guide
        n, half, sun = cfg.nodes, cfg.nodes // 2, self.sun
        rng = Stream(B, seed, path_id, depth)
        ray = LaneRay(atm, up, h, d, skip_empty_prefix=self.skip_empty_prefix)
        total_tau, total_mass = ray.totals()
        by_mass = ray.invert_masses(total_mass, half, stream_masses=self.stream_masses)
        inv_half = B.Float(1.0) / half
        by_length = tuple(ray.length * ((B.Float(j) + 1) * inv_half) for j in range(half))
        edges = _merge_cuts_lane(B, by_length, by_mass)

        use_vec4 = n in (4, 8, 12, 16)
        init_vol = tuple(B.Float(0) for _ in range(4 if use_vec4 else n))
        init_analog = tuple(B.Float(0) for _ in range(n))
        init_g = tuple(B.Float(0) for _ in range(n)) if guide is not None else ()
        nv = len(init_vol)

        def stratum_step(s, lo, cur_j, cur_e, next_e, before_tau, *regs):
            vol_reg = regs[:nv]
            analog_reg = regs[nv:nv + n]
            g_reg = regs[nv + n:]

            hi = edges[0]
            for k in range(1, n):
                hi = dr.select(s == k, edges[k], hi)

            cur_j, cur_e, next_e, before_tau = ray.advance_cursor(cur_j, cur_e, next_e, before_tau, lo)
            ds_lo = dr.maximum(next_e - cur_e, 0.)
            tau_lo = dr.fma(dr.clip(lo - cur_e, 0., ds_lo), ray.ext_at(cur_j), before_tau)

            u_node = Stream(B, seed, path_id, depth, s + 1).next_float32()
            t = dr.clip(dr.lerp(lo, hi, u_node), lo, dr.maximum(lo, below(B, hi)))
            dt = hi - lo

            cur_j, cur_e, next_e, before_tau, delta = ray.advance_cursor_overlap(
                cur_j, cur_e, next_e, before_tau, B.Float(0), lo, hi, t)
            ds_t = dr.maximum(next_e - cur_e, 0.)
            tau = dr.fma(dr.clip(t - cur_e, 0., ds_t), ray.ext_at(cur_j), before_tau)
            layer = ray.layer(cur_j)

            target_end = dr.maximum(lo, below(B, hi))
            cur_j, cur_e, next_e, before_tau, delta = ray.advance_cursor_overlap(
                cur_j, cur_e, next_e, before_tau, delta, lo, hi, target_end)
            a_end = dr.maximum(lo, cur_e)
            b_end = dr.minimum(hi, next_e)
            delta = dr.select(lo < hi, delta + dr.maximum(b_end - a_end, 0.) * ray.ext_at(cur_j), 0.)

            node_up, node_h = move(up, h, d, t, atm.radius)
            scattering = dt * read(atm.sca, layer) * dr.exp(-tau)
            sun_v = (atm.sunlight_lane(node_up, node_h, sun, active=scattering > 0.)
                     if skip_zero_shells else atm.sunlight(node_up, node_h, sun))
            direct = (scattering * sun_v *
                      phase.mueller(row, phase.fractions(layer), -sun, -d).x / FOUR_PI)
            analog_s = dr.exp(-tau_lo) * collision_mass(delta)

            if use_vec4:
                next_vol = (*vol_reg[1:], vol_reg[0] + direct)
            else:
                next_vol = (*vol_reg[1:], direct)
            next_analog = (*analog_reg[1:], analog_s)
            if guide is not None:
                src, _ = guide.source(node_h, node_up, d, sun)
                next_g = (*g_reg[1:], scattering * src)
            else:
                next_g = ()
            return (s + 1, hi, cur_j, cur_e, next_e, before_tau, *next_vol, *next_analog, *next_g)

        loop_out = dr.while_loop(
            (B.UInt(0), B.Float(0), ray.start, ray.edge(ray.start), ray.edge(ray.start + 1), B.Float(0),
             *init_vol, *init_analog, *init_g),
            lambda s, *_: s < n,
            stratum_step, mode='symbolic', label='lane strata')

        regs_out = loop_out[6:]
        vol_out = regs_out[:nv]
        analog_vals = regs_out[nv:nv + n]
        g_vals = regs_out[nv + n:]
        volume_score = (vol_out[0] + vol_out[1]) + (vol_out[2] + vol_out[3]) if use_vec4 else lane_block_sum(vol_out)

        end_up, end_h = move(up, h, d, ray.length, atm.radius)
        end_h = dr.select(ray.ground, atm.bottom, end_h)
        trans = dr.exp(-total_tau)
        ground_mass = dr.select(ray.ground, trans, 0.)
        ground_kernel = ground_mass * cfg.opt.albedo
        mu_sun = dr.maximum(dr.dot(end_up, sun), 0.)
        sun_g = (atm.sunlight_lane(end_up, end_h, sun, active=(ground_kernel > 0.) & (mu_sun > 0.))
                 if skip_zero_shells else atm.sunlight(end_up, end_h, sun))
        ground_score = row.x * ground_kernel * mu_sun * sun_g / math.pi

        norm = lane_block_sum(analog_vals) + ground_mass
        inv = dr.rcp(dr.select(norm > 0, norm, 1.))
        ps = [a * inv for a in analog_vals]
        pg = ground_mass * inv
        off = na >= cfg.guide_orders if cfg.guide_orders is not None else B.Bool(False)
        if guide is not None:
            _, mean = guide.source(end_h, end_up, d, sun)
            gg = ground_kernel * mean
            total = lane_block_sum(g_vals) + gg
            w = dr.select((total > 0) & ~off, 1 - cfg.alpha_s, 0.)
            scale = w / dr.select(total > 0, total, 1.)
            one_minus_w = 1 - w
            ps = [p * one_minus_w + g_s * scale for p, g_s in zip(ps, g_vals)]
            pg = pg * one_minus_w + gg * scale

        masses = [*ps, pg]
        physicals = [*analog_vals, ground_mass]
        supports = [(phys > 0) | (m > 0) for phys, m in zip(physicals, masses)]
        cdf = row_cdf_lane(B, masses, supports)
        picked, count = choose_lane(B, cdf, rng.ticket())
        ground = picked == n
        cell_idx = dr.minimum(picked, n - 1)
        q = B.Float(count) * (1 / TICKS)

        lo_cell = B.Float(0)
        hi_cell = edges[0]
        analog_cell = analog_vals[0]
        for k in range(1, n):
            match = cell_idx == k
            lo_cell = dr.select(match, edges[k - 1], lo_cell)
            hi_cell = dr.select(match, edges[k], hi_cell)
            analog_cell = dr.select(match, analog_vals[k], analog_cell)

        delta_cell, start_cell, end_cell = ray.interval_tau(lo_cell, hi_cell)
        dtau = optical_step(delta_cell, rng.next_float32())
        distance, layer_v = ray.invert_interval(lo_cell, hi_cell, start_cell, end_cell, dtau)
        new_up, new_h = move(up, h, d, distance, atm.radius)
        new_up, new_h = dr.select(ground, end_up, new_up), dr.select(ground, end_h, new_h)
        ext_v = read(atm.ext, layer_v)
        fv = (read(atm.sca, layer_v) / dr.select(ext_v > 0, ext_v, 1.) *
              analog_cell / dr.select(q > 0, q, 1.))
        fg = ground_kernel / dr.select(q > 0, q, 1.)

        frac = phase.fractions(layer_v)
        if guide is None:
            dn, pdf = phase.sample(frac, d, rng)
        else:
            dn, pdf = guide.direction_lane(phase, new_h, new_up, d, sun, frac, cfg.alpha_d, rng, off)
        new_row = phase.mueller(row, frac, -dn, -d) * (fv / (FOUR_PI * dr.select(pdf > 0, pdf, 1.)))
        cosine = rotate(end_up, dr.sqrt(rng.next_float32()), 2 * math.pi * rng.next_float32())
        dn = dr.select(ground, cosine, dn)
        new_row = dr.select(ground, B.Array3f(row.x * fg, 0, 0), new_row)
        imp = new_row.x / (cfg.ref if ref is None else ref)
        if guide is not None:
            imp *= guide.radiance(new_h, new_up, dn, sun) + (cfg.floor if floor is None else floor)
        survive_ticks = boundary(B, dr.clip(imp, cfg.r_min, 1.))
        survival = B.Float(survive_ticks) * (1 / TICKS)
        keep = (count > 0) & (new_row.x > 0) & (rng.ticket() < survive_ticks)
        return volume_score, ground_score, ground, (new_up, new_h, dn, new_row / survival), keep

    def run(self, count, seed, offset=0, *, loop=DEFAULT_LOOP, validate=False,
            skip_zero_shells=True, metrics=True):
        """Return (scores, stats), with a float32 NumPy array of shape (count, 6) and a statistics dict."""
        return self.run_rays(self.up0, self.h0, self.d0, self.cfg.ref, seed, offset,
                             floor=self.cfg.floor, count=count, loop=loop, validate=validate,
                             skip_zero_shells=skip_zero_shells, metrics=metrics)

    def run_rays(self, up, h, d, ref, seed, offset=0, *, floor=None, count=None,
                 loop=DEFAULT_LOOP, validate=False, skip_zero_shells=True, metrics=True):
        """Trace backend Array3f directions and Float scales, broadcasting width-one inputs.

        Path i uses Philox counter offset+i. With no explicit floor, preserve the
        configuration's floor/ref ratio for each input ray.
        """
        mode, chunk_steps = parse_loop(loop)
        if metrics not in (True, False, 'deferred'):
            raise ValueError(f'E_METRICS: expected True, False, or "deferred", got {metrics!r}')
        B = self.B
        up, h, d, ref = B.Array3f(up), B.Float(h), B.Array3f(d), B.Float(ref)
        # The roulette divides by ref: keep it a normal float32 number so that 1/ref stays finite.
        if not dr.all(dr.isfinite(ref) & (ref >= FLOAT32_TINY)):
            raise ValueError('E_REF: expected a finite per-path reference of at least the smallest normal float32')
        if not dr.all((h >= self.cfg.opt.z[0]) & (h < self.cfg.opt.z[-1])):
            raise ValueError('E_OBSERVER: expected altitude inside the optical atmosphere')
        # The shell roots and phase angles assume unit vectors; another length gives a finite but wrong radiance.
        for name, vector in (('up', up), ('d', d)):
            if not dr.all(dr.abs(dr.squared_norm(vector) - 1) < UNIT_TOLERANCE):
                raise ValueError(f'E_DIRECTION: expected unit vectors in {name}')
        floor = ref * (self.cfg.floor / self.cfg.ref) if floor is None else B.Float(floor)
        if not dr.all(dr.isfinite(floor)):
            raise ValueError('E_FLOOR: expected a finite per-path roulette floor')
        widths = [dr.width(a) for a in (up, h, d, ref, floor)]
        # NumPy integers would wrap in the range checks below; operator.index also refuses fractional counts.
        count, offset = operator.index(max(widths) if count is None else count), operator.index(offset)
        if count < 0 or count >= (1 << 31):
            raise ValueError(f'E_COUNT: expected 0 <= count < 2^31, got {count}')
        if not isinstance(seed, (int, np.integer)) or not 0 <= seed < (1 << 64):
            raise ValueError(f'E_SEED: expected an integer seed in [0, 2^64), got {seed!r}')
        # Path ids are UInt32 Philox counters. Past 2^32 they wrap and reuse the first paths' random streams
        # (the standard error is then too small; the mean stays unbiased). Continue with a new seed instead.
        if offset < 0 or offset + count > (1 << 32):
            raise ValueError(f'E_ZONES_COUNT: path ids offset..offset+count-1 must fit UInt32 '
                             f'(0 <= offset, offset+count <= 2^32), got offset={offset}, count={count}; use a new seed')
        if any(w not in (1, count) for w in widths):
            raise ValueError('E_RAY_SHAPE: inconsistent path counts')
        if mode == 'symbolic':
            return symbolic(self, up, h, d, ref, floor, count, seed, offset,
                            validate=validate, skip_zero_shells=skip_zero_shells, metrics=metrics)
        if mode == 'chunked':
            return chunked(self, up, h, d, ref, floor, count, seed, offset, chunk_steps,
                           validate=validate, skip_zero_shells=skip_zero_shells, metrics=metrics)
        if mode == 'refill':
            return refill(self, up, h, d, ref, floor, count, seed, offset, chunk_steps,
                          validate=validate, skip_zero_shells=skip_zero_shells, metrics=metrics)
        return wavefront(self, up, h, d, ref, floor, count, seed, offset)


def _merge_cuts_lane(B, by_length, by_mass):
    half = len(by_length)
    left = [*by_length, B.Float(dr.inf)]
    right = [*by_mass, B.Float(dr.inf)]
    n_left = B.UInt(half)
    n_right = B.UInt(half)
    out = []
    for _ in range(2 * half):
        take_left = (n_left > 0) & ((n_right == 0) | (left[0] <= right[0]))
        out.append(dr.select(take_left, left[0], right[0]))
        left = [*[dr.select(take_left, left[k + 1], left[k]) for k in range(half)], left[-1]]
        right = [*[dr.select(take_left, right[k], right[k + 1]) for k in range(half)], right[-1]]
        n_left = n_left - dr.select(take_left, B.UInt(1), B.UInt(0))
        n_right = n_right - dr.select(take_left, B.UInt(0), B.UInt(1))
    return tuple(out)
