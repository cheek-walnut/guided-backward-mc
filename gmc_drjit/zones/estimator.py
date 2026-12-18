"""One-wavelength guided vector Monte Carlo on the sphere, with per-path scores."""
import copy
import importlib
import math
import operator

import drjit as dr
import numpy as np

from gmc.estimator import ORDERS
from gmc.geometry import Shells
from gmc.guide import Guide as SphericalGuide
from gmc.optics import validate_coefficients
from .geometry import Atmosphere, LaneRay, Ray, below, first, lane, move, read
from .guide import Guide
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
        mode, chunk_steps = _parse_loop(loop)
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
            return self._run_symbolic(up, h, d, ref, floor, count, seed, offset,
                                      validate=validate, skip_zero_shells=skip_zero_shells, metrics=metrics)
        if mode == 'chunked':
            return self._run_chunked(up, h, d, ref, floor, count, seed, offset, chunk_steps,
                                     validate=validate, skip_zero_shells=skip_zero_shells, metrics=metrics)
        if mode == 'refill':
            return self._run_refill(up, h, d, ref, floor, count, seed, offset, chunk_steps,
                                    validate=validate, skip_zero_shells=skip_zero_shells, metrics=metrics)
        if count == 0:
            return np.zeros((0, len(ORDERS)), dtype=np.float32), dict(segments=0, events=0, lane_efficiency=None)
        idx = dr.arange(B.UInt, count)
        scores = [dr.zeros(B.Float, count) for _ in ORDERS]
        row = B.Array3f(1, 0, 0)
        na, ng = B.UInt(0), B.UInt(0)
        seed = dr.opaque(B.UInt64, seed)
        offset = dr.opaque(B.UInt, offset)
        segments = 0
        for depth in range(self.cfg.max_events):
            segments += dr.width(idx)
            vol, gnd, ground, state, keep = self.segment(idx + offset, up, h, d, row, na, seed,
                                                         dr.opaque(B.UInt, depth), lane(ref, idx), lane(floor, idx))
            vcol = dr.select(ng > 0, dr.select(na + 1 >= 3, 5, 4), dr.minimum(na + 1, 3))
            gcol = dr.select(na >= 3, 5, 4)
            values = [vol + gnd] + [dr.select(vcol == j, vol, 0.) + dr.select(gcol == j, gnd, 0.)
                                    for j in range(1, len(ORDERS))]
            for score, value in zip(scores, values):
                dr.scatter(score, read(score, idx) + value, idx)
            selected = dr.compress(keep)
            if not dr.width(selected):
                break
            idx = read(idx, selected)
            up, h, d, row = (lane(x, selected) for x in state)
            na, ng = lane(na + B.UInt(~ground), selected), lane(ng + B.UInt(ground), selected)
            dr.eval(idx, up, h, d, row, na, ng, *scores)
        else:
            raise RuntimeError(f'{dr.width(idx)} paths still alive after max_events={self.cfg.max_events}')
        return (np.column_stack([np.asarray(col) for col in scores]),
                dict(segments=segments, events=segments, lane_efficiency=None))

    def _fault_claim(self, claim_p, count_u):
        fault = self._test_fault
        if fault is None:
            return claim_p
        B = self.B
        kind = fault[0]
        if kind == 'duplicate':
            k = int(fault[1])
            return dr.select(claim_p == B.UInt(k + 1), B.UInt(k), claim_p)
        if kind == 'duplicate_ticket':
            k = int(fault[1])
            return dr.select(claim_p == count_u, B.UInt(k), claim_p)
        return claim_p

    def _fault_write(self, slot, active):
        fault = self._test_fault
        if fault is None:
            return slot, active
        B = self.B
        kind = fault[0]
        if kind == 'skip':
            k = int(fault[1])
            return slot, active & (slot != B.UInt(k))
        if kind == 'duplicate':
            k = int(fault[1])
            return dr.select(slot == B.UInt(k + 1), B.UInt(k), slot), active
        if kind == 'swap':
            a, b = int(fault[1]), int(fault[2])
            swapped = dr.select(slot == B.UInt(a), B.UInt(b),
                                dr.select(slot == B.UInt(b), B.UInt(a), slot))
            return swapped, active
        return slot, active

    def _run_symbolic(self, up, h, d, ref, floor, count, seed, offset,
                      *, validate=False, skip_zero_shells=True, metrics=True):
        if count == 0:
            return np.zeros((0, len(ORDERS)), dtype=np.float32), dict(segments=0, events=0, lane_efficiency=None)
        if self.cfg.max_events <= 0:
            raise RuntimeError(f'{count} paths still alive after max_events={self.cfg.max_events}')
        B = self.B
        offset_int = int(offset)
        idx = dr.arange(B.UInt, count)
        seed = dr.opaque(B.UInt64, seed)
        offset_u = dr.opaque(B.UInt, offset_int)
        limit = dr.opaque(B.UInt, self.cfg.max_events)
        src_idx = idx
        if self._test_fault is not None and self._test_fault[0] == 'swap':
            a, b = int(self._test_fault[1]), int(self._test_fault[2])
            src_idx = dr.select(idx == B.UInt(a), B.UInt(b), dr.select(idx == B.UInt(b), B.UInt(a), idx))
        path_id = src_idx + offset_u
        scores = tuple(dr.zeros(B.Float, count) for _ in ORDERS)
        visits = dr.zeros(B.UInt, count) if validate else None
        written_ids = dr.full(B.UInt, 0xFFFFFFFF, count) if validate else None
        if visits is not None:
            dr.eval(visits, written_ids)
        state = (up, h, d, B.Array3f(1, 0, 0), B.UInt(0), B.UInt(0),
                 dr.zeros(B.UInt, count), dr.full(B.Bool, True, count), *scores, dr.zeros(B.UInt, count))

        def cond(up_s, h_s, d_s, row_s, na_s, ng_s, depth_s, alive_s, *_):
            return alive_s & (depth_s < limit)

        def body(up_s, h_s, d_s, row_s, na_s, ng_s, depth_s, alive_s, s0, s1, s2, s3, s4, s5, segs_s):
            vol, gnd, ground, (new_up, new_h, dn, new_row), keep = self._segment_lane(
                path_id, up_s, h_s, d_s, row_s, na_s, seed, depth_s, ref, floor,
                skip_zero_shells=skip_zero_shells)
            s0, s1, s2, s3, s4, s5 = _accumulate_scores(ng_s, na_s, vol, gnd, s0, s1, s2, s3, s4, s5)
            depth_next = depth_s + 1
            if visits is not None:
                done = (~keep) | (depth_next >= limit)
                if self._test_fault is not None and self._test_fault[0] in ('skip', 'duplicate'):
                    write_slot, done = self._fault_write(idx, done)
                else:
                    write_slot = idx
                dr.scatter_reduce(dr.ReduceOp.Add, visits, B.UInt(1), write_slot, active=done)
                dr.scatter(written_ids, path_id, write_slot, active=done)
            return (new_up, new_h, dn, new_row, na_s + B.UInt(~ground), ng_s + B.UInt(ground),
                    depth_next, keep, s0, s1, s2, s3, s4, s5, segs_s + 1)

        out = dr.while_loop(state, cond, body, mode='symbolic', label='zones symbolic megakernel')
        alive_out = out[7]
        scores_out = out[8:14]
        segs_out = out[14]
        eval_vars = [alive_out, *scores_out]
        if metrics is not False:
            eval_vars.append(segs_out)
        if visits is not None:
            eval_vars.extend((visits, written_ids))
        dr.eval(*eval_vars)
        remaining = int(np.count_nonzero(np.asarray(alive_out)))
        if remaining:
            raise RuntimeError(f'{remaining} paths still alive after max_events={self.cfg.max_events}')
        if visits is not None:
            _check_assignment(visits, count, written_ids=written_ids, offset=offset_int)
        scores_np = np.column_stack([np.asarray(col) for col in scores_out])
        if metrics is False:
            return scores_np, dict(segments=None, events=None, lane_efficiency=None)
        if metrics == 'deferred':
            backend = self.backend
            return scores_np, dict(segments=None, events=None, lane_efficiency=None,
                                   _finalize_metrics=lambda: _summarize_lane_segs([segs_out], backend))
        return scores_np, _summarize_lane_segs([segs_out], self.backend)

    def _run_chunked(self, up, h, d, ref, floor, count, seed, offset, chunk_steps,
                     *, validate=False, skip_zero_shells=True, metrics=True):
        if count == 0:
            return np.zeros((0, len(ORDERS)), dtype=np.float32), dict(segments=0, events=0, lane_efficiency=None)
        if self.cfg.max_events <= 0:
            raise RuntimeError(f'{count} paths still alive after max_events={self.cfg.max_events}')
        B = self.B
        offset_int = int(offset)
        idx = dr.arange(B.UInt, count)
        scores = [dr.zeros(B.Float, count) for _ in ORDERS]
        visits = dr.zeros(B.UInt, count) if validate else None
        written_ids = dr.full(B.UInt, 0xFFFFFFFF, count) if validate else None
        if visits is not None:
            dr.eval(visits, written_ids)
        row = B.Array3f(1, 0, 0)
        na, ng = B.UInt(0), B.UInt(0)
        seed = dr.opaque(B.UInt64, seed)
        offset_u = dr.opaque(B.UInt, offset_int)
        segs_chunks = [] if metrics is not False else None
        for base in range(0, self.cfg.max_events, chunk_steps):
            m = dr.width(idx)
            stop = dr.opaque(B.UInt, min(base + chunk_steps, self.cfg.max_events))
            start_d = dr.full(B.UInt, base, m) if base == 0 else dr.zeros(B.UInt, m) + dr.opaque(B.UInt, base)
            path_id = idx + offset_u
            ref_c, floor_c = lane(ref, idx), lane(floor, idx)
            cur_scores = tuple(read(s, idx) for s in scores)
            state = (up, h, d, row, na, ng, start_d, dr.full(B.Bool, True, m), *cur_scores, dr.zeros(B.UInt, m))

            def cond(up_s, h_s, d_s, row_s, na_s, ng_s, depth_s, alive_s, *_):
                return alive_s & (depth_s < stop)

            def body(up_s, h_s, d_s, row_s, na_s, ng_s, depth_s, alive_s, s0, s1, s2, s3, s4, s5, segs_s):
                vol, gnd, ground, (new_up, new_h, dn, new_row), keep = self._segment_lane(
                    path_id, up_s, h_s, d_s, row_s, na_s, seed, depth_s, ref_c, floor_c,
                    skip_zero_shells=skip_zero_shells)
                s0, s1, s2, s3, s4, s5 = _accumulate_scores(ng_s, na_s, vol, gnd, s0, s1, s2, s3, s4, s5)
                return (new_up, new_h, dn, new_row, na_s + B.UInt(~ground), ng_s + B.UInt(ground),
                        depth_s + 1, keep, s0, s1, s2, s3, s4, s5, segs_s + 1)

            out = dr.while_loop(state, cond, body, mode='symbolic', label='zones chunked megakernel')
            up_o, h_o, d_o, row_o, na_o, ng_o, _, alive_o = out[:8]
            scores_o = out[8:14]
            segs_o = out[14]
            write_slot, done_active = self._fault_write(idx, ~alive_o)
            if self._test_fault is not None and self._test_fault[0] == 'skip':
                k_skip = B.UInt(int(self._test_fault[1]))
                for score, col in zip(scores, scores_o):
                    dr.scatter(score, col, write_slot, active=idx != k_skip)
            else:
                for score, col in zip(scores, scores_o):
                    dr.scatter(score, col, write_slot)
            eval_vars = [up_o, h_o, d_o, row_o, na_o, ng_o, alive_o, *scores]
            if segs_chunks is not None:
                eval_vars.append(segs_o)
                segs_chunks.append(segs_o)
            if visits is not None:
                dr.scatter_reduce(dr.ReduceOp.Add, visits, B.UInt(1), write_slot, active=done_active)
                dr.scatter(written_ids, path_id, write_slot, active=done_active)
                eval_vars.extend((visits, written_ids))
            dr.eval(*eval_vars)
            selected = dr.compress(alive_o)
            if not dr.width(selected):
                break
            idx = read(idx, selected)
            up, h, d, row = (lane(x, selected) for x in (up_o, h_o, d_o, row_o))
            na, ng = lane(na_o, selected), lane(ng_o, selected)
            dr.eval(idx, up, h, d, row, na, ng)
        else:
            raise RuntimeError(f'{dr.width(idx)} paths still alive after max_events={self.cfg.max_events}')
        if visits is not None:
            _check_assignment(visits, count, written_ids=written_ids, offset=offset_int)
        scores_np = np.column_stack([np.asarray(col) for col in scores])
        if metrics is False:
            return scores_np, dict(segments=None, events=None, lane_efficiency=None)
        if metrics == 'deferred':
            backend = self.backend
            return scores_np, dict(segments=None, events=None, lane_efficiency=None,
                                   _finalize_metrics=lambda: _summarize_lane_segs(segs_chunks, backend))
        return scores_np, _summarize_lane_segs(segs_chunks, self.backend)

    def _run_refill(self, up, h, d, ref, floor, count, seed, offset, max_lanes,
                    *, validate=False, skip_zero_shells=True, metrics=True):
        if count == 0:
            return (np.zeros((0, len(ORDERS)), dtype=np.float32),
                    dict(segments=0, events=0, lane_efficiency=None,
                         n_lanes=0, active_lanes=0, lane_segs_quantiles=None))
        if self.cfg.max_events <= 0:
            raise RuntimeError(f'{count} paths still alive after max_events={self.cfg.max_events}')
        B = self.B
        offset_int = int(offset)
        n_lanes = min(count, max_lanes)
        ctr = B.UInt([0])
        err_ctr = B.UInt([0])
        scores = [dr.zeros(B.Float, count) for _ in ORDERS]
        visits = dr.zeros(B.UInt, count) if validate else None
        written_ids = dr.full(B.UInt, 0xFFFFFFFF, count) if validate else None
        if visits is not None:
            dr.eval(ctr, err_ctr, visits, written_ids, *scores)
        else:
            dr.eval(ctr, err_ctr, *scores)

        seed = dr.opaque(B.UInt64, seed)
        offset_u = dr.opaque(B.UInt, offset_int)
        limit = dr.opaque(B.UInt, self.cfg.max_events)
        count_u = dr.opaque(B.UInt, count)

        wide_up, wide_h, wide_d = dr.width(up) > 1, dr.width(h) > 1, dr.width(d) > 1
        wide_ref, wide_floor = dr.width(ref) > 1, dr.width(floor) > 1
        z_u = dr.zeros(B.UInt, n_lanes)
        z_f = dr.zeros(B.Float, n_lanes)
        need_0 = dr.full(B.Bool, True, n_lanes)
        false_lanes = dr.full(B.Bool, False, n_lanes)
        up_0 = read(up, z_u)
        h_0 = read(h, z_u)
        d_0 = read(d, z_u)
        row_0 = B.Array3f(dr.full(B.Float, 1.0, n_lanes), z_f, z_f)
        init_scores = tuple(dr.zeros(B.Float, n_lanes) for _ in ORDERS)
        scale_0 = (read(ref, z_u), read(floor, z_u)) if (wide_ref or wide_floor) else ()
        state = (z_u, need_0, up_0, h_0, d_0, row_0, z_u, z_u, z_u, *init_scores, z_u, *scale_0)

        def cond(p_s, need_s, *_):
            return need_s | (p_s < count_u)

        def body(p_s, need_s, up_s, h_s, d_s, row_s, na_s, ng_s, depth_s,
                 s0, s1, s2, s3, s4, s5, segs_s, *scales_s):
            claim_p = dr.scatter_inc(ctr, B.UInt(0), active=need_s)
            if self._test_fault is not None:
                claim_p = self._fault_claim(claim_p, count_u)
            p_cur = dr.select(need_s, claim_p, p_s)
            in_bounds = p_cur < count_u
            load = need_s & in_bounds
            if wide_up:
                up_s = dr.select(load, dr.gather(B.Array3f, up, p_cur, active=load), up_s)
            if wide_h:
                h_s = dr.select(load, dr.gather(B.Float, h, p_cur, active=load), h_s)
            if wide_d:
                d_s = dr.select(load, dr.gather(B.Array3f, d, p_cur, active=load), d_s)
            if scales_s:
                ref_s, floor_s = scales_s
                if wide_ref:
                    ref_s = dr.select(load, dr.gather(B.Float, ref, p_cur, active=load), ref_s)
                if wide_floor:
                    floor_s = dr.select(load, dr.gather(B.Float, floor, p_cur, active=load), floor_s)
                scales_cur = (ref_s, floor_s)
            else:
                scales_cur = ()

            def true_fn(p_t, up_t, h_t, d_t, row_t, na_t, ng_t, depth_t,
                        t0, t1, t2, t3, t4, t5, segs_t, *sc_t):
                ref_arg = sc_t[0] if sc_t else ref
                floor_arg = sc_t[1] if sc_t else floor
                path_id_t = p_t + offset_u
                vol, gnd, ground, (new_up, new_h, dn, new_row), keep = self._segment_lane(
                    path_id_t, up_t, h_t, d_t, row_t, na_t, seed, depth_t, ref_arg, floor_arg,
                    skip_zero_shells=skip_zero_shells)
                t0, t1, t2, t3, t4, t5 = _accumulate_scores(ng_t, na_t, vol, gnd, t0, t1, t2, t3, t4, t5)

                depth_next = depth_t + 1
                hit_limit = keep & (depth_next >= limit)
                finished = (~keep) | hit_limit
                dr.scatter_inc(err_ctr, B.UInt(0), active=hit_limit)
                write_slot, write_active = p_t, finished
                if self._test_fault is not None and self._test_fault[0] in ('skip', 'swap'):
                    write_slot, write_active = self._fault_write(p_t, finished)
                for score, col in zip(scores, (t0, t1, t2, t3, t4, t5)):
                    dr.scatter(score, col, write_slot, active=write_active)
                if visits is not None:
                    dr.scatter_reduce(dr.ReduceOp.Add, visits, B.UInt(1), write_slot, active=write_active)
                    dr.scatter(written_ids, path_id_t, write_slot, active=write_active)
                return (
                    p_t,
                    finished,
                    dr.select(finished, up_0, new_up),
                    dr.select(finished, h_0, new_h),
                    dr.select(finished, d_0, dn),
                    dr.select(finished, row_0, new_row),
                    dr.select(finished, B.UInt(0), na_t + B.UInt(~ground)),
                    dr.select(finished, B.UInt(0), ng_t + B.UInt(ground)),
                    dr.select(finished, B.UInt(0), depth_next),
                    dr.select(finished, B.Float(0), t0),
                    dr.select(finished, B.Float(0), t1),
                    dr.select(finished, B.Float(0), t2),
                    dr.select(finished, B.Float(0), t3),
                    dr.select(finished, B.Float(0), t4),
                    dr.select(finished, B.Float(0), t5),
                    segs_t + 1,
                    *sc_t,
                )

            def false_fn(p_t, up_t, h_t, d_t, row_t, na_t, ng_t, depth_t,
                         t0, t1, t2, t3, t4, t5, segs_t, *sc_t):
                return (p_t, false_lanes, up_t, h_t, d_t, row_t, na_t, ng_t, depth_t,
                        t0, t1, t2, t3, t4, t5, segs_t, *sc_t)

            return dr.if_stmt(
                (p_cur, up_s, h_s, d_s, row_s, na_s, ng_s, depth_s,
                 s0, s1, s2, s3, s4, s5, segs_s, *scales_cur),
                in_bounds, true_fn, false_fn, mode='symbolic')

        out = dr.while_loop(state, cond, body, mode='symbolic', label='zones refill megakernel')
        segs_out = out[15]
        eval_vars = [err_ctr, *scores]
        if metrics is not False:
            eval_vars.append(segs_out)
        if visits is not None:
            eval_vars.extend((ctr, visits, written_ids))
        dr.eval(*eval_vars)
        remaining = int(err_ctr[0])
        if remaining:
            raise RuntimeError(f'{remaining} paths still alive after max_events={self.cfg.max_events}')
        if visits is not None:
            _check_assignment(visits, count, ctr=ctr, n_lanes=n_lanes,
                              written_ids=written_ids, offset=offset_int)
        scores_np = np.column_stack([np.asarray(col) for col in scores])
        if metrics is False:
            return scores_np, dict(segments=None, events=None, lane_efficiency=None, n_lanes=n_lanes)
        if metrics == 'deferred':
            backend = self.backend
            return scores_np, dict(segments=None, events=None, lane_efficiency=None, n_lanes=n_lanes,
                                   _finalize_metrics=lambda: _summarize_lane_segs(
                                       [segs_out], backend, n_lanes=n_lanes))
        return scores_np, _summarize_lane_segs([segs_out], self.backend, n_lanes=n_lanes)


def _accumulate_scores(ng_s, na_s, vol, gnd, s0, s1, s2, s3, s4, s5):
    vcol = dr.select(ng_s > 0, dr.select(na_s + 1 >= 3, 5, 4), dr.minimum(na_s + 1, 3))
    gcol = dr.select(na_s >= 3, 5, 4)
    return (
        s0 + (vol + gnd),
        s1 + (dr.select(vcol == 1, vol, 0.) + dr.select(gcol == 1, gnd, 0.)),
        s2 + (dr.select(vcol == 2, vol, 0.) + dr.select(gcol == 2, gnd, 0.)),
        s3 + (dr.select(vcol == 3, vol, 0.) + dr.select(gcol == 3, gnd, 0.)),
        s4 + (dr.select(vcol == 4, vol, 0.) + dr.select(gcol == 4, gnd, 0.)),
        s5 + (dr.select(vcol == 5, vol, 0.) + dr.select(gcol == 5, gnd, 0.)),
    )


def _check_assignment(visits, count, *, ctr=None, n_lanes=None, written_ids=None, offset=0):
    if ctr is not None:
        expected = count + n_lanes
        actual = int(np.asarray(ctr)[0])
        if actual != expected:
            raise RuntimeError(
                f'E_VALIDATE_TICKETS: ticket counter {actual} != expected {expected} '
                f'(count={count}, lanes={n_lanes})')
    v = np.asarray(visits)
    if v.shape != (count,) or not bool((v == 1).all()):
        unvisited = int(np.count_nonzero(v == 0))
        multi = int(np.count_nonzero(v > 1))
        raise RuntimeError(
            f'E_VALIDATE_VISITS: expected every path visited once (count={count}), '
            f'got unvisited={unvisited}, multi_visited={multi}')
    if written_ids is not None:
        w = np.asarray(written_ids, dtype=np.uint32)
        expected_ids = (np.arange(count, dtype=np.uint64) + np.uint64(offset)).astype(np.uint32)
        if w.shape != (count,) or not bool((w == expected_ids).all()):
            bad = np.flatnonzero(w != expected_ids)
            sample = [(int(i), int(w[i]), int(expected_ids[i])) for i in bad[:3]]
            raise RuntimeError(
                f'E_VALIDATE_PATH_ID: path id mismatch at {int(bad.size)} slots '
                f'(count={count}, sample[slot,got,exp]={sample})')


def _compute_lane_efficiency(segments, issued, backend):
    """Return 32-lane warp efficiency on GPU backends; None on LLVM (packet execution)."""
    if backend == 'llvm' or issued <= 0:
        return None
    return segments / issued


def _summarize_lane_segs(segs_list, backend, *, n_lanes=None):
    """Compute segment total and GPU-only warp lane efficiency from device segs buffers."""
    segments = 0
    issued = 0
    arrs = [np.asarray(s) for s in segs_list]
    for arr in arrs:
        segments += int(arr.sum(dtype=np.uint64))
        if backend != 'llvm':
            issued += _warp_issued(arr)
    lane_eff = _compute_lane_efficiency(segments, issued, backend)
    stats = dict(segments=segments, events=segments, lane_efficiency=lane_eff)
    if n_lanes is not None:
        arr0 = arrs[0]
        q10, q50, q90, qmax = (int(x) for x in np.quantile(arr0, [0.1, 0.5, 0.9, 1.0], method='nearest'))
        stats['n_lanes'] = n_lanes
        stats['active_lanes'] = int(np.count_nonzero(arr0))
        stats['lane_segs_quantiles'] = dict(p10=q10, p50=q50, p90=q90, max=qmax)
    return stats


def _warp_issued(segs, warp=32):
    """Return issued lane-iterations: sum over 32-lane warps of 32 * max_iters(warp)."""
    arr = np.asarray(segs)
    n = arr.size
    if n == 0:
        return 0
    n_full = n // warp
    issued = 0
    if n_full:
        full = arr[:n_full * warp].reshape(n_full, warp)
        issued += warp * int(full.max(axis=1).sum(dtype=np.uint64))
    if n > n_full * warp:
        issued += warp * int(arr[n_full * warp:].max())
    return issued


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


def _parse_loop(loop):
    if loop in ('wavefront', 'symbolic'):
        return loop, 0
    if loop == 'refill':
        return 'refill', 32768
    if isinstance(loop, str) and loop.startswith('chunked:'):
        tail = loop.split(':', 1)[1]
        if tail.isdigit() and int(tail) >= 1:
            return 'chunked', int(tail)
    if isinstance(loop, str) and loop.startswith('refill:'):
        tail = loop.split(':', 1)[1]
        if tail.isdigit() and int(tail) >= 1:
            return 'refill', int(tail)
    raise ValueError(f'E_LOOP: expected wavefront, symbolic, chunked:K or refill[:L], got {loop!r}')
