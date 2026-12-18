"""One path segment of the zones tracer: direct score, continuation event, new direction and roulette.

segment works on whole arrays of paths with one kernel per depth. segment_lane gives the same numbers inside a
symbolic loop, where every lane walks the shells itself. The order in which each Stream is drawn is part of the result.
"""
import math

import drjit as dr

from .geometry import LaneRay, Ray, below, first, lane, move, read
from .phase import FOUR_PI, rotate
from .sampling import TICKS, boundary, choose, choose_lane, lane_block_sum, row_cdf, row_cdf_lane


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


def merge_cuts_lane(B, by_length, by_mass):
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


def continue_path(tracer, rng, d, row, frac, dn, pdf, event, end_up, ref, floor):
    """Weight the sampled direction or draw a reflected one, then play roulette.

    event holds the ground flag, the ticket count of the choice, the new position and the scattering and ground
    weights. Returns the new state and the mask of surviving paths.
    """
    cfg, B, phase, guide, sun = tracer.cfg, tracer.B, tracer.phase, tracer.guide, tracer.sun
    ground, count, new_up, new_h, fv, fg = event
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
    return (new_up, new_h, dn, new_row / survival), keep


def segment(tracer, idx, up, h, d, row, na, seed, depth, ref=None, floor=None):
    cfg, B, atm, phase, guide = tracer.cfg, tracer.B, tracer.atm, tracer.phase, tracer.guide
    m, n, sun = dr.width(idx), cfg.nodes, tracer.sun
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
    event = ground, count, new_up, new_h, fv, fg
    state, keep = continue_path(tracer, rng, d, row, frac, dn, pdf, event, end_up, ref, floor)
    return volume_score, ground_score, ground, state, keep


def lane_strata(tracer, ray, edges, path_id, up, h, d, row, seed, depth, skip_zero_shells):
    """Visit the strata in order with one shell cursor.

    Returns the direct score of the segment and, per stratum, the analogue event mass and the guide mass.
    """
    cfg, B, atm, phase, guide, sun = tracer.cfg, tracer.B, tracer.atm, tracer.phase, tracer.guide, tracer.sun
    n = cfg.nodes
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
    return volume_score, analog_vals, g_vals


def lane_event_cdf(tracer, analog_vals, g_vals, ground_mass, ground_kernel, end_up, end_h, d, off):
    """Ticket bounds of the continuation events: one per stratum, then the ground."""
    cfg, B, guide, sun = tracer.cfg, tracer.B, tracer.guide, tracer.sun
    norm = lane_block_sum(analog_vals) + ground_mass
    inv = dr.rcp(dr.select(norm > 0, norm, 1.))
    ps = [a * inv for a in analog_vals]
    pg = ground_mass * inv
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
    return row_cdf_lane(B, masses, supports)


def segment_lane(tracer, path_id, up, h, d, row, na, seed, depth, ref=None, floor=None,
                 *, skip_zero_shells=True):
    cfg, B, atm, phase, guide = tracer.cfg, tracer.B, tracer.atm, tracer.phase, tracer.guide
    n, half, sun = cfg.nodes, cfg.nodes // 2, tracer.sun
    rng = Stream(B, seed, path_id, depth)
    ray = LaneRay(atm, up, h, d, skip_empty_prefix=tracer.skip_empty_prefix)
    total_tau, total_mass = ray.totals()
    by_mass = ray.invert_masses(total_mass, half, stream_masses=tracer.stream_masses)
    inv_half = B.Float(1.0) / half
    by_length = tuple(ray.length * ((B.Float(j) + 1) * inv_half) for j in range(half))
    edges = merge_cuts_lane(B, by_length, by_mass)

    volume_score, analog_vals, g_vals = lane_strata(
        tracer, ray, edges, path_id, up, h, d, row, seed, depth, skip_zero_shells)

    end_up, end_h = move(up, h, d, ray.length, atm.radius)
    end_h = dr.select(ray.ground, atm.bottom, end_h)
    trans = dr.exp(-total_tau)
    ground_mass = dr.select(ray.ground, trans, 0.)
    ground_kernel = ground_mass * cfg.opt.albedo
    mu_sun = dr.maximum(dr.dot(end_up, sun), 0.)
    sun_g = (atm.sunlight_lane(end_up, end_h, sun, active=(ground_kernel > 0.) & (mu_sun > 0.))
             if skip_zero_shells else atm.sunlight(end_up, end_h, sun))
    ground_score = row.x * ground_kernel * mu_sun * sun_g / math.pi

    off = na >= cfg.guide_orders if cfg.guide_orders is not None else B.Bool(False)
    cdf = lane_event_cdf(tracer, analog_vals, g_vals, ground_mass, ground_kernel, end_up, end_h, d, off)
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
    event = ground, count, new_up, new_h, fv, fg
    state, keep = continue_path(tracer, rng, d, row, frac, dn, pdf, event, end_up, ref, floor)
    return volume_score, ground_score, ground, state, keep
