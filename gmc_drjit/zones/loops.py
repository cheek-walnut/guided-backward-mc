"""Path loops of the zones tracer: one kernel per depth (wavefront) or lane kernels that run whole paths."""
import drjit as dr
import numpy as np

from gmc.estimator import ORDERS
from .bookkeeping import accumulate_scores, check_assignment, finish_scores
from .geometry import lane, read
from .segment import segment, segment_lane


def wavefront(tracer, up, h, d, ref, floor, count, seed, offset):
    """Launch one kernel per depth and keep only the surviving paths."""
    B = tracer.B
    if count == 0:
        return np.zeros((0, len(ORDERS)), dtype=np.float32), dict(segments=0, events=0, lane_efficiency=None)
    idx = dr.arange(B.UInt, count)
    scores = [dr.zeros(B.Float, count) for _ in ORDERS]
    row = B.Array3f(1, 0, 0)
    na, ng = B.UInt(0), B.UInt(0)
    seed = dr.opaque(B.UInt64, seed)
    offset = dr.opaque(B.UInt, offset)
    segments = 0
    for depth in range(tracer.cfg.max_events):
        segments += dr.width(idx)
        vol, gnd, ground, state, keep = segment(tracer, idx + offset, up, h, d, row, na, seed,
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
        raise RuntimeError(f'{dr.width(idx)} paths still alive after max_events={tracer.cfg.max_events}')
    return (np.column_stack([np.asarray(col) for col in scores]),
            dict(segments=segments, events=segments, lane_efficiency=None))


def fault_claim(tracer, claim_p, count_u):
    """Tests only: corrupt the claimed path number as tracer._test_fault asks."""
    fault = tracer._test_fault
    if fault is None:
        return claim_p
    B = tracer.B
    kind = fault[0]
    if kind == 'duplicate':
        k = int(fault[1])
        return dr.select(claim_p == B.UInt(k + 1), B.UInt(k), claim_p)
    if kind == 'duplicate_ticket':
        k = int(fault[1])
        return dr.select(claim_p == count_u, B.UInt(k), claim_p)
    return claim_p


def fault_write(tracer, slot, active):
    """Tests only: corrupt the score slot as tracer._test_fault asks."""
    fault = tracer._test_fault
    if fault is None:
        return slot, active
    B = tracer.B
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


def symbolic(tracer, up, h, d, ref, floor, count, seed, offset,
             *, validate=False, skip_zero_shells=True, metrics=True):
    """Run every path to its end in one kernel, one lane per path."""
    if count == 0:
        return np.zeros((0, len(ORDERS)), dtype=np.float32), dict(segments=0, events=0, lane_efficiency=None)
    if tracer.cfg.max_events <= 0:
        raise RuntimeError(f'{count} paths still alive after max_events={tracer.cfg.max_events}')
    B = tracer.B
    offset_int = int(offset)
    idx = dr.arange(B.UInt, count)
    seed = dr.opaque(B.UInt64, seed)
    offset_u = dr.opaque(B.UInt, offset_int)
    limit = dr.opaque(B.UInt, tracer.cfg.max_events)
    src_idx = idx
    if tracer._test_fault is not None and tracer._test_fault[0] == 'swap':
        a, b = int(tracer._test_fault[1]), int(tracer._test_fault[2])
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
        vol, gnd, ground, (new_up, new_h, dn, new_row), keep = segment_lane(
            tracer, path_id, up_s, h_s, d_s, row_s, na_s, seed, depth_s, ref, floor,
            skip_zero_shells=skip_zero_shells)
        s0, s1, s2, s3, s4, s5 = accumulate_scores(ng_s, na_s, vol, gnd, s0, s1, s2, s3, s4, s5)
        depth_next = depth_s + 1
        if visits is not None:
            done = (~keep) | (depth_next >= limit)
            if tracer._test_fault is not None and tracer._test_fault[0] in ('skip', 'duplicate'):
                write_slot, done = fault_write(tracer, idx, done)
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
        raise RuntimeError(f'{remaining} paths still alive after max_events={tracer.cfg.max_events}')
    if visits is not None:
        check_assignment(visits, count, written_ids=written_ids, offset=offset_int)
    return finish_scores(scores_out, [segs_out], metrics, tracer.backend)


def chunked(tracer, up, h, d, ref, floor, count, seed, offset, chunk_steps,
            *, validate=False, skip_zero_shells=True, metrics=True):
    """Run lanes for chunk_steps segments per kernel and compact the survivors in between."""
    if count == 0:
        return np.zeros((0, len(ORDERS)), dtype=np.float32), dict(segments=0, events=0, lane_efficiency=None)
    if tracer.cfg.max_events <= 0:
        raise RuntimeError(f'{count} paths still alive after max_events={tracer.cfg.max_events}')
    B = tracer.B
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
    for base in range(0, tracer.cfg.max_events, chunk_steps):
        m = dr.width(idx)
        stop = dr.opaque(B.UInt, min(base + chunk_steps, tracer.cfg.max_events))
        start_d = dr.full(B.UInt, base, m) if base == 0 else dr.zeros(B.UInt, m) + dr.opaque(B.UInt, base)
        path_id = idx + offset_u
        ref_c, floor_c = lane(ref, idx), lane(floor, idx)
        cur_scores = tuple(read(s, idx) for s in scores)
        state = (up, h, d, row, na, ng, start_d, dr.full(B.Bool, True, m), *cur_scores, dr.zeros(B.UInt, m))

        def cond(up_s, h_s, d_s, row_s, na_s, ng_s, depth_s, alive_s, *_):
            return alive_s & (depth_s < stop)

        def body(up_s, h_s, d_s, row_s, na_s, ng_s, depth_s, alive_s, s0, s1, s2, s3, s4, s5, segs_s):
            vol, gnd, ground, (new_up, new_h, dn, new_row), keep = segment_lane(
                tracer, path_id, up_s, h_s, d_s, row_s, na_s, seed, depth_s, ref_c, floor_c,
                skip_zero_shells=skip_zero_shells)
            s0, s1, s2, s3, s4, s5 = accumulate_scores(ng_s, na_s, vol, gnd, s0, s1, s2, s3, s4, s5)
            return (new_up, new_h, dn, new_row, na_s + B.UInt(~ground), ng_s + B.UInt(ground),
                    depth_s + 1, keep, s0, s1, s2, s3, s4, s5, segs_s + 1)

        out = dr.while_loop(state, cond, body, mode='symbolic', label='zones chunked megakernel')
        up_o, h_o, d_o, row_o, na_o, ng_o, _, alive_o = out[:8]
        scores_o = out[8:14]
        segs_o = out[14]
        write_slot, done_active = fault_write(tracer, idx, ~alive_o)
        if tracer._test_fault is not None and tracer._test_fault[0] == 'skip':
            k_skip = B.UInt(int(tracer._test_fault[1]))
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
        raise RuntimeError(f'{dr.width(idx)} paths still alive after max_events={tracer.cfg.max_events}')
    if visits is not None:
        check_assignment(visits, count, written_ids=written_ids, offset=offset_int)
    return finish_scores(scores, segs_chunks, metrics, tracer.backend)


def refill(tracer, up, h, d, ref, floor, count, seed, offset, max_lanes,
           *, validate=False, skip_zero_shells=True, metrics=True):
    """Run one kernel on at most max_lanes lanes. A lane whose path ends claims the next path."""
    if count == 0:
        return (np.zeros((0, len(ORDERS)), dtype=np.float32),
                dict(segments=0, events=0, lane_efficiency=None,
                     n_lanes=0, active_lanes=0, lane_segs_quantiles=None))
    if tracer.cfg.max_events <= 0:
        raise RuntimeError(f'{count} paths still alive after max_events={tracer.cfg.max_events}')
    B = tracer.B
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
    limit = dr.opaque(B.UInt, tracer.cfg.max_events)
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
        if tracer._test_fault is not None:
            claim_p = fault_claim(tracer, claim_p, count_u)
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
            vol, gnd, ground, (new_up, new_h, dn, new_row), keep = segment_lane(
                tracer, path_id_t, up_t, h_t, d_t, row_t, na_t, seed, depth_t, ref_arg, floor_arg,
                skip_zero_shells=skip_zero_shells)
            t0, t1, t2, t3, t4, t5 = accumulate_scores(ng_t, na_t, vol, gnd, t0, t1, t2, t3, t4, t5)

            depth_next = depth_t + 1
            hit_limit = keep & (depth_next >= limit)
            finished = (~keep) | hit_limit
            dr.scatter_inc(err_ctr, B.UInt(0), active=hit_limit)
            write_slot, write_active = p_t, finished
            if tracer._test_fault is not None and tracer._test_fault[0] in ('skip', 'swap'):
                write_slot, write_active = fault_write(tracer, p_t, finished)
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
        raise RuntimeError(f'{remaining} paths still alive after max_events={tracer.cfg.max_events}')
    if visits is not None:
        check_assignment(visits, count, ctr=ctr, n_lanes=n_lanes,
                          written_ids=written_ids, offset=offset_int)
    return finish_scores(scores, [segs_out], metrics, tracer.backend, n_lanes=n_lanes)
