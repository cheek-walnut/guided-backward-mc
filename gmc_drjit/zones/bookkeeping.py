"""Loop names, order columns, path assignment checks and lane statistics of the zones tracer."""
import drjit as dr
import numpy as np


def accumulate_scores(ng_s, na_s, vol, gnd, s0, s1, s2, s3, s4, s5):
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


def check_assignment(visits, count, *, ctr=None, n_lanes=None, written_ids=None, offset=0):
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


def compute_lane_efficiency(segments, issued, backend):
    """Return 32-lane warp efficiency on GPU backends; None on LLVM (packet execution)."""
    if backend == 'llvm' or issued <= 0:
        return None
    return segments / issued


def summarize_lane_segs(segs_list, backend, *, n_lanes=None):
    """Compute segment total and GPU-only warp lane efficiency from device segs buffers."""
    segments = 0
    issued = 0
    arrs = [np.asarray(s) for s in segs_list]
    for arr in arrs:
        segments += int(arr.sum(dtype=np.uint64))
        if backend != 'llvm':
            issued += warp_issued(arr)
    lane_eff = compute_lane_efficiency(segments, issued, backend)
    stats = dict(segments=segments, events=segments, lane_efficiency=lane_eff)
    if n_lanes is not None:
        arr0 = arrs[0]
        q10, q50, q90, qmax = (int(x) for x in np.quantile(arr0, [0.1, 0.5, 0.9, 1.0], method='nearest'))
        stats['n_lanes'] = n_lanes
        stats['active_lanes'] = int(np.count_nonzero(arr0))
        stats['lane_segs_quantiles'] = dict(p10=q10, p50=q50, p90=q90, max=qmax)
    return stats


def finish_scores(columns, segs_list, metrics, backend, *, n_lanes=None):
    """Copy the order columns to one array and build the statistics now, later ('deferred') or not at all (False)."""
    scores = np.column_stack([np.asarray(col) for col in columns])
    if metrics is not False and metrics != 'deferred':
        return scores, summarize_lane_segs(segs_list, backend, n_lanes=n_lanes)
    stats = dict(segments=None, events=None, lane_efficiency=None)
    if n_lanes is not None:
        stats['n_lanes'] = n_lanes
    if metrics == 'deferred':
        stats['_finalize_metrics'] = lambda: summarize_lane_segs(segs_list, backend, n_lanes=n_lanes)
    return scores, stats


def warp_issued(segs, warp=32):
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


def parse_loop(loop):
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
