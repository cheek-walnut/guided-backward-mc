"""Discrete proposals on the 23 uniformly random high bits of a Philox word."""
import drjit as dr
import numpy as np

from .geometry import first, read

TICKS = 1 << 23


def boundary(B, probability):
    """Integer upper boundary for the half-open float32 comparison u < p."""
    return B.UInt(dr.ceil(dr.clip(probability, 0., 1.) * TICKS))


def table_cdf(cumulative, ticks=TICKS):
    """Quantize each host row, keeping one ticket per positive increment."""
    cumulative = np.asarray(cumulative)
    positive = np.diff(cumulative, prepend=np.zeros_like(cumulative[..., :1]), axis=-1) > 0
    reserved = np.cumsum(positive, axis=-1)
    return (reserved + np.rint(cumulative * (ticks - reserved[..., -1:]))).astype(np.uint32)


def row_cdf(B, mass, support, width, ticks=TICKS):
    """Inclusive upper bounds. Sum integer weights so all prefixes are monotone."""
    if width > ticks:
        raise ValueError('E_TICKET_CAPACITY: more categories than random tickets')
    i = dr.arange(B.UInt, dr.width(mass)) // width
    total = dr.block_sum(mass, width)
    relative = mass / read(dr.select(total > 0, total, 1.), i)
    units = B.UInt(dr.round(dr.clip(relative, 0., 1.) * ticks))
    prefix = dr.block_prefix_sum(units, width, exclusive=False)
    reserved = dr.block_prefix_sum(B.UInt(support), width, exclusive=False)
    last = i * width + width - 1
    end = read(prefix, last)
    free = ticks - read(reserved, last)
    fraction = B.Float(prefix) / B.Float(dr.maximum(end, 1))
    extra = B.UInt(dr.round(dr.clip(fraction, 0., 1.) * B.Float(free)))
    # A row with only reserved tickets is possible on small test grids.
    extra = dr.select(end == 0, dr.select(reserved > 0, free, 0),
                      dr.select(prefix == end, free, extra))
    return reserved + extra


def count_at(cdf, start, index):
    end = read(cdf, start + index)
    before = dr.select(index > 0, read(cdf, start + dr.maximum(index, 1) - 1), 0)
    return end - before


def choose(B, cdf, start, width, ticket):
    index = first(B.UInt, width - 1, lambda j: read(cdf, start + j) <= ticket)
    return index, count_at(cdf, start, index)


def lane_block_sum(cols):
    """Reduce lane-wise floats in 16-wide -> 4-wide -> scalar order.

    Matches Dr.Jit 1.5.0 arm64 LLVM KernelType.BlockReduce; byte-identical pairing is
    only required for repository strata counts nodes in {4, 8, 16, 32}.
    """
    def fold4(a):
        return (a[0] + a[1]) + (a[2] + a[3])

    w, pos, res = len(cols), 0, None
    if w >= 16:
        pos = (w // 16) * 16
        acc = list(cols[:16])
        for j in range(16, pos):
            acc[j % 16] = acc[j % 16] + cols[j]
        res = fold4([((acc[k] + acc[k + 4]) + acc[k + 8]) + acc[k + 12] for k in range(4)])
    if w - pos >= 4:
        end = pos + ((w - pos) // 4) * 4
        acc = list(cols[pos:pos + 4]) if res is None else [res + cols[pos], *cols[pos + 1:pos + 4]]
        for j in range(pos + 4, end):
            acc[(j - pos) % 4] = acc[(j - pos) % 4] + cols[j]
        res, pos = fold4(acc), end
    if res is None:
        res, pos = cols[0], 1
    for j in range(pos, w):
        res = res + cols[j]
    return res


def row_cdf_lane(B, masses, supports, ticks=TICKS):
    """Per-lane equivalent of row_cdf on a Python sequence of lane-wise weights."""
    width = len(masses)
    if width > ticks:
        raise ValueError('E_TICKET_CAPACITY: more categories than random tickets')
    total = lane_block_sum(masses)
    denom = dr.select(total > 0, total, 1.)
    prefixes, reserveds = [], []
    p_acc, r_acc = B.UInt(0), B.UInt(0)
    for m, s in zip(masses, supports):
        relative = m / denom
        p_acc = p_acc + B.UInt(dr.round(dr.clip(relative, 0., 1.) * ticks))
        r_acc = r_acc + B.UInt(s)
        prefixes.append(p_acc)
        reserveds.append(r_acc)
    end = prefixes[-1]
    free_u = ticks - reserveds[-1]
    free = B.Float(free_u)
    denom_end = B.Float(dr.maximum(end, 1))
    out = []
    for prefix, reserved in zip(prefixes, reserveds):
        fraction = B.Float(prefix) / denom_end
        extra = B.UInt(dr.round(dr.clip(fraction, 0., 1.) * free))
        extra = dr.select(end == 0, dr.select(reserved > 0, free_u, 0),
                          dr.select(prefix == end, free_u, extra))
        out.append(reserved + extra)
    return tuple(out)


def count_at_lane(B, cdf_row, index):
    prev = B.UInt(0)
    end = cdf_row[0]
    for j in range(1, len(cdf_row)):
        match = index == j
        prev = dr.select(match, cdf_row[j - 1], prev)
        end = dr.select(match, cdf_row[j], end)
    return end - prev


def choose_lane(B, cdf_row, ticket):
    index = B.UInt(0)
    prev = B.UInt(0)
    end = cdf_row[0]
    for j in range(len(cdf_row) - 1):
        advance = cdf_row[j] <= ticket
        index = dr.select(advance, B.UInt(j + 1), index)
        prev = dr.select(advance, cdf_row[j], prev)
        end = dr.select(advance, cdf_row[j + 1], end)
    return index, end - prev


def block_sum_order_matches(B, widths, *, rows=128, seed=7):
    """Return True if dr.block_sum matches lane_block_sum byte-for-byte for every width."""
    rng = np.random.default_rng(seed)
    for w in dict.fromkeys(int(w) for w in widths):
        if w < 1:
            raise ValueError(f'E_WIDTH: expected positive block width, got {w}')
        x = rng.uniform(0.1, 10.0, size=(rows, w)).astype(np.float32)
        ref = np.asarray(dr.block_sum(B.Float(x.ravel()), w))
        got = np.asarray(lane_block_sum([B.Float(np.ascontiguousarray(x[:, j])) for j in range(w)]))
        if ref.shape != got.shape or ref.dtype != got.dtype or ref.tobytes() != got.tobytes():
            return False
    return True
