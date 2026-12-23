"""Register-only traversal of the ordered air spans and intervening vacuum.

An interval number addresses a vacuum gap or an optical layer on a monotone
piece. Only the span descriptors depend on the ray, never a layer-sized tape.
"""
import drjit as dr

from ..zones.geometry import below
from .bake import read
from .geometry import _Span


class Flight:
    def __init__(self, ray, ext, sca):
        self.ray, self.ext, self.sca = ray, ext, sca
        B = self.B = ray.world.B
        self.n = ray.world.n
        self.groups = []
        base = B.UInt(0)
        for span, lo, hi in ray.spans:
            down = span.h1 < span.h0
            first = ray._layer(span.h0, down)
            last = ray._layer(span.h1, ~down & (span.h1 != span.h0))
            layers = dr.maximum(first, last) - dr.minimum(first, last) + 1
            stop = base + dr.select(hi > lo, layers + 1, 0)
            self.groups.append((base, stop, first, down, span, lo, hi))
            base = stop
        self.last = base  # final vacuum, including a completely empty flight

    def group(self, i):
        """The span holding interval i: (base, stop, first, down, lo, hi, *polynomial)."""
        B = self.B
        # No member (past the last span): the final vacuum up to the end of the ray.
        out = [B.UInt(0xffffffff), B.UInt(0xffffffff), B.UInt(0), B.Bool(False), self.ray.length, self.ray.length]
        out += [B.Float(0) for _ in range(7)]
        for base, stop, first, down, span, lo, hi in self.groups:
            member = (base <= i) & (i < stop)
            values = (base, stop, first, down, lo, hi, span.lo, span.hi, span.h0, span.h1, span.g0, span.g1, span.q)
            out = [dr.select(member, v, o) for v, o in zip(values, out)]
        return tuple(out)

    def within(self, i, group):
        """Right edge and optical layer of interval i; coincident edges are legal."""
        B = self.B
        base, stop, first, down, lo, hi, *fields = group
        air = (i > base) & (i < stop)
        offset = i - base - 1
        layer = dr.select(air, dr.select(down, first - offset, first + offset), self.n)
        limit = dr.select(air, hi, lo)
        edge_level = dr.minimum(layer + B.UInt(~(air & down)), self.n)
        edge = _Span(*fields).time(read(self.ray.world.z, edge_level))
        return dr.select(~air | (i + 1 >= stop), limit, dr.minimum(edge, limit)), layer

    def interval(self, i):
        return self.within(i, self.group(i))

    def totals(self):
        B = self.B
        return self.ray.fold_segments((B.Float(0), B.Float(0)), lambda acc, lo, hi, j: (
            dr.fma(hi-lo, read(self.ext, j), acc[0]), dr.fma(hi-lo, read(self.sca, j), acc[1])))

    def mass_cuts(self, total, half):
        B = self.B
        targets = tuple(total * ((k+1)/(half+1)) for k in range(half))

        def visit(acc, lo, hi, layer):
            before, cuts = acc
            rate = read(self.sca, layer)
            after = dr.fma(hi-lo, rate, before)
            new = tuple(dr.select((before < target) & (target <= after),
                                  dr.clip(lo + (target-before)/dr.select(rate > 0, rate, 1.), lo, hi), cut)
                        for target, cut in zip(targets, cuts))
            return after, new

        return self.ray.fold_segments((B.Float(0), (B.Float(0),)*half), visit,
                                      keep_going=lambda acc: acc[0] < targets[-1])[1]

    def start(self):
        hi, layer = self.interval(self.B.UInt(0))
        return self.B.UInt(0), hi, layer

    def advance(self, cursor, lo, target):
        """Advance to the forward-owned interval at target, integrating from lo.

        The accumulator is local to this subinterval to retain FP32 accuracy
        even when a thin layer follows a large accumulated optical depth.
        """
        B = self.B
        def step(i, hi, layer, pos, delta, group):
            j = i + 1  # look up another span only on leaving this one
            group = dr.if_stmt((j, group), j >= group[1], lambda j, g: self.group(j), lambda j, g: g,
                               mode='symbolic')
            return j, *self.within(j, group), hi, dr.fma(hi-pos, read(self.ext, layer), delta), group

        i, hi, layer, pos, delta, _ = dr.while_loop(
            (*cursor, lo, B.Float(0), self.group(cursor[0])),
            lambda i, hi, *_: (hi <= target) & (i < self.last),
            step, mode='symbolic', label='ridge stratum cursor')
        return (i, hi, layer), dr.fma(target-pos, read(self.ext, layer), delta)

    def invert(self, start, lo, hi, target):
        """Invert extinction *within* the selected interval, skipping plateaus."""
        B = self.B

        def step(i, pos, left, distance, layer, found):
            edge, j = self.interval(i)
            end = dr.minimum(edge, hi)
            rate = read(self.ext, j)
            depth = (end-pos)*rate
            positive = depth > 0
            t = dr.clip(pos + left/dr.select(rate > 0, rate, 1.), pos, dr.maximum(pos, below(B, end)))
            return (i+1, end, left-depth, dr.select(positive, t, distance),
                    dr.select(positive, j, layer), positive & (left <= depth))

        out = dr.while_loop((start, lo, target, lo, B.UInt(self.n), B.Bool(False)),
                            lambda i, pos, left, t, j, found: (pos < hi) & (i <= self.last) & ~found,
                            step, mode='symbolic', label='ridge conditional distance')
        return out[3:5]
