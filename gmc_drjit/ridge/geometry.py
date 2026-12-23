"""Batches of FP32 rays through the ridge world: a saddle continued by parabolic caps.

Ridge(backend, levels) takes a Dr.Jit backend module and level heights increasing from 0 km. trace(p, h, d) takes
Cartesian positions and unit directions (Array3f). The height h above the ground travels separately and overrides the
rounding of p.z. Width-one inputs broadcast. advance_height(p, h, d, t) gives the height after a distance t >= 0, also
across a seam or outside the patch.

Ray.length is the distance to the first obstacle or to the last exit from the air, zero for a miss. `ground` marks
entry into the ground and `blocked` also counts a buried side of the patch. ground_distance is +inf without ground.
fold_segments(state, reducer) calls reducer(state, lo, hi, layer) in order on intervals [lo, hi); vacuum has number n,
zero widths are to be ignored, and one layer can repeat across a seam or vertex. layer_at(t) gives the layer ahead of a
boundary and n from the end point on.

column(c) and partial(c, lo, hi) integrate a nonnegative coefficient c per layer, zero in vacuum. invert(c, target)
returns (distance, layer, medium event) for target >= 0. A target equal to the integral on a plateau gives the end of
the interval before it, and target zero the start of the first positive interval. If the whole integral is zero it
returns the start and layer of the first interval and no event. A target above the total gives (length, n, False).
sunlight(p, h, sun, c) gives the visibility and the optical depth up to the end of the ray.

Each monotone piece needs seven polynomial values and its two ends in the air, at most 36 bytes per ray, and a ray has
at most six pieces. Layer boundaries are computed on the way, so no table grows with the number of layers.
"""
from dataclasses import dataclass
from typing import NamedTuple

import drjit as dr
import numpy as np


_EPS = float(np.finfo(np.float32).eps)


def _read(table, index):
    return dr.gather(type(table), table, index)


def _slab(x, dx, lower, upper):
    moving = dx != 0
    den = dr.select(moving, dx, 1.)
    a, b = (lower - x) / den, (upper - x) / den
    return (dr.select(moving, dr.minimum(a, b), -dr.inf),
            dr.select(moving, dr.maximum(a, b), dr.inf),
            moving | ((x >= lower) & (x <= upper)))


def _height(h, slope, q, dt):
    return dr.fma(dt, dr.fma(q, dt, slope), h)


def _stationary_height(h, slope, q, dt):
    # A contact within the rounding error of this local evaluation is a graze.
    value = _height(h, slope, q, dt)
    error = _EPS * (abs(h) + abs(dt * slope) + abs(dt * dt * q))
    return dr.select((dt != 0) & (abs(value) <= error), 0., value)


@dataclass(slots=True)
class _Span:
    lo: object
    hi: object
    h0: object
    h1: object
    g0: object
    g1: object
    q: object

    def time(self, height):
        """Clamped inverse on one monotone branch of h = h0 + g0*u + q*u²."""
        rising = self.h1 >= self.h0
        delta0, delta1 = height - self.h0, height - self.h1
        left = abs(delta0) <= abs(delta1)
        delta = dr.select(left, delta0, delta1)
        slope = dr.select(left, self.g0, self.g1)
        speed = dr.sqrt(dr.maximum(dr.fma(4 * self.q, delta, slope * slope), 0.))
        den = abs(slope) + speed
        step = 2 * abs(delta) / dr.select(den > 0, den, 1.)
        t = dr.select(left, self.lo + step, self.hi - step)
        before = dr.select(rising, delta0 <= 0, delta0 >= 0)
        after = dr.select(rising, delta1 >= 0, delta1 <= 0)
        return dr.select(before, self.lo, dr.select(after, self.hi, dr.clip(t, self.lo, self.hi)))


class Flight(NamedTuple):
    distance: object
    layer: object
    collision: object


class Ridge:
    def __init__(self, backend, levels, *, a2=12742., b2=12742., L=4800., seam=1200., Rc=6371.,
                 layer_lut=False):
        z = np.asarray(levels, dtype=np.float32)
        if (z.ndim != 1 or len(z) < 2 or z[0] != 0 or not np.isfinite(z).all()
                or not (np.diff(z) > 0).all()):
            raise ValueError("E_RIDGE_PARAM: expected increasing finite FP32 levels from zero")
        a2, b2, L, seam, Rc = np.asarray([a2, b2, L, seam, Rc], dtype=np.float32)
        if not np.isfinite([a2, b2, L, seam, Rc]).all() or min(a2, b2, L, Rc) <= 0 or seam < 0:
            raise ValueError("E_RIDGE_PARAM: invalid sizes")
        self.B, self.z, self.n, self.top = backend, backend.Float(z), len(z) - 1, float(z[-1])
        self.a2, self.b2, self.L, self.seam, self.Rc = map(float, (a2, b2, L, seam, Rc))
        self.caps = seam < L
        self.crest = float(seam + (2 * seam / a2) * Rc)
        join = min(seam, L)
        crest = min(L, join + (2 * join / a2) * Rc)

        def profile(x):
            u, v = min(x, join), max(x - join, 0)
            return u * u / a2 + v * (2 * u / a2 - v / (2 * Rc))

        self._layer_lut(z, layer_lut)
        self.zmin = float(min(0, profile(L)) - L * L / b2)
        self.zmax = float(profile(crest) + z[-1])
        self.min_x = self.L if profile(L) < 0 else 0.
        self.max_x = float(crest)

    def _layer_lut(self, z, enabled):
        """Uniform height bins holding the first layer whose ceiling can reach the bin.

        `lut_steps` ceilings remain to be compared, so the result equals the binary
        search. Bins are widened by a relative 1e-5 against FP32 bin rounding.
        """
        self.lut = None
        bins = 4096
        if not enabled or not 1e-3 < float(z[-1]) < 1e6:
            return
        self.lut_scale = float(np.float32(bins / float(z[-1])))
        edges, pad = np.arange(bins + 1) / self.lut_scale, 1e-5 * float(z[-1])
        first = np.searchsorted(z[1:-1].astype(float), edges[:-1] - pad, side='left')
        last = np.searchsorted(z[1:-1].astype(float), edges[1:] + pad, side='right')
        self.lut_steps = int((last - first).max())
        if self.lut_steps <= 3:  # otherwise the binary search is as short
            self.lut, self.lut_bins = self.B.UInt(first), bins

    def _slope(self, x, y, d):
        fx = 2 * x / self.a2
        if self.caps:
            cap_slope = (self.crest - abs(x)) / self.Rc
            fx = dr.select(abs(x) <= self.seam, fx, dr.sign(x) * cap_slope)
        by = (2 * y / self.b2) * d.y
        g = dr.fma(-fx, d.x, d.z + by)
        err = 2 * _EPS * (abs(d.z) + abs(fx * d.x) + abs(by))
        return dr.select(abs(g) <= err, 0., g)

    def _path(self, p, d):
        # Factor the difference of squares to preserve the ruled diagonal exactly.
        if self.a2 == self.b2:
            inner = ((d.y - d.x) * (d.y + d.x)) / self.a2
        else:
            inner = d.y * d.y / self.b2 - d.x * d.x / self.a2
        outer = d.y * d.y / self.b2 + d.x * d.x / (2 * self.Rc)
        sx = dr.select(d.x > 0, -self.seam, self.seam)
        den = dr.select(d.x != 0, d.x, 1.)
        near = dr.select(d.x != 0, (sx - p.x) / den, dr.inf)
        far = dr.select(d.x != 0, (-sx - p.x) / den, dr.inf)
        return inner, outer, sx, near, far

    def _profile_delta(self, r0, r1, dradius):
        """F(r1, 0) - F(r0, 0), factored even when the endpoints share a cap."""
        if not self.caps:
            return dradius * ((r0 + r1) / self.a2)
        cap0, cap1 = r0 > self.seam, r1 > self.seam
        u0, u1 = dr.minimum(r0, self.seam), dr.minimum(r1, self.seam)
        v0, v1 = r0 - u0, r1 - u1
        du = dr.select(~cap0 & ~cap1, dradius, u1 - u0)
        dv = dr.select(cap0 & cap1, dradius, v1 - v0)
        cap_mean_slope = ((self.crest - (self.seam + v0)) +
                          (self.crest - (self.seam + v1))) / (2 * self.Rc)
        return dr.fma(dv, cap_mean_slope, du * ((u0 + u1) / self.a2))

    def _transport(self, p, h, d, t, path):
        """Height increment from launch, factoring the surface difference across joins."""
        inner, outer, sx, near, far = path
        g = self._slope(p.x, p.y, d)
        if not self.caps:
            return _height(h, g, inner, t)
        x = dr.fma(t, d.x, p.x)
        x = dr.select(t == near, sx, dr.select(t == far, -sx, x))
        r0, r1 = abs(p.x), abs(x)
        cap0, cap1 = r0 > self.seam, r1 > self.seam
        different_half = (x < 0) != (p.x < 0)
        # Opposite crests can have a small net surface change after a long flight.
        dradius = dr.fma(t, dr.select(x < 0, -d.x, d.x),
                         dr.select(different_half, -2 * r0, 0.))
        df = self._profile_delta(r0, r1, dradius)
        gy = dr.fma(d.y, dr.fma(t, d.y, 2 * p.y) / self.b2, d.z)
        cross_height = dr.fma(t, gy, h) - df
        same_piece = (~cap0 & ~cap1) | (cap0 & cap1 & ~different_half)
        q = dr.select(cap0, outer, inner)
        # For an endpoint exactly on a join, use the adjoining launch
        # polynomial as well (particularly important on the tangent line).
        same_piece |= (r1 == self.seam) & ~different_half
        return dr.select(same_piece, _height(h, g, q, t), cross_height)

    def _pieces(self, p, launch_h, d, start, end, path, h):
        inner, outer, sx, near, far = path

        def x_at(t):
            x = dr.fma(t, d.x, p.x)
            if self.caps:
                x = dr.select(t == near, sx, dr.select(t == far, -sx, x))
            return x

        lo = start
        x0 = x_at(lo)
        g0 = self._slope(x0, dr.fma(lo, d.y, p.y), d)
        ends = (dr.clip(near, lo, end), dr.clip(far, lo, end), end) if self.caps else (end,)
        for hi in ends:
            x1 = x_at(hi)
            q = dr.select(abs(x0 + x1) <= 2 * self.seam, inner, outer) if self.caps else inner
            dt = hi - lo
            g1 = self._slope(x1, dr.fma(hi, d.y, p.y), d)
            transported = self._transport(p, launch_h, d, hi, path)
            h1 = dr.select(g1 == 0, _stationary_height(h, g0, q, dt), transported)
            h1 = dr.select(dt == 0, h, h1)
            yield _Span(lo, hi, h, h1, g0, g1, q)
            lo, x0, h, g0 = hi, x1, h1, g1

    def advance_height(self, p, h, d, t):
        h, t = self.B.Float(h), self.B.Float(t)
        return self._transport(p, h, d, t, self._path(p, d))

    def trace(self, p, h, d):
        B = self.B
        h = B.Float(h)
        x0, x1, xok = _slab(p.x, d.x, -self.L, self.L)
        y0, y1, yok = _slab(p.y, d.y, -self.L, self.L)
        # Relative z bounds retain a carried sub-ulp height at the corner/crest.
        rx, ry = abs(p.x), abs(p.y)
        bottom = self._profile_delta(rx, B.Float(self.min_x), self.min_x - rx)
        bottom = (bottom - (self.L - ry) * ((self.L + ry) / self.b2)) - h
        top = self._profile_delta(rx, B.Float(self.max_x), self.max_x - rx)
        top = (top + ry * (ry / self.b2)) + (self.top - h)
        z0, z1, zok = _slab(B.Float(0), d.z, bottom, top)
        side = dr.maximum(0., dr.maximum(x0, y0))
        side_end = dr.minimum(x1, y1)
        footprint = xok & yok & (side <= side_end)
        side = dr.select(footprint, side, 0.)
        leave = dr.minimum(side_end, z1)
        box = footprint & zok & (dr.maximum(side, z0) <= leave)
        leave = dr.select(box, leave, side)
        path = self._path(p, d)
        side_h = self._transport(p, h, d, side, path)
        side_h = dr.select((side == 0) & (abs(side_h) <= 1.e-9), 0., side_h)
        buried = footprint & (side_h < 0)
        hit = dr.select(buried, side, dr.inf)
        # Include forward-facing contact even on a zero-width side intersection.
        x, y = dr.fma(side, d.x, p.x), dr.fma(side, d.y, p.y)
        slope = self._slope(x, y, d)
        inner = (abs(x) < self.seam) | ((abs(x) == self.seam) & (x * d.x < 0))
        q = dr.select(inner, path[0], path[1]) if self.caps else path[0]
        contact = footprint & (side_h == 0) & ((slope < 0) | ((slope == 0) & (q < 0)))
        hit = dr.select(contact, side, hit)

        spans = []
        last_air = B.Float(0)
        for piece in self._pieces(p, h, d, side, leave, path, side_h):
            dt = piece.hi - piece.lo
            vertex = -0.5 * piece.g0 / dr.select(piece.q != 0, piece.q, 1.)
            turns = (piece.q != 0) & (vertex > 0) & (vertex < dt)
            t = dr.select(turns, piece.lo + vertex, piece.hi)
            stationary = _stationary_height(piece.h0, piece.g0, piece.q, vertex)
            hv = dr.select(turns, dr.select(stationary == 0, 0., self._transport(p, h, d, t, path)),
                           piece.h1)
            gv = dr.select(turns, 0., piece.g1)
            for span in (_Span(piece.lo, t, piece.h0, hv, piece.g0, gv, piece.q),
                         _Span(t, piece.hi, hv, piece.h1, gv, piece.g1, piece.q)):
                floor, roof = span.time(0.), span.time(self.top)
                enters = (span.h0 >= 0) & ((span.h1 < 0) | ((span.h1 == 0) & (span.g1 < 0)))
                hit = dr.minimum(hit, dr.select((span.hi > span.lo) & enters, floor, dr.inf))
                flat_air = (span.h0 == span.h1) & (span.h0 >= 0) & (span.h0 < self.top)
                lo = dr.select(flat_air, span.lo, dr.minimum(floor, roof))
                hi = dr.minimum(hit, dr.select(flat_air, span.hi, dr.maximum(floor, roof)))
                hi = dr.maximum(lo, hi)
                spans.append((span, lo, hi))
                last_air = dr.select(hi > lo, hi, last_air)
        blocked = dr.isfinite(hit)
        return Ray(self, spans, dr.select(blocked, hit, last_air), blocked & ~buried, blocked)

    def sunlight(self, p, h, sun, c):
        ray = self.trace(p, h, sun)
        return ~ray.blocked, ray.column(c)


class Ray:
    def __init__(self, world, spans, length, ground, blocked):
        self.world, self.spans = world, spans
        self.length, self.ground, self.blocked = length, ground, blocked
        self.ground_distance = dr.select(ground, length, dr.inf)

    def _layer(self, height, left_limit):
        z = self.world.z

        def before(j):
            ceiling = _read(z, j + 1)
            return (ceiling < height) | ((ceiling == height) & ~left_limit)

        world = self.world
        if world.lut is None:
            return world.B.UInt(dr.binary_search(0, world.n - 1, before))
        slot = dr.clip(height * world.lut_scale, 0., world.lut_bins - 1)
        j = _read(world.lut, world.B.UInt(slot))
        for _ in range(world.lut_steps):
            j = j + world.B.UInt((j < world.n - 1) & before(j))
        return j

    def layer_at(self, t):
        t = self.world.B.Float(t)
        layer = self.world.B.UInt(self.world.n)
        for span, lo, hi in self.spans:
            def above(j):
                ceiling = _read(self.world.z, j + 1)
                edge = span.time(ceiling)
                return dr.select(span.h1 < span.h0,
                                 (ceiling <= span.h1) | ((ceiling <= span.h0) & (t < edge)),
                                 (ceiling <= span.h0) | ((ceiling <= span.h1) & (t >= edge)))

            j = dr.binary_search(0, self.world.n - 1, above)
            layer = dr.select((lo <= t) & (t < hi), j, layer)
        return layer

    def fold_segments(self, state, reducer, *, keep_going=None, unroll=1):
        B, n = self.world.B, self.world.n
        previous = B.Float(0)
        for span, lo, hi in self.spans:
            active = hi > lo
            state = reducer(state, previous, dr.select(active, lo, previous), B.UInt(n))
            down = span.h1 < span.h0
            layer = self._layer(span.h0, down)

            def step(start, j, acc):
                # A visit past the span end has zero width; its layer only has to be readable.
                for k in range(unroll):
                    if k:
                        j = dr.minimum(j, n)
                    level = _read(self.world.z, dr.select(down, j, dr.minimum(j + 1, n) if k else j + 1))
                    edge = span.time(level)
                    # Includes a ray lying exactly on the level (upper-layer ownership).
                    beyond = dr.select(down, level <= span.h1, level >= span.h1)
                    stop = dr.select(beyond, hi, dr.clip(edge, start, hi))
                    acc = reducer(acc, start, stop, j)
                    start, j = stop, dr.select(down, j - 1, j + 1)
                return start, j, acc

            def active_layer(start, j, acc):
                valid = (start < hi) & (j < n)
                return valid if keep_going is None else valid & keep_going(acc)

            _, _, state = dr.while_loop(
                (lo, layer, state), active_layer, step,
                mode='symbolic', label='ridge layer intervals')
            previous = dr.select(active, hi, previous)
        return reducer(state, previous, self.length, B.UInt(n))

    def _coefficients(self, c):
        c = self.world.B.Float(c)
        if dr.width(c) != self.world.n:
            raise ValueError("E_RIDGE_COEF: expected one coefficient per layer")
        return c

    def partial(self, c, lo, hi, *, unroll=1):
        c = self._coefficients(c)

        def integrate(tau, start, stop, j):
            ds = dr.maximum(0., dr.minimum(stop, hi) - dr.maximum(start, lo))
            rate = dr.gather(type(c), c, j, active=j < self.world.n)
            return dr.fma(ds, rate, tau)

        return self.fold_segments(self.world.B.Float(0), integrate, unroll=unroll)

    def column(self, c, *, unroll=1):
        return self.partial(c, 0., self.length, unroll=unroll)

    def invert(self, c, target):
        B, n = self.world.B, self.world.n
        target, c = B.Float(target), self._coefficients(c)

        def sample(state, lo, hi, j):
            tau, distance, layer, found = state
            rate = dr.gather(type(c), c, j, active=j < n)
            new_tau = dr.fma(hi - lo, rate, tau)
            select = ~found & (hi > lo) & (rate > 0) & (new_tau > 0) & (target <= new_tau)
            step = (target - tau) / dr.select(rate > 0, rate, 1.)
            t = dr.select(target == new_tau, hi, dr.clip(lo + step, lo, hi))
            layer = dr.select((target == 0) & (lo == 0) & (hi > lo), j, layer)
            return new_tau, dr.select(select, t, distance), dr.select(select, j, layer), found | select

        _, distance, layer, found = self.fold_segments(
            (B.Float(0), dr.select(target == 0, 0., self.length), B.UInt(n), B.Bool(False)),
            sample, keep_going=lambda state: ~state[-1])
        return Flight(distance, layer, found)
