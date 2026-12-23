"""Straight unit rays through an atmosphere whose layers follow a curved surface, in km.

The ground is z = f(x, y) over the square |x|, |y| <= L, and height is the vertical offset z - f. The air depends on
height alone. Outside the square is vacuum, so the edge of the patch is part of the world: rays leave through it.
Saddle: f = x^2/a^2 - y^2/b^2. With a^2 = b^2 = 12742 km both principal radii of curvature at the origin are 6371 km.
Ridge: the same surface for |x| <= seam, continued with matching slope by parabolic caps of radius Rc.
"""
import numpy as np

from .geometry import search_rows

SADDLE_SCALE = np.sqrt(12742.0)
PATCH_L = 1200.0


def _roots(a, b, c):
    """Both real roots of a quadratic, infinity for absent roots."""
    disc = b * b - 4 * a * c
    q = -0.5 * (b + np.copysign(np.sqrt(np.maximum(disc, 0)), b))
    with np.errstate(divide='ignore', invalid='ignore'):
        first = np.where(a != 0, q / a, np.where(b != 0, -c / b, np.inf))
        second = np.where((a != 0) & (q != 0), c / q, np.inf)
    return np.where(disc >= 0, first, np.inf), np.where(disc >= 0, second, np.inf)


def _take(table, k):
    return np.take_along_axis(table, k, axis=1)


def _ordered(a, b):
    return np.minimum(a, b), np.maximum(a, b)


class Ray:
    """Breakpoints are distances from the start. Padding has zero length and vacuum layer n."""
    def __init__(self, brk, layer, ground, blocked=None):
        self.brk, self.layer, self.ground = brk, layer, ground
        # A buried patch side stops a beam but has no reflecting terrain surface.
        self.blocked = ground if blocked is None else blocked
        self.t0, self.length = brk[:, 0], brk[:, -1]
        self.len = np.diff(brk, axis=1)

    def layer_of(self, k):
        if k.ndim == 1:
            return self.layer[np.arange(len(k)), k]
        return _take(self.layer, k)

    def column(self, coef):
        return (self.len * np.append(coef, 0.)[self.layer]).sum(axis=1)

    def cumulative(self, coef):
        c = np.append(coef, 0.)[self.layer]
        return np.cumsum(self.len * c, axis=1), c

    def locate(self, t):
        return search_rows(self.brk[:, 1:-1], t, np.less_equal)

    def partial(self, cum, c, t):
        k = self.locate(t)
        before = np.where(k > 0, _take(cum, np.maximum(k - 1, 0)), 0.)
        step = np.clip(t - _take(self.brk, k), 0., _take(self.len, k))
        return before + _take(c, k) * step, k

    def invert(self, cum, c, target):
        k = search_rows(cum[:, :-1], target, np.less)
        # At zero use the first positive interval, skipping leading vacuum.
        k = np.where((target == 0) & (cum[:, -1:] > 0), (cum > 0).argmax(axis=1)[:, None], k)
        before = np.where(k > 0, _take(cum, np.maximum(k - 1, 0)), 0.)
        ck = _take(c, k)
        step = (target - before) / np.where(ck > 0, ck, 1.)
        return _take(self.brk, k) + np.clip(step, 0., _take(self.len, k)), k


class _Layers:
    def __init__(self, z):
        self.z = np.asarray(z, dtype=float)
        self.n = len(self.z) - 1
        # Solar rays are consumed one batch at a time. Bound temporary root tables too.
        self.trace_chunk = min(200000, max(1, 1000000 // len(self.z)))

    def trace(self, p, d):
        p, d = np.broadcast_arrays(np.asarray(p, float), np.asarray(d, float))
        if len(p) <= self.trace_chunk:
            return self._trace(p, d)
        parts = [self._trace(p[i:i + self.trace_chunk], d[i:i + self.trace_chunk])
                 for i in range(0, len(p), self.trace_chunk)]
        width = max(ray.layer.shape[1] for ray in parts)
        brk = np.empty((len(p), width + 1))
        layer = np.full((len(p), width), self.n, dtype=parts[0].layer.dtype)
        for i, ray in enumerate(parts):
            rows = slice(i * self.trace_chunk, i * self.trace_chunk + len(ray.length))
            k = ray.layer.shape[1]
            brk[rows, :k + 1], brk[rows, k + 1:] = ray.brk, ray.length[:, None]
            layer[rows, :k] = ray.layer
        return Ray(brk, layer, np.concatenate([ray.ground for ray in parts]),
                   np.concatenate([ray.blocked for ray in parts]))

    def _trace(self, p, d):
        first, second, entry, end, ground, blocked = self._crossings(p, d)
        # Sort interior crossings; the repeated endpoint pads shorter rows.
        cuts = np.concatenate((entry[:, None], first, second), axis=1)
        inside = (cuts > 0) & (cuts < end[:, None]) & (cuts >= entry[:, None])
        cuts = np.where(inside, cuts, end[:, None])
        cuts.sort(axis=1)
        width = int(inside.sum(axis=1).max(initial=0))
        brk = np.column_stack((np.zeros(len(p)), cuts[:, :width], end))
        mid = (brk[:, :-1] + brk[:, 1:]) * 0.5
        # Evaluate height directly without an (m, K, 3) position array.
        layer = self._mid_layer(p, d, mid)
        layer[(brk[:, :-1] == brk[:, 1:]) | (mid < entry[:, None])] = self.n
        return Ray(brk, layer, ground, blocked)

    def ground_normal(self, x):
        return self.up(x)

    def ground_cosine(self, x, sun):
        """Cosine of the solar incidence on the ground at points x, zero from below."""
        return np.maximum(self.up(x) @ sun, 0)


class Saddle(_Layers):
    def __init__(self, z, a=SADDLE_SCALE, b=SADDLE_SCALE, L=PATCH_L):
        super().__init__(z)
        if (self.z.ndim != 1 or len(self.z) < 2 or self.z[0] != 0 or not np.isfinite(self.z).all()
                or not (np.diff(self.z) > 0).all()):
            raise ValueError('E_SADDLE_LEVELS: expected increasing finite levels starting at zero')
        if not all(np.isfinite(v) and v > 0 for v in (a, b, L)):
            raise ValueError('E_SADDLE_SIZE: a, b and L must be positive and finite')
        self.a2, self.b2, self.L = a ** 2, b ** 2, L
        self.box_lo = np.array([-L, -L, -L ** 2 / self.b2])
        self.box_hi = np.array([L, L, L ** 2 / self.a2 + self.z[-1]])

    def height(self, x):
        return x[..., 2] - (x[..., 0] ** 2 / self.a2 - x[..., 1] ** 2 / self.b2)

    def up(self, x):
        n = np.stack((-2 * x[..., 0] / self.a2, 2 * x[..., 1] / self.b2, np.ones_like(x[..., 2])), axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def _coeff(self, p, d):
        a = d[..., 0] ** 2 / self.a2 - d[..., 1] ** 2 / self.b2
        b = 2 * (p[..., 0] * d[..., 0] / self.a2 - p[..., 1] * d[..., 1] / self.b2) - d[..., 2]
        return a, b, -self.height(p)

    def _box_interval(self, p, d):
        """Clip the air box, stopping earlier if the footprint is entered below ground."""
        moving = d != 0
        den = np.where(moving, d, 1.)
        lo, hi = _ordered((self.box_lo - p) / den, (self.box_hi - p) / den)
        lo, hi = np.where(moving, lo, -np.inf), np.where(moving, hi, np.inf)
        outside = ~moving & ((p < self.box_lo) | (p > self.box_hi))
        side = np.maximum(lo[..., :2].max(-1), 0.)
        crosses = (side <= hi[..., :2].min(-1)) & ~outside[..., :2].any(-1)
        entry = np.maximum(side, lo[..., 2])
        leave = hi.min(-1)
        valid = (entry <= leave) & ~outside.any(-1)
        at_side = p + side[..., None] * d
        h = self.height(at_side)
        err = 8*np.finfo(float).eps * (abs(at_side[..., 2]) + at_side[..., 1]**2 / self.b2
                                       + abs(at_side[..., 2] - h))
        buried = crosses & (h < -np.where(side == 0, np.maximum(1e-9, err), err))
        entry = np.where(buried, side, np.where(valid, entry, 0.))
        leave = np.where(buried, side, np.where(valid, leave, 0.))
        return entry, leave, buried

    def _ground(self, p, d, a, b, c, entry, buried):
        # Snap the constant only in the ground equation. An outward self-root
        # is then exactly zero while its distant partner is still present.
        on = np.abs(c) <= 1e-9
        c = np.where(on, 0., c)
        if on.any():
            scale = (2*abs(p[..., 0]*d[..., 0]) / self.a2
                     + 2*abs(p[..., 1]*d[..., 1]) / self.b2 + abs(d[..., 2]))
            b = np.where(on & (abs(b) <= 8*np.finfo(float).eps * scale), 0., b)
        enters = (b > 0) | ((b == 0) & (a > 0))
        answer = np.where(on & enters & (np.abs(p[..., :2]) <= self.L).all(axis=-1), 0., np.inf)
        answer = np.where(buried, entry, answer)
        # Re-evaluate the one-sided contact where a ray comes through a side.
        if (entry > 0).any():
            point = p + entry[..., None] * d
            _, slope, offset = self._coeff(point, d)
            at_ground = (offset == 0) & ((slope > 0) | ((slope == 0) & (a > 0)))
            answer = np.where((entry > 0) & at_ground, entry, answer)
        disc = b * b - 4 * a * c
        # Cancellation at a double root can leave a few ulps of positive discriminant.
        crosses = disc > 8 * np.finfo(float).eps * (b * b + np.abs(4 * a * c))
        for root in _roots(a, b, c):
            t = np.where(np.isfinite(root), root, 0.)
            xy = p[..., :2] + t[..., None] * d[..., :2]
            enters = crosses & (2 * a * t + b > 0) & (t > 0)
            answer = np.minimum(answer, np.where(enters & (np.abs(xy) <= self.L + 1e-10).all(axis=-1), t, np.inf))
        return answer

    def lit(self, pos, sun):
        pos, sun = np.asarray(pos), np.asarray(sun)
        entry, _, buried = self._box_interval(pos, sun)
        return ~np.isfinite(self._ground(pos, sun, *self._coeff(pos, sun), entry, buried))

    def _crossings(self, p, d):
        a, b, c = self._coeff(p, d)
        entry, box, buried = self._box_interval(p, d)
        first, second = _roots(a[:, None], b[:, None], c[:, None] + self.z[None, 1:])
        # If the box ends in vacuum, retain the last upward crossing of the top.
        exit_top = np.zeros(len(p))
        for root in (first[:, -1], second[:, -1]):
            t = np.where(np.isfinite(root), root, -1.)
            exits = (t >= entry) & (t <= box) & (2 * a * t + b < 0)
            exit_top = np.maximum(exit_top, np.where(exits, t, 0.))
        h_box = -((a * box + b) * box + c)
        slope = -(2 * a * box + b)
        air_before_box = (h_box < self.z[-1]) | ((h_box == self.z[-1]) & ((slope > 0) | ((slope == 0) & (a > 0))))
        out = np.where(air_before_box, box, exit_top)
        hit = self._ground(p, d, a, b, c, entry, buried)
        blocked = buried | (hit <= out + 1e-10)
        return first, second, entry, np.where(blocked, hit, out), blocked & ~buried, blocked

    def _mid_layer(self, p, d, t):
        a, b, c = self._coeff(p, d)
        h = -((a[:, None] * t + b[:, None]) * t + c[:, None])
        return np.maximum(np.searchsorted(self.z, h, side='right') - 1, 0)


class Ridge(Saddle):
    """A saddle joined at x = ±seam to two concave parabolic caps."""

    def __init__(self, z, a=SADDLE_SCALE, b=SADDLE_SCALE, L=4800., seam=1200., Rc=6371.):
        try:
            z = np.asarray(z, dtype=float)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError('E_RIDGE_PARAM: expected numerical levels') from exc
        sizes = (a, b, L, seam, Rc)
        if not all(np.ndim(v) == 0 and np.asarray(v).dtype.kind in 'iuf' and np.isfinite(v) for v in sizes):
            raise ValueError('E_RIDGE_PARAM: sizes must be finite real scalars')
        if min(a, b, L, Rc) <= 0 or seam < 0:
            raise ValueError('E_RIDGE_PARAM: sizes must be positive and finite, seam nonnegative and finite')
        if z.ndim != 1 or len(z) < 2 or z[0] != 0 or not np.isfinite(z).all() or not (np.diff(z) > 0).all():
            raise ValueError('E_RIDGE_PARAM: expected increasing finite levels starting at zero')
        self.seam, self.Rc = float(seam), float(Rc)
        if seam < L:
            a, b, L = map(float, (a, b, L))
        try:
            with np.errstate(over='raise', divide='raise', invalid='raise'):
                super().__init__(z, a, b, L)
                if seam < L:
                    crest = min(L, self.seam + 2 * self.seam / self.a2 * self.Rc)
                    self.box_lo[2] += min(0., self._profile(L))
                    self.box_hi[2] = self._profile(crest) + z[-1]
        except (OverflowError, ZeroDivisionError, FloatingPointError) as exc:
            raise ValueError('E_RIDGE_PARAM: sizes must give representable bounds') from exc

    def _profile(self, x):
        u = np.minimum(np.abs(x), self.seam)
        v = np.abs(x) - u
        return u ** 2 / self.a2 + v * (2 * u / self.a2 - 0.5 * v / self.Rc)

    def _slope(self, x):
        u = np.minimum(np.abs(x), self.seam)
        return np.sign(x) * (2 * u / self.a2 - (np.abs(x) - u) / self.Rc)

    def height(self, x):
        if self.seam >= self.L:
            return super().height(np.asarray(x))
        x = np.asarray(x, float)
        return x[..., 2] - (self._profile(x[..., 0]) - x[..., 1] ** 2 / self.b2)

    def up(self, x):
        if self.seam >= self.L:
            return super().up(np.asarray(x))
        x = np.asarray(x, float)
        n = np.stack((-self._slope(x[..., 0]), 2 * x[..., 1] / self.b2, np.ones_like(x[..., 2])), axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)


    @staticmethod
    def _piece_roots(a, b, c, lo, hi, b_end, at_end, err):
        """Interior cuts and the first downward ground crossing of one open piece."""
        first, second = _roots(a, b, c)
        disc = b*b - 4*a*c
        disc_err = 8*np.finfo(float).eps*(b*b + abs(4*a*c)) + 4*abs(a)*err
        # The computed height at the origin also has roundoff. Near a graze
        # it can dominate the cancellation in the discriminant itself.
        double = (a != 0) & (c != 0) & (abs(disc) <= disc_err)
        den = np.where(a != 0, a, 1.)
        first = np.where(double, -0.5*b/den, first)
        second = np.where(double | (first == second), np.inf, second)
        # If the far endpoint is itself a root, factor there. Its other
        # root is hi - h'(hi)/a. When both endpoints are roots neither
        # belongs to the open piece.
        partner = np.where((a != 0) & (c != 0), hi - b_end/den, np.inf)
        roots = (np.where(at_end, np.inf, lo + first), np.where(at_end, partner, lo + second))
        cuts = []
        hit = np.full(len(a), np.inf)
        for root in roots:
            interior = (lo < root) & (root < hi)
            t = np.where(interior[:, 0], root[:, 0], lo[:, 0])
            slope = b[:, 0] + 2*a[:, 0]*(t - lo[:, 0])
            enters = np.where(at_end[:, 0], b_end[:, 0] > 0, ~double[:, 0] & (slope < 0))
            hit = np.minimum(hit, np.where(interior[:, 0] & enters, t, np.inf))
            if c.shape[1] > 1:
                cuts.append(np.where(interior[:, 1:], root[:, 1:], np.inf))
        return cuts, hit

    def _events(self, p, d, levels):
        """Ground entry and interior level cuts in the bounded portions of the three quadratics."""
        entry, leave, buried = self._box_interval(p, d)
        dx, dy, dz = d.T
        near_x = np.where(dx > 0, -self.seam, self.seam)
        den = np.where(dx != 0, dx, 1.)
        near = np.where(dx != 0, (near_x - p[:, 0]) / den, np.inf)
        far = np.where(dx != 0, (-near_x - p[:, 0]) / den, np.inf)
        inner_a = dy ** 2 / self.b2 - dx ** 2 / self.a2
        outer_a = dy ** 2 / self.b2 + 0.5 * dx ** 2 / self.Rc
        eps = 8 * np.finfo(float).eps

        def boundary(t):
            x, y, z = (p + t[:, None] * d).T
            x = np.where(t == near, near_x, np.where(t == far, -near_x, x))
            fx, fy = self._profile(x), y ** 2 / self.b2
            h = z - (fx - fy)
            bx, by = self._slope(x) * dx, 2 * y / self.b2 * dy
            b = dz - bx + by
            b = np.where(abs(b) <= eps * (abs(dz) + abs(bx) + abs(by)), 0., b)
            # Arithmetic uncertainty at this endpoint, especially z = p_z + t d_z.
            err = eps * (abs(p[:, 2]) + abs(t * dz) + abs(fx) + fy)
            # A stationary contact enters solid if the forward piece bends down.
            inner = (abs(x) < self.seam) | ((abs(x) == self.seam) & (x * dx < 0))
            enters = (b < 0) | ((b == 0) & inner & (inner_a < 0))
            ground = enters & (abs(h) <= np.where(t == 0, np.maximum(err, 1e-9), err))
            return x, h, b, err, ground

        lo = entry
        x0, h0, b0, err0, ground0 = boundary(lo)
        hit = np.where(buried | (ground0 & ((lo > 0) | (abs(p[:, :2]) <= self.L).all(1))), lo, np.inf)
        cuts, level_lines = [], []
        for hi in (np.clip(near, entry, leave), np.clip(far, entry, leave), leave):
            x1, h1, b1, err1, ground1 = boundary(hi)
            rows = np.flatnonzero((lo < hi) & (lo < hit))
            if len(rows):
                # h(lo + u) = a*u² + b*u + h0. Rebase at each actual seam.
                inside = abs((x0[rows] + x1[rows]) * 0.5) <= self.seam
                a = np.where(inside, inner_a[rows], outer_a[rows])[:, None]
                b = b0[rows, None]
                c = h0[rows, None] - levels
                c = np.where(abs(c) <= err0[rows, None], 0., c)
                c[:, 0] = np.where((lo[rows] == 0) & (abs(c[:, 0]) <= 1e-9), 0., c[:, 0])
                at_hi = abs(h1[rows, None] - levels) <= err1[rows, None]
                roots, ground_hit = self._piece_roots(a, b, c, lo[rows, None], hi[rows, None],
                                                       b1[rows, None], at_hi, err0[rows, None])
                hit[rows] = np.minimum(ground_hit, np.where(ground1[rows], hi[rows], np.inf))
                if len(levels) > 1:
                    cuts.extend((rows, root) for root in roots)
                    # The piece ending at the seam emits its boundary event exactly once.
                    cuts.append((rows, np.where(at_hi[:, 1:].any(1), hi[rows], np.inf)[:, None]))
                    # A line lying on a level belongs to its upper layer over
                    # the whole piece, even if midpoint coordinates round down.
                    flat = rows[(a[:, 0] == 0) & (b[:, 0] == 0)]
                    if len(flat):
                        layer = np.argmin(abs(h0[flat, None] - levels), axis=1)
                        on_level = abs(h0[flat] - levels[layer]) <= err0[flat]
                        flat = flat[on_level]
                        level_lines.append((flat, lo[flat], hi[flat], layer[on_level]))
            lo, x0, h0, b0, err0 = hi, x1, h1, b1, err1
        return entry, leave, hit, cuts, level_lines, buried

    def lit(self, pos, sun):
        if self.seam >= self.L:
            return super().lit(np.asarray(pos), np.asarray(sun))
        pos, sun = np.asarray(pos, float), np.asarray(sun, float)
        p = pos.reshape(-1, 3)
        _, _, hit, _, _, _ = self._events(p, np.broadcast_to(sun, p.shape), self.z[:1])
        return ~np.isfinite(hit.reshape(pos.shape[:-1]))

    def trace(self, p, d):
        return super().trace(np.atleast_2d(p), np.atleast_2d(d))

    def _trace(self, p, d):
        if self.seam >= self.L:
            return super()._trace(p, d)
        entry, leave, hit, cuts, level_lines, buried = self._events(p, d, self.z)
        blocked = np.isfinite(hit)
        end = np.minimum(leave, hit)
        # Pack just the cuts present on each ray before sorting. The number
        # per level is no longer limited to the two roots of one quadratic.
        counts = np.zeros(len(p), dtype=np.intp)
        packed = []
        for rows, ts in [(np.arange(len(p)), entry[:, None]), *cuts]:
            valid = (ts > 0) & (ts < end[rows, None])
            r, j = np.nonzero(valid)
            n = valid.sum(1)
            col = np.arange(len(r)) - (np.cumsum(n) - n)[r] + counts[rows[r]]
            packed.append((rows[r], col, ts[r, j]))
            counts[rows] += n
        brk = np.broadcast_to(end[:, None], (len(p), 2 + counts.max(initial=0))).copy()
        brk[:, 0] = 0.
        for r, col, t in packed:
            brk[r, col + 1] = t
        brk.sort(axis=1)
        mid = (brk[:, :-1] + brk[:, 1:]) * 0.5
        x, y, z = (p[:, i, None] + mid * d[:, i, None] for i in range(3))
        h = z - (self._profile(x) - y ** 2 / self.b2)
        layer = np.maximum(np.searchsorted(self.z, h, side='right') - 1, 0)
        for rows, lo, hi, j in level_lines:
            inside = (lo[:, None] <= mid[rows]) & (mid[rows] <= hi[:, None])
            layer[rows] = np.where(inside, j[:, None], layer[rows])
        layer[(brk[:, :-1] == brk[:, 1:]) | (mid < entry[:, None])] = self.n
        # Drop trailing vacuum only after classifying *all* segments out to the box.
        last_air = np.where(layer < self.n, brk[:, 1:], 0.).max(1)
        end = np.where(blocked, hit, last_air)
        width = (brk[:, :-1] < end[:, None]).sum(1).max(initial=1)
        brk = np.minimum(brk[:, :width + 1], end[:, None])
        layer = np.where(brk[:, 1:] > brk[:, :-1], layer[:, :width], self.n)
        return Ray(brk, layer, blocked & ~buried, blocked)


