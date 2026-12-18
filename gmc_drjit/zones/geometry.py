"""FP32 shell traversal in distances from the flight origin (km).

A position is (radial unit vector, altitude). Keeping altitude separately avoids
rounding a near-ground point to a planet-sized Cartesian FP32 coordinate.
"""
import drjit as dr
import numpy as np


def read(table, index):
    return dr.gather(type(table), table, index)


def lane(array, index):
    return array if dr.width(array) == 1 else read(array, index)


def below(B, distance):
    """Previous nonnegative FP32 distance (zero stays zero)."""
    bits = dr.reinterpret_array(B.UInt, distance)
    return dr.select(distance > 0, dr.reinterpret_array(B.Float, bits - 1), 0.)


def first(U, count, pred):
    """Count leading true entries in a sorted row of 'count' entries."""
    index = U(0)
    while count:
        step = (count + 1) // 2
        index += dr.select(pred(index + step - 1), step, 0)
        count -= step
    return index


def move(up, h, d, s, radius):
    r = radius + h
    b = r * dr.dot(up, d)
    change = s * dr.fma(2., b, s)
    length = dr.sqrt(dr.fma(r, r, change))
    return dr.normalize(r * up + s * d), h + change / (length + r)


def roots(h, b, z, radius):
    # c = |p|² - (R+z)². Solve with the large root and Vieta's product,
    # including the tangent double root for a shell the ray misses.
    c = (h - z) * (2 * radius + h + z)
    disc = dr.fma(b, b, -c)
    sq = dr.sqrt(dr.maximum(disc, 0.))
    big = -b - dr.select(b >= 0, sq, -sq)
    small = c / dr.select(big != 0, big, 1.)
    near = dr.select(b >= 0, big, small)
    far = dr.select(b >= 0, small, big)
    return dr.select(disc > 0, near, -b), dr.select(disc > 0, far, -b), disc


def _shell_packets(B, heights, ext, width):
    """One contiguous window per possible starting index, padded at the top."""
    def pack(values, pad):
        padded = np.pad(values, (0, width - 1), constant_values=pad)
        return B.Float(np.lib.stride_tricks.sliding_window_view(padded, width).flatten())

    return pack(heights, heights[-1]), pack(ext, 0.)


class Atmosphere:
    def __init__(self, backend, opt, *, packet_cursor=False, packet_sun=False):
        self.B = backend
        self.radius = opt.radius
        self.z = backend.Float(opt.z)
        self.n = len(opt.ext)
        self.ext = backend.Float(opt.ext)
        self.sca = backend.Float(opt.sca_total)
        self.bottom, self.top = opt.z[0], opt.z[-1]
        self.solar_packets = _shell_packets(backend, opt.z[1:], opt.ext, 4) if packet_sun else None
        self.cursor_packets = None
        if packet_cursor:
            # Cursor j already holds edges j and j+1. Each advance consumes
            # ext[j] and fetches edge j+2. The final shell is never advanced.
            edges = np.concatenate((opt.z[::-1], opt.z))
            ext = np.concatenate((opt.ext[::-1], [0.], opt.ext))
            self.cursor_packets = _shell_packets(backend, edges[2:], ext[:-1], 2)

    def bounds(self, h, b):
        near, _, disc = roots(h, b, self.bottom, self.radius)
        _, far, _ = roots(h, b, self.top, self.radius)
        ground = (b < 0) & (disc > 0)
        return dr.maximum(dr.select(ground, near, far), 0.), ground

    def sunlight(self, up, h, sun):
        """Sum the optical column of the solar ray, one shell pair at a time."""
        b = (self.radius + h) * dr.dot(up, sun)
        length, ground = self.bounds(h, b)
        near, far, surface_disc = roots(h, b, self.bottom, self.radius)
        shadow = ground | ((b < 0) & (surface_disc == 0))
        near, far = dr.clip(near, 0., length), dr.clip(far, 0., length)

        def step(i, inner_near, inner_far, tau):
            lo, hi, _ = roots(h, b, read(self.z, i + 1), self.radius)
            lo, hi = dr.clip(lo, 0., length), dr.clip(hi, 0., length)
            ds = dr.maximum(inner_near - lo, 0.) + dr.maximum(hi - inner_far, 0.)
            return i + 1, lo, hi, dr.fma(ds, read(self.ext, i), tau)

        _, _, _, tau = dr.while_loop(
            (self.B.UInt(0), near, far, self.B.Float(0)),
            lambda i, lo, hi, tau: (i < self.n) & ~shadow, step,
            mode='symbolic', label='solar shell column')
        return dr.select(shadow, 0., dr.exp(-tau))

    def sunlight_lane(self, up, h, sun, active=None, skip_zero_shells=True):
        """Per-lane solar column transmittance skipping zero-contribution lower shells."""
        if not skip_zero_shells:
            return self.sunlight(up, h, sun)
        b = (self.radius + h) * dr.dot(up, sun)
        length, ground = self.bounds(h, b)
        near0, far0, surface_disc = roots(h, b, self.bottom, self.radius)
        shadow = ground | ((b < 0) & (surface_disc == 0))
        if active is not None:
            shadow = shadow | ~active
        lit = ~shadow

        def empty_below(k):
            zk = dr.gather(type(self.z), self.z, k + 1, active=lit)
            ck = (h - zk) * (2 * self.radius + h + zk)
            return dr.select(b >= 0, zk <= h, dr.fma(b, b, -ck) <= 0.)

        start = dr.select(shadow, self.B.UInt(self.n), first(self.B.UInt, self.n, empty_below))
        t_tan = dr.clip(-b, 0., length)
        near = dr.select(start == 0, dr.clip(near0, 0., length), t_tan)
        far = dr.select(start == 0, dr.clip(far0, 0., length), t_tan)

        def accumulate(inner_near, inner_far, tau, z, ext):
            lo, hi, _ = roots(h, b, z, self.radius)
            lo, hi = dr.clip(lo, 0., length), dr.clip(hi, 0., length)
            ds = dr.maximum(inner_near - lo, 0.) + dr.maximum(hi - inner_far, 0.)
            return lo, hi, dr.fma(ds, ext, tau)

        def step(i, inner_near, inner_far, tau):
            if self.solar_packets is None:
                return i + 1, *accumulate(inner_near, inner_far, tau, read(self.z, i + 1), read(self.ext, i))
            zs, exts = (dr.gather(self.B.Array4f, table, i) for table in self.solar_packets)
            # Keep the scalar FMA order. Past the top, padding repeats the
            # last edge with zero extinction.
            for z, ext in zip(zs, exts, strict=True):
                inner_near, inner_far, tau = accumulate(inner_near, inner_far, tau, z, ext)
            return i + 4, inner_near, inner_far, tau

        _, _, _, tau = dr.while_loop(
            (start, near, far, self.B.Float(0)),
            lambda i, lo, hi, tau: i < self.n, step,
            mode='symbolic', label='solar shell column lane')
        return dr.select(shadow, 0., dr.exp(-tau))


class Ray:
    """Clipped flight intervals, device prefix sums and per-ray binary searches."""
    def __init__(self, atm, up, h, d, size):
        self.B, self.n = atm.B, atm.n
        b = (atm.radius + h) * dr.dot(up, d)
        self.length, self.ground = atm.bounds(h, b)
        # Breaks are [-x_n .. -x_0, +x_0 .. +x_n] relative to the start.
        self.width = 2 * self.n + 1
        k = dr.arange(self.B.UInt, size * (self.width + 1))
        i, j = k // (self.width + 1), k % (self.width + 1)
        z = read(atm.z, dr.select(j <= self.n, self.n - j, j - self.n - 1))
        lo, hi, _ = roots(lane(h, i), lane(b, i), z, atm.radius)
        self.edges = dr.clip(dr.select(j <= self.n, lo, hi), 0., lane(self.length, i))
        ij = dr.arange(self.B.UInt, size * self.width)
        j = ij % self.width
        k = ij + ij // self.width
        self.ds = dr.maximum(read(self.edges, k + 1) - read(self.edges, k), 0.)
        self.ext = dr.select(j == self.n, 0., read(atm.ext, self.layer(j)))
        self.sca = dr.select(j == self.n, 0., read(atm.sca, self.layer(j)))
        self.tau = dr.block_prefix_sum(self.ext * self.ds, self.width, exclusive=False)
        self.mass = dr.block_prefix_sum(self.sca * self.ds, self.width, exclusive=False)
        dr.eval(self.edges, self.ext, self.sca, self.tau, self.mass)

    def layer(self, j):
        return dr.select(j < self.n, self.n - 1 - j, dr.maximum(j, self.n + 1) - self.n - 1)

    def total(self, cum, i):
        return read(cum, i * self.width + self.width - 1)

    def before(self, cum, i, j):
        return dr.select(j == 0, 0., read(cum, i * self.width + dr.maximum(j, 1) - 1))

    def shell(self, i, distance):
        base = i * (self.width + 1)
        return first(self.B.UInt, self.width - 1, lambda k: read(self.edges, base + k + 1) <= distance)

    def partial(self, i, distance):
        base = i * (self.width + 1)
        j = self.shell(i, distance)
        seg = i * self.width + j
        step = dr.clip(distance - read(self.edges, base + j), 0., read(self.ds, seg))
        return dr.fma(step, read(self.ext, seg), self.before(self.tau, i, j)), self.layer(j)

    def overlap(self, i, j, lo, hi):
        edge = i * (self.width + 1) + j
        a = dr.maximum(lo, read(self.edges, edge))
        b = dr.minimum(hi, read(self.edges, edge + 1))
        ext = read(self.ext, i * self.width + j)
        return a, b, ext, dr.maximum(b - a, 0.) * ext

    def interval_tau(self, i, lo, hi):
        """Integrate only the pieces inside [lo, hi), even if global prefixes coincide."""
        start = self.shell(i, lo)
        end = self.shell(i, below(self.B, hi))

        def step(j, tau):
            return j + 1, tau + self.overlap(i, j, lo, hi)[3]

        _, delta = dr.while_loop((start, self.B.Float(0)),
                                 lambda j, tau: (lo < hi) & (j <= end), step,
                                 mode='symbolic', label='stratum optical depth')
        return delta, start, end

    def invert_interval(self, i, lo, hi, start, end, dtau):
        """Spend optical depth from lo with half-open ownership of shell boundaries."""
        def step(j, left, distance, layer):
            a, b, ext, depth = self.overlap(i, j, lo, hi)
            # Keep the last positive piece as a fallback if dtau rounded up to delta.
            t = dr.clip(dr.fma(left, dr.rcp(dr.select(ext > 0, ext, 1.)), a),
                        a, dr.maximum(a, below(self.B, b)))
            return (j + 1, left - depth, dr.select(depth > 0, t, distance),
                    dr.select(depth > 0, self.layer(j), layer))

        _, _, distance, layer = dr.while_loop(
            (start, dtau, lo, self.layer(start)),
            lambda j, left, t, layer: (j <= end) & (left >= 0) & (lo < hi), step,
            mode='symbolic', label='conditional distance in stratum')
        return distance, layer

    def invert(self, i, target, cum, coef):
        base = i * self.width
        j = first(self.B.UInt, self.width - 1, lambda k: read(cum, base + k) < target)
        ck = read(coef, base + j)
        step = (target - self.before(cum, i, j)) / dr.select(ck > 0., ck, 1.)
        step = dr.clip(step, 0., read(self.ds, base + j))
        return read(self.edges, i * (self.width + 1) + j) + step, self.layer(j)


class LaneRay:
    """Per-lane spherical shell traversal without cross-lane or per-shell buffers."""
    def __init__(self, atm, up, h, d, *, skip_empty_prefix=False):
        self.B, self.atm, self.n = atm.B, atm, atm.n
        self.h = h
        self.b = (atm.radius + h) * dr.dot(up, d)
        self.length, self.ground = atm.bounds(h, self.b)
        self.width = 2 * self.n + 1
        # Reuse the cursor's half-open ownership at distance zero. All
        # preceding edges clip to zero, including on a zero-length flight.
        self.start = self.shell(self.B.Float(0)) if skip_empty_prefix else self.B.UInt(0)

    def layer(self, j):
        return dr.select(j < self.n, self.n - 1 - j, dr.maximum(j, self.n + 1) - self.n - 1)

    def edge(self, j):
        z = read(self.atm.z, dr.select(j <= self.n, self.n - j, j - self.n - 1))
        return self._boundary(j, z)[0]

    def _boundary(self, j, z):
        lo, hi, disc = roots(self.h, self.b, z, self.atm.radius)
        return dr.clip(dr.select(j <= self.n, lo, hi), 0., self.length), disc

    def ext_at(self, j):
        return dr.select(j == self.n, 0., read(self.atm.ext, self.layer(j)))

    def sca_at(self, j):
        return dr.select(j == self.n, 0., read(self.atm.sca, self.layer(j)))

    def totals(self):
        B = self.B

        def step(j, prev_e, tau, mass):
            next_e = self.edge(j + 1)
            ds = dr.maximum(next_e - prev_e, 0.)
            lyr = self.layer(j)
            active = j != self.n
            ext = dr.select(active, read(self.atm.ext, lyr), 0.)
            sca = dr.select(active, read(self.atm.sca, lyr), 0.)
            return j + 1, next_e, tau + ext * ds, mass + sca * ds

        _, _, total_tau, total_mass = dr.while_loop(
            (self.start, self.edge(self.start), B.Float(0), B.Float(0)),
            lambda j, prev_e, tau, mass: j < self.width,
            step, mode='symbolic', label='lane ray totals')
        return total_tau, total_mass

    def invert_masses(self, total_mass, half, *, stream_masses=False):
        B = self.B
        inv_denom = B.Float(1.0) / (half + 1)
        targets = tuple(total_mass * ((B.Float(r) + 1) * inv_denom) for r in range(half))
        if stream_masses:
            return self._stream_masses(targets)
        init_cuts = tuple(B.Float(-1.) for _ in range(half))

        def step(j, prev_e, cum_mass, *cuts):
            next_e = self.edge(j + 1)
            ds = dr.maximum(next_e - prev_e, 0.)
            sca = self.sca_at(j)
            new_mass = cum_mass + sca * ds
            denom = dr.select(sca > 0., sca, 1.)
            last_shell = j == self.width - 1
            new_cuts = []
            for cut, target in zip(cuts, targets):
                hit = (cut < 0.) & (last_shell | (new_mass >= target))
                s = dr.clip((target - cum_mass) / denom, 0., ds)
                new_cuts.append(dr.select(hit, prev_e + s, cut))
            return (j + 1, next_e, new_mass, *new_cuts)

        res = dr.while_loop(
            (self.start, self.edge(self.start), B.Float(0), *init_cuts),
            lambda j, prev_e, cum_mass, *cuts: (j < self.width) & (cuts[-1] < 0.),
            step, mode='symbolic', label='lane ray invert masses')
        return res[3:]

    def _stream_masses(self, targets):
        """Merge ordered targets with shell prefixes, testing one target per step."""
        B = self.B

        def step(j, prev_e, cum_mass, left, *slots):
            next_e = self.edge(j + 1)
            ds = dr.maximum(next_e - prev_e, 0.)
            sca = self.sca_at(j)
            new_mass = cum_mass + sca * ds
            hit = (j == self.width - 1) | (new_mass >= slots[0])
            s = dr.clip((slots[0] - cum_mass) / dr.select(sca > 0., sca, 1.), 0., ds)
            # A hit consumes only the target. Keep the same shell and prefix
            # for ties and multiple cuts. Finished cuts trail pending targets.
            shifted = (*slots[1:], prev_e + s)
            return (dr.select(hit, j, j + 1), dr.select(hit, prev_e, next_e),
                    dr.select(hit, cum_mass, new_mass), left - B.UInt(hit),
                    *(dr.select(hit, new, old) for new, old in zip(shifted, slots, strict=True)))

        res = dr.while_loop(
            (self.start, self.edge(self.start), B.Float(0), B.UInt(len(targets)), *targets),
            lambda j, prev_e, cum_mass, left, *slots: left > 0,
            step, mode='symbolic', label='lane ray stream masses')
        return res[4:]

    def shell(self, distance):
        return first(self.B.UInt, self.width - 1, lambda k: self.edge(k + 1) <= distance)

    def advance_cursor(self, cur_j, cur_e, next_e, before_tau, target_dist):
        def step(j, e0, e1, btau):
            ds = dr.maximum(e1 - e0, 0.)
            btau = btau + self.ext_at(j) * ds
            j_next = j + 1
            return j_next, e1, self.edge(j_next + 1), btau

        return dr.while_loop(
            (cur_j, cur_e, next_e, before_tau),
            lambda j, e0, e1, btau: (j < self.width - 1) & (e1 <= target_dist),
            step, mode='symbolic', label='advance shell cursor')

    def advance_cursor_overlap(self, cur_j, cur_e, next_e, before_tau, delta, lo, hi, target_dist):
        def accumulate(e0, e1, ext, btau, dlt):
            ds = dr.maximum(e1 - e0, 0.)
            btau = btau + ext * ds
            a = dr.maximum(lo, e0)
            b = dr.minimum(hi, e1)
            dlt = dr.select(lo < hi, dlt + dr.maximum(b - a, 0.) * ext, dlt)
            return btau, dlt

        def step(j, e0, e1, btau, dlt):
            if self.atm.cursor_packets is None:
                return j + 1, e1, self.edge(j + 2), *accumulate(e0, e1, self.ext_at(j), btau, dlt)

            zs, exts = (dr.gather(self.B.Array2f, table, j) for table in self.atm.cursor_packets)
            e2, disc = self._boundary(j + 2, zs.x)
            e3, _ = self._boundary(j + 3, zs.y)
            btau, dlt = accumulate(e0, e1, exts.x, btau, dlt)
            btau2, dlt2 = accumulate(e1, e2, exts.y, btau, dlt)
            twice = (j + 2 < self.width) & (e2 <= target_dist)

            # A missed incoming sphere and all smaller ones have both
            # roots at -b. Jump to the last zero-width interval, whose
            # two edges are still e2 and e3. Byte identity needs FP32 c
            # to grow as z falls, which holds unless edges are within
            # centimetres of each other (equal edges are fine).
            jump = (j + 2 < self.n) & (disc <= 0.)
            j2 = dr.select(jump, 2 * self.n - (j + 2), j + 2)
            return (dr.select(twice, j2, j + 1), dr.select(twice, e2, e1), dr.select(twice, e3, e2),
                    dr.select(twice, btau2, btau), dr.select(twice, dlt2, dlt))

        return dr.while_loop(
            (cur_j, cur_e, next_e, before_tau, delta),
            lambda j, e0, e1, btau, dlt: (j < self.width - 1) & (e1 <= target_dist),
            step, mode='symbolic', label='advance shell cursor overlap')

    def interval_tau(self, lo, hi):
        start = self.shell(lo)
        end = self.shell(below(self.B, hi))

        def step(j, tau):
            e_lo = self.edge(j)
            e_hi = self.edge(j + 1)
            a = dr.maximum(lo, e_lo)
            b = dr.minimum(hi, e_hi)
            return j + 1, tau + dr.maximum(b - a, 0.) * self.ext_at(j)

        _, delta = dr.while_loop((start, self.B.Float(0)),
                                 lambda j, tau: (lo < hi) & (j <= end), step,
                                 mode='symbolic', label='lane stratum optical depth')
        return delta, start, end

    def invert_interval(self, lo, hi, start, end, dtau):
        def step(j, left, distance, layer):
            e_lo = self.edge(j)
            e_hi = self.edge(j + 1)
            a = dr.maximum(lo, e_lo)
            b = dr.minimum(hi, e_hi)
            ext = self.ext_at(j)
            depth = dr.maximum(b - a, 0.) * ext
            t = dr.clip(dr.fma(left, dr.rcp(dr.select(ext > 0, ext, 1.)), a),
                        a, dr.maximum(a, below(self.B, b)))
            return (j + 1, left - depth, dr.select(depth > 0, t, distance),
                    dr.select(depth > 0, self.layer(j), layer))

        _, _, distance, layer = dr.while_loop(
            (start, dtau, lo, self.layer(start)),
            lambda j, left, t, layer: (j <= end) & (left >= 0) & (lo < hi), step,
            mode='symbolic', label='lane conditional distance in stratum')
        return distance, layer
