"""Full-azimuth ridge proposals on a signed local angular grid."""
import math

import drjit as dr
import numpy as np

from gmc.build import key as optics_key
from gmc.guide import EL_EDGES
from ..zones.phase import rotate
from ..zones.sampling import (TICKS, boundary, choose, choose_lane, count_at, count_at_lane,
                              row_cdf_lane, table_cdf)
from .bake import Integrator, Y00, coordinate, harmonics, read

EPS = 8*2.**-23
MAX_DRAWS = 32


class DeviceGuide:
    def __init__(self, B, g, opt, bands=(-10., 10.), *, ground=False):
        if g.opt is not opt and optics_key(g.opt, 'guided-5pass') != optics_key(opt, 'guided-5pass'):
            raise ValueError('E_GUIDE_OPTICS: the table was made for other optics')
        g.check_finite()
        with np.errstate(over='ignore'):
            L, C = np.asarray(g.L, np.float32), np.asarray(g.C, np.float32)
            axes = tuple(np.asarray(v, np.float32) for v in (g.u_nodes, g.v_nodes, g.h_nodes))
        if not (np.isfinite(L).all() and np.isfinite(C).all()):
            raise ValueError('E_GUIDE_FIELD: the table overflows in FP32')
        for axis in axes:
            if not np.isfinite(axis).all() or not np.all(np.diff(axis) > 0):
                raise ValueError('E_GUIDE_GRID: axes must remain finite and increasing in FP32')
        bands = tuple(bands)
        if tuple(sorted(set(bands))) != bands or not all(v in EL_EDGES[1:-1] for v in bands):
            raise ValueError('E_RIDGE_BANDS: expected increasing interior elevation grid edges')
        self.B, self.axes = B, tuple(B.Float(v) for v in axes)
        self.shape = tuple(len(a) for a in axes)
        if (g.omega.shape[1] % 4 or C.shape != (*self.shape, 9) or L.shape != (math.prod(self.shape), 1, *g.omega.shape)):
            raise ValueError('E_GUIDE_SHAPE: axes and table dimensions disagree')
        self.L = B.Float(L.ravel())
        self.C = tuple(B.Float(C[..., k].ravel()) for k in (0, 4, 5, 6, 7, 8))
        # Reuse exactly the local tangent frame of the GPU bake (including its pole convention).
        self.frame = Integrator(B, g).frame
        self.ne, self.na = g.omega.shape
        self.sin_edges = B.Float(g.sin_edges)
        self.area = B.Float(np.diff(g.sin_edges)*(2*math.pi/self.na))
        if ground:
            self.cos_area = B.Float(np.diff(g.sin_edges**2)*(math.pi/self.na))
        self.band_rows = tuple(int(np.searchsorted(EL_EDGES, v)) for v in bands)
        self.nsector = 4*(1+len(bands))
        limits = (0, *self.band_rows, self.ne)
        centres = np.stack(np.broadcast_arrays(g.cos_c[:, None]*g.az_cos,
                                               g.cos_c[:, None]*g.az_sin, g.sin_c[:, None]), axis=-1)
        # Direction probabilities are invariant under a common positive scale per node.
        table = L.reshape(-1, self.ne, self.na)
        if ground:
            self.row0 = int(np.searchsorted(g.sin_edges, 0.))
            if g.h_nodes[0] != 0 or self.row0 >= self.ne or g.sin_edges[self.row0] != 0:
                raise ValueError('E_GUIDE_GROUND: expected ground height and horizon edge at zero')
            self.ground_cells = (self.ne-self.row0)*self.na
            cell = dr.arange(B.UInt, self.ground_cells)
            lo, hi, left, right = self.rectangle(self.row0 + cell//self.na, cell%self.na)
            self.ground_integral = .5*(hi**2-lo**2)*(right-left)
            ground_L = table[::self.shape[2], self.row0:, :].reshape(-1, self.ground_cells)
            prefix = np.cumsum(ground_L * (np.asarray(self.ground_integral, float)/math.pi), axis=1)
            total = prefix[:, -1:]
            self.ground_cdf = B.UInt(table_cdf(prefix / np.where(total > 0, total, 1.)).ravel())
            self.ground_nonempty = B.Bool((total > 0).ravel())
        scale = table.max(axis=(1, 2))
        scale = np.where(scale > 0, scale, 1.)
        totals, means, rows, widths, cdfs = [], [], [], [], []
        quadrant = self.na//4
        for lo, hi in zip(limits, limits[1:]):
            for q in range(4):
                cells = np.s_[lo:hi, q*quadrant:(q+1)*quadrant]
                mass = (table[:, cells[0], cells[1]] * g.omega[cells]).reshape(len(table), -1)
                prefix = mass.cumsum(axis=1)
                total = prefix[:, -1]
                totals.append(total / scale)
                average = mass @ centres[cells].reshape(-1, 3)
                norm = np.linalg.norm(average, axis=1)
                means.append(average / np.where(norm > 0, norm, 1.)[:, None])
                cdfs.append(table_cdf(prefix / np.where(total > 0, total, 1.)[:, None]))
                rows.append(lo)
                widths.append(mass.shape[1])
        self.centres = B.Array3f(np.stack(means, axis=1).reshape(-1, 3).T.copy())
        self.total = B.Float(np.stack(totals, axis=1).ravel())
        self.within = B.UInt(np.concatenate(cdfs, axis=1).ravel())
        self.starts = B.UInt(np.cumsum([0, *widths[:-1]]))
        self.rows, self.widths = B.UInt(rows), B.UInt(widths)
        self.max_width = max(widths)

    def node(self, p, h):
        indices = []
        for x, axis in zip((p.x, p.y, h), self.axes):
            lo, _ = coordinate(axis, x)
            indices.append(lo + self.B.UInt(read(axis, lo+1)-x < x-read(axis, lo)))
        i, j, k = indices
        return (i*self.shape[1]+j)*self.shape[2]+k

    def _moments(self, p, h, tables):
        (i, a), (j, b), (k, c) = (coordinate(axis, v) for axis, v in zip(self.axes, (p.x, p.y, h)))
        _, nv, nh = self.shape
        base = (i*nv+j)*nh+k
        for table in tables:
            def plane(z):
                low = dr.lerp(read(table, z), read(table, z+nh), b)
                high = dr.lerp(read(table, z+nv*nh), read(table, z+(nv+1)*nh), b)
                return dr.lerp(low, high, a)
            yield dr.lerp(plane(base), plane(base+1), c)

    def mean(self, p, h):
        c0, = self._moments(p, h, self.C[:1])
        return dr.maximum(c0, 0.)*Y00

    def source(self, p, h, d):
        up, ex, ey = self.frame(p.x, p.y)
        y = harmonics(dr.dot(d, ex), dr.dot(d, ey), dr.dot(d, up))
        c0, *rest = self._moments(p, h, self.C)
        return dr.maximum(c0*Y00 + .1*sum(c*v for c, v in zip(rest, y[4:])), 0.)

    def angular(self, frame, d):
        up, ex, ey = frame
        s, az = dr.dot(d, up), dr.atan2(dr.dot(d, ey), dr.dot(d, ex))
        el = self.B.UInt(dr.binary_search(0, self.ne-1, lambda j: read(self.sin_edges, j+1) <= s))
        ia = self.B.UInt(dr.clip(dr.fma(az, self.na/(2*math.pi), self.na/2), 0., self.na-1))
        return el, ia, s, az

    def radiance(self, p, h, d):
        ie, ia, _, _ = self.angular(self.frame(p.x, p.y), d)
        return read(self.L, (self.node(p, h)*self.ne + ie)*self.na+ia)

    def rectangle(self, ie, ia):
        # Uniform in (sin elevation, signed azimuth). Fix margins per cell
        # before drawing either coordinate, including the two polar rows.
        eps = 8*2.**-23
        low, high = read(self.sin_edges, ie)+eps, read(self.sin_edges, ie+1)-eps
        pole = dr.maximum(abs(low), abs(high))
        inset = 2*eps / dr.sqrt((1-pole)*(1+pole))
        da = 2*math.pi/self.na
        left = (self.B.Float(ia)-self.na/2)*da + inset
        right = (self.B.Float(ia+1)-self.na/2)*da - inset
        return low, high, left, right

    def guarded(self, ie, ia, ground=False):
        lo, hi = read(self.sin_edges, ie), read(self.sin_edges, ie+1)
        pole = dr.maximum(abs(lo+EPS), abs(hi-EPS))
        pad = 2*EPS / dr.sqrt((1-pole)*(1+pole))
        da = 2*math.pi/self.na
        left = (self.B.Float(ia)-self.na/2)*da - pad
        right = (self.B.Float(ia+1)-self.na/2)*da + pad
        low = dr.maximum(lo-EPS, EPS-1)
        if ground:
            low = dr.select(ie == self.row0, 0., low)
        return low, dr.minimum(hi+EPS, 1-EPS), left, right

    def candidate(self, frame, ie, ia, bounds, u, v, ground):
        lo, hi, left, right = bounds
        s = dr.sqrt(dr.lerp(lo**2, hi**2, u)) if ground else dr.lerp(lo, hi, u)
        d = self.local_direction(frame, s, dr.lerp(left, right, v))
        el, az, actual, _ = self.angular(frame, d)
        return d, (el == ie) & (az == ia) & (abs(actual) <= 1-EPS)

    def reject_cell(self, frame, ie, ia, u, v, stream, ground=False):
        B = self.B
        bounds = self.guarded(ie, ia, ground)

        def draw(u, v):
            return self.candidate(frame, ie, ia, bounds, u, v, ground)

        # Both streams start retries on a Philox block boundary. Carry the
        # block number explicitly so nested symbolic loops replay each lane.
        def retry(n, d, ok):
            rng = B.Philox4x32(stream.rng)
            counter = rng.counter
            counter.w += n-1
            rng.counter = counter
            words = rng.next_uint32x4()
            return n+1, *draw(B.Float(words.x >> 9)/TICKS, B.Float(words.y >> 9)/TICKS)

        _, d, ok = dr.while_loop((B.UInt(1), *draw(u, v)), lambda n, d, ok: ~ok & (n < MAX_DRAWS),
                                 retry, mode='symbolic', label='ridge cell rejection')
        return d, ok

    @staticmethod
    def local_direction(frame, s, phi):
        sy, sx = dr.sincos(phi)
        up, ex, ey = frame
        return dr.normalize(s*up + dr.sqrt((1-s)*(1+s))*(sx*ex + sy*ey))

    def ground_direction(self, p, alpha, cos_uv, gs, off):
        B = self.B
        frame = self.frame(p.x, p.y)
        node = self.node(p, B.Float(0)) // self.shape[2]
        start = node*self.ground_cells
        share = dr.select(read(self.ground_nonempty, node) & ~off, boundary(B, B.Float(alpha)), TICKS)
        cosine = rotate(frame[0], dr.sqrt(cos_uv[0]), 2*math.pi*cos_uv[1])
        from_cos = gs.ticket() < share
        cell, _ = choose(B, self.ground_cdf, start, self.ground_cells, gs.ticket())
        guided, ok = self.reject_cell(frame, self.row0+cell//self.na, cell%self.na,
                                      gs.next_float32(), gs.next_float32(), gs, ground=True)
        d = dr.select(from_cos, cosine, guided)
        ie, ia, s, _ = self.angular(frame, d)
        valid = (ie >= self.row0) & (abs(s) <= 1-EPS)
        idx = (dr.maximum(ie, self.row0)-self.row0)*self.na+ia
        count = dr.select(valid, count_at(self.ground_cdf, start, idx), 0)
        a = B.Float(share)*(1/TICKS)
        ratio = (B.Float(count)*(1/TICKS))*math.pi/read(self.cos_area, dr.maximum(ie, self.row0))
        factor = dr.select(share == TICKS, 1., 1/(a+(1-a)*ratio))
        return d, dr.select(from_cos | ok, factor, float('nan'))

    def sectors(self, phase, node, frame, axis, frac, *, ticks=TICKS):
        up, ex, ey = frame
        local = self.B.Array3f(dr.dot(axis, ex), dr.dot(axis, ey), dr.dot(axis, up))
        masses = []
        for j in range(self.nsector):
            index = node*self.nsector+j
            mu = dr.clip(dr.dot(read(self.centres, index), local), -1., 1.)
            masses.append(read(self.total, index)*phase.physical(frac, mu))
        return row_cdf_lane(self.B, masses, [m > 0 for m in masses], ticks)

    def pick_cell(self, node, sector, ticket):
        B = self.B
        start = node*(self.ne*self.na) + read(self.starts, sector)
        last = read(self.widths, sector)-1
        j = B.UInt(dr.binary_search(0, self.max_width-1, lambda k:
                   (k < last) & (read(self.within, start+dr.minimum(k, last)) <= ticket)))
        width = self.na//4
        return read(self.rows, sector)+j//width, (sector%4)*width+j%width

    def cell_mass(self, node, cdf, el, az):
        width = self.na//4
        band = sum((self.B.UInt(el >= r) for r in self.band_rows), self.B.UInt(0))
        sec = 4*band+az//width
        inner = (el-read(self.rows, sec))*width+az%width
        start = node*(self.ne*self.na) + read(self.starts, sec)
        p = self.B.Float(count_at_lane(self.B, cdf, sec))*(1/TICKS)
        pc = self.B.Float(count_at(self.within, start, inner))*(1/TICKS)
        return p*pc

    def cell_pdf(self, node, cdf, el, az):
        return self.cell_mass(node, cdf, el, az)/read(self.area, el)

    def direction(self, phase, p, h, axis, frac, alpha, rng, off, cs):
        """Draw from the phase function (share alpha) or the table; cs is a separate stream for redrawn cell points."""
        B = self.B
        frame, node = self.frame(p.x, p.y), self.node(p, h)
        cdf = self.sectors(phase, node, frame, axis, frac)
        share = dr.select((cdf[-1] > 0) & ~off, boundary(B, B.Float(alpha)), TICKS)
        sector, _ = choose_lane(B, cdf, rng.ticket())
        ie, ia = self.pick_cell(node, sector, rng.ticket())
        dg, ok = self.reject_cell(frame, ie, ia, rng.next_float32(), rng.next_float32(), cs)
        dp, qp = phase.sample(frac, axis, rng)
        from_phase = rng.ticket() < share
        d = dr.select(from_phase, dp, dg)
        el, az, s, _ = self.angular(frame, d)
        qg = dr.select(abs(s) <= 1-EPS, self.cell_pdf(node, cdf, el, az), 0.)
        qp = dr.select(from_phase, qp, phase.density(frac, dr.clip(dr.dot(axis, dg), -1., 1.)))
        a = B.Float(share)*(1/TICKS)
        return d, dr.select(from_phase | ok, a*qp+(1-a)*qg, float('nan'))
