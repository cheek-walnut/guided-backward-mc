"""Piecewise linear physical aerosol tables and the PDF of their inverse CDF."""
import math

import drjit as dr
import numpy as np

from .geometry import first, read
from .sampling import TICKS, table_cdf

FOUR_PI = 4 * math.pi


def unit_or(v, fallback):
    norm = dr.norm(v)
    return dr.select(norm > 1e-10, v / dr.select(norm > 0., norm, 1.), fallback)


def rotate(axis, mu, phi):
    V = type(axis)
    e1 = unit_or(dr.cross(axis, V(0, 0, 1)), V(1, 0, 0))
    sin_phi, cos_phi = dr.sincos(phi)
    return dr.normalize(mu * axis + dr.safe_sqrt((1 - mu) * (1 + mu)) *
                        (cos_phi * e1 + sin_phi * dr.cross(axis, e1)))


def frame(d):
    V = type(d)
    right = unit_or(dr.cross(V(0, 0, 1), d), V(1, 0, 0))
    return dr.cross(d, right), right


def rotation(left, right, other):
    c, s = dr.dot(other, left), dr.dot(other, right)
    return c * c - s * s, 2 * c * s


class Phase:
    def __init__(self, B, opt):
        self.B = B
        self.mu = B.Float(opt.mu)
        self.p11 = [B.Float(v) for v in opt.p11]
        # A proposal bin must contain a cosine resolvable after FP32 rotation.
        # Coalesce only too-close knots in the proposal; physical P11 keeps its grid.
        grid = opt.mu.astype(np.float32)
        if not np.all(np.diff(grid) > 0):
            # P11 is interpolated on this grid; two cosines that round to one float32 value divide by zero.
            raise ValueError('E_DRJIT_PHASE_GRID: phase-function cosines must stay strictly increasing in float32')
        knots = [0]
        margin = 8 * np.finfo(np.float32).eps
        for j in range(1, len(grid) - 1):
            if grid[j] - grid[knots[-1]] >= margin and grid[-1] - grid[j] >= margin:
                knots.append(j)
        knots.append(len(grid) - 1)
        self.proposal_mu = B.Float(grid[knots])
        self.cdf = [B.UInt(table_cdf(v[knots])) for v in opt.cdf]
        self.delta = (1 - opt.depol) / (1 + opt.depol / 2)
        self.rayleigh_ticks = math.ceil(self.delta * TICKS)
        sca = opt.sca_total
        self.f = [B.Float(np.divide(s, sca, out=np.zeros_like(s), where=sca > 0)) for s in opt.sca.T]

    def fractions(self, layer):
        return self.B.Array3f(*(read(table, layer) for table in self.f))

    def interval(self, table, value):
        return first(self.B.UInt, dr.width(table) - 2, lambda k: read(table, k + 1) <= value)

    def physical(self, frac, mu):
        j = self.interval(self.mu, mu)
        left, right = read(self.mu, j), read(self.mu, j + 1)
        f = dr.clip((mu - left) / (right - left), 0., 1.)
        rayleigh = 0.75 * self.delta * (1 + mu * mu) + 1 - self.delta
        return (frac.x * rayleigh +
                frac.y * dr.lerp(read(self.p11[0], j), read(self.p11[0], j + 1), f) +
                frac.z * dr.lerp(read(self.p11[1], j), read(self.p11[1], j + 1), f))

    def species_bounds(self, frac):
        B = self.B
        xy = frac.x + frac.y
        total = xy + frac.z
        nx, ny, nz = (B.UInt(f > 0) for f in frac)
        free = B.Float(TICKS - nx - ny - nz)
        norm = dr.select(total > 0, total, 1.)
        def extra(weight):
            ratio = dr.clip(weight / norm, 0., 1.)
            return B.UInt(dr.select(weight == total, free, dr.round(ratio * free)))
        return nx + extra(frac.x), nx + ny + extra(xy)

    def density(self, frac, mu, j=None, bounds=None):
        if j is None:
            j = self.interval(self.proposal_mu, mu)
        x, xy = self.species_bounds(frac) if bounds is None else bounds
        px, py, pz = (self.B.Float(c) * (1 / TICKS) for c in (x, xy - x, TICKS - xy))
        step = read(self.proposal_mu, j + 1) - read(self.proposal_mu, j)
        a, b = (self.B.Float(read(c, j + 1) - read(c, j)) * (1 / TICKS) for c in self.cdf)
        delta = self.rayleigh_ticks / TICKS
        rayleigh = .75 * delta * (1 + mu * mu) + 1 - delta
        return (px * rayleigh + 2 * (py * a + pz * b) / step) / FOUR_PI

    def sample(self, frac, axis, rng):
        u = rng.next_float32()
        # Solve mu^3 + 3 mu = 4 (2u-1) for the Rayleigh component.
        z = 2 * (2 * u - 1)
        c = dr.cbrt(z + dr.sqrt(1 + z * z))
        ray_mu = dr.select(rng.ticket() < self.rayleigh_ticks, c - 1 / c, 2 * u - 1)
        bounds = self.species_bounds(frac)
        species = rng.ticket()
        aerosol = species >= bounds[0]
        ticket = rng.ticket()
        j = dr.select(species < bounds[1], self.interval(self.cdf[0], ticket),
                      self.interval(self.cdf[1], ticket))
        lo, hi = read(self.proposal_mu, j), read(self.proposal_mu, j + 1)
        mu = dr.select(aerosol, dr.lerp(lo, hi, u), dr.clip(ray_mu, -1., 1.))
        phi = 2 * math.pi * rng.next_float32()
        d = rotate(axis, mu, phi)
        observed = dr.dot(axis, d)
        crossed = ((lo > -1) & (observed < lo)) | ((hi < 1) & (observed >= hi))
        # Repair a crossing in the chosen scattering plane. Most samples, including
        # interior samples of the narrow forward bins, keep their original cosine.
        inset = dr.minimum(.5 * (hi - lo), 4 * 2.**-23)
        safe = dr.clip(mu, lo + inset, hi - inset)
        d = dr.select(aerosol & crossed, rotate(axis, safe, phi), d)
        actual = dr.clip(dr.dot(axis, d), -1., 1.)
        index = dr.select(aerosol, j, self.interval(self.proposal_mu, actual))
        return d, self.density(frac, actual, index, bounds)

    def mueller(self, row, frac, wi, wo):
        V = self.B.Array3f
        mu = dr.clip(dr.dot(wi, wo), -1., 1.)
        alt = dr.cross(wi, dr.select(dr.abs(wi.z) < .9, V(0, 0, 1), V(1, 0, 0)))
        n = unit_or(dr.cross(wi, wo), dr.normalize(alt))
        l_in, r_in = frame(wi)
        l_out, _ = frame(wo)
        c1, s1 = rotation(l_in, r_in, dr.cross(wi, n))
        c2, s2 = rotation(dr.cross(wo, n), n, l_out)
        b1 = row.y * c2 - row.z * s2
        b2 = row.y * s2 + row.z * c2
        scale = .75 * self.delta * frac.x
        f12 = scale * (mu * mu - 1)
        e0 = row.x * self.physical(frac, mu) + b1 * f12
        e1 = row.x * f12 + b1 * scale * (1 + mu * mu)
        e2 = b2 * 2 * scale * mu
        return V(e0, e1 * c1 - e2 * s1, e1 * s1 + e2 * c1)
