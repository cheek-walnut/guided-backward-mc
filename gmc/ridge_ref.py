"""Deterministic single-scattering reference for a finite, vertically layered ridge (km).

Sight rays can have any direction. For an axis-aligned sun the terrain separates
into G(q) + J(v), with q increasing towards the sun. On a solar ray K = z - J(v)
+ m*q is constant, so its height over the ground at coordinate u is K - P(u),
where P(u) = G(u) + m*u and m is the tangent of the solar depression.

The code shares only the phase function with the Monte Carlo estimators; its geometry is written separately.
"""
from dataclasses import dataclass
from math import copysign, cos, radians, sin, sqrt, tan

import numpy as np

from . import phase


@dataclass(frozen=True)
class World:
    a: float = sqrt(12742.)
    b: float = sqrt(12742.)
    seam: float = 1200.
    Rc: float = 6371.
    L: float = 4800.

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in (self.a, self.b, self.Rc, self.L)):
            raise ValueError('a, b, Rc and L must be finite and positive')
        if not np.isfinite(self.seam) or self.seam < 0:
            raise ValueError('seam must be finite and nonnegative')

    def _x_floor(self, x):
        u = np.abs(x)
        inner = np.minimum(u, self.seam)
        outer = np.maximum(0., u - self.seam)
        return (inner**2 + 2*self.seam*outer) / self.a**2 - outer**2 / (2*self.Rc)

    def _x_slope(self, x):
        u = abs(x)
        return np.sign(x) * (2*min(u, self.seam) / self.a**2 - max(0., u-self.seam) / self.Rc)

    def _x_quadratic(self, x):
        return 1 / self.a**2 if abs(x) < self.seam else -0.5 / self.Rc

    def ground(self, x, y):
        """Terrain z in km. The physical patch includes only |x|, |y| <= L."""
        return self._x_floor(x) - (np.asarray(y) / self.b)**2


class AxisSun:
    """Closed-form shadow height and direct-beam transmission for a cardinal sun."""

    def __init__(self, world, azimuth, depression):
        if azimuth % 360 not in (0, 90, 180, 270) or not -90 < depression < 90:
            raise ValueError('expected a cardinal azimuth and a depression strictly between -90 and 90 degrees')
        self.world = world
        self.axis = 0 if azimuth % 180 == 0 else 1
        self.sign = 1 if azimuth % 360 < 180 else -1
        self.m = tan(radians(depression))
        self.horizontal = cos(radians(depression))
        self.direction = np.array([0., 0., -sin(radians(depression))])
        self.direction[self.axis] = self.sign * self.horizontal

        # On each of these spans P is monotone, including when another dome
        # beyond the first one sets the horizon. Clip all vertices to the patch.
        cuts = [-world.L, world.L]
        if self.axis == 0 and world.seam < world.L:
            cuts.extend([-world.seam, world.seam])
        cuts = np.unique(cuts)
        vertices = []
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            a = self._quadratic((lo + hi) / 2)
            vertex = lo - self._slope(lo) / (2*a)
            if lo < vertex < hi:
                vertices.append(vertex)
        self.cuts = np.unique([*cuts, *vertices])
        self.cut_values = self._profile(self.cuts)

    def _profile(self, q):
        g = self.world._x_floor(q) if self.axis == 0 else -(q / self.world.b)**2
        return g + self.m*q

    def _slope(self, q):
        slope = self.world._x_slope(q) if self.axis == 0 else -2*q / self.world.b**2
        return slope + self.m

    def _quadratic(self, q):
        return self.world._x_quadratic(q) if self.axis == 0 else -1 / self.world.b**2

    def _horizon(self, q):
        # Include the starting point and every downstream endpoint and vertex.
        peak = self._profile(q)
        for cut, value in zip(self.cuts, self.cut_values):
            peak = np.where(q <= cut, np.maximum(peak, value), peak)
        return peak

    def shadow_height(self, x, y):
        """Shadow boundary as a vertical offset for in-patch (x, y), in km."""
        x, y = np.broadcast_arrays(x, y)
        q = self.sign * (x if self.axis == 0 else y)
        return self._horizon(q) - self._profile(q)

    def _lengths(self, q, k, levels):
        """Layer lengths of unobstructed solar rays, batched over starting points."""
        threshold = k[:, None] - levels
        below = np.zeros_like(threshold)  # horizontal length at height < each level
        for lo, hi, p0, p1 in zip(self.cuts[:-1], self.cuts[1:], self.cut_values[:-1], self.cut_values[1:]):
            if np.all(q >= hi):
                continue
            # Invert P on this span. The stable root measured from lo is
            # 2*delta / (v + sign(P')*sqrt(v^2+4*a*delta)).
            delta = np.clip(threshold, min(p0, p1), max(p0, p1)) - p0
            sign = copysign(1., p1-p0)
            v = sign * max(0., sign*self._slope(lo))
            a = self._quadratic((lo + hi) / 2)
            den = v + sign*np.sqrt(np.maximum(0., v*v + 4*a*delta))
            root = lo + np.divide(2*delta, den, out=np.zeros_like(delta), where=den != 0)
            # Pin exact endpoints even where the tangent inverse is ill-conditioned.
            if p1 > p0:
                root = np.where(threshold <= p0, lo, np.where(threshold >= p1, hi, root))
                below += np.maximum(0., hi - np.maximum(q[:, None], root))
            else:
                root = np.where(threshold >= p0, lo, np.where(threshold <= p1, hi, root))
                below += np.maximum(0., root - np.maximum(q[:, None], lo))
        return np.diff(below, axis=1) / self.horizontal

    def transmittance(self, points, opt):
        """Direct-beam transmission from positions (..., 3), including exterior vacuum."""
        points = np.asarray(points, dtype=float)
        xyz = points.reshape(-1, 3)
        q = self.sign * xyz[:, self.axis]
        crosses_patch = (q <= self.world.L) & (np.abs(xyz[:, 1-self.axis]) <= self.world.L)
        entry = np.maximum(q, -self.world.L)
        j = -(xyz[:, 1] / self.world.b)**2 if self.axis == 0 else self.world._x_floor(xyz[:, 0])
        k = xyz[:, 2] - j + self.m*q
        # Equality at a remote maximum is grazing contact without ground entry.
        visible = np.flatnonzero(crosses_patch & (k >= self._horizon(entry)))
        transmission = (~crosses_patch).astype(float)
        for start in range(0, len(visible), 256):
            idx = visible[start:start + 256]
            lengths = self._lengths(entry[idx], k[idx], opt.z)
            transmission[idx] = np.exp(-np.sum(lengths * opt.ext, axis=1))
        return transmission.reshape(points.shape[:-1])


def _unit(direction):
    d = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(d)
    if d.shape != (3,) or not np.isfinite(norm) or norm == 0:
        raise ValueError('expected a finite nonzero direction vector of length 3')
    return d / norm


def _patch_interval(p, d, top, w):
    """Forward slab intersection. Bound only the far end by the global z extrema."""
    near, far = 0., np.inf
    for coord, speed in zip(p[:2], d[:2]):
        if speed == 0:
            if abs(coord) > w.L:
                return 0., 0.
        else:
            t1, t2 = (-w.L - coord) / speed, (w.L - coord) / speed
            near, far = max(near, min(t1, t2)), min(far, max(t1, t2))
    if d[2] > 0:
        crest = min(w.L, w.seam * (1 + 2*w.Rc / w.a**2))
        far = min(far, (w.ground(crest, 0.) + top - p[2]) / d[2])
    elif d[2] < 0:
        lowest = min(0., w._x_floor(w.L)) - (w.L / w.b)**2
        far = min(far, (lowest - p[2]) / d[2])
    return near, far


def _crossings(poly, levels, width, center=0.):
    """All interior roots of a local quadratic against a vector of levels."""
    c, b, a = poly
    offset = c - levels
    if a == 0:
        roots = -offset / b if b != 0 else np.empty(0)
    else:
        disc = b*b - 4*a*offset
        real = disc >= 0
        q = -0.5 * (b + copysign(1., b)*np.sqrt(disc[real]))
        # q=0 is a double root at the expansion point.
        other = np.divide(offset[real], q, out=np.zeros_like(q), where=q != 0)
        roots = np.concatenate((q / a, other))
    roots = roots + center
    return roots[(roots > 0) & (roots < width)]


def _air_intervals(p, d, levels, world, sun=None):
    """Ordered (start, end, layer) arrays to first ground entry, skipping vacuum.

    With a sun, also partition the sight integral when a solar layer crosses
    a seam, extremum or patch edge. These include every visibility transition.
    """
    near, far = _patch_interval(p, d, levels[-1], world)
    if far <= near:
        return np.empty(0), np.empty(0), np.empty(0, dtype=int)
    pieces = [near, far]
    if d[0] != 0:
        seams = (np.array([-world.seam, world.seam]) - p[0]) / d[0]
        pieces.extend(seams[(seams > near) & (seams < far)])
    pieces.sort()
    starts, ends, layers = [], [], []
    for lo, hi in zip(pieces[:-1], pieces[1:]):
        if hi <= lo:
            continue
        x, y, z = p + lo*d
        dx, dy, dz = d
        width = hi-lo
        central = abs(x + 0.5*width*dx) < world.seam
        # Identical x and y terms cancel exactly along a ruled central level.
        quadratic_x = -(dx / world.a)**2 if central else 0.5*dx**2 / world.Rc
        x_part = np.array([-world._x_floor(x), -world._x_slope(x)*dx,
                           quadratic_x])
        y_part = np.array([(y / world.b)**2, 2*y*dy / world.b**2, (dy / world.b)**2])
        z_part = np.array([z, dz, 0.])
        h = z_part + x_part + y_part
        h[0] = z - world.ground(x, y)
        # A constructed tangent can lose a few ulps when its direction is
        # normalized. Cancel only roundoff relative to the terms forming h'.
        slope_scale = abs(dz) + abs(x_part[1]) + abs(y_part[1])
        if abs(h[1]) <= 4*np.finfo(float).eps*slope_scale:
            h[1] = 0.
        if h[1] == 0 and h[2] == 0:
            nearest = levels[np.argmin(abs(h[0] - levels))]
            scale = abs(z) + abs(x_part[0]) + abs(y_part[0])
            if abs(h[0] - nearest) <= 4*np.finfo(float).eps*scale:
                h[0] = nearest
        # At a turning point evaluating the discriminant from the far end of
        # the dome can turn a tangent into two crossings and a false ground hit.
        center = 0.
        if h[2] != 0 and 0 < -h[1] / (2*h[2]) < width:
            center = -h[1] / (2*h[2])
            xv, yv, zv = p + (lo + center)*d
            h[0], h[1] = zv - world.ground(xv, yv), 0.
            nearest = levels[np.argmin(abs(levels - h[0]))]
            scale = abs(zv) + abs(world._x_floor(xv)) + (yv/world.b)**2
            if abs(h[0] - nearest) <= 4*np.finfo(float).eps*scale:
                h[0] = nearest
        roots = _crossings(h, levels, width, center)
        if sun is not None:
            axis = sun.axis
            q, dq = sun.sign * (p[axis] + lo*d[axis]), sun.sign*d[axis]
            k = z_part + (y_part if axis == 0 else x_part) + sun.m*np.array([q, dq, 0.])
            downstream = sun.cut_values[sun.cuts >= min(q, q + width*dq)]
            targets = (downstream[:, None] + levels).ravel()
            roots = np.concatenate((roots, _crossings(k, targets, width)))
        edges = np.unique(np.r_[0., roots, width])
        mid = (edges[:-1] + edges[1:]) / 2 - center
        layer = np.searchsorted(levels, h[0] + mid*(h[1] + mid*h[2]), side='right') - 1
        ground = np.flatnonzero(layer < 0)
        stop = ground[0] if len(ground) else len(layer)
        air = np.flatnonzero(layer[:stop] < len(levels)-1)
        starts.extend(lo + edges[air])
        ends.extend(lo + edges[air+1])
        layers.extend(layer[air])
        if len(ground):
            break
    return np.array(starts), np.array(ends), np.array(layers, dtype=int)


def layer_lengths(origin, direction, levels, world=World()):
    """Lengths in km for any forward ray up to first ground entry or patch exit."""
    levels = np.asarray(levels, dtype=float)
    lo, hi, layer = _air_intervals(np.asarray(origin), _unit(direction), levels, world)
    return np.bincount(layer, weights=hi-lo, minlength=len(levels)-1)


def single_scatter(origin, direction, sun_azimuth, depression, world, opt, order=32):
    """Unreflected I1/F (sr^-1) with Gauss-Legendre nodes per smooth sight interval."""
    p, d = np.asarray(origin, dtype=float), _unit(direction)
    sun = AxisSun(world, sun_azimuth, depression)
    lo, hi, layer = _air_intervals(p, d, opt.z, world, sun)
    if not len(layer):
        return 0.
    width = hi-lo
    tau0 = np.r_[0., np.cumsum(width * opt.ext[layer])[:-1]]
    nodes, weights = np.polynomial.legendre.leggauss(order)
    ds = 0.5*width[:, None] * (1 + nodes)
    points = p + (lo[:, None] + ds)[..., None]*d
    transmission = sun.transmittance(points, opt) * np.exp(-tau0[:, None] - ds*opt.ext[layer, None])
    sca = opt.sca_total
    frac = np.divide(opt.sca, sca[:, None], out=np.zeros_like(opt.sca), where=sca[:, None] != 0)
    source = sca * phase.p11(opt, frac, np.clip(sun.direction @ d, -1., 1.)) / phase.FOUR_PI
    return float(np.sum(0.5*width * source[layer] * np.sum(transmission * weights, axis=1)))
