"""Guide table of a Saddle or Ridge world, behind the lookup interface of guide.Guide.

Nodes are (u, v, h): surface points (u, v) times heights h, the vertical offset above the ground. These worlds have no
mirror symmetry in azimuth, so every node keeps all 2 N_AZ azimuth cells. The nodes are laid out in one row, number
(iu * N_v + iv) * N_h + ih, and L has shape (nodes, 1, ne, 2 N_AZ), which lets Guide read it with two indices.

Source moments C (N_u, N_v, N_h, 9) are the nine real spherical harmonics l <= 2 in the local frame (up = normal of the
level surface, ex = the sun projected on the tangent plane), interpolated linearly in u, v and h.

A table belongs to one sun direction, one world and one node grid, and lookups check the sun they are given. It enters
only probabilities, so a coarse or wrong table costs variance, never bias. gmc_drjit.ridge.bake fills it for a Ridge; make
an open saddle there as Ridge(levels, L=1200.).
"""
import numpy as np

from . import guide
from .guide import Guide

FH9 = np.array([1, 0, 0, 0, 0.1, 0.1, 0.1, 0.1, 0.1])  # Funk-Hecke factors of the Rayleigh phase function per l (1, 0, 0.1)
SUN_TOL = 1e-12


def world_fields(world):
    """The numbers that fix the ground of a world, as stored with a table."""
    return dict(a2=float(world.a2), b2=float(world.b2), L=float(world.L),
                seam=float(getattr(world, 'seam', np.inf)), Rc=float(getattr(world, 'Rc', np.inf)))


def sh9(x, y, z):
    """Orthonormal real spherical harmonics l <= 2 of a unit vector with local components (x, y, z), z = up.
    Order: l = 0; l = 1, m = -1, 0, 1 (y, z, x); l = 2, m = -2 ... 2 (xy, yz, 3z^2 - 1, xz, x^2 - y^2). Shape (..., 9)."""
    c = 1 / np.sqrt(4 * np.pi)
    s3, s15 = np.sqrt(3) * c, np.sqrt(15) * c
    return np.stack([np.full_like(z, c), s3 * y, s3 * z, s3 * x, s15 * x * y, s15 * y * z,
                     np.sqrt(5) / 2 * c * (3 * z * z - 1), s15 * x * z, s15 / 2 * (x * x - y * y)], -1)


def _axis(nodes, half):
    axis = np.array(nodes, dtype=float)
    if (axis.ndim != 1 or axis.size < 2 or axis[0] != -half or axis[-1] != half
            or not (axis[1:] > axis[:-1]).all()):
        raise ValueError('E_GUIDE_GRID: u and v nodes must increase strictly from -L to L')
    return axis


def surface_points(world, u, v):
    points = np.stack((u, v, np.zeros_like(u)), axis=-1)
    points[..., 2] = -world.height(points)
    return points


def _shadow_nodes(world, sun, dim, base, dh):
    """Find every sampled crossing of a shadow-height contour, including disconnected bands."""
    half, top = world.L, world.z[-1]
    # A 12.5 km scan finds a band even when both its edges fall between coarse nodes.
    count = max(8 * (len(base) - 1), int(np.ceil(2 * half / 12.5)))
    # For axial sunlight the horizon is a downstream maximum of f(x) - slope*x.
    # Between its vertices and seams this profile is monotone, so a shadow
    # contour cannot cross twice unnoticed. Keep the vertices as guide nodes
    # as well, so even a narrow illuminated island has an interior sample.
    slope = sun[2] / sun[dim]
    if dim == 1:
        vertices = [-slope * world.b2 / 2]
    else:
        seam = min(getattr(world, 'seam', half), half)
        vertices = [np.clip(slope * world.a2 / 2, -seam, seam)]
        if seam < half:
            for sign in (-1, 1):
                vertex = seam + world.Rc * (2*seam / world.a2 - sign*slope)
                vertices.extend((sign*seam, sign*max(seam, vertex)))
    base = np.union1d(base, np.clip(vertices, -half, half))
    probe = np.union1d(base, np.linspace(-half, half, count + 1))

    def ground(x):
        zero = np.zeros_like(x)
        return surface_points(world, x, zero) if dim == 0 else surface_points(world, zero, x)

    def lit_at(floor, height):
        p = floor.copy()
        p[:, 2] += height
        return world.lit(p, sun)

    floor = ground(probe)
    # At this height the ray stays above the whole box even after traversing the patch.
    upper = (world.box_hi[2] - world.box_lo[2]) + 2 * half * abs(sun[2] / sun[dim]) + top
    ground_lit, top_lit = lit_at(floor, 0.), lit_at(floor, top)
    lo = np.where(top_lit, 0., top)
    hi = np.where(ground_lit, 0., np.where(top_lit, top, upper))
    for _ in range(44):
        mid = (lo + hi) * 0.5
        bright = lit_at(floor, mid)
        lo, hi = np.where(bright, lo, mid), np.where(bright, mid, hi)

    # Equal steps in height give local spacing DH / |dh_shadow/dx|. Limit the
    # density to 2..64 intervals per full traversal of the atmosphere.
    intervals = int(np.ceil(top / np.clip(dh, top / 64, top / 2)))
    levels = np.linspace(0., top, intervals + 1)
    shaded = levels[:, None] < (lo + hi) * 0.5
    # These two masks distinguish full shade, mixed and full light even at
    # tangencies and at the finite patch edge where the ground has a self-hit.
    shaded[0] = ~ground_lit
    shaded[-1] = ~top_lit
    level, left = np.nonzero(shaded[:, :-1] != shaded[:, 1:])
    if not len(left):
        return base
    x0, x1 = probe[left], probe[left + 1]
    left_shaded = shaded[level, left]
    for _ in range(36):
        mid = (x0 + x1) * 0.5
        same = (~lit_at(ground(mid), levels[level])) == left_shaded
        x0, x1 = np.where(same, mid, x0), np.where(same, x1, mid)
    # Coalesce contours at the patch edge and at existing nodes (sub-micrometre bracket).
    roots = np.round((x0 + x1) * 0.5, 9)
    nearest = base[np.abs(roots[:, None] - base).argmin(axis=1)]
    roots = np.where(np.abs(roots - nearest) < 1e-9, nearest, roots)
    return np.union1d(base, roots)


def shadow_axes(world, sun, dh=5.):
    """Node axes (u, v) that follow the shadow edge in height steps of dh km, for a sun azimuth of 0, 90, 180 or 270.

    The step is kept between 1/64 and 1/2 of the height of the atmosphere.
    """
    sun = np.asarray(sun, dtype=float)
    if not np.isfinite(dh) or dh <= 0:
        raise ValueError('E_GUIDE_GRID: expected a finite height step above zero')
    dim = int(np.argmax(np.abs(sun[:2])))
    roundoff = 8 * np.finfo(float).eps
    if not np.isfinite(sun).all() or abs(sun[dim]) <= roundoff or abs(sun[1 - dim]) > roundoff * abs(sun[dim]):
        raise ValueError('E_GUIDE_GRID: the shadow axes need a sun azimuth of 0, 90, 180 or 270 degrees; '
                         'give u_nodes and v_nodes for another sun')
    # Samples near the origin cover the ground that an observer there can see, out to the horizon.
    anchors = np.array([50., 100., 225., 600., 1200., 1800.])
    anchors = anchors[anchors < world.L]
    axes = [np.union1d(np.linspace(-world.L, world.L, 3), np.r_[-anchors, 0., anchors]) for _ in range(2)]
    axes[dim] = _shadow_nodes(world, sun, dim, axes[dim], dh)
    return axes


class PatchGuide(Guide):
    """Radiance L[node, 0, el, az] and source moments C[u, v, h, 9] of one world and one sun direction."""

    def __init__(self, opt, world, sun, u_nodes=None, v_nodes=None, h_nodes=None):
        super().__init__(opt)
        sun = np.array(sun, dtype=float)
        if sun.shape != (3,) or not np.isfinite(sun).all() or abs(np.linalg.norm(sun) - 1) > 1e-9:
            raise ValueError('E_GUIDE_SUN: the sun must be one finite unit vector')
        if sun[2] > SUN_TOL:  # the local azimuth follows the sun on the tangent plane and degenerates near the zenith
            raise ValueError('E_GUIDE_SZA: these tables are for solar zenith angles of 90 degrees and more')
        if not np.array_equal(world.z, opt.z):
            raise ValueError('E_GUIDE_GEOMETRY: the world and the optics use different levels')
        if u_nodes is None or v_nodes is None:
            default = shadow_axes(world, sun)
            u_nodes, v_nodes = (d if n is None else n for n, d in zip((u_nodes, v_nodes), default))
        heights = np.array(guide.H_NODES if h_nodes is None else h_nodes, dtype=float)
        if (heights.ndim != 1 or heights.size < 2 or not np.isfinite(heights).all() or not (np.diff(heights) > 0).all()):
            raise ValueError('E_GUIDE_GRID: expected at least two finite, increasing heights')
        self.world, self.sun, self.h_nodes = world, sun, heights
        self.u_nodes, self.v_nodes = _axis(u_nodes, world.L), _axis(v_nodes, world.L)
        self.shape = len(self.u_nodes), len(self.v_nodes), len(heights)
        self.half = np.arange(2 * guide.N_AZ)
        self.C = np.zeros((*self.shape, 9))
        self.L = np.zeros((self.n_nodes, 1, self.ne, 2 * guide.N_AZ))
        self.kind = None  # set by the bake

    @property
    def n_nodes(self):
        return int(np.prod(self.shape))

    def check_world(self, world):
        if world_fields(world) != world_fields(self.world) or not np.array_equal(world.z, self.world.z):
            raise ValueError('E_GUIDE_GEOMETRY: the table was made for another world')

    def check_sun(self, sun):
        if sun is not self.sun and not (np.shape(sun) == (3,) and np.abs(np.asarray(sun) - self.sun).max() <= SUN_TOL):
            raise ValueError(f'E_GUIDE_SUN: lookup with sun {np.asarray(sun).tolist()}, table made for {self.sun.tolist()}')

    def check_finite(self):
        if not (np.isfinite(self.L).all() and np.isfinite(self.C).all() and (self.L >= 0).all()):
            raise ValueError('E_GUIDE_FIELD: invalid radiance or moments')

    def bake(self, *_, **__):
        raise NotImplementedError('E_GUIDE_BAKE: use gmc_drjit.ridge.bake')

    def _frame(self, x, sun):
        self.check_sun(sun)
        up = self.world.up(x)
        ex = sun - (up @ sun)[..., None] * up
        pole = np.linalg.norm(ex, axis=-1) < 1e-12
        if pole.any():  # the azimuth origin is arbitrary: cross with the axis least aligned with up
            ex[pole] = np.cross(up[pole], np.eye(3)[np.abs(up[pole]).argmin(axis=-1)])
        ex /= np.linalg.norm(ex, axis=-1, keepdims=True)
        return up, ex, np.cross(up, ex)

    def _node(self, x, sun):
        self.check_sun(sun)
        iu, iv = self._nearest_axis(x[..., 0], self.u_nodes), self._nearest_axis(x[..., 1], self.v_nodes)
        ih = np.abs(self.world.height(x)[..., None] - self.h_nodes).argmin(-1)
        flat = (iu * self.shape[1] + iv) * self.shape[2] + ih
        return flat, np.zeros_like(flat)

    @staticmethod
    def _nearest_axis(value, nodes):
        hi = np.clip(np.searchsorted(nodes, value), 1, len(nodes) - 1)
        lo = hi - 1
        # Compare the two distances themselves: a rounded midpoint can pick the farther node. Exact ties go low.
        return np.where(nodes[hi] - value < value - nodes[lo], hi, lo)

    def moments(self, x):
        """C interpolated trilinearly in (u, v, h); points off the patch or off the height range use the edge."""
        nu, nv, nh = self.shape
        fu, fv = np.interp(x[..., 0], self.u_nodes, np.arange(nu)), np.interp(x[..., 1], self.v_nodes, np.arange(nv))
        fh = np.interp(self.world.height(x), self.h_nodes, np.arange(nh))
        i0 = np.minimum(fu.astype(np.intp), nu - 2)
        j0 = np.minimum(fv.astype(np.intp), nv - 2)
        k0 = np.minimum(fh.astype(np.intp), nh - 2)
        a, b, c = (fu - i0)[..., None], (fv - j0)[..., None], (fh - k0)[..., None]
        C = self.C
        low = ((1 - a) * ((1 - b) * C[i0, j0, k0] + b * C[i0, j0 + 1, k0])
               + a * ((1 - b) * C[i0 + 1, j0, k0] + b * C[i0 + 1, j0 + 1, k0]))
        high = ((1 - a) * ((1 - b) * C[i0, j0, k0 + 1] + b * C[i0, j0 + 1, k0 + 1])
                + a * ((1 - b) * C[i0 + 1, j0, k0 + 1] + b * C[i0 + 1, j0 + 1, k0 + 1]))
        return (1 - c) * low + c * high

    def source(self, x, d, sun):
        """Approximate multiple-scattering source (per unit scattering coefficient) seen along look direction d at x,
        and its direction mean."""
        up, ex, ey = self._frame(x, sun)
        c = self.moments(x)
        y = sh9(np.einsum('...j,...j->...', d, ex), np.einsum('...j,...j->...', d, ey), np.einsum('...j,...j->...', d, up))
        return np.maximum((c * y * FH9).sum(-1), 0.0), np.maximum(c[..., 0], 0) / np.sqrt(4 * np.pi)
