"""Approximate radiance field used only to choose where paths go (never in a score).

The world interface the estimator sees is small: `Guide.cells(x, sun)` gives, for world points x, a set of direction
cells with an approximate incoming radiance each, and `Guide.source(x, d, sun)` an approximate multiple-scattering
source. This file implements it for a spherically symmetric atmosphere, where both depend on height and local solar
zenith angle only and can be baked once per wavelength. A world without that symmetry would implement the same two
calls differently (for example by evaluating candidates on the fly) and must return the probabilities it really used.

Local frame at a point: up = radial, ex = horizontal towards the sun, ey = up x ex. Direction cells are boxes in
(sin elevation, azimuth from ex); the field is mirror symmetric in azimuth.
"""
import numpy as np

from . import phase
from .geometry import Shells

EL_EDGES = np.array([-90, -60, -40, -25, -15, -10, -7, -5, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 5, 7, 10,
                     15, 25, 40, 60, 90.0])
N_AZ = 12  # half circle
H_NODES = np.array([0, 0.5, 1, 2, 3, 5, 7, 10, 13, 16, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80.0])
CHI_NODES = np.deg2rad(np.arange(84.0, 122.01, 0.5))
SH_SIGN = np.array([1, 1, -1, 1, -1, 1.0])  # engine basis: (-1)^m
RAYLEIGH_FH = np.array([1, 0, 0, 0.1, 0.1, 0.1])  # Funk-Hecke factors of the Rayleigh phase function, l = 0, 1, 1, 2, 2, 2


def sh6(mu, cphi):
    """Orthonormal real spherical harmonics l <= 2, m >= 0 (cos m phi), order k = l(l+1)/2 + m; shape (..., 6)."""
    st = np.sqrt(np.maximum(1 - mu * mu, 0))
    c = 1 / np.sqrt(4 * np.pi)
    y = np.stack([np.full_like(mu, c), np.sqrt(3) * c * mu, np.sqrt(3) * c * st * cphi, np.sqrt(5) / 2 * c * (3 * mu * mu - 1),
                  np.sqrt(15) * c * st * mu * cphi, np.sqrt(15) / 2 * c * st * st * (2 * cphi * cphi - 1)], -1)
    return y * SH_SIGN


def local_frame(x, sun):
    up = x / np.linalg.norm(x, axis=-1, keepdims=True)
    ex = sun - np.einsum('...j,j->...', up, sun)[..., None] * up
    n = np.linalg.norm(ex, axis=-1, keepdims=True)
    # At solar zenith or nadir the horizontal azimuth origin is arbitrary.
    pole = n[..., 0] <= 1e-9
    ex = ex / np.where(n > 1e-9, n, 1)
    if np.any(pole):
        vertical = up[pole]
        axis = np.where(abs(vertical[:, 1:2]) < 0.9, [0., 1., 0.], [1., 0., 0.])
        tangent = np.cross(vertical, axis)
        ex[pole] = tangent / np.linalg.norm(tangent, axis=-1, keepdims=True)
    return up, ex, np.cross(up, ex)


def strata(ray, cum_s, c_s, n):
    """n strata per ray: the union of n/2 equal-length and n/2 equal-scattering-mass cuts. Returns edges (m, n+1) in t."""
    half = n // 2
    f = np.arange(half + 1) / half
    by_len = ray.t0[:, None] + ray.length[:, None] * f[None, :]
    by_mass, _ = ray.invert(cum_s, c_s, cum_s[:, -1:] * (np.arange(1, half + 1) / (half + 1))[None, :])
    return np.sort(np.concatenate([by_len, by_mass], axis=1), axis=1)


def lit(pos, sun, radius):
    """False inside the geometric shadow cylinder of the Earth, whose surface is the lowest level."""
    along = pos @ sun
    return (along >= 0) | (np.einsum('...j,...j->...', pos, pos) - along * along > radius * radius)


def sun_transmittance(shells, ext, pos, sun, mask):
    """Direct-beam transmittance at points pos (..., 3); zero where mask is False or the beam is blocked."""
    out = np.zeros(pos.shape[:-1])
    idx = np.nonzero(mask)
    if len(idx[0]):
        p = pos[idx]
        # Optional Shells.trace_chunk bounds the points traced at once. Chunk size can change the last bits of the
        # transmittance; the E3 runner sets 1024 to reproduce its archived cells.
        chunk = getattr(shells, 'trace_chunk', 200000)
        for a in range(0, len(p), chunk):
            points = p[a:a + chunk]
            ray = shells.trace(points, np.broadcast_to(sun, points.shape))
            out[tuple(i[a:a + chunk] for i in idx)] = np.where(ray.blocked, 0.0, np.exp(-ray.column(ext)))
    return out


class Guide:
    """Baked field: radiance per direction cell L[h, chi, el, az] and source moments C[h, chi, 6]."""

    def __init__(self, opt, moments=None, frame='local'):
        self.opt = opt
        self.shells = Shells(opt.z, opt.radius)
        self.sin_edges = np.sin(np.deg2rad(EL_EDGES))
        self.ne = len(EL_EDGES) - 1
        el_c = np.deg2rad(0.5 * (EL_EDGES[1:] + EL_EDGES[:-1]))
        az_c = (np.arange(2 * N_AZ) + 0.5) * np.pi / N_AZ - np.pi  # signed centres, (-pi, pi)
        self.sin_c, self.cos_c = np.sin(el_c), np.cos(el_c)
        self.az_cos, self.az_sin = np.cos(az_c), np.sin(az_c)
        self.half = np.where(np.arange(2 * N_AZ) < N_AZ, N_AZ - 1 - np.arange(2 * N_AZ), np.arange(2 * N_AZ) - N_AZ)
        self.omega = np.diff(self.sin_edges)[:, None] * np.full((1, 2 * N_AZ), np.pi / N_AZ)  # (ne, 2 N_AZ)
        self.frame = frame
        self.C = np.zeros((len(H_NODES), len(CHI_NODES), 6)) if moments is None else moments
        self.L = np.zeros((len(H_NODES), len(CHI_NODES), self.ne, N_AZ))

    # ---- lookups -------------------------------------------------------------------------------------------------
    def _hc(self, x, sun):
        r = np.linalg.norm(x, axis=-1)
        chi = np.arccos(np.clip((x @ sun) / r, -1, 1))
        return r - self.opt.radius, chi

    def _nearest(self, h, chi):
        ih = np.abs(h[..., None] - H_NODES).argmin(-1)
        ic = np.clip(np.rint((chi - CHI_NODES[0]) / (CHI_NODES[1] - CHI_NODES[0])).astype(int), 0, len(CHI_NODES) - 1)
        return ih, ic

    def _frame(self, x, sun):
        return local_frame(x, sun)

    def _node(self, x, sun):
        return self._nearest(*self._hc(x, sun))

    def source(self, x, d, sun):
        """Approximate multiple-scattering source (per unit scattering coefficient) seen along look direction d at x."""
        h, chi = self._hc(x, sun)
        fh = np.interp(h, H_NODES, np.arange(len(H_NODES)))
        fc = np.clip((chi - CHI_NODES[0]) / (CHI_NODES[1] - CHI_NODES[0]), 0, len(CHI_NODES) - 1)
        i0 = np.minimum(fh.astype(int), len(H_NODES) - 2)
        j0 = np.minimum(fc.astype(int), len(CHI_NODES) - 2)
        u, v = (fh - i0)[..., None], (fc - j0)[..., None]
        c = ((1 - u) * (1 - v) * self.C[i0, j0] + u * (1 - v) * self.C[i0 + 1, j0] + (1 - u) * v * self.C[i0, j0 + 1]
             + u * v * self.C[i0 + 1, j0 + 1])
        up, ex, _ = self._frame(x, sun)
        if self.frame == 'local':
            mu, cx = np.einsum('...j,...j->...', d, up), np.einsum('...j,...j->...', d, ex)
        else:  # global sun frame: z = sun, x = radial minus its sun component
            mu = d @ sun
            gx = up - np.einsum('...j,j->...', up, sun)[..., None] * sun
            gx /= np.maximum(np.linalg.norm(gx, axis=-1, keepdims=True), 1e-12)
            cx = np.einsum('...j,...j->...', d, gx)
        st = np.sqrt(np.maximum(1 - mu * mu, 1e-24))
        y = sh6(mu, np.clip(cx / st, -1, 1))
        return np.maximum((c * y * RAYLEIGH_FH).sum(-1), 0.0), np.maximum(c[..., 0], 0) / np.sqrt(4 * np.pi)

    def cell_of(self, x, d, sun):
        up, ex, ey = self._frame(x, sun)
        ie = np.clip(np.searchsorted(self.sin_edges, np.einsum('...j,...j->...', d, up), side='right') - 1, 0, self.ne - 1)
        az = np.arctan2(np.einsum('...j,...j->...', d, ey), np.einsum('...j,...j->...', d, ex))
        ia = np.clip(((az + np.pi) / (np.pi / N_AZ)).astype(int), 0, 2 * N_AZ - 1)
        return ie, ia

    def radiance(self, x, d, sun):
        ih, ic = self._node(x, sun)
        ie, ia = self.cell_of(x, d, sun)
        return self.L[ih, ic, ie, self.half[ia]]

    def cells(self, x, sun):
        """World directions of all cell centres (m, ne, 2 N_AZ, 3) and the baked radiance in them (m, ne, 2 N_AZ)."""
        up, ex, ey = self._frame(x, sun)
        hor = self.az_cos[None, :, None] * ex[:, None, :] + self.az_sin[None, :, None] * ey[:, None, :]
        dirs = self.sin_c[None, :, None, None] * up[:, None, None, :] + self.cos_c[None, :, None, None] * hor[:, None, :, :]
        ih, ic = self._node(x, sun)
        return dirs, self.L[ih, ic][:, :, self.half]

    def sample_in_cell(self, x, sun, ie, ia, rng):
        up, ex, ey = self._frame(x, sun)
        s = self.sin_edges[ie] + rng.random(len(ie)) * (self.sin_edges[ie + 1] - self.sin_edges[ie])
        az = -np.pi + (ia + rng.random(len(ie))) * np.pi / N_AZ
        c = np.sqrt(np.maximum(1 - s * s, 0))
        return s[:, None] * up + c[:, None] * (np.cos(az)[:, None] * ex + np.sin(az)[:, None] * ey)

    # ---- baking --------------------------------------------------------------------------------------------------
    def bake(self, nodes=32, chunk=3000, log=None):
        """L = line integral of (single-scattering source + moment source) along every cell centre, scalar approximation."""
        opt = self.opt
        sun = np.array([0.0, 0.0, 1.0])
        sca = opt.sca_total
        frac_layer = opt.sca / np.maximum(sca, 1e-300)[:, None]
        hh, cc, ee, aa = np.meshgrid(np.arange(len(H_NODES)), np.arange(len(CHI_NODES)), np.arange(self.ne), np.arange(N_AZ),
                                     indexing='ij')
        hh, cc, ee, aa = (v.ravel() for v in (hh, cc, ee, aa))
        out = np.zeros(len(hh))
        for a in range(0, len(hh), chunk):
            s = slice(a, a + chunk)
            r = opt.radius + np.minimum(H_NODES[hh[s]], opt.z[-1] - 1e-6) + 1e-7
            chi = CHI_NODES[cc[s]]
            x = r[:, None] * np.stack([np.sin(chi), np.zeros_like(chi), np.cos(chi)], 1)
            up, ex, ey = local_frame(x, sun)
            ia = N_AZ + aa[s]  # the positive-azimuth half
            d = self.sin_c[ee[s], None] * up + self.cos_c[ee[s], None] * (self.az_cos[ia, None] * ex + self.az_sin[ia, None] * ey)
            out[s] = self._integrate(x, d, sun, nodes, sca, frac_layer)
            if log and (a // chunk) % 20 == 0:
                log(f'bake {a}/{len(hh)}')
        self.L = out.reshape(self.L.shape)
        return self

    def _integrate(self, x, d, sun, nodes, sca, frac_layer):
        opt, sh = self.opt, self.shells
        ray = sh.trace(x, d)
        cum_e, c_e = ray.cumulative(opt.ext)
        cum_s, c_s = ray.cumulative(sca)
        edges = strata(ray, cum_s, c_s, nodes)
        t = 0.5 * (edges[:, 1:] + edges[:, :-1])
        width = np.diff(edges, axis=1)
        tau, k = ray.partial(cum_e, c_e, t)
        layer = np.minimum(sh.layer[k], sh.n - 1)
        pos = x[:, None, :] + (t - ray.t0[:, None])[..., None] * d[:, None, :]
        ts = sun_transmittance(sh, opt.ext, pos, sun, lit(pos, sun, sh.rho[0]))
        mu = np.broadcast_to((d @ sun)[:, None], t.shape)
        j1 = phase.p11(opt, frac_layer[layer], mu) / phase.FOUR_PI * ts
        jm, _ = self.source(pos, np.broadcast_to(d[:, None, :], pos.shape), sun)
        val = (width * sca[layer] * np.exp(-tau) * (j1 + jm)).sum(1)
        end = x + ray.length[:, None] * d
        mu0 = np.maximum(end @ sun, 0) / np.linalg.norm(end, axis=1)
        tg = sun_transmittance(sh, opt.ext, end, sun, ray.ground & (mu0 > 0))
        _, mean = self.source(end, d, sun)
        return val + np.where(ray.ground, np.exp(-cum_e[:, -1]) * opt.albedo * (mu0 * tg / np.pi + mean), 0.0)

    def project(self):
        """Moments (local frame) of the baked radiance, for use as the next source."""
        mu = np.broadcast_to(self.sin_c[:, None], (self.ne, 2 * N_AZ))
        y = sh6(mu, np.broadcast_to(self.az_cos[None, :], mu.shape))  # (ne, 2 N_AZ, 6)
        full = self.L[:, :, :, self.half]
        return np.einsum('hcea,eak,ea->hck', full, y, self.omega)
