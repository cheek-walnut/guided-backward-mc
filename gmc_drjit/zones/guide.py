"""Two-stage direction sampling: phase-weighted sectors, then L dΩ inside a sector."""
import math

import drjit as dr
import numpy as np

from gmc.guide import CHI_NODES, EL_EDGES, H_NODES, N_AZ
from .geometry import first, lane, read
from .phase import unit_or
from .sampling import TICKS, boundary, choose, choose_lane, count_at, count_at_lane, row_cdf, row_cdf_lane, table_cdf


def tangent_frame(up, sun):
    V = type(up)
    axis = dr.select(dr.abs(up.y) < .9, V(0, 1, 0), V(1, 0, 0))
    ex = unit_or(dr.cross(dr.cross(up, sun), up), dr.normalize(dr.cross(up, axis)))
    return ex, dr.cross(up, ex)


GUIDE_LIMIT = 1e30  # largest table magnitude accepted, eight orders of magnitude below the float32 maximum


class Guide:
    def __init__(self, B, g):
        grid = (len(H_NODES), len(CHI_NODES))
        ne = len(EL_EDGES) - 1
        if (g.ne != ne or getattr(g.L, 'shape', None) != (*grid, ne, N_AZ) or
                getattr(g.C, 'shape', None) != (*grid, 6)):
            raise ValueError('E_DRJIT_GUIDE: expected local spherical radiance and moment grids')
        # Sector sums and guide masses add and scale table values in float32. Keep them far below its limit.
        if not all(np.isfinite(t).all() and np.abs(t).max(initial=0.) <= GUIDE_LIMIT for t in (g.L, g.C)):
            raise ValueError(f'E_DRJIT_GUIDE: radiance and moment tables must be finite with magnitude <= {GUIDE_LIMIT:g}')
        if np.any(g.L < 0):  # a decreasing cell CDF would wrap the integer ticket counts
            raise ValueError('E_DRJIT_GUIDE: radiance must be nonnegative')
        self.B = B
        self.ne, self.na = g.ne, N_AZ
        self.heights = B.Float(H_NODES)
        self.sin_edges = B.Float(g.sin_edges)
        self.L = B.Float(g.L.ravel())
        self.C = [B.Float(g.C[..., k].ravel()) for k in (0, 3, 4, 5)]
        # Each absolute-azimuth half has six sectors. The negative half is a mirror.
        limits = [0, *np.searchsorted(EL_EDGES, [-10., 10.]), g.ne]
        self.bands = limits[1:3]
        half = N_AZ // 2
        az = (np.arange(N_AZ) + .5) * math.pi / N_AZ
        centres = np.stack(np.broadcast_arrays(g.cos_c[:, None] * np.cos(az),
                                               g.cos_c[:, None] * np.sin(az),
                                               g.sin_c[:, None]), axis=-1)
        totals, means, cdfs, starts, counts, rows = [], [], [], [], [], []
        for low, high in zip(limits, limits[1:]):
            for side in range(2):
                cut = np.s_[low:high, side * half:(side + 1) * half]
                mass = (g.L[..., cut[0], cut[1]] * g.omega[cut]).reshape(*g.L.shape[:2], -1)
                cdf = np.cumsum(mass, axis=-1)
                total = cdf[..., -1]
                normalizer = np.where(total > 0, total, 1)
                totals.append(total)
                mean = (mass @ centres[cut].reshape(-1, 3)) / normalizer[..., None]
                means.append(mean / np.maximum(np.linalg.norm(mean, axis=-1, keepdims=True), 1e-30))
                starts.append(sum(counts))
                counts.append(mass.shape[-1])
                rows.append(low)
                cdfs.append(table_cdf(cdf / normalizer[..., None]))
        self.total = B.Float(np.stack(totals, axis=-1).ravel())
        self.centres = B.Array3f(np.stack(means, axis=-2).reshape(-1, 3).T.copy())
        self.within = B.UInt(np.concatenate(cdfs, axis=-1).ravel())
        self.start, self.count, self.row = (B.UInt(x) for x in (starts, counts, rows))
        self.max_count = max(counts)

    def coords(self, h, up, sun):
        ih = first(self.B.UInt, len(H_NODES) - 2, lambda j: read(self.heights, j + 1) <= h)
        a, b = read(self.heights, ih), read(self.heights, ih + 1)
        u = dr.clip((h - a) / (b - a), 0., 1.)
        chi = dr.acos(dr.clip(dr.dot(up, sun), -1., 1.))
        fc = dr.clip((chi - CHI_NODES[0]) / (CHI_NODES[1] - CHI_NODES[0]), 0., len(CHI_NODES) - 1.)
        ic = self.B.UInt(dr.minimum(fc, len(CHI_NODES) - 2))
        return ih, u, ic, fc - ic

    def node(self, h, up, sun):
        ih, u, ic, v = self.coords(h, up, sun)
        fc = self.B.Float(ic) + v
        return (ih + self.B.UInt(u > .5)) * len(CHI_NODES) + self.B.UInt(dr.round(fc))

    def source(self, h, up, d, sun):
        ih, u, ic, v = self.coords(h, up, sun)
        base = ih * len(CHI_NODES) + ic
        coefs = []
        for table in self.C:
            x = dr.lerp(read(table, base), read(table, base + 1), v)
            nxt = base + len(CHI_NODES)
            coefs.append(dr.lerp(x, dr.lerp(read(table, nxt), read(table, nxt + 1), v), u))
        mu = dr.clip(dr.dot(d, up), -1., 1.)
        cx = dr.dot(d, tangent_frame(up, sun)[0])
        st = dr.safe_sqrt(1 - mu * mu)
        cx = dr.clip(cx, -st, st)
        c = 1 / math.sqrt(4 * math.pi)
        m0, m3, m4, m5 = coefs
        high = (math.sqrt(5) / 2 * (3 * mu * mu - 1) * m3 -
                math.sqrt(15) * mu * cx * m4 + math.sqrt(15) / 2 * (2 * cx * cx - st * st) * m5)
        return dr.maximum(c * (m0 + .1 * high), 0.), dr.maximum(c * m0, 0.)

    def cell(self, up, ex, ey, d):
        s = dr.dot(d, up)
        el = first(self.B.UInt, self.ne - 1, lambda k: read(self.sin_edges, k + 1) <= s)
        az = dr.atan2(dr.dot(d, ey), dr.dot(d, ex))
        ia = self.B.UInt(dr.minimum(dr.abs(az) * self.na / math.pi, self.na - 1))
        return el, ia, az < 0

    def radiance(self, h, up, d, sun):
        node = self.node(h, up, sun)
        ie, ia, _ = self.cell(up, *tangent_frame(up, sun), d)
        return read(self.L, (node * self.ne + ie) * self.na + ia)

    def sectors(self, phase, node, up, ex, ey, axis, frac, size):
        j = dr.arange(self.B.UInt, size * 12)
        i, sector = j // 12, j % 12
        k = lane(node, i) * 6 + sector % 6
        centre = read(self.centres, k)
        local = self.B.Array3f(dr.dot(axis, ex), dr.dot(axis, ey), dr.dot(axis, up))
        incoming = lane(local, i)
        mu = (centre.x * incoming.x + centre.z * incoming.z +
              dr.select(sector < 6, centre.y, -centre.y) * incoming.y)
        mass = read(self.total, k) * phase.physical(lane(frac, i), dr.clip(mu, -1., 1.))
        return row_cdf(self.B, mass, mass > 0, 12)

    def cell_density(self, node, i, sectors, ie, ia, negative):
        half = self.na // 2
        band = self.B.UInt(ie >= self.bands[0]) + self.B.UInt(ie >= self.bands[1])
        group = 2 * band + ia // half
        sector = group + dr.select(negative, 6, 0)
        p = self.B.Float(count_at(sectors, i * 12, sector)) * (1 / TICKS)
        inner = (ie - read(self.row, group)) * half + ia % half
        start = node * (self.ne * self.na) + read(self.start, group)
        pc = self.B.Float(count_at(self.within, start, inner)) * (1 / TICKS)
        omega = (math.pi / self.na) * (read(self.sin_edges, ie + 1) - read(self.sin_edges, ie))
        return p * pc / omega

    def in_cell(self, up, ex, ey, ie, ia, negative, u, v):
        lo, hi = read(self.sin_edges, ie), read(self.sin_edges, ie + 1)
        # Stay inside both half-open angular bins after world-frame rotation.
        # At the poles azimuth becomes undefined. Its roundoff grows as 1/cos(el).
        eps = 2.**-23
        s = dr.clip(dr.lerp(lo, hi, u), lo + 8 * eps, hi - 8 * eps)
        st = dr.sqrt((1 - s) * (1 + s))
        da = math.pi / self.na
        margin = (8 * eps / da) / st
        az = (self.B.Float(ia) + dr.clip(v, margin, 1 - margin)) * da
        sy, sx = dr.sincos(dr.select(negative, -az, az))
        return dr.normalize(s * up + st * (sx * ex + sy * ey))

    def direction(self, phase, h, up, axis, sun, frac, alpha, rng, size, off):
        i = dr.arange(self.B.UInt, size)
        ex, ey = tangent_frame(up, sun)
        node = self.node(h, up, sun)
        sectors = self.sectors(phase, node, up, ex, ey, axis, frac, size)
        share_ticks = dr.select((read(sectors, i * 12 + 11) > 0) & ~off,
                                boundary(self.B, self.B.Float(alpha)), TICKS)
        sector, _ = choose(self.B, sectors, 12 * i, 12, rng.ticket())
        group = sector % 6
        offset = node * (self.ne * self.na) + read(self.start, group)
        last = read(self.count, group) - 1
        ticket = rng.ticket()
        inner = first(self.B.UInt, self.max_count - 1, lambda k:
                      (k < last) & (read(self.within, offset + dr.minimum(k, last)) <= ticket))
        half = self.na // 2
        ie, ia = read(self.row, group) + inner // half, (group % 2) * half + inner % half
        negative = sector >= 6
        dg = self.in_cell(up, ex, ey, ie, ia, negative, rng.next_float32(), rng.next_float32())
        dp, qp_sample = phase.sample(frac, axis, rng)
        from_phase = rng.ticket() < share_ticks
        lookup = self.cell(up, ex, ey, dp)
        cell = (dr.select(from_phase, found, picked)
                for found, picked in zip(lookup, (ie, ia, negative)))
        qg = self.cell_density(node, i, sectors, *cell)
        qp = dr.select(from_phase, qp_sample, phase.density(frac, dr.clip(dr.dot(dg, axis), -1., 1.)))
        d = dr.select(from_phase, dp, dg)
        share = self.B.Float(share_ticks) * (1 / TICKS)
        return d, share * qp + (1 - share) * qg

    def sectors_lane(self, phase, node, up, ex, ey, axis, frac):
        local = self.B.Array3f(dr.dot(axis, ex), dr.dot(axis, ey), dr.dot(axis, up))
        pos_masses, neg_masses = [], []
        base = node * 6
        for g in range(6):
            k = base + g
            centre = read(self.centres, k)
            tot = read(self.total, k)
            base_mu = centre.x * local.x + centre.z * local.z
            pos_mu = base_mu + centre.y * local.y
            neg_mu = base_mu + (-centre.y) * local.y
            pos_masses.append(tot * phase.physical(frac, dr.clip(pos_mu, -1., 1.)))
            neg_masses.append(tot * phase.physical(frac, dr.clip(neg_mu, -1., 1.)))
        masses = pos_masses + neg_masses
        return row_cdf_lane(self.B, masses, [m > 0 for m in masses])

    def cell_density_lane(self, node, sectors_cdf, ie, ia, negative):
        half = self.na // 2
        band = self.B.UInt(ie >= self.bands[0]) + self.B.UInt(ie >= self.bands[1])
        group = 2 * band + ia // half
        sector = group + dr.select(negative, 6, 0)
        p = self.B.Float(count_at_lane(self.B, sectors_cdf, sector)) * (1 / TICKS)
        inner = (ie - read(self.row, group)) * half + ia % half
        start = node * (self.ne * self.na) + read(self.start, group)
        pc = self.B.Float(count_at(self.within, start, inner)) * (1 / TICKS)
        omega = (math.pi / self.na) * (read(self.sin_edges, ie + 1) - read(self.sin_edges, ie))
        return p * pc / omega

    def direction_lane(self, phase, h, up, axis, sun, frac, alpha, rng, off):
        ex, ey = tangent_frame(up, sun)
        node = self.node(h, up, sun)
        sectors = self.sectors_lane(phase, node, up, ex, ey, axis, frac)
        share_ticks = dr.select((sectors[11] > 0) & ~off,
                                boundary(self.B, self.B.Float(alpha)), TICKS)
        sector, _ = choose_lane(self.B, sectors, rng.ticket())
        group = sector % 6
        offset = node * (self.ne * self.na) + read(self.start, group)
        last = read(self.count, group) - 1
        ticket = rng.ticket()
        inner = first(self.B.UInt, self.max_count - 1, lambda k:
                      (k < last) & (read(self.within, offset + dr.minimum(k, last)) <= ticket))
        half = self.na // 2
        ie, ia = read(self.row, group) + inner // half, (group % 2) * half + inner % half
        negative = sector >= 6
        dg = self.in_cell(up, ex, ey, ie, ia, negative, rng.next_float32(), rng.next_float32())
        dp, qp_sample = phase.sample(frac, axis, rng)
        from_phase = rng.ticket() < share_ticks
        lookup = self.cell(up, ex, ey, dp)
        cell = (dr.select(from_phase, found, picked)
                for found, picked in zip(lookup, (ie, ia, negative)))
        qg = self.cell_density_lane(node, sectors, *cell)
        qp = dr.select(from_phase, qp_sample, phase.density(frac, dr.clip(dr.dot(dg, axis), -1., 1.)))
        d = dr.select(from_phase, dp, dg)
        share = self.B.Float(share_ticks) * (1 / TICKS)
        return d, share * qp + (1 - share) * qg
