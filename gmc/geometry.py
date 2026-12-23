"""Straight rays through homogeneous spherical shells. Earth centre at the origin, lengths in km.

A ray p + s d is described by t = s + p.d (distance from its closest point to the centre) and the impact parameter q.
Shell j (radius rho_j) is crossed at t = -x_j and +x_j with x_j = sqrt(rho_j^2 - q^2). Sorted along t the breakpoints are
[-x_n .. -x_0, +x_0 .. +x_n]; the interval between consecutive breakpoints lies in one layer (or inside the Earth).
"""
import numpy as np


def search_rows(edges, values, compare):
    """Count the leading edges in each sorted row that satisfy compare(edge, value)."""
    lo = np.zeros(values.shape, dtype=np.intp)
    width = edges.shape[1]
    while width:
        # The count is in [lo, lo + width]. Both halves fit in the next width.
        step = (width + 1) // 2
        mid = lo + (step - 1)
        edge = np.take_along_axis(edges, mid, axis=1)
        lo = np.where(compare(edge, values), lo + step, lo)
        width -= step
    return lo


class Shells:
    def __init__(self, z, radius):
        self.radius = float(radius)
        self.rho = radius + np.asarray(z, float)  # (n+1), ascending
        n = len(self.rho) - 1
        self.n = n
        # layer of each of the 2n+1 intervals; n marks the interval inside the Earth
        self.layer = np.concatenate([np.arange(n - 1, -1, -1), [n], np.arange(n)])

    def pad(self, per_layer):
        """Append a zero for the interval inside the Earth so that per_layer[self.layer] works."""
        return np.concatenate([np.asarray(per_layer, float), [0.0]])

    def lit(self, pos, sun):
        """False inside the geometric shadow cylinder of the lowest level."""
        along = pos @ sun
        return (along >= 0) | (np.einsum('...j,...j->...', pos, pos) - along * along > self.rho[0] * self.rho[0])

    def ground_normal(self, points):
        return points / np.linalg.norm(points, axis=1, keepdims=True)

    def ground_cosine(self, points, sun):
        """Cosine of the solar incidence on the ground at points, zero from below."""
        return np.maximum(points @ sun, 0) / np.linalg.norm(points, axis=1)

    def trace(self, p, d):
        """Rays from points p (m,3) in the atmosphere or on the ground along unit directions d (m,3), to the ground or the top."""
        b = np.einsum('ij,ij->i', p, d)
        q2 = np.einsum('ij,ij->i', p, p) - b * b
        x = np.sqrt(np.maximum(self.rho[None, :] ** 2 - q2[:, None], 0.0))
        # a start on the ground, heading out, may sit a hair below the surface (round-off): it has left the Earth
        x[:, 0] = np.where(b >= 0, np.minimum(x[:, 0], b), x[:, 0])
        brk = np.concatenate([-x[:, ::-1], x], axis=1)  # (m, 2n+2)
        ground = (b < 0) & (q2 < self.rho[0] ** 2)
        t_end = np.where(ground, -x[:, 0], x[:, -1])
        # a start a hair outside the top shell (round-off) would give a negative length
        t_end = np.maximum(t_end, b)
        return Ray(self, b, q2, brk, t_end, ground)


class Ray:
    def __init__(self, shells, t0, q2, brk, t_end, ground):
        self.shells, self.t0, self.q2, self.brk, self.t_end, self.ground = shells, t0, q2, brk, t_end, ground
        lo = np.maximum(brk[:, :-1], t0[:, None])
        self.lo = lo
        self.len = np.maximum(np.minimum(brk[:, 1:], t_end[:, None]) - lo, 0.0)  # (m, 2n+1)

    @property
    def length(self):
        return self.t_end - self.t0

    @property
    def blocked(self):
        return self.ground

    def layer_of(self, k):
        """Atmospheric layer of the intervals k; the interval inside the Earth maps to the top layer."""
        return np.minimum(self.shells.layer[k], self.shells.n - 1)

    def column(self, coef):
        """Integral of a per-layer coefficient along the whole ray."""
        return self.len @ self.shells.pad(coef)[self.shells.layer]

    def cumulative(self, coef):
        """Cumulative integral at the end of every interval (m, 2n+1), and the per-interval coefficient (2n+1)."""
        c = self.shells.pad(coef)[self.shells.layer]
        return np.cumsum(self.len * c[None, :], axis=1), c

    def locate(self, t):
        """Interval index of positions t (m, k) on the rays."""
        k = (self.brk[:, None, 1:-1] <= t[:, :, None]).sum(-1)
        return np.minimum(k, self.brk.shape[1] - 2)

    def partial(self, cum, c, t):
        """Integral from the start to positions t (m, k), given cumulative() output."""
        k = self.locate(t)
        before = np.where(k > 0, np.take_along_axis(cum, np.maximum(k - 1, 0), axis=1), 0.0)
        lo = np.take_along_axis(self.lo, k, axis=1)
        return before + c[k] * np.clip(t - lo, 0.0, np.take_along_axis(self.len, k, axis=1)), k

    def invert(self, cum, c, target):
        """Positions t (m, k) where the cumulative integral reaches target (m, k); target must not exceed the total."""
        k = (cum[:, None, :] < target[:, :, None]).sum(-1)
        k = np.minimum(k, cum.shape[1] - 1)
        before = np.where(k > 0, np.take_along_axis(cum, np.maximum(k - 1, 0), axis=1), 0.0)
        ck = c[k]
        step = np.where(ck > 0, (target - before) / np.where(ck > 0, ck, 1.0), 0.0)
        ln = np.take_along_axis(self.len, k, axis=1)
        return np.take_along_axis(self.lo, k, axis=1) + np.clip(step, 0.0, ln), k
