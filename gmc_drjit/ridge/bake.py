"""Bake the guide table of a ridge world with FP32 quadrature, and store it.

All distances are from launch. Heights travel independently of world z.
Only the two 32-sample vectors (midpoint and scattering weight) and a few
per-ray scalars cross the pass barrier.
"""
from dataclasses import dataclass, fields
import importlib
import math
import os
from pathlib import Path
from zipfile import BadZipFile

import drjit as dr
import numpy as np

from gmc.build import BAKE_NODES, PASSES
from gmc.build import key as optics_key
from gmc.guide_patch import PatchGuide, world_fields
from gmc.surface import Ridge as HostRidge
from .geometry import Ridge

FORMAT = 'ridge-guide-1'
Y00 = 1 / math.sqrt(4 * math.pi)


def backend(name):
    which = {'llvm': dr.JitBackend.LLVM, 'cuda': dr.JitBackend.CUDA, 'metal': dr.JitBackend.Metal}.get(name)
    if which is None or not dr.has_backend(which):
        raise ValueError(f'E_DRJIT_BACKEND: {name} unavailable')
    return importlib.import_module(f'drjit.{name}')


def read(a, i, active=True):
    return dr.gather(type(a), a, i, active=active)


def coordinate(axis, value):
    i = dr.binary_search(0, dr.width(axis) - 2, lambda j: read(axis, j + 1) <= value)
    lo, hi = read(axis, i), read(axis, i + 1)
    return i, dr.clip((value - lo) / (hi - lo), 0., 1.)


def harmonics(x, y, z):
    s3, s15 = math.sqrt(3) * Y00, math.sqrt(15) * Y00
    return (Y00, s3*y, s3*z, s3*x, s15*x*y, s15*y*z, math.sqrt(5)/2*Y00*(3*z*z-1),
            s15*x*z, s15/2*(x*x-y*y))


@dataclass
class Samples:
    t: object
    weight: object
    direct: object
    length: object
    ground_weight: object
    ground: object

    def values(self):
        return tuple(getattr(self, f.name) for f in fields(self))


class Integrator:
    def __init__(self, B, guide):
        self.B, self.guide = B, guide
        g, o = guide.world, guide.opt
        if not isinstance(g, HostRidge):
            raise ValueError('E_GUIDE_GEOMETRY: expected a Ridge world (an open saddle is Ridge(levels, L=1200.))')
        if o.aer_matrix is not None:
            raise ValueError('E_RIDGE_CONFIG: aerosol scattering matrices are not implemented')
        self.world = Ridge(B, o.z, a2=g.a2, b2=g.b2, seam=g.seam, Rc=g.Rc, L=g.L)
        self._sun = tuple(map(float, guide.sun))
        self.axes = tuple(B.Float(v) for v in (guide.u_nodes, guide.v_nodes, guide.h_nodes))
        if any(np.any(np.diff(np.asarray(a)) <= 0) for a in self.axes):
            raise ValueError('E_GUIDE_GRID: axes collapse in FP32')
        self.ext = B.Float(np.r_[o.ext, 0])
        self.solar_ext = B.Float(o.ext)
        rates = [B.Float(np.r_[s, 0]) for s in o.sca.T]
        self.sca = sum(rates)
        self.fractions = [rate / dr.select(self.sca > 0, self.sca, 1.) for rate in rates]
        dr.eval(self.sca, *self.fractions)
        self.delta = (1 - o.depol) / (1 + o.depol / 2)
        self.phase_axis = B.Float(o.mu)
        self.phase_values = [B.Float(v) for v in o.p11]
        self.cells = guide.omega.size
        self.sin_el, self.cos_el, self.cos_az, self.sin_az = (
            B.Float(v) for v in (guide.sin_c, guide.cos_c, guide.az_cos, guide.az_sin))
        self.omega = B.Float(guide.omega.ravel())

    @property
    def sun(self):
        # A static vector can be widened in place by a broadcast in Dr.Jit.
        return self.B.Array3f(*self._sun)

    def frame(self, x, y):
        g, B = self.world, self.B
        fx = dr.select(abs(x) <= g.seam, 2*x/g.a2, dr.sign(x)*(g.crest-abs(x))/g.Rc)
        up = dr.normalize(B.Array3f(-fx, 2*y/g.b2, 1))
        tangent = self.sun - dr.dot(up, self.sun)*up
        # Same least-aligned Cartesian axis as PatchGuide._frame at a pole.
        ax, ay = abs(up.x), abs(up.y)
        use_x = (ax <= ay) & (ax <= abs(up.z))
        use_y = ~use_x & (ay <= abs(up.z))
        fallback = dr.cross(up, B.Array3f(B.Float(use_x), B.Float(use_y), B.Float(~(use_x | use_y))))
        ex = dr.normalize(dr.select(dr.squared_norm(tangent) < 1e-24, fallback, tangent))
        return up, ex, dr.cross(up, ex)

    def rays(self, ids):
        """Flat node-major cell IDs -> position, carried height and look direction."""
        B, g = self.B, self.guide
        node, cell = ids // self.cells, ids % self.cells
        nh, nv = len(g.h_nodes), len(g.v_nodes)
        u, v, z = self.axes
        x, y = read(u, node // (nv*nh)), read(v, node // nh % nv)
        h = dr.minimum(read(z, node % nh), self.world.top - 1e-6) + 1e-7
        # trace() uses x/y and the carried height, independently of world z.
        r = dr.minimum(abs(x), self.world.seam)
        s = abs(x) - r
        floor = (r*r/self.world.a2 + s*(2*r/self.world.a2 - s/(2*self.world.Rc)) - y*y/self.world.b2)
        p = B.Array3f(x, y, floor + h)
        up, ex, ey = self.frame(x, y)
        el, az = cell // len(g.az_cos), cell % len(g.az_cos)
        d = read(self.sin_el, el)*up + read(self.cos_el, el)*(read(self.cos_az, az)*ex + read(self.sin_az, az)*ey)
        dr.eval(p, h, d)
        return p, h, d

    def _quadrature(self, ray, count):
        """Record nonempty intervals once; invert mass and locate midpoints in that tape."""
        B = self.B
        stride = len(ray.spans) * (self.world.n + 1) + 1
        size = count * stride
        end, mass, depth = (dr.empty(B.Float, size) for _ in range(3))
        layer = dr.empty(B.UInt, size)
        lanes = dr.arange(B.UInt, count)

        def record(state, lo, hi, j):
            k, s, e = state
            s = dr.fma(hi-lo, read(self.sca, j), s)
            e = dr.fma(hi-lo, read(self.ext, j), e)
            active = hi > lo
            addr = k * count + lanes
            for buf, value in ((end, hi), (mass, s), (depth, e), (layer, j)):
                dr.scatter(buf, value, addr, active)
            return k + B.UInt(active), s, e

        n, total_s, total_e = ray.fold_segments((B.UInt(0), B.Float(0), B.Float(0)), record)
        dr.eval(n, total_s, total_e, end, mass, depth, layer)
        half = BAKE_NODES // 2
        lane = dr.arange(B.UInt, count*half)
        r, j = lane // half, lane % half
        target = read(total_s, r) * (B.Float(j + 1) / (half + 1))

        def locate(table, value, r, right):
            num = read(n, r)
            def before(k):
                valid = k < num
                v = read(table, k*count+r, valid)
                return valid & ((v <= value) if right else (v < value))
            k = B.UInt(dr.binary_search(0, stride-1, before))
            return dr.minimum(k, dr.maximum(num, 1)-1), num > 0

        k, valid = locate(mass, target, r, False)
        a = k*count+r
        start = read(end, a-count, k > 0)
        rate = read(self.sca, read(layer, a, valid))
        cut = start + (target - read(mass, a-count, k > 0)) / dr.select(rate > 0, rate, 1.)
        mass_cut = dr.clip(cut, start, read(end, a, valid))
        # Bitonic merge: 16 increasing length cuts and 16 decreasing mass cuts.
        # The terminal length is the 33rd edge and never needs sorting.
        lane = dr.arange(B.UInt, count*BAKE_NODES)
        r, j = lane // BAKE_NODES, lane % BAKE_NODES
        length = read(ray.length, r)
        edge = dr.select(j < half, length * (B.Float(j)/half), read(mass_cut, r*half + (half-1 - j%half)))
        step = half
        while step:
            peer = read(edge, lane ^ step)
            edge = dr.select((j & step) == 0, dr.minimum(edge, peer), dr.maximum(edge, peer))
            step //= 2
        hi = dr.select(j == BAKE_NODES-1, length, read(edge, lane+1, j < BAKE_NODES-1))
        t, width = .5*(edge+hi), hi-edge
        k, valid = locate(end, t, r, True)
        a = k*count+r
        medium = dr.select(valid, read(layer, a, valid), self.world.n)
        tau = dr.fma(t-read(end, a-count, k > 0), read(self.ext, medium), read(depth, a-count, k > 0))
        weight = width * read(self.sca, medium) * dr.exp(-tau)
        dr.eval(t, weight, medium)
        return t, weight, medium, total_e

    def _phase(self, d, layer):
        mu = dr.clip(dr.dot(d, self.sun), -1., 1.)
        j, f = coordinate(self.phase_axis, mu)
        aerosol = [dr.lerp(read(v, j), read(v, j+1), f) for v in self.phase_values]
        rayleigh = .75*self.delta*(1+mu*mu) + (1-self.delta)
        return sum(read(s, layer)*v for s, v in zip(self.fractions, [rayleigh, *aerosol])) / (4*math.pi)

    def prepare(self, p, h, d):
        ray = self.world.trace(p, h, d)
        count = max(dr.width(p), dr.width(h), dr.width(d))
        t, weight, medium, depth = self._quadrature(ray, count)
        mid, height, view = self._midpoints(p, h, d, t)
        visible, tau = self.world.sunlight(mid, height, self.sun, self.solar_ext)
        single = weight * self._phase(view, medium) * dr.select(visible, dr.exp(-tau), 0.)
        end = dr.fma(d, ray.length, p)
        mu = dr.maximum(dr.dot(self.frame(end.x, end.y)[0], self.sun), 0.)
        lit, tg = self.world.sunlight(end, self.B.Float(0), self.sun, self.solar_ext)
        ground_weight = dr.select(ray.ground, self.guide.opt.albedo * dr.exp(-depth), 0.)
        direct = dr.block_sum(single, BAKE_NODES) + ground_weight*mu*dr.select(lit, dr.exp(-tg), 0.)/math.pi
        samples = Samples(t, weight, direct, ray.length, ground_weight, ray.ground)
        dr.eval(*samples.values())
        return samples

    def _midpoints(self, p, h, d, t):
        r = dr.arange(self.B.UInt, dr.width(t)) // BAKE_NODES
        p, h, d = (read(v, r) if dr.width(v) > 1 else v for v in (p, h, d))
        return dr.fma(d, t, p), self.world.advance_height(p, h, d, t), d

    def moments(self, C, x, y, h, components):
        g = self.guide
        (i, a), (j, b), (k, c) = (coordinate(axis, v) for axis, v in zip(self.axes, (x, y, h)))
        nh, nv = len(g.h_nodes), len(g.v_nodes)
        base = ((i*nv+j)*nh+k)*9
        for n in components:
            def plane(level):
                v = base + 9*level+n
                return dr.lerp(dr.lerp(read(C, v), read(C, v+9*nh), b),
                               dr.lerp(read(C, v+9*nv*nh), read(C, v+9*(nv+1)*nh), b), a)
            yield dr.lerp(plane(0), plane(1), c)

    def integrate(self, p, h, d, samples, C):
        if C is None:
            return samples.direct
        mid, height, view = self._midpoints(p, h, d, samples.t)
        up, ex, ey = self.frame(mid.x, mid.y)
        sh = harmonics(dr.dot(view, ex), dr.dot(view, ey), dr.dot(view, up))
        orders = (0, 4, 5, 6, 7, 8)
        coeff = self.moments(C, mid.x, mid.y, height, orders)
        source = sum(v * (sh[k] if k == 0 else .1*sh[k]) for k, v in zip(orders, coeff))
        end = dr.fma(d, samples.length, p)
        c0, = self.moments(C, end.x, end.y, self.B.Float(0), (0,))
        return (samples.direct + dr.block_sum(samples.weight*dr.maximum(source, 0.), BAKE_NODES)
                + samples.ground_weight * dr.maximum(c0, 0.) * Y00)

    def project(self, L):
        """Project the entire completed L into nine real local SH coefficients."""
        B, g = self.B, self.guide
        lane = dr.arange(B.UInt, g.n_nodes * self.cells)
        cell = lane % self.cells
        el, az = cell // len(g.az_cos), cell % len(g.az_cos)
        sh = harmonics(read(self.cos_el, el)*read(self.cos_az, az), read(self.cos_el, el)*read(self.sin_az, az),
                       read(self.sin_el, el))
        mass = L * read(self.omega, cell)
        C = dr.empty(B.Float, g.n_nodes*9)
        node = dr.arange(B.UInt, g.n_nodes)
        for k, y in enumerate(sh):
            dr.scatter(C, dr.block_sum(mass*y, self.cells), node*9+k)
        dr.eval(C)
        return C


def bake(B, guide, kind='guided-5pass', *, block=64, keep=True):
    """Fill guide.L and guide.C: the directly lit field, then one more scattering order per pass.

    `block` nodes are traced per launch. The ray samples stay on the device between passes, about 2 GB for the default
    axes; keep=False traces them again in every pass instead.
    """
    if block < 1 or kind not in PASSES:
        raise ValueError(f'E_GUIDE_BAKE: expected a positive block and one of {", ".join(PASSES)}')
    engine = Integrator(B, guide)
    cache, C, L = {}, None, None
    for i in range(PASSES[kind]+1):
        if i:
            C = engine.project(L)
        L = dr.empty(B.Float, guide.n_nodes*engine.cells)
        for a in range(0, guide.n_nodes, block):
            size = min(block, guide.n_nodes-a)*engine.cells
            ids = dr.arange(B.UInt, size) + dr.opaque(B.UInt, a*engine.cells)
            p, h, d = engine.rays(ids)
            samples = cache[a] if a in cache else engine.prepare(p, h, d)
            if keep:
                cache[a] = samples
            dr.scatter(L, engine.integrate(p, h, d, samples, C), ids)
            dr.eval(L)
        # Finish the pass before any C that reads neighbouring blocks.
        dr.sync_thread()
        if not dr.all(dr.isfinite(L) & (L >= 0))[0] or (i and not dr.all(dr.isfinite(C))[0]):
            raise ValueError(f'E_GUIDE_FIELD: pass {i} gave an invalid radiance or moment')
    guide.L, guide.C = np.array(L).reshape(guide.L.shape), np.array(C).reshape(guide.C.shape)
    guide.kind = kind
    return guide


def _identity(opt, world, sun, kind):
    """What the baked numbers depend on besides the nodes, as arrays that compare exactly."""
    return dict(format=np.array(FORMAT), kind=np.array(kind), optics=np.array(optics_key(opt, kind)),
                world=np.array(list(world_fields(world).values())), levels=np.asarray(world.z, float),
                sun=np.asarray(sun, float))


def save_table(path, guide):
    """Write a baked table to an .npz file, replacing it in one step."""
    if guide.kind not in PASSES:
        raise ValueError('E_GUIDE_BAKE: bake the table before saving it')
    guide.check_finite()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
    np.savez(tmp, L=guide.L, C=guide.C, u_nodes=guide.u_nodes, v_nodes=guide.v_nodes, h_nodes=guide.h_nodes,
             **_identity(guide.opt, guide.world, guide.sun, guide.kind))
    tmp.replace(path)


def load_table(path, opt, world, sun):
    """Read a table back for the same optics, world and sun; anything else is refused."""
    try:
        with np.load(path, allow_pickle=False) as z:
            stored = {k: z[k] for k in z.files}
        if str(stored['format']) != FORMAT or str(stored['kind']) not in PASSES:
            raise KeyError('format')
        L, C, nodes = stored['L'], stored['C'], [stored[k] for k in ('u_nodes', 'v_nodes', 'h_nodes')]
        kind = str(stored['kind'])
        differ = [k for k, v in _identity(opt, world, sun, kind).items() if not np.array_equal(stored[k], v)]
    except (BadZipFile, EOFError, KeyError, TypeError, AttributeError, ValueError) as error:
        raise ValueError(f'E_GUIDE_FILE: {path} is not a readable table of this version') from error
    if differ:
        raise ValueError(f'E_GUIDE_FILE: {path} was baked with another {", ".join(differ)}')
    guide = PatchGuide(opt, world, sun, *nodes)
    if L.shape != guide.L.shape or C.shape != guide.C.shape:
        raise ValueError(f'E_GUIDE_FILE: {path} has arrays of another size')
    guide.L, guide.C, guide.kind = L, C, kind
    guide.check_finite()
    return guide
