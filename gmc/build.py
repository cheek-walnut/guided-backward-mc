"""Build and cache scalar guide fields for the spherical transport calculation."""
import hashlib
import os
import time
import warnings
from pathlib import Path

import numpy as np

from . import guide as guide_mod
from .guide import Guide

PASSES = {'guided-1pass': 1, 'guided-3pass': 3, 'guided-5pass': 5, 'guided-10pass': 10}
# These exact tokens are part of the archived guide fingerprints.
_HASH_TOKENS = {'guided-1pass': 'first', 'guided-3pass': 'p3', 'guided-5pass': 'self', 'guided-10pass': 'p10'}
_KIND_ALIASES = {token: kind for kind, token in _HASH_TOKENS.items()}
BAKE_NODES = 32
VERSION = 1  # bump when the bake or projection changes what a cached file means


def cache_dir():
    root = os.environ.get('GUIDED_MC_CACHE')
    if not root and (root := os.environ.get('SPHERICAL_MC_CACHE')):
        warnings.warn('SPHERICAL_MC_CACHE is now GUIDED_MC_CACHE; the old name stops working in 0.7', FutureWarning, stacklevel=2)
    root = root or Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'guided-backward-mc'
    return Path(root) / 'guides'


def key(opt, kind, nodes=BAKE_NODES):
    kind = _KIND_ALIASES.get(kind, kind)
    if kind not in PASSES:
        raise ValueError(f'E_GUIDE_KIND: {kind!r}, expected one of {sorted(PASSES)}')
    h = hashlib.sha256()
    for name in ('z', 'ext', 'sca', 'mu', 'p11', 'cdf'):
        a = np.ascontiguousarray(getattr(opt, name), dtype='f8')
        h.update(name.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    for name in ('albedo', 'depol', 'radius', 'wavelength_nm'):
        h.update(f'{name}={float(getattr(opt, name))!r}'.encode())
    for name in ('EL_EDGES', 'H_NODES', 'CHI_NODES'):
        h.update(np.ascontiguousarray(getattr(guide_mod, name), dtype='f8').tobytes())
    if opt.z[0] < 0:  # fields baked when the shadow started at height zero must not be reused
        h.update(b'shadow from the lowest level')
    h.update(f'N_AZ={guide_mod.N_AZ} kind={_HASH_TOKENS[kind]} passes={PASSES[kind]} nodes={nodes} v={VERSION}'.encode())
    return h.hexdigest()


def build(opt, kind, log=None, cache=True, nodes=BAKE_NODES):
    """Return a baked Guide of the given kind, from the cache when possible. Writes are atomic (tmp + rename)."""
    kind = _KIND_ALIASES.get(kind, kind)
    path = cache_dir() / f'{key(opt, kind, nodes)}.npz'
    guide = Guide(opt, frame='local')
    if cache and path.is_file():
        load_field(guide, path)
        return guide
    t = time.time()
    guide.bake(nodes=nodes, log=log)
    for i in range(1, PASSES[kind] + 1):
        guide.C = guide.project()
        guide.bake(nodes=nodes, log=log)
        if cache:
            for other, n in PASSES.items():
                if n == i:
                    _save(cache_dir() / f'{key(opt, other, nodes)}.npz', guide, time.time() - t, other, opt)
    return guide


def load_field(guide, path):
    """Load a matching grid, with finite moments and nonnegative directional masses."""
    with np.load(path) as field:
        radiance, moments = field['L'], field['C']
    if radiance.shape != guide.L.shape or moments.shape != guide.C.shape:
        raise ValueError(f'E_GUIDE_GRID: field dimensions do not match the active grid in {path}')
    if not (np.isfinite(radiance).all() and np.isfinite(moments).all() and np.all(radiance >= 0)):
        raise ValueError(f'E_GUIDE_FIELD: invalid radiance or moments in {path}')
    peak_phase = max(1.5, float(np.max(guide.opt.p11)))  # Rayleigh peak and both aerosol tables
    if np.max(radiance) > np.finfo(float).max / (4 * np.pi) / peak_phase:
        raise ValueError(f'E_GUIDE_FIELD: direction masses could overflow in {path}')
    guide.L, guide.C = radiance, moments


def _save(path, guide, seconds, kind, opt):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
    np.savez(tmp, L=guide.L, C=guide.C, seconds=seconds, kind=kind, wavelength_nm=opt.wavelength_nm)
    tmp.replace(path)
