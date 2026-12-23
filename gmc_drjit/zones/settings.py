"""Checks that stop the zones tracer before it ignores a setting or returns a wrong number."""
import copy
import math
import operator

import drjit as dr
import numpy as np

from gmc.geometry import Shells
from gmc.guide import Guide as SphericalGuide
from gmc.optics import validate_coefficients

FLOAT32_TINY = float(np.finfo(np.float32).tiny)  # smallest normal float32
UNIT_TOLERANCE = 1e-5  # of a squared length; float32 rounding of a unit vector stays below 1e-6


def checked_config(cfg, backend):
    """Return a private copy of the Config, or raise if zones cannot honour it on this backend."""
    # Keep a deep copy (optics and guide included): the checks below and the uploaded tables describe these
    # settings, so later changes to the caller's objects must not reach run().
    cfg = copy.deepcopy(cfg)
    validate_coefficients(cfg.opt)  # the arrays may have changed since Optics checked them
    if (cfg.mode != 'segment' or cfg.nodes < 2 or cfg.nodes % 2 or
            cfg.shells is not None and type(cfg.shells) is not Shells):
        raise ValueError('E_DRJIT_CONFIG: spherical segment scoring with even strata required')
    if cfg.geometry is not None or cfg.alpha_g is not None:
        raise ValueError('E_ZONES_UNSUPPORTED: zones traces the sphere without guided ground reflections; '
                         'use gmc_drjit.ridge for a Ridge world')
    # The tracer builds its shells from opt.z and opt.radius; other boundaries would be ignored.
    if cfg.shells is not None and not (cfg.shells.radius == float(cfg.opt.radius) and np.array_equal(
            cfg.shells.rho, cfg.opt.radius + np.asarray(cfg.opt.z, float))):
        raise ValueError('E_DRJIT_CONFIG: shells must match the optical levels opt.z and opt.radius')
    # The tracer scores unpolarised intensity with scalar aerosol phase functions.
    unsupported = [text for text, on in (
        (f'components={cfg.components!r}', cfg.components != 3),
        ('stokes', bool(cfg.stokes)),
        ('aerosol_direct', bool(cfg.aerosol_direct)),
        ('aer_matrix', getattr(cfg.opt, 'aer_matrix', None) is not None)) if on]
    if unsupported:
        raise ValueError('E_ZONES_UNSUPPORTED: not implemented in the zones tracer: ' + ', '.join(unsupported))
    if cfg.guide is not None and (not isinstance(cfg.guide, SphericalGuide) or cfg.guide.frame != 'local'):
        raise ValueError('E_DRJIT_GUIDE: expected local spherical guide')
    # The kernels use float32: the probabilities must stay positive and the scales finite after rounding.
    with np.errstate(over='ignore', under='ignore'):
        single = [np.float32(v) for v in (cfg.alpha_s, cfg.alpha_d, cfg.r_min, cfg.ref, cfg.floor)]
    if not (0 < cfg.alpha_s <= 1 and 0 < cfg.alpha_d <= 1 and 0 < cfg.r_min <= 1 and
            math.isfinite(cfg.ref) and cfg.ref > 0 and math.isfinite(cfg.floor) and
            all(v > 0 for v in single[:3]) and single[3] >= FLOAT32_TINY and all(np.isfinite(v) for v in single)):
        raise ValueError('E_DRJIT_PROBABILITY: expected mixture and survival probabilities, a reference scale '
                         'and a floor that stay positive (floor: finite) in float32')
    backends = {'llvm': dr.JitBackend.LLVM, 'cuda': dr.JitBackend.CUDA, 'metal': dr.JitBackend.Metal}
    jit = backends.get(backend) if isinstance(backend, str) else None
    if jit is None or not dr.has_backend(jit):
        raise ValueError(f"E_DRJIT_BACKEND: expected an available backend 'llvm', 'cuda' or 'metal', got {backend!r}")
    return cfg


def checked_rays(cfg, up, h, d, ref, floor, count, seed, offset):
    """Check the arrays and counters of one run. Returns the path count and offset as Python integers."""
    # The roulette divides by ref: keep it a normal float32 number so that 1/ref stays finite.
    if not dr.all(dr.isfinite(ref) & (ref >= FLOAT32_TINY)):
        raise ValueError('E_REF: expected a finite per-path reference of at least the smallest normal float32')
    if not dr.all((h >= cfg.opt.z[0]) & (h < cfg.opt.z[-1])):
        raise ValueError('E_OBSERVER: expected altitude inside the optical atmosphere')
    # The shell roots and phase angles assume unit vectors; another length gives a finite but wrong radiance.
    for name, vector in (('up', up), ('d', d)):
        if dr.width(vector) and not dr.all(dr.abs(dr.squared_norm(vector) - 1) < UNIT_TOLERANCE):
            raise ValueError(f'E_DIRECTION: expected unit vectors in {name}')
    if not dr.all(dr.isfinite(floor)):
        raise ValueError('E_FLOOR: expected a finite per-path roulette floor')
    widths = [dr.width(a) for a in (up, h, d, ref, floor)]
    # NumPy integers would wrap in the range checks below; operator.index also refuses fractional counts.
    count, offset = operator.index(max(widths) if count is None else count), operator.index(offset)
    if count < 0 or count >= (1 << 31):
        raise ValueError(f'E_COUNT: expected 0 <= count < 2^31, got {count}')
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < (1 << 64):
        raise ValueError(f'E_SEED: expected an integer seed in [0, 2^64), got {seed!r}')
    # Path ids are UInt32 Philox counters. Past 2^32 they wrap and reuse the first paths' random streams
    # (the standard error is then too small; the mean stays unbiased). Continue with a new seed instead.
    if offset < 0 or offset + count > (1 << 32):
        raise ValueError(f'E_ZONES_COUNT: path ids offset..offset+count-1 must fit UInt32 '
                         f'(0 <= offset, offset+count <= 2^32), got offset={offset}, count={count}; use a new seed')
    if any(w not in (1, count) for w in widths):
        raise ValueError('E_RAY_SHAPE: inconsistent path counts')
    return count, offset
