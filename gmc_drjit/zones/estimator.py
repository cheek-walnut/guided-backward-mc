"""One-wavelength guided vector Monte Carlo on the sphere, with per-path scores."""
import importlib

import numpy as np

from .bookkeeping import parse_loop
from .geometry import Atmosphere
from .guide import Guide
from .loops import chunked, refill, symbolic, wavefront
from .phase import Phase
from .segment import segment_lane
from .settings import checked_config, checked_rays

# This refill width was fastest or within measurement noise on the backends tested.
# Each refill call uses one kernel launch. Size calls to fit device memory.
DEFAULT_LOOP = 'refill:65536'


class Tracer:
    """Upload immutable optics and guide once. Input is a gmc.estimator.Config.

    The lane loops start each flight at the first shell of nonzero length (skip_empty_prefix), find the
    equal-mass cuts one after another (stream_masses), advance the shell cursor of the strata in pairs
    (packet_cursor) and sum solar columns four shells at a time (packet_sun). For levels at least 3 cm apart under a top of 200 km or less the
    scores are byte-identical to the plain loops; pass False to get those. Wavefront ignores these options.
    """
    segment_lane = segment_lane  # the lane loops trace one flight through this method

    def __init__(self, cfg, backend='llvm', *, skip_empty_prefix=True, stream_masses=True,
                 packet_cursor=True, packet_sun=True):
        cfg = self.cfg = checked_config(cfg, backend)
        B = self.B = importlib.import_module('drjit.' + backend)
        self.backend = backend
        self.skip_empty_prefix = skip_empty_prefix
        self.stream_masses = stream_masses
        self.atm = Atmosphere(B, cfg.opt, packet_cursor=packet_cursor, packet_sun=packet_sun)
        self.phase = Phase(B, cfg.opt)
        self.guide = Guide(B, cfg.guide) if cfg.guide is not None else None
        self.sun = B.Array3f(cfg.sun)
        self.h0 = float(np.linalg.norm(cfg.x0) - cfg.opt.radius)
        self.up0 = B.Array3f(cfg.x0 / np.linalg.norm(cfg.x0))
        self.d0 = B.Array3f(cfg.d0)
        self._test_fault = None

    def run(self, count, seed, offset=0, *, loop=DEFAULT_LOOP, validate=False,
            skip_zero_shells=True, metrics=True):
        """Return (scores, stats), with a float32 NumPy array of shape (count, 6) and a statistics dict."""
        return self.run_rays(self.up0, self.h0, self.d0, self.cfg.ref, seed, offset,
                             floor=self.cfg.floor, count=count, loop=loop, validate=validate,
                             skip_zero_shells=skip_zero_shells, metrics=metrics)

    def run_rays(self, up, h, d, ref, seed, offset=0, *, floor=None, count=None,
                 loop=DEFAULT_LOOP, validate=False, skip_zero_shells=True, metrics=True):
        """Trace backend Array3f directions and Float scales, broadcasting width-one inputs.

        Path i uses Philox counter offset+i. With no explicit floor, preserve the
        configuration's floor/ref ratio for each input ray.
        """
        mode, chunk_steps = parse_loop(loop)
        if metrics not in (True, False, 'deferred'):
            raise ValueError(f'E_METRICS: expected True, False, or "deferred", got {metrics!r}')
        B = self.B
        up, h, d, ref = B.Array3f(up), B.Float(h), B.Array3f(d), B.Float(ref)
        floor = ref * (self.cfg.floor / self.cfg.ref) if floor is None else B.Float(floor)
        count, offset = checked_rays(self.cfg, up, h, d, ref, floor, count, seed, offset)
        if mode == 'symbolic':
            return symbolic(self, up, h, d, ref, floor, count, seed, offset,
                            validate=validate, skip_zero_shells=skip_zero_shells, metrics=metrics)
        if mode == 'chunked':
            return chunked(self, up, h, d, ref, floor, count, seed, offset, chunk_steps,
                           validate=validate, skip_zero_shells=skip_zero_shells, metrics=metrics)
        if mode == 'refill':
            return refill(self, up, h, d, ref, floor, count, seed, offset, chunk_steps,
                          validate=validate, skip_zero_shells=skip_zero_shells, metrics=metrics)
        return wavefront(self, up, h, d, ref, floor, count, seed, offset)
