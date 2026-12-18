"""Observer, view direction and sun vector for a single line of sight.

Frame: the observer stands on the z axis at height z_obs above the sphere of radius opt.radius; the sun lies in the
x-z plane at solar zenith angle sza; the view is given by elevation and azimuth relative to the sun (degrees).
Figure 1 used z_obs 0.1 km, view elevation 20.25 deg, relative azimuth 0.5 deg.
"""
import numpy as np

from .phase import MERIDIAN_EPS


def line_of_sight(opt, sza, z_obs=0.1, view_el=20.25, view_az=0.5):
    """Returns (sun, x0, d0): unit vector towards the sun, observer position (km), unit view direction."""
    if not opt.z[0] <= z_obs <= opt.z[-1]:
        raise ValueError(f'E_OBSERVER: z_obs={z_obs} km lies outside the atmosphere levels [{opt.z[0]}, {opt.z[-1]}] km')
    if not np.isfinite([sza, view_el, view_az]).all():
        raise ValueError(f'E_VIEW: angles must be finite, got sza={sza}, view_el={view_el}, view_az={view_az}')
    s, e, a = np.deg2rad(sza), np.deg2rad(view_el), np.deg2rad(view_az)
    sun = np.array([np.sin(s), 0.0, np.cos(s)])
    x0 = np.array([0.0, 0.0, opt.radius + z_obs])
    d0 = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    return sun, x0, d0


def meridian_rotation(view_el, view_az):
    """At the zenith/nadir orient the solar-meridian fallback along the requested view azimuth."""
    if abs(np.cos(np.deg2rad(view_el))) <= MERIDIAN_EPS:
        return view_az if view_el > 0 else -view_az
    return 0.
