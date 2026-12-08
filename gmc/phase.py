"""Scattering matrices and direction sampling for the Rayleigh and aerosol mixture.

Phase functions have sphere mean one. Six-element aerosol matrices couple linear and circular polarisation
when a fourth Stokes component is retained. Scalar aerosol tables contribute only to intensity.

A Stokes vector of light travelling along u refers to the frame r(u) = normalise(z x u), l(u) = u x r(u); Q = I_l - I_r.
Any fixed rule u -> r(u) gives the same intensity, as long as the same rule is used at both ends of every flight.
"""
import numpy as np

FOUR_PI = 4.0 * np.pi
MERIDIAN_EPS = 8 * np.finfo(float).eps  # indistinguishable from a radial view


def _unit(v, fallback):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-12, v / np.where(n > 1e-12, n, 1.0), fallback)


def frame(u):
    r = _unit(np.cross(np.array([0.0, 0.0, 1.0]), u), np.array([1.0, 0.0, 0.0]))
    return np.cross(u, r), r


def rayleigh_delta(depol):
    return (1.0 - depol) / (1.0 + depol / 2.0)


def rayleigh_p11(mu, depol):
    d = rayleigh_delta(depol)
    return d * 0.75 * (1.0 + mu * mu) + (1.0 - d)


def aerosol_tables(theta_deg, p11, sub=16):
    """Tabulate the inverse-CDF sampler for P11 linear in scattering angle. Return the pre-normalisation mean too."""
    theta = np.deg2rad(theta_deg)
    p11 = np.asarray(p11, dtype=float)
    if (theta.ndim != 1 or theta.size < 2 or p11.shape != theta.shape or
            theta[0] != 0. or theta[-1] != np.pi or not np.all(np.diff(theta) > 0)):
        raise ValueError('expected increasing angles from 0 to 180 degrees and one P11 per angle')
    if not np.isfinite(p11).all() or np.any(p11 < 0):
        raise ValueError('expected finite, nonnegative P11')
    if not isinstance(sub, (int, np.integer)) or sub < 1:
        raise ValueError('sub must be a positive integer')
    grid = np.r_[np.linspace(theta[:-1], theta[1:], sub, endpoint=False, axis=1).ravel(), theta[-1]]
    p = np.interp(grid, theta, p11)
    h = np.diff(grid) / 2
    mid = grid[:-1] + h
    # Integrate the constant and linear terms about the midpoint. For small h,
    # sin(h)/h - cos(h) loses precision; its leading term is h²/3.
    moment = np.where(h < 1e-2, h**2 * (1/3 - h**2 / 30 + h**4 / 840),
                      np.sinc(h / np.pi) - np.cos(h))
    mass = (p[:-1] + p[1:]) * np.sin(mid) * np.sin(h) + np.diff(p) * np.cos(mid) * moment
    mu = np.cos(grid)[::-1].copy()
    mu[0], mu[-1] = -1., 1.
    cdf = np.r_[0., np.cumsum(mass[::-1])]
    mean = cdf[-1] / 2
    if not np.isfinite(mean) or mean <= 0:
        raise ValueError('P11 sphere mean must be finite and positive')
    cdf /= cdf[-1]
    positive = (p[:-1] > 0) | (p[1:] > 0)
    if np.any(np.diff(mu) <= 0) or np.any(np.diff(cdf)[positive[::-1]] <= 0):
        raise ValueError('sampling grid cannot resolve a mu interval or its positive mass')
    return mu, p[::-1] / mean, cdf, float(mean)


def aerosol_p11(opt, k, mu):
    if getattr(opt, 'aer_matrix', None) is not None:
        theta = np.arccos(np.clip(mu, -1., 1.))
        return np.interp(theta, opt.aer_theta, opt.aer_matrix[k, 0])
    return np.interp(mu, opt.mu, opt.p11[k])


def aerosol_density(opt, k, mu):
    """Density per unit mu of the table sampler below (piecewise constant, integrates to 1)."""
    i = np.clip(np.searchsorted(opt.mu, mu, side='right') - 1, 0, len(opt.mu) - 2)
    return (opt.cdf[k][i + 1] - opt.cdf[k][i]) / (opt.mu[i + 1] - opt.mu[i])


def p11(opt, frac, mu):
    """Mixture phase function at cos(scattering angle) mu; frac (..., 3) are the scattering fractions."""
    return (frac[..., 0] * rayleigh_p11(mu, opt.depol) + frac[..., 1] * aerosol_p11(opt, 0, mu)
            + frac[..., 2] * aerosol_p11(opt, 1, mu))


def sampling_pdf(opt, frac, mu):
    """Density per steradian of sample() at cos(scattering angle) mu."""
    return (frac[..., 0] * rayleigh_p11(mu, opt.depol) / FOUR_PI
            + (frac[..., 1] * aerosol_density(opt, 0, mu) + frac[..., 2] * aerosol_density(opt, 1, mu)) / (2.0 * np.pi))


def sample_mu(opt, frac, rng):
    m = len(frac)
    pick = rng.random(m) * frac.sum(-1)
    u = rng.random(m)
    # Rayleigh with depolarisation = isotropic with probability 1 - delta, else 0.75 (1 + mu^2)
    z = 2.0 * (2.0 * u - 1.0)
    a = np.cbrt(z + np.sqrt(z * z + 1.0))
    mu = np.where(rng.random(m) < rayleigh_delta(opt.depol), a - 1.0 / a, 2.0 * u - 1.0)
    for k, sel in enumerate(((pick >= frac[:, 0]) & (pick < frac[:, 0] + frac[:, 1]), pick >= frac[:, 0] + frac[:, 1])):
        if sel.any():
            mu[sel] = np.interp(u[sel], opt.cdf[k], opt.mu)
    return np.clip(mu, -1.0, 1.0)


def rotate_about(axis, mu, phi):
    """Unit vectors at angle acos(mu) from axis (m,3), azimuth phi."""
    e1 = _unit(np.cross(axis, np.array([0.0, 0.0, 1.0])), np.array([1.0, 0.0, 0.0]))
    e2 = np.cross(axis, e1)
    s = np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
    return mu[:, None] * axis + s[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)


def sample(opt, frac, axis, rng):
    """Directions around axis drawn from the mixture; returns them and their density per steradian."""
    mu = sample_mu(opt, frac, rng)
    d = rotate_about(axis, mu, rng.random(len(mu)) * 2.0 * np.pi)
    return d, sampling_pdf(opt, frac, mu)


def _rotation(l_from, r_from, l_to):
    c = np.einsum('...j,...j->...', l_to, l_from)
    s = np.einsum('...j,...j->...', l_to, r_from)
    return c * c - s * s, 2.0 * s * c


def observer_rows(x, look, sun, rotation_deg=0.0, components=3):
    """I,Q,U (optionally V) analysers in the transport frame for light travelling towards the observer.

    The positive Q axis lies in the local meridian. For a radial view use the solar
    meridian, then +x (or +y if parallel). Positive rotation goes from l towards r.
    """
    if not isinstance(components, (int, np.integer)) or components not in (3, 4):
        raise ValueError('E_COMPONENTS: expected 3 or 4')
    if not np.isfinite(rotation_deg):
        raise ValueError('E_ROTATION: reference rotation must be finite')
    u = -np.asarray(look, dtype=float)
    up = x / np.linalg.norm(x)
    for pole in (up, sun, np.array([1., 0., 0.]), np.array([0., 1., 0.])):
        r = np.cross(pole, u)
        length = np.linalg.norm(r)
        if length > MERIDIAN_EPS:
            break
    r /= length
    psi = np.deg2rad(rotation_deg)
    l = np.cos(psi) * np.cross(u, r) + np.sin(psi) * r
    c, s = _rotation(*frame(u), l)
    rows = np.eye(components)
    rows[1:3, 1:3] = [[c, s], [-s, c]]
    return rows


def row_times_mueller(a, opt, frac, u_in, u_out):
    """An IQU or IQUV row times the mixture matrix for light scattered from u_in into u_out (mean-1 normalisation).

    a refers to the frame of u_out; the result refers to the frame of u_in.
    """
    if a.shape[-1] not in (3, 4):
        raise ValueError('E_COMPONENTS: expected a three- or four-component adjoint row')
    mu = np.clip(np.einsum('...j,...j->...', u_in, u_out), -1.0, 1.0)
    n = np.cross(u_in, u_out)
    nn = np.linalg.norm(n, axis=-1, keepdims=True)
    # forward and backward scattering: any plane through the common line will do
    alt = np.cross(u_in, np.where(abs(u_in[..., 2:3]) < 0.9, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])))
    n = np.where(nn > 1e-10, n, alt)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    l_in, r_in = frame(u_in)
    l_out, _ = frame(u_out)
    c1, s1 = _rotation(l_in, r_in, np.cross(u_in, n))  # frame of u_in -> scattering plane
    c2, s2 = _rotation(np.cross(u_out, n), n, l_out)  # scattering plane -> frame of u_out
    d = rayleigh_delta(opt.depol)
    fr = frac[..., 0]
    f11 = fr * (d * 0.75 * (1.0 + mu * mu) + (1.0 - d))
    f12 = fr * d * 0.75 * (mu * mu - 1.0)
    f22 = fr * d * 0.75 * (1.0 + mu * mu)
    f33 = fr * d * 1.5 * mu
    circular = a.shape[-1] == 4
    if circular:
        f34 = 0.
        f44 = fr * ((1. - 2. * opt.depol) / (1. + opt.depol / 2.)) * 1.5 * mu
    if getattr(opt, 'aer_matrix', None) is None:
        aer = frac[..., 1] * aerosol_p11(opt, 0, mu) + frac[..., 2] * aerosol_p11(opt, 1, mu)
        f11 = f11 + aer
    else:
        theta = np.arccos(mu)
        for k, table in enumerate(opt.aer_matrix):
            share = frac[..., k + 1]
            if not np.any(share):
                continue
            f11 = f11 + share * np.interp(theta, opt.aer_theta, table[0])
            f12 = f12 + share * np.interp(theta, opt.aer_theta, table[1])
            f22 = f22 + share * np.interp(theta, opt.aer_theta, table[2])
            f33 = f33 + share * np.interp(theta, opt.aer_theta, table[3])
            if circular:
                f34 = f34 + share * np.interp(theta, opt.aer_theta, table[4])
                f44 = f44 + share * np.interp(theta, opt.aer_theta, table[5])
    # b = a . L(sc -> out)
    b0 = a[..., 0]
    b1 = a[..., 1] * c2 - a[..., 2] * s2
    b2 = a[..., 1] * s2 + a[..., 2] * c2
    # e = b . F
    e0 = b0 * f11 + b1 * f12
    e1 = b0 * f12 + b1 * f22
    e2 = b2 * f33
    if circular:
        e2 = e2 - a[..., 3] * f34
        e3 = b2 * f34 + a[..., 3] * f44
    # result = e . L(in -> sc)
    result = [e0, e1 * c1 - e2 * s1, e1 * s1 + e2 * c1]
    if circular:
        result.append(e3)
    return np.stack(result, -1)
