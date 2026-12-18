import dataclasses

import numpy as np
from gmc import phase


def test_double_rayleigh_right_angles(opt):
    """Two right-angle scatterings distinguish orthogonal and aligned polarisation planes."""
    o = dataclasses.replace(opt, depol=0.0)
    f = np.array([[1.0, 0.0, 0.0]])
    x, y, z = np.eye(3)
    a = np.array([[1.0, 0.0, 0.0]])
    for u3, want in ((z, 0.0), (-x, 0.75 * 1.5)):
        b = phase.row_times_mueller(a, o, f, y[None], u3[None])
        c = phase.row_times_mueller(b, o, f, x[None], y[None])
        assert abs(c[0, 0] - want) < 1e-12


def test_intensity_does_not_depend_on_the_coordinate_axes(opt):
    """A rigid rotation must preserve intensity along a polarised scattering chain."""
    rng = np.random.default_rng(3)
    m = 200
    u = rng.normal(size=(5, m, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    f = rng.dirichlet([1, 1, 1], m)

    def chain(u):
        a = np.zeros((m, 3))
        a[:, 0] = 1
        for k in range(4, 0, -1):
            a = phase.row_times_mueller(a, opt, f, u[k - 1], u[k])
        return a[:, 0]

    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    assert np.allclose(chain(u), chain(u @ q.T), rtol=1e-10)
    # polarisation matters: the scalar product of phase functions differs
    scalar = np.prod([phase.p11(opt, f, np.einsum('ij,ij->i', u[k - 1], u[k])) for k in range(1, 5)], axis=0)
    assert np.abs(chain(u) / scalar - 1).max() > 0.01


def test_sampler_matches_its_density(opt):
    """Rayleigh and aerosol samples must follow their reported density in scattering cosine."""
    rng = np.random.default_rng(5)
    n = 400000
    for f in ([1.0, 0, 0], [0.2, 0.7, 0.1], [0, 0, 1.0]):
        frac = np.tile(np.array(f, float), (n, 1))
        mu = phase.sample_mu(opt, frac, rng)
        edges = np.linspace(-1, 1, 41)
        got, _ = np.histogram(mu, edges)
        fine = np.linspace(-1, 1, 400001)
        dens = phase.sampling_pdf(opt, np.array(f, float), fine) * 2 * np.pi
        cum = np.concatenate([[0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(fine))])
        want = np.diff(np.interp(edges, fine, cum)) * n
        assert abs(cum[-1] - 1) < 1e-4
        assert ((got - want) ** 2 / want).sum() < 80  # 40 bins
    # the physical phase function over the sampling density is close to 1 (table interpolation only)
    mu = np.linspace(-0.999, 0.999, 1001)
    f = np.array([0.0, 1.0, 0.0])
    assert np.abs(phase.p11(opt, f, mu) / (phase.sampling_pdf(opt, f, mu) * 4 * np.pi) - 1).max() < 0.02


def test_rayleigh_sampler_follows_its_density_at_high_statistics(opt):
    """A mismatch of a few per cent between the sampler and its reported density biases multiple scattering, so the
    pure-Rayleigh draws are compared with the density at a sample size that resolves one per cent of the mixture."""
    rng = np.random.default_rng(11)
    n, bins, chunk = 3_000_000, 20, 500_000
    edges = np.linspace(-1, 1, bins + 1)
    got = sum(np.histogram(phase.sample_mu(opt, np.tile([1., 0., 0.], (chunk, 1)), rng), edges)[0]
              for _ in range(n // chunk))
    fine = np.linspace(-1, 1, 200001)
    dens = phase.sampling_pdf(opt, np.array([1., 0., 0.]), fine) * 2 * np.pi
    cum = np.concatenate([[0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(fine))])
    want = np.diff(np.interp(edges, fine, cum)) * n
    assert ((got - want) ** 2 / want).sum() < 45  # 19 degrees of freedom: the 0.1 % level is about 43
