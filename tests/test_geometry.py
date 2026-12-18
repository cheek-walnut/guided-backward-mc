import numpy as np
import pytest
from gmc.geometry import Shells

Z = np.concatenate([[0, 0.1], np.arange(0.5, 80.01, 0.5)])
R = 6371.0


def rays(m, rng):
    r = R + rng.uniform(0.0, 80.0, m)
    p = np.stack([np.zeros(m), np.zeros(m), r], 1)
    mu = rng.uniform(-1, 1, m)
    ph = rng.uniform(0, 2 * np.pi, m)
    s = np.sqrt(1 - mu * mu)
    return p, np.stack([s * np.cos(ph), s * np.sin(ph), mu], 1)


def brute(sh, coef, p, d, s_max, n=200001):
    s = (np.arange(n) + 0.5) / n * s_max
    r = np.linalg.norm(p[None, :] + s[:, None] * d[None, :], axis=1)
    j = np.clip(np.searchsorted(sh.rho, r, side='right') - 1, 0, sh.n - 1)
    return coef[j].sum() * s_max / n


def test_column_matches_brute_force():
    """Shell columns and endpoints must agree with independently stepped rays."""
    sh = Shells(Z, R)
    coef = np.exp(-0.5 * (Z[1:] + Z[:-1]) / 7.0)
    rng = np.random.default_rng(7)
    p, d = rays(40, rng)
    ray = sh.trace(p, d)
    got = ray.column(coef)
    for i in range(len(p)):
        assert abs(got[i] - brute(sh, coef, p[i], d[i], ray.length[i])) < 2e-4 * got[i] + 1e-9
    # the end point is on the ground or on the top shell
    end = np.linalg.norm(p + ray.length[:, None] * d, axis=1)
    assert np.allclose(end, np.where(ray.ground, sh.rho[0], sh.rho[-1]), rtol=0, atol=1e-6)


def test_partial_and_invert_round_trip():
    """Recover positions from their columns across layer crossings and check a partial integral."""
    sh = Shells(Z, R)
    coef = np.exp(-0.5 * (Z[1:] + Z[:-1]) / 7.0)
    rng = np.random.default_rng(7)
    p, d = rays(500, rng)
    ray = sh.trace(p, d)
    cum, c = ray.cumulative(coef)
    u = rng.uniform(0, 1, (len(p), 6))
    t = ray.t0[:, None] + u * ray.length[:, None]
    part, k = ray.partial(cum, c, t)
    assert np.all(part <= cum[:, -1:] * (1 + 1e-12) + 1e-15)
    back, _ = ray.invert(cum, c, part)
    assert np.allclose(back, t, rtol=0, atol=1e-6)
    r = np.sqrt(ray.q2[:, None] + t * t)
    lay = sh.layer[k]
    assert np.all((r >= sh.rho[lay] - 1e-6) & (r <= sh.rho[lay + 1] + 1e-6))
    # brute-force check of a few partial integrals
    for i in range(10):
        assert abs(part[i, 0] - brute(sh, coef, p[i], d[i], t[i, 0] - ray.t0[i])) < 2e-4 * part[i, 0] + 1e-9


def test_ray_leaving_the_ground_starts_on_the_ground():
    """Reflection points are used as they are: no interval inside the Earth, and the column equals the reversed ray's."""
    sh = Shells(Z, R)
    coef = np.exp(-0.5 * (Z[1:] + Z[:-1]) / 7.0)
    rng = np.random.default_rng(7)
    p, d = rays(4000, rng)
    down = sh.trace(p, d)
    g = down.ground
    assert g.sum() > 500
    end = (p + down.length[:, None] * d)[g]  # on the surface up to round-off, on either side of it
    r = np.linalg.norm(end, axis=1)
    assert (r < sh.rho[0]).any() and (r > sh.rho[0]).any() and np.abs(r - sh.rho[0]).max() < 1e-9
    normal = end / r[:, None]
    tangent = np.cross(normal, [0.0, 1.0, 0.0])
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    for c in (1.0, 0.1, 0.01, 1e-3, 1e-6):
        out = c * normal + np.sqrt(1 - c * c) * tangent
        ray = sh.trace(end, out)
        assert not ray.ground.any()
        assert np.all(ray.len[:, sh.n] == 0.0)
        top = end + ray.length[:, None] * out
        assert np.allclose(np.linalg.norm(top, axis=1), sh.rho[-1], rtol=0, atol=1e-6)
        if c >= 1e-3:  # the reversed ray comes back to the ground through the same layers
            back = sh.trace(top * (1 - 1e-13), -out)
            assert back.ground.all()
            assert np.allclose(back.column(coef), ray.column(coef), rtol=1e-8)
            # a lift of 1e-9 of the radius would show here: about 1 ppm of the column at c = 1, more when grazing
            lifted = sh.trace(end * (1 + 1e-9), out).column(coef)
            assert np.all(ray.column(coef) - lifted > 1e-7 * lifted)


def test_guide_cells_at_solar_zenith_and_nadir(opt):
    """A polar direction cell must produce unit directions in that same cell."""
    from gmc.guide import Guide
    guide = Guide(opt)
    sun = np.array([0., 1., 0.])
    points = (opt.radius + 1) * np.stack([sun, -sun])
    elevation, azimuth = np.array([0, 1]), np.array([1, 2])
    directions = guide.sample_in_cell(points, sun, elevation, azimuth, np.random.default_rng(4))
    assert np.allclose(np.linalg.norm(directions, axis=1), 1.)
    np.testing.assert_array_equal(guide.cell_of(points, directions, sun), (elevation, azimuth))


@pytest.fixture(params=['gmc', 'historical'])
def shells_class(request):
    import importlib
    return importlib.import_module(f'{request.param}.geometry').Shells


def test_ray_that_only_grazes_the_lowest_layer_does_not_meet_the_ground(shells_class):
    """A ray whose closest approach lies inside the lowest layer but above the surface passes over the ground."""
    sh = shells_class(Z, R)
    start = np.array([[0., 0., R + 0.05]])
    for closest, hits in ((R + 0.02, False), (R - 0.02, True)):
        cos = closest / (R + 0.05)
        direction = np.array([[cos, 0., -np.sqrt(1 - cos * cos)]])  # heading slightly downward
        ray = sh.trace(start, direction)
        assert bool(ray.ground[0]) == hits
        end = np.linalg.norm(start + ray.length[:, None] * direction, axis=1)
        assert end[0] == pytest.approx(sh.rho[0] if hits else sh.rho[-1], abs=1e-6)


def test_start_a_hair_outside_the_top_shell_gives_an_empty_ray(shells_class):
    sh = shells_class(Z, R)
    start = np.array([[0., 0., sh.rho[-1] * (1 + 1e-12)]])
    ray = sh.trace(start, np.array([[0., 0., 1.]]))
    assert ray.length[0] == 0. and not ray.ground[0]
