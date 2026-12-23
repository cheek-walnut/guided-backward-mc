"""Guide tables of the Saddle and Ridge worlds: axes, lookups and the probabilities made from them."""
import numpy as np
import pytest

from gmc import estimator
from gmc.guide import H_NODES, N_AZ
from gmc.guide_patch import PatchGuide, shadow_axes, surface_points
from gmc.scene import patch_line_of_sight
from gmc.surface import Ridge, Saddle
from test_estimator import stats

A2 = 12742.  # a^2 = b^2 of the default patch, km
PATCH = 1200.
SIN_TERMS = [1, 4, 5]  # moments odd in the local y: l = 1 m = -1, l = 2 m = -2 and -1


def table(opt, world, sun, grid, h_nodes=None):
    """A table on evenly spaced surface nodes."""
    return PatchGuide(opt, world, sun, *(np.linspace(-world.L, world.L, n) for n in grid), h_nodes)


def node_points(g):
    u, v, h = (a.ravel() for a in np.meshgrid(g.u_nodes, g.v_nodes, g.h_nodes, indexing='ij'))
    x = surface_points(g.world, u, v)
    x[:, 2] += np.minimum(h, g.world.z[-1] - 1e-6) + 1e-7
    return x


def angle_harmonics(mu, phi):
    """The same nine functions from the textbook angle form (polar angle from up, azimuth from ex towards ey)."""
    st, c = np.sqrt(1 - mu * mu), 1 / np.sqrt(4 * np.pi)
    return np.stack([np.full_like(mu, c), np.sqrt(3) * c * st * np.sin(phi), np.sqrt(3) * c * mu, np.sqrt(3) * c * st * np.cos(phi),
                     np.sqrt(15) / 2 * c * st * st * np.sin(2 * phi), np.sqrt(15) * c * st * mu * np.sin(phi),
                     np.sqrt(5) / 2 * c * (3 * mu * mu - 1), np.sqrt(15) * c * st * mu * np.cos(phi),
                     np.sqrt(15) / 2 * c * st * st * np.cos(2 * phi)], -1)


def local(g, x, d):
    up, ex, ey = g._frame(x, g.sun)
    return np.einsum('...j,...j->...', d, up), np.arctan2(np.einsum('...j,...j->...', d, ey), np.einsum('...j,...j->...', d, ex))


def flat(g, iu, iv, ih):
    return (iu * g.shape[1] + iv) * len(g.h_nodes) + ih


def random_table(opt, sun, seed, grid=(4, 3), holes=False, spread=2.0):
    """A positive field unrelated to the physics. holes: dark nodes and cells, moments of every l with either sign."""
    rng = np.random.default_rng(seed)
    g = table(opt, Saddle(opt.z), sun, grid)
    g.L = np.exp(rng.normal(0, spread, g.L.shape)) * 1e-5
    g.C[..., 0] = np.exp(rng.normal(0, spread, g.C.shape[:3])) * 1e-5
    if holes:
        g.L[rng.random(g.L.shape) < 0.3] = 0
        g.L[rng.random(g.n_nodes) < 0.3] = 0
        g.C[..., 1:] = rng.normal(0, 1.0, g.C[..., 1:].shape) * 2 * g.C[..., :1]
        g.C[rng.random(g.C.shape[:3]) < 0.2] = 0
    return g


def test_signature_table_lookups(opt):
    """A table that holds its own node and cell numbers: the lookups must find them, at nodes, between
    nodes, on corners, off the patch and above the top."""
    sun = patch_line_of_sight(100, 30)[0]
    g = table(opt, Saddle(opt.z), sun, (4, 3))
    nh = len(H_NODES)
    assert g.L.shape == (4 * 3 * nh, 1, g.ne, 2 * N_AZ) and g.C.shape == (4, 3, nh, 9)
    assert np.array_equal(g.half, np.arange(2 * N_AZ))
    cell = np.arange(g.ne * 2 * N_AZ).reshape(g.ne, 2 * N_AZ)
    g.L = np.arange(g.n_nodes)[:, None, None, None] * 1000.0 + cell[None, None]
    idx = np.arange(g.n_nodes)
    ih, ic = g._node(node_points(g), sun)
    assert np.array_equal(ih, idx) and ih.shape == ic.shape and not ic.any()
    rng = np.random.default_rng(4)
    m = 4000
    xy = rng.uniform(-1500, 1500, (m, 2))  # a third of them off the patch
    h = rng.uniform(-0.5, 95, m)
    xy[:8] = [(1200, 1200), (-1200, 1200), (1200, -1200), (-1200, -1200), (5000, 30), (40, -5000), (-1e4, 1e4), (399, 601)]
    h[:8] = [0, 80, 200, 79.9, 2.6, 2.4, 1e3, 77.4]
    x = np.column_stack([xy, (xy[:, 0] ** 2 - xy[:, 1] ** 2) / A2 + h])
    iu = np.abs(np.clip(xy[:, :1], -PATCH, PATCH) - np.linspace(-PATCH, PATCH, 4)).argmin(1)
    iv = np.abs(np.clip(xy[:, 1:], -PATCH, PATCH) - np.linspace(-PATCH, PATCH, 3)).argmin(1)
    want = (iu * 3 + iv) * nh + np.abs(h[:, None] - H_NODES).argmin(1)
    ih, ic = g._node(x, sun)
    assert np.array_equal(ih, want) and not ic.any()
    assert ih[0] == flat(g, 3, 2, 0) and ih[2] == flat(g, 3, 0, nh - 1) and ih[6] == flat(g, 0, 2, nh - 1) and ih[7] == flat(g, 2, 2, nh - 2)
    # every cell centre of a few points reads its own cell, and a direction drawn inside a cell reads that cell
    pts = x[[0, 5, 7, 100, 101]]
    dirs, rad = g.cells(pts, sun)
    assert np.array_equal(rad, want[[0, 5, 7, 100, 101], None, None] * 1000.0 + cell[None])
    for j in range(len(pts)):
        got = g.radiance(np.broadcast_to(pts[j], (cell.size, 3)), dirs[j].reshape(-1, 3), sun)
        assert np.array_equal(got, rad[j].ravel())
    ie, ia = rng.integers(0, g.ne, m), rng.integers(0, 2 * N_AZ, m)
    d = g.sample_in_cell(x, sun, ie, ia, rng)
    assert np.array_equal(g.radiance(x, d, sun), want * 1000.0 + cell[ie, ia])
    # 2-D batches as the estimator sends them
    ih2, ic2 = g._node(x.reshape(40, 100, 3), sun)
    assert np.array_equal(ih2.ravel(), want) and ic2.shape == (40, 100)


def test_lookups_refuse_another_sun_or_patch(opt):
    sun = patch_line_of_sight(102, 0)[0]
    geom = Saddle(opt.z)
    g = random_table(opt, sun, 2)
    x = np.array([[10., 20., 5.]])
    g._node(x, sun.copy())
    g.source(x, sun[None], sun + 5e-13)
    other = patch_line_of_sight(102, 1e-9)[0]
    for call in (lambda: g._node(x, other), lambda: g.source(x, sun[None], other), lambda: g.cells(x, other),
                 lambda: g.radiance(x, sun[None], other)):
        with pytest.raises(ValueError, match='E_GUIDE_SUN'):
            call()
    g.check_world(Saddle(opt.z))
    for world in (Saddle(opt.z, L=1000.), Ridge(opt.z), Saddle(opt.z * 2)):
        with pytest.raises(ValueError, match='E_GUIDE_GEOMETRY'):
            g.check_world(world)
    with pytest.raises(ValueError, match='E_GUIDE_SZA'):
        PatchGuide(opt, geom, patch_line_of_sight(80, 0)[0])
    with pytest.raises(ValueError, match='E_GUIDE_GRID'):
        table(opt, geom, sun, (1, 5))


def test_source_is_trilinear_in_u_v_h(opt):
    """Moments that are linear in (u, v, h) come back exactly between the nodes, and the source is their sum over the
    nine functions (written here in the angle form) with the Rayleigh factors 1, 0, 0.1 per l."""
    sun = patch_line_of_sight(105, 90)[0]
    g = table(opt, Saddle(opt.z), sun, (4, 3))
    rng = np.random.default_rng(8)
    coef = rng.normal(0, 1, (4, 9)) * [[1], [1e-3], [1e-3], [1e-2]]
    coef[0, 0] = 30  # keeps the source positive
    line = lambda u, v, h: coef[0] + u[..., None] * coef[1] + v[..., None] * coef[2] + h[..., None] * coef[3]  # noqa: E731
    uu, vv, hh = np.meshgrid(g.u_nodes, g.v_nodes, g.h_nodes, indexing='ij')
    g.C = line(uu, vv, hh)
    m = 3000
    u, v, h = rng.uniform(-PATCH, PATCH, m), rng.uniform(-PATCH, PATCH, m), rng.uniform(0, 80, m)
    x = np.column_stack([u, v, (u * u - v * v) / A2 + h])
    want = line(u, v, h)
    np.testing.assert_allclose(g.moments(x), want, rtol=1e-11, atol=1e-11)
    d = rng.normal(size=(m, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    src, mean = g.source(x, d, sun)
    mu, phi = local(g, x, d)
    fh = np.array([1, 0, 0, 0, 0.1, 0.1, 0.1, 0.1, 0.1])
    np.testing.assert_allclose(src, (want * angle_harmonics(mu, phi) * fh).sum(1), rtol=1e-10)
    np.testing.assert_allclose(mean, want[:, 0] / np.sqrt(4 * np.pi), rtol=1e-12)
    assert src.min() > 0
    # beyond the patch and the height range the edge value is used
    out = np.array([[2000., -3000., 500.], [-1300., 0., 1300. ** 2 / A2 - 4.]])
    np.testing.assert_allclose(g.moments(out), line(np.array([1200., -1200.]), np.array([-1200., 0.]), np.array([80., 0.])), rtol=1e-11)
    # negative sources are cut to zero, as in Guide.source
    g.C = -g.C
    src, mean = g.source(x, d, sun)
    assert not src.any() and not mean.any()


def test_direction_density(opt):
    sun, _, d = patch_line_of_sight(100, 90)
    geom = Saddle(opt.z)
    x = np.array([600., -400., (600 ** 2 - 400 ** 2) / A2 + 30])
    cfg = estimator.Config(opt, sun, x, d, guide=random_table(opt, sun, 1), geometry=geom)
    rng = np.random.default_rng(3)
    shape = (1000, 3)
    samples = []
    for _ in range(32):
        _, q = estimator.direction(cfg, np.broadcast_to(x, shape), np.broadcast_to(d, shape),
                                   np.broadcast_to([0.7, 0.2, 0.1], shape), rng)
        samples.append(1 / q)
    inv = np.concatenate(samples)
    assert abs(inv.mean() - 4 * np.pi) < 4 * inv.std(ddof=1) / np.sqrt(len(inv))


def test_wrong_table_with_holes_gives_the_same_answer(opt):
    """Dark nodes, dark cells and moments of every l and sign: the analogue shares still cover the support."""
    sun, x, d = patch_line_of_sight(92, 90.)
    guide = random_table(opt, sun, 5, holes=True, spread=.7)
    assert (guide.L == 0).mean() > 0.4 and (guide.C[..., SIN_TERMS] != 0).any() and (guide.C[..., 1:4] != 0).any()
    args = dict(opt=opt, sun=sun, x0=x, d0=d, geometry=Saddle(opt.z))
    base, se = stats(estimator.Config(**args, ref=0.25), 40000, 11, batch=4000)
    guided, se_g = stats(estimator.Config(**args, guide=guide, ref=1e-5, floor=1e-6), 40000, 17, batch=4000)
    allowed = 4 * np.hypot(se, se_g)
    assert np.all(abs(base - guided) < allowed), (base, guided, se, se_g)
    assert allowed[0] < 0.1 * base[0] and allowed[2] < 0.3 * base[2]  # a wrong weight could not hide in the noise


def test_hidden_shadow_band_and_spacing(opt):
    geom = Saddle(opt.z, L=9600.)
    sun = patch_line_of_sight(102., 90.)[0]
    axes = shadow_axes(geom, sun)
    y = axes[1]
    radius = geom.b2 / 2
    horizon = radius * np.tan(np.deg2rad(12.))
    # Closed form is an independent oracle for +y only. All 17 height contours lie in one old cell.
    levels = np.arange(0., 81., 5.)
    exact = horizon - np.sqrt(2 * radius * levels)
    assert 0 < exact.min() < exact.max() < 1600.
    np.testing.assert_allclose(y[np.abs(y - exact[:, None]).argmin(1)], exact, atol=1e-6, rtol=0.)
    assert {-225., -100., -50., 0., 1200., 1800.} <= set(axes[0])
    for az, dim in ((0., 0), (90., 1)):
        positive = shadow_axes(geom, patch_line_of_sight(102., az)[0])
        negative = shadow_axes(geom, patch_line_of_sight(102., az + 180.)[0])
        np.testing.assert_allclose(negative[dim], -positive[dim][::-1], rtol=0., atol=1e-6)
    # At sunset the native saddle has *two* illuminated edge bands on x.
    x = shadow_axes(geom, patch_line_of_sight(90., 0.)[0])[0]
    edge = np.sqrt(geom.L ** 2 - geom.a2 * levels[1:])
    for sign in (-1., 1.):
        target = sign * edge
        np.testing.assert_allclose(x[np.abs(x - target[:, None]).argmin(1)], target, atol=1e-6, rtol=0.)
    with pytest.raises(ValueError, match='E_GUIDE_GRID'):
        shadow_axes(geom, patch_line_of_sight(102., 45.)[0])
    for invalid in (0., np.nan, np.inf):
        with pytest.raises(ValueError, match='E_GUIDE_GRID'):
            shadow_axes(geom, sun, invalid)


def test_ridge_shadow_band_between_probes():
    geom = Ridge([0., 80.])
    m = (80. - 1e-6) / geom.L
    peak = -geom.seam - geom.Rc * (2*geom.seam / geom.a2 - m)
    sun = np.array([1., 0., -m]) / np.hypot(1., m)
    x = np.array([-2300., peak, -2287.5])
    p = np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))
    p[:, 2] += 80. - geom.height(p)
    np.testing.assert_array_equal(geom.lit(p, sun), [False, True, False])
    axes = shadow_axes(geom, sun)
    # At this maximum the top clears the shadow by 1e-6 km.
    # The top contour crosses twice at distances sqrt(2 Rc delta_h).
    delta = np.sqrt(2*geom.Rc*1e-6)
    u = axes[0]
    assert np.min(abs(u - peak)) < 1e-8
    for edge in (peak - delta, peak + delta):
        assert np.min(abs(u - edge)) < 1e-5


@pytest.mark.parametrize('sun,heights,code', [
    ([np.nan, 1., 0.], [0., 80.], 'E_GUIDE_SUN'),
    ([1., 0., 0.], [0., np.inf], 'E_GUIDE_GRID'),
    ([1., 0., 0.], [[0., 1.], [2., 3.]], 'E_GUIDE_GRID'),
])
def test_patch_guide_coordinate_validation(opt, sun, heights, code):
    with pytest.raises(ValueError, match=code):
        table(opt, Saddle(opt.z), sun, (2, 2), heights)
