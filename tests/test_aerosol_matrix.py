from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from gmc import estimator, guide, optics, phase
from gmc.scene import line_of_sight


ANGLE = np.array([0., 40., 124.5, 180.])
# Physical element order, with distinct entries so column swaps are detectable.
ELEMENTS = np.array([[2.5, 1.4, 1., .8], [0., -.2, -.04, 0.],
                     [2., 1.1, .77, .6], [1.6, .8, -.4, -.55],
                     [0., -.11, .25, 0.], [1.5, .6, -.3, -.5]])


def write_table(path, angles=ANGLE, elements=ELEMENTS):
    columns = np.column_stack((angles, elements[[0, 1, 3, 4, 2, 5]].T))
    np.savetxt(path, columns, header='ssa 0.9\nwavelength_um 0.45\nsource synthetic')


@pytest.fixture
def inputs(tmp_path):
    sca = tmp_path / 'scattering.dat'
    sca.write_text('6 0\n3 0.04\n1 0.06\n0 0.03\n')
    table = tmp_path / 'dust.dat'
    write_table(table)
    return sca, optics.AerosolBox(table, bottom=0., top=3., tau=.6)


@pytest.fixture
def mixed(inputs):
    return optics.layers(inputs[0], aerosol=inputs[1])


def run(opt, stokes=True, components=4, **options):
    cfg = estimator.Config(opt, *line_of_sight(opt, 48., 0., 32., 43.), stokes=stokes,
                           components=components, nodes=4, ref=.45, **options)
    rng = np.random.default_rng(4721)
    scores, stats = estimator.run(cfg, 160, rng)
    return scores, stats, rng.bit_generator.state


def test_exact_interval_masses_and_sampling_bound(mixed):
    angles = [0., .5, 2., 40., 180.]
    p = [1000., 200., 1., 1., .5]
    mu, sampled, cdf, mean = phase.aerosol_tables(angles, p)
    assert (mu[0], mu[-1], cdf[0], cdf[-1]) == (-1., 1., 0., 1.)
    assert len(mu) == 16 * (len(angles) - 1) + 1 and np.all(np.diff(cdf) > 0.)
    # Independent numerical integration on each refined interval tests the whole CDF.
    theta = np.arccos(mu)
    grid = np.linspace(theta[1:], theta[:-1], 12001, axis=1)
    kernel = np.interp(grid, np.deg2rad(angles), p) * np.sin(grid)
    mass = np.trapezoid(kernel, grid, axis=1) / 2
    np.testing.assert_allclose(mean, mass.sum(), rtol=0., atol=1e-9)
    np.testing.assert_allclose(np.diff(cdf) * mean, mass, rtol=0., atol=1e-10)
    matrix = np.zeros((2, 6, len(p)))
    matrix[:, 0] = np.asarray(p) / mean
    opt = replace(mixed, aer_theta=np.deg2rad(angles), aer_matrix=matrix, aer_sphere_mean=(mean, mean),
                  mu=mu, p11=np.stack([sampled, sampled]), cdf=np.stack([cdf, cdf]))
    at_edges = phase.aerosol_p11(opt, 0, mu)
    np.testing.assert_allclose(sampled, at_edges, rtol=1e-10)
    # Linear in theta, hence the maximum on each entire interval is at an endpoint.
    density = phase.aerosol_density(opt, 0, (mu[:-1] + mu[1:]) / 2)
    assert np.max(np.maximum(at_edges[1:], at_edges[:-1]) / (2 * density)) < 2.01

    theta = opt.aer_theta
    mid = np.cos((theta[1] + theta[2]) / 2)
    assert phase.aerosol_p11(opt, 0, mid) == pytest.approx(matrix[0, 0, 1:3].mean(), rel=1e-12)


def test_adjoint_against_independent_matrix_product(mixed):
    def unit(v):
        return v / np.linalg.norm(v)

    def rotation(u, old_normal, new_normal):
        old_axis, new_axis = np.cross(u, old_normal), np.cross(u, new_normal)
        angle = 2 * np.arctan2(new_axis @ old_normal, new_axis @ old_axis)
        rot = np.eye(4)
        rot[1:3, 1:3] = [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
        return rot

    rng = np.random.default_rng(432)
    table = mixed.aer_matrix.copy()
    table[1] = table[0, :, ::-1]
    opt = replace(mixed, aer_matrix=table)
    for _ in range(12):
        u, v = (unit(rng.normal(size=3)) for _ in range(2))
        angle = np.arccos(u @ v)
        share = rng.uniform()
        elements = share * table[0] + (1 - share) * table[1]
        p, q, r, s, t, w = [np.interp(angle, opt.aer_theta, e) for e in elements]
        f = [[p, q, 0., 0.], [q, r, 0., 0.], [0., 0., s, t], [0., 0., -t, w]]
        n = unit(np.cross(u, v))
        z = [0., 0., 1.]
        l1 = rotation(u, unit(np.cross(z, u)), n)
        l2 = rotation(v, n, unit(np.cross(z, v)))
        a = rng.normal(size=(5, 4))
        got = phase.row_times_mueller(a, opt, np.array([0., share, 1 - share]), u, v)
        np.testing.assert_allclose(got, a @ l2 @ f @ l1, rtol=0., atol=1e-12)


def test_tabulated_rayleigh_matches_builtin(inputs):
    path, box = inputs
    angles = np.linspace(0., 180., 1801)
    mu = np.cos(np.deg2rad(angles))
    delta = .03
    d = (1 - delta) / (1 + delta / 2)
    f22 = .75 * d * (1 + mu**2)
    table = np.array([f22 + (1 - d), .75 * d * (mu**2 - 1), f22, 1.5 * d * mu,
                      np.zeros_like(mu), 1.5 * mu * (1 - 2 * delta) / (1 + delta / 2)])
    write_table(box.table, angles, table)
    opt = optics.layers(path, aerosol=box, depol=delta)
    u = np.array([1., 0., 0.])
    v = np.array([.3, -.4, np.sqrt(.75)])
    for direction in (v, -v):
        got = phase.row_times_mueller(np.eye(4), opt, np.array([0., 1., 0.]), u, direction)
        ref = phase.row_times_mueller(np.eye(4), opt, np.array([1., 0., 0.]), u, direction)
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-15)


def test_f34_sign_reversal_and_four_component_scalar_score(mixed):
    full, _, state = run(mixed)
    assert np.any(full[:, 2:, 3] != 0)
    table = mixed.aer_matrix.copy()
    table[:, 4] *= -1
    flipped, _, flipped_state = run(replace(mixed, aer_matrix=table))
    np.testing.assert_allclose(flipped, full * [1, 1, 1, -1], atol=0., rtol=1e-12)
    scalar, _, scalar_state = run(mixed, stokes=False)
    np.testing.assert_allclose(scalar, full[..., 0], atol=0., rtol=1e-12)
    assert state == flipped_state == scalar_state


def test_aerosol_direct_share(inputs):
    path, box = inputs
    rayleigh = optics.rayleigh(path, albedo=.4)
    path.write_text('6 0\n3 0\n1 0\n0 0\n')
    dust = optics.layers(path, aerosol=box)
    # Identical isotropic kernels with a known scattering fraction in every layer.
    path.write_text('6 0\n3 0\n1 0.12\n0 0.06\n')
    write_table(box.table, ANGLE, dust.aer_matrix[1])
    isotropic = optics.layers(path, aerosol=box, depol=1.)
    for mode in ('point', 'segment'):
        for opt in (dust, rayleigh):
            for stokes in (False, True):
                scores, stats, rng_state = run(opt, stokes=stokes, mode=mode, aerosol_direct=True)
                plain, counters, plain_state = run(opt, stokes=stokes, mode=mode)
                share = stats.pop('aerosol_direct')
                assert share.shape == scores[:, 0].shape
                assert scores.tobytes() == plain.tobytes() and rng_state == plain_state and stats == counters
                assert scores[:, 1:4].any()
                if opt is dust:
                    np.testing.assert_allclose(share, scores[:, 0], atol=0., rtol=1e-12)
                else:
                    assert scores[:, 4:].any()  # ground reflection contributes to total, but never to share
                    assert not share.any()
        scores, stats, _ = run(isotropic, stokes=False, mode=mode, aerosol_direct=True)
        np.testing.assert_allclose(stats['aerosol_direct'], .75 * scores[:, 0], rtol=1e-12)


def test_single_scatter_p12_and_p34_signs(mixed):
    theta = np.deg2rad(124.5)
    u, v = np.array([1., 0., 0.]), np.array([np.cos(theta), 0., np.sin(theta)])
    frac = np.array([0., 1., 0.])
    for angle in (0., 45.):
        rows = phase.observer_rows(np.array([0., 0., 1.]), -v, -u, angle, components=4)
        result = phase.row_times_mueller(rows, mixed, frac, u, v)
        unpolarised = result @ [1., 0., 0., 0.]
        expected = [1., -.04, 0., 0.] if angle == 0. else [1., 0., .04, 0.]
        np.testing.assert_allclose(unpolarised / unpolarised[0], expected, rtol=0., atol=1e-14)
        linear = result @ [1., 0., 1., 0.]
        assert linear[3] / linear[0] == pytest.approx(-.25, abs=1e-14)


def test_layer_inputs_and_errors(inputs, tmp_path):
    path, box = inputs
    rayleigh, plain = optics.rayleigh(path), optics.layers(path)
    assert rayleigh.input_sha256 == plain.input_sha256 == {}
    for name in ('z', 'ext', 'sca', 'mu', 'p11', 'cdf'):
        assert getattr(rayleigh, name).tobytes() == getattr(plain, name).tobytes()
    absorption = tmp_path / 'abs.dat'
    absorption.write_text('0 0.1\n1 0.2\n3 0.3\n6 0\n')
    for override in (None, .4):
        opt = optics.layers(path, absorption, replace(box, ssa=override))
        added = np.array([.2, .2, 0.])
        np.testing.assert_allclose(opt.ext, rayleigh.ext + [.1, .1, .1] + added)
        np.testing.assert_allclose(opt.sca[:, 1], added * (.9 if override is None else override))
        assert not opt.sca[:, 2].any()
        np.testing.assert_array_equal(opt.aer_matrix[0], ELEMENTS / opt.aer_sphere_mean[0])
        np.testing.assert_array_equal(opt.aer_matrix[1, 0], 1.)
        assert not opt.aer_matrix[1, 1:].any()
        assert set(opt.input_sha256.values()) == {sha256(p.read_bytes()).hexdigest() for p in (path, absorption, box.table)}
    with pytest.raises(ValueError, match='^E_AEROSOL_LEVELS:'):
        optics.layers(path, aerosol=replace(box, top=1.5))
    absorption.write_text('0 0.1\n6 0\n')
    with pytest.raises(ValueError, match='^E_LEVEL_GRIDS:'):
        optics.layers(path, absorption)
    header = '# ssa 1\n# wavelength_um .45\n0 1 0 0 0 0 0\n'
    for bad in ('180 1 0', '0 1 0 0 0 0 0', '90 1 0 0 0 0 0', '180 1 0 nan 0 0 0'):
        box.table.write_text(header + bad)
        with pytest.raises(ValueError, match=r'^E_AEROSOL_TABLE: .*dust\.dat:4 '):
            optics.layers(path, aerosol=box)


def test_two_boxes_keep_their_own_layers_and_matrices(inputs, tmp_path):
    path, dust = inputs
    other = ELEMENTS[:, ::-1] * 2.
    write_table(tmp_path / 'sulfate.dat', ANGLE, other)
    np.savetxt(tmp_path / 'shifted.dat', np.column_stack((ANGLE + [0., 1., 0., 0.], ELEMENTS[[0, 1, 3, 4, 2, 5]].T)),
               header='ssa 0.9\nwavelength_um 0.45')
    sulfate = optics.AerosolBox(tmp_path / 'sulfate.dat', bottom=3., top=6., tau=.3, ssa=.5)
    one, both = optics.layers(path, aerosol=dust), optics.layers(path, aerosol=(dust, sulfate))
    np.testing.assert_allclose(both.ext, one.ext + [0., 0., .1], rtol=1e-15)
    np.testing.assert_allclose(both.sca, one.sca + [[0., 0., 0.], [0., 0., 0.], [0., 0., .05]], rtol=1e-15)
    alone = optics.layers(path, aerosol=sulfate)
    for name in ('aer_matrix', 'p11', 'cdf'):
        np.testing.assert_array_equal(getattr(both, name)[0], getattr(one, name)[0])
        np.testing.assert_array_equal(getattr(both, name)[1], getattr(alone, name)[0])
    assert both.aer_sphere_mean == (one.aer_sphere_mean[0], alone.aer_sphere_mean[0])
    assert both.input_sha256 == dict(one.input_sha256, aerosol2=alone.input_sha256['aerosol'])
    np.testing.assert_array_equal(optics.layers(path, aerosol=[dust]).ext, one.ext)
    with pytest.raises(ValueError, match='^E_AEROSOL_TABLE: .*angles differ'):
        optics.layers(path, aerosol=(dust, replace(sulfate, table=tmp_path / 'shifted.dat')))
    with pytest.raises(ValueError, match='^E_AEROSOL_LEVELS: expected at most two'):
        optics.layers(path, aerosol=(dust, sulfate, sulfate))


def test_splitting_one_aerosol_over_both_scatterers_changes_nothing_on_average(inputs):
    """Two boxes with the same table and half the optical depth each describe the same atmosphere as one box."""
    path, dust = inputs
    half = replace(dust, tau=dust.tau / 2)
    frac = np.array([.2, .8, 0.])
    one, two = optics.layers(path, aerosol=dust), optics.layers(path, aerosol=(half, half))
    np.testing.assert_allclose(one.sca_total, two.sca_total, rtol=1e-14)
    u, v = np.array([1., 0., 0.]), np.array([.3, -.4, np.sqrt(.75)])
    np.testing.assert_allclose(phase.row_times_mueller(np.eye(4), one, frac, u, v),
                               phase.row_times_mueller(np.eye(4), two, np.array([.2, .4, .4]), u, v), rtol=1e-14, atol=1e-16)
    first, second = (run(opt)[0][:, 1] for opt in (one, two))
    np.testing.assert_allclose(first, second, rtol=1e-12, atol=1e-16)  # the same draws give the same first order


def test_guide_keeps_the_four_component_means_of_two_aerosols(inputs, tmp_path, small_guide_grid):
    """A positive guide field unrelated to the physics may change the errors of I, Q, U and V, not their means."""
    path, dust = inputs
    write_table(tmp_path / 'upper.dat', ANGLE, ELEMENTS * np.array([1., 2., 1., 1., 3., 1.])[:, None])  # stronger P12 and P34
    opt = optics.layers(path, aerosol=(dust, optics.AerosolBox(tmp_path / 'upper.dat', bottom=3., top=6., tau=.3)))
    view = line_of_sight(opt, 88., 0., 32., 43.)
    rng = np.random.default_rng(5)
    field = guide.Guide(opt)
    field.L = np.exp(rng.normal(0., 1., field.L.shape)) * .01
    field.C[..., 0] = np.exp(rng.normal(0., 1., field.C.shape[:2])) * .01
    estimates = []
    for seed, settings, paths in ((29, dict(ref=.25), 48000), (31, dict(guide=field, ref=.01, floor=1e-5), 48000)):
        cfg = estimator.Config(opt, *view, stokes=True, components=4, **settings)
        rng = np.random.default_rng(seed)
        scores = np.concatenate([estimator.run(cfg, 4000, rng)[0][:, 0] for _ in range(paths // 4000)])
        estimates.append((scores.mean(0), scores.std(0, ddof=1) / np.sqrt(paths)))
    (plain, plain_se), (guided, guided_se) = estimates
    assert np.all(np.abs(plain) > 5 * plain_se)  # every component carries a signal
    assert np.all(np.abs(guided - plain) < 4 * np.hypot(plain_se, guided_se)), (plain, plain_se, guided, guided_se)


def test_circular_coupling_and_wavelength_checks(inputs, mixed):
    with pytest.raises(ValueError, match='^E_COMPONENTS:'):
        estimator.Config(mixed, *line_of_sight(mixed, 48., 0., 32., 43.), components=3)
    clear = optics.layers(inputs[0], aerosol=replace(inputs[1], tau=0.))  # no aerosol scattering: allowed
    estimator.Config(clear, *line_of_sight(clear, 48., 0., 32., 43.), components=3)
    with pytest.raises(ValueError, match=r'^E_AEROSOL_TABLE: .*dust\.dat:2 '):
        optics.layers(inputs[0], aerosol=inputs[1], wavelength_nm=550.)
