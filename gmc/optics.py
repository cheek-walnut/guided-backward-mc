"""Layer optics of one wavelength, read from the MYSTIC input tree of Figure 1 (the same files uvspec reads).

Layers are homogeneous spherical shells between consecutive levels. Index 0 is the lowest layer. All coefficients are
per km. Scatterer order: 0 Rayleigh, 1 tropospheric aerosol, 2 stratospheric aerosol. In layers(), 1 and 2 are the
aerosol boxes in the order given.
"""
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .phase import aerosol_tables


@dataclass
class Optics:
    z: np.ndarray  # level heights, ascending, km (n+1)
    ext: np.ndarray  # extinction per layer, 1/km (n)
    sca: np.ndarray  # scattering per layer and scatterer, 1/km (n, 3)
    mu: np.ndarray  # aerosol phase table abscissa cos(theta), ascending (m)
    p11: np.ndarray  # aerosol phase functions normalised to mean 1 over the sphere (2, m)
    cdf: np.ndarray  # their cumulative distributions in mu (2, m)
    albedo: float
    depol: float
    radius: float
    wavelength_nm: float
    input_sha256: dict = field(default_factory=dict)
    aer_theta: np.ndarray | None = None  # increasing scattering angles in radians
    aer_matrix: np.ndarray | None = None  # (species, P11/P12/P22/P33/P34/P44, angle)
    aer_sphere_mean: tuple[float, float] | None = None  # raw P11 mean for each matrix

    def __post_init__(self):
        validate_coefficients(self)

    @property
    def sca_total(self):
        return self.sca.sum(1)


def _nonnegative(values, source):
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f'E_OPTICS: {source} must be finite and nonnegative')


def validate_coefficients(opt):
    _nonnegative(opt.ext, 'layer extinction')
    _nonnegative(opt.sca, 'layer scattering')
    if not (np.isfinite(opt.radius) and opt.radius > 0):
        raise ValueError('E_OPTICS: radius must be finite and positive')
    if not (0 <= opt.albedo <= 1 and 0 <= opt.depol <= 1):
        raise ValueError(f'E_OPTICS: albedo {opt.albedo} and depolarisation {opt.depol} must lie in [0, 1]')
    # relative slack for round-off in ext = scattering + absorption
    if np.any(opt.sca.sum(1) > opt.ext * (1 + 1e-9)):
        raise ValueError('E_OPTICS: layer scattering exceeds extinction (single-scattering albedo above one)')

    theta = getattr(opt, 'aer_theta', None)
    matrix = getattr(opt, 'aer_matrix', None)
    means = getattr(opt, 'aer_sphere_mean', None)
    if theta is None and matrix is None and means is None:
        return
    if theta is None or matrix is None:
        raise ValueError('E_OPTICS: aerosol angles and matrix must be supplied together')
    theta, matrix = np.asarray(theta), np.asarray(matrix)
    if (theta.ndim != 1 or theta.size < 2 or theta[0] != 0 or theta[-1] != np.pi
            or not np.all(np.diff(theta) > 0)):
        raise ValueError('E_OPTICS: aerosol angles must increase from zero to pi')
    if matrix.shape != (2, 6, len(theta)) or not np.isfinite(matrix).all() or np.any(matrix[:, 0] < 0):
        raise ValueError('E_OPTICS: expected two finite six-element aerosol matrices with nonnegative P11')
    if means is not None and (np.shape(means) != (2,) or not np.isfinite(means).all() or np.any(np.asarray(means) <= 0)):
        raise ValueError('E_OPTICS: aerosol sphere means must be finite and positive')


def _column(path, col=1):
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip() and not line.startswith('#')]
    a = np.array(rows, float)
    order = np.argsort(a[:, 0])
    return a[order, 0], a[order][:, 1:] if col is None else a[order, col]


def _cdl(path, name):
    m = re.search(rf'^\s*{name}\s*=\s*([^;]*);', Path(path).read_text(), re.MULTILINE)
    if not m:
        raise ValueError(f'E_CDL_FIELD: {name} not in {path}')
    return np.array([float(x) for x in m.group(1).replace('_', 'nan').split(',')])


def _species(path, wavelength_nm):
    """ext (1/km per unit profile density), single-scattering albedo and the phase table of one species at one wavelength."""
    wl = _cdl(path, 'wavelen') * 1000.0
    i = int(np.argmin(abs(wl - wavelength_nm)))
    if abs(wl[i] - wavelength_nm) > 1e-3:
        raise ValueError(f'E_SPECIES_WAVELENGTH: {wavelength_nm} nm is not on the grid of {path}')
    n = len(wl)
    theta = _cdl(path, 'theta').reshape(n, -1)[i]
    phase = _cdl(path, 'phase').reshape(n, -1)[i]
    mu = np.cos(np.deg2rad(theta))
    order = np.argsort(mu)
    return _cdl(path, 'ext')[i], _cdl(path, 'ssa')[i], mu[order], phase[order]


def load(tree, wl_index, albedo, variant='11', depol=0.03, radius=6371.0):
    tree = Path(tree)
    w = tree / f'wl_{wl_index:02d}'
    wavelength = float((w / 'solar.dat').read_text().split('\n')[1].split()[0])
    z, tau_sca = _column(w / 'tau_sca.dat')
    # Absorption optical depth: the Figure 1 tree keeps one file per absorber variant, the multi-state trees keep
    # the summed absorbers beside the scattering file.
    abs_file = tree / f'abs_{variant}' / f'wl_{wl_index:02d}.dat'
    if not abs_file.is_file():
        abs_file = w / 'tau_abs.dat'
    if not abs_file.is_file():
        raise ValueError(f'E_ABS_FILE: neither abs_{variant}/wl_{wl_index:02d}.dat nor wl_{wl_index:02d}/tau_abs.dat in {tree}')
    z2, tau_abs = _column(abs_file)
    _nonnegative(tau_sca, w / 'tau_sca.dat')
    _nonnegative(tau_abs, abs_file)
    z3, dens = _column(tree / 'species_profile.dat', None)
    _nonnegative(dens, tree / 'species_profile.dat')
    if not (np.array_equal(z, z2) and np.array_equal(z, z3)):
        raise ValueError('E_LEVEL_GRIDS: the optical-depth and species files use different levels')
    dz = np.diff(z)
    # A row at level z holds the layer above it; the top row is empty.
    if tau_sca[-1] or tau_abs[-1] or dens[-1].any():
        raise ValueError('E_TOP_ROW: the top level row should be empty')
    sca = np.zeros((len(dz), 3))
    sca[:, 0] = tau_sca[:-1] / dz
    ext = sca[:, 0] + tau_abs[:-1] / dz
    mus, p11 = None, []
    for k, name in enumerate(('tropo', 'strato')):
        e, ssa, mu, ph = _species(tree / 'speclib' / f'{name}.cdl', wavelength)
        _nonnegative(e, f'{name} extinction')
        if mus is not None and not np.array_equal(mu, mus):
            raise ValueError('E_PHASE_GRIDS: the two species use different angle grids')
        if (len(mu) < 2 or mu[0] != -1 or mu[-1] != 1 or not np.all(np.diff(mu) > 0)
                or not np.isfinite(ph).all() or np.any(ph < 0) or not np.any(ph > 0)):
            raise ValueError(f'E_PHASE_SUPPORT: {name} needs a full cosine grid and a nonnegative phase function')
        mus = mu
        ph = ph / (np.trapezoid(ph, mu) / 2.0)
        p11.append(ph)
        ext += dens[:-1, k] * e
        sca[:, 1 + k] = dens[:-1, k] * e * ssa
    p11 = np.array(p11)
    cdf = np.concatenate([np.zeros((2, 1)), np.cumsum(0.5 * (p11[:, 1:] + p11[:, :-1]) * np.diff(mus), axis=1)], axis=1)
    cdf /= cdf[:, -1:]
    positive = (p11[:, :-1] > 0) | (p11[:, 1:] > 0)
    if not np.isfinite(cdf).all() or np.any(positive & (np.diff(cdf, axis=1) <= 0)):
        raise ValueError('E_PHASE_SUPPORT: positive phase mass lost in the tabulated CDF')
    return Optics(z=z, ext=ext, sca=sca, mu=mus, p11=p11, cdf=cdf, albedo=float(albedo), depol=float(depol),
                  radius=float(radius), wavelength_nm=wavelength)


@dataclass
class AerosolBox:
    table: Path | str
    bottom: float  # km
    top: float
    tau: float  # extinction optical depth across the box
    ssa: float | None = None


def _aerosol_table(path, text, wavelength_nm=float('nan')):
    metadata, rows, header_line = {}, [], {}
    last_row = 1

    def error(line, reason):
        return ValueError(f'E_AEROSOL_TABLE: {path}:{line} {reason}')

    for line, raw in enumerate(text.splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        if raw.startswith('#'):
            fields = raw[1:].split()
            if not fields or fields[0] not in ('ssa', 'wavelength_um'):
                continue
            key = fields[0]
            if len(fields) != 2 or key in metadata:
                raise error(line, f'expected a single {key} value')
            try:
                value = float(fields[1])
            except ValueError as exc:
                raise error(line, f'invalid {key}') from exc
            if not np.isfinite(value) or (key == 'ssa' and not 0 <= value <= 1) or (key == 'wavelength_um' and value <= 0):
                raise error(line, f'invalid {key}')
            metadata[key] = value
            header_line[key] = line
            continue
        try:
            row = [float(v) for v in raw.split()]
        except ValueError as exc:
            raise error(line, 'invalid numeric row') from exc
        if len(row) != 7 or not np.isfinite(row).all() or row[1] < 0:
            raise error(line, 'expected seven finite columns and nonnegative P11')
        if (not rows and row[0] != 0) or (rows and not rows[-1][0] < row[0] <= 180):
            raise error(line, 'angles must increase from 0 to 180 degrees')
        last_row = line
        rows.append(row)
    if not rows or rows[-1][0] != 180:
        raise error(last_row, 'expected angles through 180 degrees')
    for key in ('ssa', 'wavelength_um'):
        if key not in metadata:
            raise error(1, f'missing {key} header')
    if not np.isnan(wavelength_nm) and not (np.isfinite(wavelength_nm) and np.isclose(
            1000 * metadata['wavelength_um'], wavelength_nm, rtol=1e-6, atol=0)):
        raise error(header_line['wavelength_um'], f'table wavelength differs from {wavelength_nm:g} nm')
    theta, p11, p12, p33, p34, p22, p44 = np.array(rows).T
    try:
        mu, p, cdf, mean = aerosol_tables(theta, p11)
    except ValueError as exc:
        raise error(last_row, str(exc)) from exc
    matrix = np.array([p11, p12, p22, p33, p34, p44]) / mean
    if not np.isfinite(matrix).all():
        raise error(last_row, 'normalised matrix must be finite')
    return metadata['ssa'], np.deg2rad(theta), matrix, mu, p, cdf, mean


def layers(tau_sca_file, tau_abs_file=None, aerosol=None, albedo=0.0, depol=0.03, radius=6371.0,
           wavelength_nm=float('nan')):
    """Build shells from level heights (km) and optical depths in the layer above each level.

    A box adds uniform aerosol extinction between two levels. Its table has header
    values ssa and wavelength_um, followed by theta_deg, P11, P12, P33, P34, P22, P44.
    aerosol takes one AerosolBox, or two with tables on the same angles, one scatterer each.
    """
    boxes = [] if aerosol is None else [aerosol] if isinstance(aerosol, AerosolBox) else list(aerosol)
    if len(boxes) > 2:
        raise ValueError('E_AEROSOL_LEVELS: expected at most two aerosol boxes')
    digests = {}

    def read(path, role):
        raw = Path(path).read_bytes()
        if boxes or tau_abs_file is not None:
            digests[role] = hashlib.sha256(raw).hexdigest()
        return raw.decode('utf-8')

    def depth_file(path, role):
        rows = np.loadtxt(read(path, role).splitlines(), usecols=(0, 1), ndmin=2)
        if len(rows) < 2:
            raise ValueError(f'E_LEVEL_GRIDS: {path} needs at least two levels')
        z, depth = rows[np.argsort(rows[:, 0])].T
        if not np.isfinite(z).all() or not np.all(np.diff(z) > 0):
            raise ValueError(f'E_LEVEL_GRIDS: {path} needs finite, distinct levels')
        _nonnegative(depth, path)
        if depth[-1]:
            raise ValueError(f'E_TOP_ROW: {path} top level row should be empty')
        return z, depth

    z, tau = depth_file(tau_sca_file, 'tau_sca')
    sca = np.zeros((len(z) - 1, 3))
    dz = np.diff(z)
    sca[:, 0] = tau[:-1] / dz
    ext = sca[:, 0].copy()
    if tau_abs_file is not None:
        za, absorption = depth_file(tau_abs_file, 'tau_abs')
        if not np.array_equal(za, z):
            raise ValueError(f'E_LEVEL_GRIDS: {tau_abs_file} levels disagree with {tau_sca_file}')
        ext += absorption[:-1] / dz

    mu, p11, cdf = np.array([-1., 1.]), np.ones((2, 2)), np.tile([0., 1.], (2, 1))
    theta = matrices = means = None
    for k, box in enumerate(boxes):
        if box.bottom not in z or box.top not in z or box.bottom >= box.top:
            raise ValueError('E_AEROSOL_LEVELS: box must span complete layers')
        if not np.isfinite(box.tau) or box.tau < 0:
            raise ValueError('E_OPTICS_PARAMETER: aerosol tau must be finite and nonnegative')
        ssa, angles, matrix, cosines, p, row, mean = _aerosol_table(
            box.table, read(box.table, 'aerosol2' if k else 'aerosol'), float(wavelength_nm))
        if box.ssa is not None:
            ssa = box.ssa
        if not 0 <= ssa <= 1:
            raise ValueError('E_OPTICS_PARAMETER: aerosol ssa must be in [0, 1]')
        inside = (z[:-1] >= box.bottom) & (z[1:] <= box.top)
        extinction = box.tau / (box.top - box.bottom)
        ext[inside] += extinction
        sca[inside, k + 1] = extinction * ssa
        if k == 0:
            theta, mu = angles, cosines
            matrices = np.stack([matrix, np.zeros_like(matrix)])
            matrices[1, 0] = 1.
            means = (mean, 1.)
            p11 = np.stack([p, np.ones_like(p)])
            cdf = np.stack([row, (mu + 1.) / 2])
            if np.any(np.diff(cdf[1]) <= 0):
                raise ValueError(f'E_AEROSOL_TABLE: {box.table}:1 isotropic CDF cannot resolve the angle grid')
        else:
            if not np.array_equal(angles, theta):
                raise ValueError(f'E_AEROSOL_TABLE: {box.table}:1 angles differ from {boxes[0].table}')
            matrices[1], p11[1], cdf[1], means = matrix, p, row, (means[0], mean)
    return Optics(z=z, ext=ext, sca=sca, mu=mu, p11=p11, cdf=cdf,
                  albedo=float(albedo), depol=float(depol), radius=float(radius), wavelength_nm=float(wavelength_nm),
                  input_sha256=digests,
                  aer_theta=theta, aer_matrix=matrices, aer_sphere_mean=means)


def rayleigh(tau_file, albedo=0.0, depol=0.03, radius=6371.0, wavelength_nm=float('nan')):
    """Pure Rayleigh optics from level heights (km) and scattering optical depth in the layer above."""
    return layers(tau_file, albedo=albedo, depol=depol, radius=radius, wavelength_nm=wavelength_nm)
