"""Verify the IPRT downloads and extract the E1/E3 or E4 inputs and reference radiances at 450 nm."""
import argparse
import hashlib
from pathlib import Path
import shutil

import numpy as np


MANIFESTS = Path(__file__).resolve().parents[1] / 'runs/inputs'
# Reference cases and phase tables of each input set.
SETS = {'e3': (('e1', 'e3'), ('desert',)), 'e4': (('e4', 'e4_toa'), ('desert', 'sulfate'))}
TOP = 120.  # sensor height in km of the _toa cases; the others look up from the ground


def verified_files(folder, name):
    files = {}
    for line in (MANIFESTS / f'{name}.sha256').read_text().splitlines():
        digest, name = line.split()
        path = folder / name
        if name.endswith('.nc') and not path.exists():
            path = folder / 'smartg_ref_res' / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'E_INPUT_HASH SHA-256 mismatch for {name}')
        files[name] = (path, digest)
    return files


def table(path):
    from netCDF4 import Dataset
    with Dataset(path) as f:
        i = np.flatnonzero(f['wavelen'][:] == 0.45).item()
        theta = np.asarray(f['theta'][i, 0])[:, ::-1]
        phase = np.asarray(f['phase'][i, 0])[:, ::-1]
        if (not np.all(f['ntheta'][i, 0] == 361) or theta.shape != (6, 361)
                or not np.all(theta == theta[0]) or not np.all(np.diff(theta[0]) > 0)
                or theta[0, 0] != 0 or theta[0, -1] != 180):
            raise ValueError('E_TABLE_GRID inconsistent angles')
        return np.column_stack((theta[0], phase.T)), float(f['ssa'][i, 0])


def reference(path, case, height):
    from netCDF4 import Dataset
    with Dataset(path) as f:
        f.set_auto_mask(False)
        keys = tuple(f'{case}_{dim}' for dim in ('zout', 'sza', 'saa', 'vza', 'vaa')) + ('stokes',)
        names = [f'radiance_{case}', f'std_{case}']
        if any(f[key].dimensions != keys for key in names) or not np.array_equal(f['stokes'][:], np.arange(4)):
            raise ValueError('E_REF_GRID invalid reference axes')
        iz, ia = (np.flatnonzero(f[keys[i]][:] == value).item() for i, value in ((0, height), (2, 0.)))
        axes = {k: f[f'{case}_{k}'][:] for k in ('sza', 'vza', 'vaa')}
        return axes, [f[name][iz, :, ia] for name in names]


def extract(src, out, input_set='e3'):
    cases, species = SETS[input_set]
    files = verified_files(src, input_set)
    tables = {k: (*table(files[f'{k}.cdf'][0]), files[f'{k}.cdf'][1]) for k in species}
    packed = {}
    for case in cases:
        source = case.removesuffix('_toa')
        axes, arrays = reference(files[f'iprt_phase3_{source}.nc'][0], source, 0. if source == case else TOP)
        if any(k in packed and not np.array_equal(packed[k], v) for k, v in axes.items()):
            raise ValueError('E_REF_GRID reference coordinates differ')
        packed.update(axes, **dict(zip((case, case + '_std'), arrays)))
    out.mkdir(parents=True, exist_ok=True)
    for name, (path, _) in files.items():
        if name.endswith('.dat') and path.resolve() != (out / name).resolve():
            shutil.copyfile(path, out / name)
    for k, (data, ssa, digest) in tables.items():
        header = (f'ssa {ssa:.17g}\nwavelength_um 0.45\nsource_sha256 {digest}\n'
                  'columns theta_deg P11 P12 P33 P34 P22 P44')
        np.savetxt(out / f'{k}_450nm.dat', data, fmt='%.9g', header=header)
    np.savez_compressed(out / 'smartg_ground.npz', **packed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--iprt', type=Path, required=True, help='Directory holding the downloaded IPRT files')
    p.add_argument('--set', choices=SETS, default='e3', help='e3: E1 and E3 (default); e4: E4')
    p.add_argument('--out', type=Path, required=True, help='Directory for the extracted 450 nm inputs and reference')
    args = p.parse_args()
    try:
        import netCDF4  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != 'netCDF4':
            raise
        p.exit(2, 'netCDF4 is required. Install the test extra with python -m pip install ".[test]".\n')
    try:
        extract(args.iprt, args.out, args.set)
    except (OSError, ValueError) as exc:
        p.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
