"""Compare one E1 estimator's transport JSON files with the SMART-G NetCDF reference."""
import argparse
import json
import sys
from collections import defaultdict
from math import hypot, pi, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gmc.methods import estimator_name, run_files


def compare(rows):
    weighted = weight_sum = chi2 = 0.0
    for intensity, se, ref, sd in rows:
        weight = 1 / ((se / intensity)**2 + (sd / ref)**2)
        weighted += weight * (intensity / ref - 1)
        weight_sum += weight
        chi2 += ((intensity - ref) / hypot(se, sd))**2
    return weighted / weight_sum, 1 / sqrt(weight_sum), chi2 / len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True, help='Estimator directory containing sza*/vza*_vaa*.json')
    parser.add_argument('--smartg', type=Path, required=True, help='iprt_phase3_e1.nc')
    args = parser.parse_args()
    pattern = 'sza*/vza*_vaa*.json'
    method = estimator_name(args.runs.name)
    if method in ('unguided', 'guided-5pass'):
        files = run_files(args.runs.parent, method, pattern)
    else:
        files = sorted(args.runs.glob(pattern))
    print('record | input file')
    if args.smartg.is_file():
        print('SMART-G |', args.smartg)
    for path in files:
        print('E1 transport |', path)
    print(f'E1 transport JSON files: {len(files)} from {args.runs}')
    if not args.smartg.is_file():
        print('Missing SMART-G reference:', args.smartg)
        return
    if not files:
        return

    try:
        from netCDF4 import Dataset
    except ModuleNotFoundError as exc:
        if exc.name != 'netCDF4':
            raise
        parser.exit(2, 'netCDF4 is required. Install the test extra with python -m pip install ".[test]".\n')

    rows = defaultdict(list)
    horizon = defaultdict(int)
    unmatched = defaultdict(int)
    with Dataset(args.smartg) as ref:
        sza, vza, vaa = ({float(v): i for i, v in enumerate(ref[axis][:])}
                         for axis in ('e1_sza', 'e1_vza', 'e1_vaa'))
        ground = list(ref['e1_zout'][:]).index(0)
        intensity = ref['radiance_e1'][ground, :, 0, :, :, 0]
        sd = ref['std_e1'][ground, :, 0, :, :, 0]
        for path in files:
            run = json.loads(path.read_text())
            if run['vza'] == 90:
                horizon[run['sza']] += 1
                continue
            if run['sza'] not in sza or run['vza'] not in vza or run['vaa'] not in vaa:
                unmatched[run['sza']] += 1
                continue
            idx = sza[run['sza']], vza[run['vza']], vaa[run['vaa']]
            order = run['orders'].index('total')
            rows[run['sza']].append((pi * run['mean'][order], pi * run['se'][order],
                                     float(intensity[idx]), float(sd[idx])))
    for angle in sorted(rows.keys() | horizon.keys() | unmatched.keys()):
        print(f'E1 SZA {angle:g}: {len(rows[angle])} directions below 90, {horizon[angle]} horizon directions excluded, '
              f'{unmatched[angle]} directions outside the reference grid')
        if rows[angle]:
            value, se, chi2 = compare(rows[angle])
            print(f'Table 19 {angle:g} MC/SMART-G-1 {100*value:+.3f} ± {100*se:.3f}%, chi2/direction {chi2:.2f}')


if __name__ == '__main__':
    main()
