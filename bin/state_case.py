"""Recompute one eight-state luminance case at its fixed per-wavelength allocation.

The result is printed on standard output when every wavelength and seed has run. Progress goes to standard error,
one line per wavelength with the elapsed seconds.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import sweep

RUNS = Path(__file__).resolve().parents[1] / 'runs'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state', required=True, help='State name in runs/states.csv, for example clear_37')
    p.add_argument('--tree', type=Path, required=True, help='Optical input directory for this state')
    p.add_argument('--export', type=Path, required=True, help='optics.json containing solar irradiance and colour weights')
    p.add_argument('--sza', type=int, choices=[93, 99, 102, 105, 108], required=True, help='Solar zenith angle in degrees')
    p.add_argument('--view', type=float, nargs=2, metavar=('ELEVATION', 'AZIMUTH'), required=True,
                   help='View in degrees, azimuth relative to the sun')
    p.add_argument('--estimator', type=sweep.estimator_name, choices=['guided-10pass', 'guided-5pass', 'unguided'], default='guided-10pass',
                   help='Guided runs use the archived path counts and unguided runs 20000 paths per cell (default: guided-10pass)')
    p.add_argument('--out', type=Path, required=True, help='Fresh output root for these optical inputs')
    args = p.parse_args()
    with (RUNS / 'states.csv').open() as f:
        plan = [r for r in csv.DictReader(f) if r['state'] == args.state]
    if not plan:
        p.error(f'E_STATE: {args.state} has no rows in runs/states.csv')
    try:
        state = json.loads(args.export.read_text())['states'][args.state]
        colour, solar = np.asarray(state['weights'], float)[:, 1], np.asarray(state['solar'], float)
        if colour.ndim != 1 or solar.shape != colour.shape or not np.isfinite([solar, colour]).all():
            raise ValueError('expected one finite solar irradiance per colour weight')
        if len(solar) <= max(int(r['wl']) for r in plan):
            raise ValueError('fewer wavelengths than runs/states.csv')
        weights = colour * solar
    except (OSError, ValueError, LookupError, TypeError) as exc:
        p.error(f'E_EXPORT: cannot read the solar irradiances and colour weights of {args.state} '
                f'from {args.export}: {exc!r}')
    y = np.zeros(8)
    high = np.zeros_like(y)
    el, az = args.view
    start = time.monotonic()
    for done, r in enumerate(plan, 1):
        wl = int(r['wl'])
        paths = int(r['n' + str(args.sza)]) if args.estimator != 'unguided' else 20000
        cfg = argparse.Namespace(tree=args.tree, albedo=float(r['albedo']), variant='11',
                                 z_obs=0.1, estimator=args.estimator, guide_orders=None, floor_mult=1.,
                                 alpha=0.3, nodes=16, batch=4000, paths={'default': paths}, tag='',
                                 stream=int(r['stream']), out=args.out / args.state)
        for j, seed in enumerate(range(101, 109)):
            cfg.seed = seed
            sweep.init(cfg)
            rec = sweep.cell((wl, args.sza, el, az))
            y[j] += weights[wl] * rec['mean'][0]
            high[j] += weights[wl] * rec['mean'][rec['orders'].index('high')]
        sweep.clear_cache()
        print(f'wl {wl:02d} {done}/{len(plan)} {time.monotonic() - start:.0f}s', file=sys.stderr, flush=True)
    print('state sza elevation azimuth estimator Y standard_error high_fraction')
    print(args.state, args.sza, el, az, args.estimator, y.mean(), y.std(ddof=1) / np.sqrt(len(y)), high.mean() / y.mean())


if __name__ == '__main__':
    main()
