"""IPRT phase III E1 grid and seed schedules. Supply the 450 nm Rayleigh profile."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gmc import build, estimator, optics
from gmc.methods import run_files
from gmc.sampling import roulette_reference
from gmc.scene import line_of_sight

E1_SEED = 0x1352909  # First entropy word of the archived E1 benchmark.
VZA = [0, 9, 18, 26, 34, 41, 48, 54, 60, 65, 70, 74, 78, 81, 84, 86, 88, 89, 90]
GUIDED = [(0, 0), (34, 0), (60, 0), (60, 90), (60, 180), (84, 0), (84, 180),
          (89, 0), (89, 180), (78, 0), (81, 0), (86, 0), (88, 0), (84, 90),
          (78, 180), (90, 0), (90, 90), (90, 180)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tau', required=True, type=Path, help='Rayleigh optical-depth profile at 450 nm')
    parser.add_argument('--sza', type=int, choices=[93, 96], required=True, help='Solar zenith angle in degrees')
    parser.add_argument('--view', type=int, nargs=2, metavar=('VZA', 'VAA'), help='Run one direction instead of the grid')
    parser.add_argument('--guided', action='store_true',
                        help='Use the five-pass guide and its 18 directions instead of the unguided 361-direction grid')
    parser.add_argument('--out', type=Path, help='Write one JSON per direction under unguided/ or guided-5pass/')
    args = parser.parse_args()
    print('input file\n' + str(args.tau), flush=True)
    opt = optics.rayleigh(args.tau, wavelength_nm=450)
    guide = build.build(opt, 'guided-5pass') if args.guided else None
    grid = GUIDED if args.guided else [(v, a) for v in VZA for a in range(0, 181, 10)]
    batch = 4000 if args.guided else 20000
    count = 2000000 if args.sza == 96 and not args.guided else 1000000
    print('vza vaa paths pi_I_over_E0 se events cpu_seconds')
    for vza, vaa in ([args.view] if args.view else grid):
        start = time.process_time()
        sun, x, d = line_of_sight(opt, args.sza, 0, 90 - vza, vaa)
        ref = roulette_reference(guide, x, d, sun)
        cfg = estimator.Config(opt, sun, x, d, guide=guide, ref=ref, floor=0.001 * ref if guide else 0)
        key = [E1_SEED] + ([2] if guide else []) + [args.sza, vza, vaa]
        rng = np.random.default_rng(key)
        s1 = np.zeros(len(estimator.ORDERS))
        s2 = np.zeros_like(s1)
        events = 0
        for i in range(0, count, batch):
            scores, stats = estimator.run(cfg, min(batch, count - i), rng)
            s1 += scores.sum(0)
            s2 += (scores * scores).sum(0)
            events += stats['events']
        mean = s1[0] / count
        se = np.sqrt(max(0, s2[0] / count - mean**2) / (count - 1))
        print(vza, vaa, count, np.pi * mean, np.pi * se, events, round(time.process_time() - start, 2), flush=True)
        if args.out:
            method = 'guided-5pass' if args.guided else 'unguided'
            relative = f'sza{args.sza}/vza{vza}_vaa{vaa}.json'
            existing = run_files(args.out, method, relative)
            path = existing[0] if existing else args.out / method / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {'sza': args.sza, 'vza': vza, 'vaa': vaa, 'paths': count, 'estimator': method,
                          'orders': ['total'], 'mean': [mean], 'se': [se], 'events': events}
            tmp = path.with_suffix(f'.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(record) + '\n')
            tmp.replace(path)


if __name__ == '__main__':
    main()
