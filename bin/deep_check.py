"""Replay a 555.8 nm run from the earlier unguided and guided comparison."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gmc import optics
from gmc.build import load_field
from gmc.methods import estimator_name
from gmc.sampling import roulette_reference
from gmc.scene import line_of_sight
from historical import estimator
from historical.guide import Guide

# The historical key used the character code of each method's last letter or digit.
SEED_WORDS = {'unguided': 49, 'guided-1pass': 97, 'guided-5pass': 115, 'engine-moments': 98}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tree', required=True, help='State A optical input directory')
    p.add_argument('--sza', type=int, required=True, help='Solar zenith angle in degrees')
    p.add_argument('--estimator', type=estimator_name, choices=sorted(SEED_WORDS), required=True,
                   help='Estimator of the archived row')
    p.add_argument('--alpha', type=float, default=0.3, help='Analogue share of the guided mixtures (default: 0.3)')
    p.add_argument('--paths', type=int, required=True, help='Path count of the archived row')
    p.add_argument('--seed', type=int, required=True, help='Seed of the archived row')
    p.add_argument('--batch', type=int, default=4000, help='Paths per batch (default: 4000)')
    p.add_argument('--field', type=Path, help='Baked L and C arrays from the original run (required for engine-moments)')
    args = p.parse_args()
    if args.paths < 2 or args.batch < 1:
        p.error('E_PATHS: at least two paths and a positive batch size are required')
    opt = optics.load(args.tree, 12, 0.3762377272)
    sun, x, d = line_of_sight(opt, args.sza)
    guide = None
    if args.estimator != 'unguided':
        guide = Guide(opt, frame='global' if args.estimator == 'engine-moments' else 'local')
        if args.field:
            load_field(guide, args.field)
        elif args.estimator == 'engine-moments':
            p.error('engine-moments requires --field from the engine-moment guide')
        else:
            guide.bake()
            for _ in range(5 if args.estimator == 'guided-5pass' else 1):
                guide.C = guide.project()
                guide.bake()
    ref = roulette_reference(guide, x, d, sun)
    cfg = estimator.Config(opt, sun, x, d, guide=guide, alpha_s=args.alpha, alpha_d=args.alpha,
                           ref=ref, floor=0.001 * ref if guide else 0)
    rng = np.random.default_rng([args.seed, args.sza * 100, SEED_WORDS[args.estimator]])
    total = np.zeros(len(estimator.ORDERS) + 1)
    squares = np.zeros_like(total)
    capped = 0
    for i in range(0, args.paths, args.batch):
        s, stats = estimator.run(cfg, min(args.batch, args.paths - i), rng)
        s = np.column_stack((s, s[:, 3] + s[:, 5]))
        total += s.sum(0)
        squares += (s * s).sum(0)
        capped += stats['capped']
    mean = total / args.paths
    se = np.sqrt(np.maximum(0, squares / args.paths - mean * mean) / (args.paths - 1))
    print('order mean se')
    for order, value, error in zip((*estimator.ORDERS, 'high'), mean, se):
        print(order, value, error)
    print('capped paths', capped)


if __name__ == '__main__':
    main()
