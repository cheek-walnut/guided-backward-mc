"""Second-order radiance (two atmospheric scatterings, no ground reflection) by deterministic nested quadrature.

No random numbers, no proposal densities, no roulette: view-segment nodes x direction cells x second-segment nodes, with
the same geometry, optics and polarised phase matrices as the Monte Carlo. It checks the Monte Carlo's order-2 column.

    direct2.py --tree DIR --out DIR --sza 108 [--view-nodes 96] [--elevation-subdivisions 4] [--azimuth-cells 96]
               [--second-nodes 32]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gmc import optics, phase
from gmc.scene import line_of_sight
from historical.geometry import Shells
from historical.guide import EL_EDGES, lit, local_frame, strata, sun_transmittance


def quadrature_nodes(sh, opt, x, d, n):
    ray = sh.trace(x, d)
    cum_e, c_e = ray.cumulative(opt.ext)
    cum_s, c_s = ray.cumulative(opt.sca_total)
    edges = strata(ray, cum_s, c_s, n)
    t = 0.5 * (edges[:, 1:] + edges[:, :-1])
    tau, k = ray.partial(cum_e, c_e, t)
    layer = np.minimum(sh.layer[k], sh.n - 1)
    pos = x[:, None, :] + (t - ray.t0[:, None])[..., None] * d[:, None, :]
    return pos, np.diff(edges, axis=1) * opt.sca_total[layer] * np.exp(-tau), layer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sza', type=float, required=True, help='solar zenith angle in degrees')
    parser.add_argument('--view-nodes', '--n1', type=int, default=96,
                        help='quadrature nodes on the view segment, an even number (default: 96)')
    parser.add_argument('--elevation-subdivisions', '--sub', type=int, default=4,
                        help='direction cells per elevation interval of the guide grid (default: 4)')
    parser.add_argument('--azimuth-cells', '--az', type=int, default=96, help='direction cells in azimuth (default: 96)')
    parser.add_argument('--second-nodes', '--n2', type=int, default=32,
                        help='quadrature nodes on each second segment, an even number (default: 32)')
    parser.add_argument('--tree', type=Path, required=True,
                        help='state A optical input directory; the calculation uses wavelength index 12 (555.8 nm)')
    parser.add_argument('--out', type=Path, required=True, help='output directory; one JSON per resolution')
    args = parser.parse_args()
    if any(n < 2 or n % 2 for n in (args.view_nodes, args.second_nodes)):
        parser.error('E_STRATA: view and second node counts must be positive and even')
    if min(args.elevation_subdivisions, args.azimuth_cells) < 1:
        parser.error('E_CELLS: direction cell counts must be positive')
    opt = optics.load(args.tree, 12, 0.3762377272)
    sun, x0, d0 = line_of_sight(opt, args.sza)
    sh = Shells(opt.z, opt.radius)
    frac_layer = opt.sca / np.maximum(opt.sca_total, 1e-300)[:, None]
    t0 = time.time()
    p1, w1, layer1 = quadrature_nodes(sh, opt, x0[None], d0[None], args.view_nodes)
    p1, w1, layer1 = p1[0], w1[0], layer1[0]
    el = np.concatenate([np.linspace(EL_EDGES[i], EL_EDGES[i + 1], args.elevation_subdivisions, endpoint=False) for i in range(len(EL_EDGES) - 1)] + [[90.0]])
    sin_edges = np.sin(np.deg2rad(el))
    sin_centres, sin_width = 0.5 * (sin_edges[1:] + sin_edges[:-1]), np.diff(sin_edges)
    az = (np.arange(args.azimuth_cells) + 0.5) * 2 * np.pi / args.azimuth_cells - np.pi
    sin_elevation, azimuth = np.meshgrid(sin_centres, az, indexing='ij')
    solid_angle = (sin_width[:, None] * np.full((1, args.azimuth_cells), 2 * np.pi / args.azimuth_cells)).ravel()
    sin_elevation, azimuth = sin_elevation.ravel(), azimuth.ravel()
    cos_elevation = np.sqrt(1 - sin_elevation * sin_elevation)
    total, by_height = 0.0, []
    e_i = np.array([[1.0, 0.0, 0.0]])
    for i in range(args.view_nodes):
        up, ex, ey = local_frame(p1[i][None], sun)
        d1 = sin_elevation[:, None] * up + cos_elevation[:, None] * (np.cos(azimuth)[:, None] * ex + np.sin(azimuth)[:, None] * ey)
        m = len(d1)
        a1 = phase.row_times_mueller(np.broadcast_to(e_i, (m, 3)), opt, frac_layer[layer1[i]][None], -d1, np.broadcast_to(-d0, (m, 3))) / phase.FOUR_PI
        val = np.zeros(m)
        for s in range(0, m, 3000):
            sl = slice(s, s + 3000)
            pos, w2, layer2 = quadrature_nodes(sh, opt, np.broadcast_to(p1[i], (len(d1[sl]), 3)), d1[sl], args.second_nodes)
            ts = sun_transmittance(sh, opt.ext, pos, sun, lit(pos, sun, sh.rho[0]))
            r, c = np.nonzero(ts > 0)
            if len(r):
                z = phase.row_times_mueller(a1[sl][r], opt, frac_layer[layer2[r, c]], np.broadcast_to(-sun, (len(r), 3)), -d1[sl][r])
                np.add.at(val[sl], r, w2[r, c] * ts[r, c] * z[:, 0] / phase.FOUR_PI)
        part = w1[i] * (val * solid_angle).sum()
        total += part
        by_height.append((float(np.linalg.norm(p1[i]) - opt.radius), part))
    rec = {'sza': args.sza, 'n1': args.view_nodes, 'sub': args.elevation_subdivisions, 'az': args.azimuth_cells, 'n2': args.second_nodes, 'second_order': total, 'seconds': time.time() - t0, 'by_height': by_height}
    out = args.out
    sza = int(args.sza) if args.sza == int(args.sza) else args.sza
    out.mkdir(parents=True, exist_ok=True)
    (out / f'sza{sza}_n{args.view_nodes}_s{args.elevation_subdivisions}_a{args.azimuth_cells}_m{args.second_nodes}.json').write_text(json.dumps(rec))
    print(f"sza {args.sza:g} n1 {args.view_nodes} sub {args.elevation_subdivisions} az {args.azimuth_cells} n2 {args.second_nodes}: second order {total:.5e}  ({rec['seconds']:.0f} s)")


if __name__ == '__main__':
    main()
