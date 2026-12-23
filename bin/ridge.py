"""Render a one-wavelength picture of the twilight sky over a ridge or an open saddle with the Dr.Jit kernel.

The observer stands above the origin of the world and looks along --view (azimuth from +x towards +y, elevation). The
ground falls away along y and rises along x; the ridge world closes the rise with two parabolic caps. Output: a table of
pixel radiances I/E0 (sr^-1) with standard errors, and a grey picture with a square-root scale up to the 99th percentile.
"""
import argparse
import csv
from pathlib import Path
import struct
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gmc import optics
from gmc.build import PASSES
from gmc.estimator import Config
from gmc.guide_patch import PatchGuide, shadow_axes
from gmc.scene import patch_line_of_sight
from gmc.surface import Ridge

CALL = 2_000_000  # paths per kernel launch


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tree', type=Path, required=True, help='Layer optics, for example examples/layers')
    p.add_argument('--wl', type=int, default=0, help='Wavelength index in the tree (default: 0)')
    p.add_argument('--albedo', type=float, default=0.3, help='Lambertian ground albedo (default: 0.3)')
    p.add_argument('--world', choices=('ridge', 'saddle'), default='ridge',
                   help='ridge: half-width 4800 km with caps beyond 1200 km; saddle: open patch of half-width 1200 km')
    p.add_argument('--sza', type=float, default=96., help='Solar zenith angle at the origin, 90 or more (default: 96)')
    p.add_argument('--sun-az', type=float, choices=(0., 90., 180., 270.), default=90., help='Solar azimuth (default: 90)')
    p.add_argument('--view', type=float, nargs=2, default=(90., 12.), metavar=('AZ', 'EL'), help='Picture centre (default: 90 12)')
    p.add_argument('--fov', type=float, default=70., help='Horizontal field of view in degrees (default: 70)')
    p.add_argument('--size', type=int, nargs=2, default=(96, 54), metavar=('W', 'H'))
    p.add_argument('--spp', type=int, default=256, help='Paths per pixel (default: 256)')
    p.add_argument('--guide', choices=tuple(PASSES), default='guided-5pass')
    p.add_argument('--shadow-step', type=float, default=5.,
                   help='Height step in km between guide nodes along the shadow edge, at least 1/64 of the atmosphere (default: 5)')
    p.add_argument('--table', type=Path, help='Guide table file: read if it exists, else baked with --guide and --shadow-step and written')
    p.add_argument('--backend', choices=('llvm', 'cuda', 'metal'), default='llvm')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--out', type=Path, required=True, help='Output folder; receives ridge.csv and ridge.png')
    return p


def camera(a, jitter):
    """Unit directions (3, W H), row-major from the top left; jitter (2, W H) in [0, 1) places each ray in its pixel."""
    w, h = a.size
    pixel = np.arange(w*h)
    f = np.tan(np.radians(a.fov)/2)
    x, y = (2*(pixel % w + jitter[0])/w - 1)*f, (1 - 2*(pixel//w + jitter[1])/h)*f*h/w
    az, el = np.radians(a.view)
    forward = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
    right = np.array([np.sin(az), -np.cos(az), 0.])
    d = forward[:, None] + x*right[:, None] + y*np.cross(right, forward)[:, None]
    return d/np.linalg.norm(d, axis=0)


def write_png(path, grey):
    rows = np.pad(np.round(255*np.clip(grey, 0, 1)).astype(np.uint8), ((0, 0), (1, 0)))  # filter byte 0 before each row

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

    header = struct.pack('>IIBBBBB', grey.shape[1], grey.shape[0], 8, 0, 0, 0, 0)
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(rows.tobytes(), 9))
                     + chunk(b'IEND', b''))


def main():
    p = parser()
    a = p.parse_args()
    n = a.size[0]*a.size[1]
    if (min(a.size) < 1 or a.spp < 2 or n > CALL or n*a.spp > 2**32 or not 0 < a.fov < 180 or not 90 <= a.sza < 180
            or not 0 <= a.seed < 2**64 or not np.isfinite(a.view).all() or abs(a.view[1]) > 90):
        p.error('expected a picture of at most 2,000,000 pixels, at least 2 paths per pixel, at most 2^32 paths, '
                'a field of view below 180 degrees, a solar zenith angle from 90 to below 180 degrees, '
                'a view elevation from -90 to 90 degrees and a seed from 0 to below 2^64')
    try:
        from gmc_drjit.ridge.bake import backend, bake, load_table, save_table
        from gmc_drjit.ridge.estimator import Tracer
    except ModuleNotFoundError as error:
        raise SystemExit(f'E_DRJIT: install the drjit extra first ({error})') from error
    try:
        a.out.mkdir(parents=True, exist_ok=True)
        opt = optics.load(a.tree, a.wl, a.albedo)
        world = Ridge(opt.z) if a.world == 'ridge' else Ridge(opt.z, L=1200.)
        sun, eye, _ = patch_line_of_sight(a.sza, a.sun_az)
        tick = time.perf_counter()
        stored = a.table is not None and a.table.exists()
        if stored:
            guide = load_table(a.table, opt, world, sun)
        else:
            guide = bake(backend(a.backend), PatchGuide(opt, world, sun, *shadow_axes(world, sun, a.shadow_step)), a.guide)
            if a.table:
                save_table(a.table, guide)
        print(f'guide table ({guide.kind}) {"read" if stored else "baked"}: {guide.n_nodes} nodes, {time.perf_counter()-tick:.1f} s')
        centre = camera(a, np.full((2, n), .5))
        ref = guide.radiance(np.broadcast_to(eye, (n, 3)), centre.T, sun)
        if not (ref > 0).any():
            raise ValueError('E_GUIDE_FIELD: the table is dark in every pixel')
        ref = np.maximum(ref, 1e-3*np.median(ref[ref > 0])).astype('f4')
        tracer = Tracer(Config(opt, sun, eye, centre[:, 0], geometry=world, guide=guide, ref=float(ref.max()),
                               floor=1e-3*float(ref.max()), alpha_g=.3), a.backend)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(2) from error
    rng = np.random.default_rng(a.seed)
    total, square, done, tick = np.zeros(n), np.zeros(n), 0, time.perf_counter()
    while done < a.spp:
        k = min(CALL//n, a.spp-done)
        d = np.concatenate([camera(a, rng.random((2, n))) for _ in range(k)], axis=1)
        scale = np.tile(ref, k)
        scores, _ = tracer.run_rays(eye.astype('f4'), .1, np.ascontiguousarray(d.astype('f4')), scale, a.seed,
                                    offset=done*n, floor=1e-3*scale)
        block = scores[:, 0].astype(float).reshape(k, n)
        total += block.sum(0)
        square += (block**2).sum(0)
        done += k
    mean = total/done
    se = np.sqrt(np.maximum(square/done - mean**2, 0)/(done-1))
    seconds = time.perf_counter()-tick
    azimuth, elevation = np.degrees(np.arctan2(centre[1], centre[0])) % 360, np.degrees(np.arcsin(centre[2]))
    with (a.out/'ridge.csv').open('w', newline='') as f:
        table = csv.writer(f, lineterminator='\n')
        table.writerow(('column', 'row', 'azimuth_deg', 'elevation_deg', 'I_per_E0_sr', 'standard_error'))
        table.writerows((i % a.size[0], i//a.size[0], f'{azimuth[i]:.4f}', f'{elevation[i]:.4f}', f'{mean[i]:.6e}', f'{se[i]:.3e}')
                        for i in range(n))
    top = np.quantile(mean, .99)
    write_png(a.out/'ridge.png', np.sqrt(mean/top if top > 0 else mean).reshape(a.size[1], a.size[0]))
    lit = mean > 0
    print(f'{n*done} paths in {seconds:.1f} s; median relative standard error {100*np.median(se[lit]/mean[lit]):.1f} %')
    print(f'wrote {a.out/"ridge.csv"} and {a.out/"ridge.png"}')


if __name__ == '__main__':
    main()
