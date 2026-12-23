# Backward Monte Carlo reference for twilight radiance

This code traces light paths backward from an observer through an atmosphere of uniform layers.
The layers are spherical shells, or they follow a saddle-shaped or ridge-shaped ground.
It estimates sky intensity per unit incident solar irradiance, $I/E_0$, in sr⁻¹.
It can also report the linear and circular polarisation components $Q/E_0$, $U/E_0$ and $V/E_0$.
An approximate radiance field guides the sampling of rare paths in deep twilight.
The solver reads the same layer optics used in the sosfuse2 comparisons.
It computes an independent transport solution without importing sosfuse2. [Transport equations](METHOD.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/guide-efficiency-dark.png">
  <img src="docs/figures/guide-efficiency-light.png" alt="Sampling efficiency at 105 and 108 degrees for the unguided estimator and the one-pass and five-pass guides">
</picture>

In the archived 555.8 nm runs, the five-pass guide was about 2,900 times as efficient as the unguided estimator at 105° and about 6,600 times as efficient at 108°.
Efficiency is $1 / [(\mathrm{SE}(I)/I)^2 t_{\mathrm{CPU}}]$ for the pooled total intensity $I$ and the summed sampling CPU seconds $t_{\mathrm{CPU}}$.
These factors count sampling CPU time only; building the guide is a separate one-time cost for each state and wavelength.
Earlier work on backward twilight Monte Carlo and on guided sampling is listed under [Related methods](METHOD.md#related-methods).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/mystic-agreement-dark.png">
  <img src="docs/figures/mystic-agreement-light.png" alt="MYSTIC and backward Monte Carlo intensity differences with combined standard errors at five solar zenith angles">
</picture>

The panels show state A MYSTIC/MC − 1 with bands at ±1 and ±2 combined standard errors around zero and a short line for the weighted mean, using [MYSTIC values from sosfuse2 v1.10.5 docs/validation (CC0)](https://github.com/cheek-walnut/sosfuse2/tree/v1.10.5/docs/validation).
The inverse-variance weighted mean differences range from −0.22% to −0.02% across the five solar zenith angles, each within 1.6 standard errors of zero (largest 1.50, at 93°), with χ²/N from 0.75 to 1.08.

Engine comparison in [sosfuse2 v1.10.5 docs/VALIDATION.md Figure 1](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/VALIDATION.md#L12-L19).

**Validation.** The IPRT E1 benchmark checks pure Rayleigh intensity against SMART-G.
In IPRT E3, unguided ground-level $I,Q,U,V$ for desert dust with molecular absorption at 450 nm passed the comparison with published SMART-G values at solar zenith angles of 93° and 96° using the opposite sign for MC $V$.
Daytime checks at 60° and 80° passed for E3 and the Rayleigh-only E1 control; at 80° the E3 check needed a second stream to meet its precision limit. [E3 results and reproduction](REPRODUCE.md#iprt-phase-iii-e3)
IPRT E4 adds a stratospheric sulfate layer and asks for $I,Q,U,V$ at the ground and at 120 km, for eight solar zenith angles from 30° to 99°, 19 viewing zenith angles and 19 azimuths. Its ground-level $I,Q,U,V$ passed the same limits against SMART-G at 60°, 80°, 93° and 96°, again with the opposite sign for MC $V$; at 93° and 96° the paths are guided. The other ground angles and all eight angles from 120 km passed too, except the ground at 90°, where the MC intensity is 0.034 ± 0.008 % lower than SMART-G and misses the bias limit. [E4 results and reproduction](REPRODUCE.md#iprt-phase-iii-e4)
Refraction, wavelengths other than 450 nm and the remaining E3 angles are untested, and at 96° the statistical errors of SMART-G dominate the E4 comparison. [Evidence and limits](LIMITATIONS.md)

MYSTIC provides an external intensity comparison for the Figure 1 view through a solar zenith angle of 105°.
At 108°, the unguided check on orders three and higher covers one wavelength and one view.
There is no independent all-order reference for that case.

**Try it offline.** Run these commands from the source root with Python and NumPy installed.
The first pools the archived run summaries in under one CPU-second.
The second traces 4,000 new paths through the synthetic atmosphere with the unguided option (`unguided`).
Its sampling cost is about 0.1 CPU-second on a fresh run. [Requirements](pyproject.toml) · [Output and timing](REPRODUCE.md#offline-checks)

```sh
python bin/audit.py
python bin/sweep.py --tree examples/layers --albedo 0.3 --wl 0 --sza 93 \
  --view 20.25:0.5 --estimator unguided --paths 4000 --seed 7 --out work/example
```

The first command recovers the 180 Figure 1 radiances from 330 summaries.
A new Figure 1 simulation requires the state A optical files.
This distribution supplies their fingerprints. [Run summaries](runs/figure1.csv) · [Input manifest](runs/inputs/state_A.sha256)

Figure 3(d) compares photopic luminance across atmospheric states.
Table 22 uses the Monte Carlo samples from Table 20 with a refined engine grid.
An earlier Table 19 check also used a guide derived from engine output.
That field changes the sampling probabilities alone. [Why the guide preserves the expectation](METHOD.md#why-the-guide-preserves-the-expectation) · [Reproduction instructions](REPRODUCE.md) · [Published figures and tables](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/VALIDATION.md#backward-monte-carlo-reference-1104)

## Optional Dr.Jit estimator

`gmc_drjit.zones` runs the NumPy segment estimator in Dr.Jit and returns intensity only.
`Tracer` takes a `gmc.estimator.Config` and uploads the optics and guide tables to the device once. [Sampling method](METHOD.md#drjit-path-sampling) · [Supported settings](LIMITATIONS.md#drjit-zones)

Run the installation command and the Python example from the source root.

```sh
pip install ".[drjit]"
```

The `drjit` extra installs `drjit==1.5.0` and is optional for NumPy runs.
Dr.Jit 1.5.0 is published as wheels only, for macOS on Apple silicon, Linux on x86-64 and aarch64, and Windows on x86-64; elsewhere, including Intel macOS, the extra does not install. [Dr.Jit 1.5.0 files](https://pypi.org/project/drjit/1.5.0/#files)
The default backend, `'llvm'`, uses the LLVM JIT on the CPU and needs the libLLVM shared library.
Dr.Jit searches the standard locations for libLLVM, or you can set `DRJIT_LIBLLVM_PATH` to the library file.
Use `'cuda'` for an NVIDIA GPU with the NVIDIA driver, or `'metal'` for an Apple GPU on macOS.
CI runs the zones tests on LLVM with CPython 3.12 on ubuntu-24.04 (x86-64) and macos-15 (arm64).
CUDA and Metal are outside CI coverage; the example below printed the same values on LLVM, CUDA and Metal before release.
On two test machines the tracer sampled paths 4–29 times as fast as one NumPy worker on one CPU thread, 20–350 times on 10 or 22 threads and 250–4,900 times on the GPU, depending on the case. [Speedups, intervals and conditions](PERFORMANCE.md)

```python
import numpy as np

from gmc import build, optics
from gmc.estimator import Config, ORDERS
from gmc.scene import line_of_sight
from gmc_drjit.zones.estimator import Tracer, DEFAULT_LOOP

opt = optics.load("examples/layers", wl_index=0, albedo=0.3)
guide = build.build(opt, "guided-5pass")
sun, x0, d0 = line_of_sight(opt, sza=93)
ref = float(guide.radiance(x0[None], d0[None], sun)[0])
cfg = Config(opt, sun, x0, d0, guide=guide, ref=ref, floor=ref * 1e-3)
tracer = Tracer(cfg, backend="llvm")
scores, stats = tracer.run(count=4000, seed=7, loop=DEFAULT_LOOP)

means = scores.mean(axis=0, dtype=np.float64)
errors = scores.std(axis=0, dtype=np.float64, ddof=1) / np.sqrt(len(scores))
for order, mean, se in zip(ORDERS, means, errors):
    print(f"{order}: {mean:.6g} ± {se:.2g}")
```

`scores` is a float32 array of shape `(count, 6)` with columns `total`, `a1`, `a2`, `a3p`, `g12` and `g3p`.
The example prints the mean and one standard error for each column. [Reading the scores](METHOD.md#reading-the-scores)
Its first run builds and caches the five-pass guide, about half a CPU-minute for this atmosphere; later runs read the cached guide.
`stats` is a dictionary that includes the segment count.

## Saddle and ridge worlds

`gmc.surface` replaces the sphere by a curved ground $z=f(x,y)$ on a square patch, with an atmosphere that depends only on the vertical height above it.
`Saddle` is $f=x^2/a^2-y^2/b^2$, whose principal radii of curvature at the origin are 6,371 km by default.
`Ridge` continues it beyond $|x|=1200$ km with parabolic caps. [Geometry and sampling](METHOD.md#saddle-and-ridge-worlds) · [Checks and limits](LIMITATIONS.md#saddle-and-ridge-worlds)

With the `drjit` extra, this command bakes a guide table and renders a small picture of the twilight at a solar zenith angle of 96°, in under a minute on a ten-core desktop CPU:

```sh
python bin/ridge.py --tree examples/layers --out work/ridge
```

It writes the radiance and standard error of each pixel to `ridge.csv` and a grey picture to `ridge.png`.
`--world saddle` renders the open patch, and `--backend cuda` or `metal` uses a GPU. [Runner](bin/ridge.py)

In `gmc.estimator.Config`, set `geometry` to the world and use `gmc_drjit.ridge.estimator.Tracer` for a `Ridge`, or `gmc.estimator.run` for either world.

## Licence and data

The source code, the run summaries and allocations under `runs/`, the input fingerprints and the synthetic example under `examples/layers/` are distributed under the [MIT licence](LICENSE).
External optical inputs, reference spectra, benchmark files and archived guide fields are not included. [Data sources and terms](DATA_RIGHTS.md) gives where to obtain each one, its terms and the fingerprint to check it against.
