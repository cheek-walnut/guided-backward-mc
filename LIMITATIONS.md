# What the comparisons establish

## Higher scattering orders at 108°

The deep check uses state A at 555.8 nm in the Figure 1 view.
It compares unguided paths with paths pooled across several guides.
The ratio is unguided intensity divided by guided intensity, minus one.
Each uncertainty below is one propagated standard error in percentage points. [View and wavelength](bin/deep_check.py) · [Run summaries](runs/deep_check.csv) · [Pooling calculation](bin/audit.py)

| Contribution at solar zenith angle 108° | Archive column | Difference |
|---|---|---:|
| At least three atmospheric scatterings, no ground reflection | `a3p` | −4.96% (about 2.3 standard errors below zero) |
| At least three atmospheric scatterings, including paths with ground reflection | `high_I` | −3.88% ± 2.44% |
| Total intensity | `I` | −1.68% ± 1.10% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/deep-108-dark.png">
  <img src="docs/figures/deep-108-light.png" alt="Unguided versus guided intensity differences for three scattering contributions at 108 degrees, with one-standard-error whiskers">
</picture>

Points show unguided/guided − 1 and whiskers show one propagated standard error.

The unguided paths use the same transport implementation as the guided paths.
MYSTIC supplies no independent all-order reference for this view at 108°.
The deterministic quadrature tests exactly two atmospheric scatterings with no ground reflection.
It shares the geometry, optics and phase matrices with the historical Monte Carlo.
It cannot resolve the difference in the higher orders. [Quadrature](bin/direct2.py) · [Table 19](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/VALIDATION.md#backward-monte-carlo-reference-1104)

## Observable and geometry

The IPRT E3 comparison checks ground-level $I,Q,U,V$ at 450 nm for unguided transport with a desert dust matrix and molecular absorption.
The sign of circular polarisation remains unresolved.
The comparison reverses the MC sign to match SMART-G, so it tests the magnitude and angular pattern of $V$ under that convention. [Stokes frames and matrix signs](METHOD.md)
The IPRT E4 comparison adds a sulfate layer with its own matrix. Its ground cells test the three-pass guide together with aerosol matrices and four-component transport at 93° and 96°, and unguided transport at 60° and 80°.
Other wavelengths, E3 at 120 km and E3 solar zenith angles of 30°, 87°, 90° and 99° remain untested.
E4 intensity at the ground fails its bias limit at 90°: the MC lies 0.034 ± 0.008 % below SMART-G, for a reason not yet known.
The model omits refraction.
These comparisons cover straight rays, spherical layers, a collimated Sun and a Lambertian surface.
Level heights are measured from the sphere of the given radius, and the lowest level is the ground surface, which also casts the solar shadow. Every archived comparison starts at 0 km. The guide tables start at 0 km too; below that height they repeat their lowest row, which affects only the sampling efficiency.
Clouds, non-spherical geometry and anisotropic reflection are outside their scope; [saddle and ridge worlds](#saddle-and-ridge-worlds) have separate checks. [Estimator and phase matrices](METHOD.md) · [Geometry](gmc/geometry.py)

## External comparisons and sampling uncertainty

The IPRT E1 benchmark compares pure Rayleigh intensity over black ground at 450 nm at solar zenith angles of 93° and 96°.
The E3 four-component checks passed at 93° and 96° and in the daytime checks at 60° and 80°, including the daytime E1 controls. At 80° the first stream missed the Q precision limit, and the check passed after a second stream was pooled. [Verdicts and precision limits](REPRODUCE.md#iprt-phase-iii-e3)
SMART-G supplies the only external E3 reference.
At 96° the unguided path scores have heavy tails, and the median relative standard error of the SMART-G intensity is about 0.68% across the judged cells.
The median reference share of the intensity comparison variance is about 84% in the registered run and 94% after pooling two additional streams.
More MC paths refine the cell estimates, but this reference cannot resolve a bias smaller than its sampling uncertainty.

The E4 four-component checks passed at the ground at 60°, 80°, 93° and 96°. Of the registered extensions, the ground at 30°, 87° and 99° and the 120 km sensor at all eight angles passed too, and the ground at 90° failed in $I$.
The 120 km verdicts cover viewing zenith angles up to 81°. In the limb views set apart from 84° to 89° some groups disagree by more than the stated errors, most of all $U$ at 89° for the Sun at 90° (χ² per cell 35.5 over 19 cells). For the Sun at 96° the largest residual at 86°, 6.8 standard errors in $Q$ at azimuth 10°, is a difference of 0.05% of the intensity. A reference that samples such rare paths too seldom would show this pattern, but the cause was not tested.
E4 has the same single reference and the same reversed sign of $V$.
At the ground the median reference share of the comparison variance is 75–81% per component at 93° and 97–98% at 96°.
The 96° comparison therefore says little about the MC standard errors: it would pass even if they were zero.
Their test there is the agreement of the two streams with each other, with χ² per cell between 0.88 and 1.04. [E4 comparison](REPRODUCE.md#iprt-phase-iii-e4)

For the Figure 1 spectrum, the published MYSTIC comparison reaches 105°.
The deep eight-state luminance results rely on agreement between guides built from the same optics. [E1 configuration](bin/e1.py) · [Guide comparisons in Tables 19 and 20](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/VALIDATION.md#backward-monte-carlo-reference-1104)

At short wavelengths in deep shadow, a few high-weight paths can carry much of the intensity.
A finite sample can miss these paths and underestimate both the mean and its standard error.
Agreement between guide settings is an internal check.
The reported standard errors describe sampling variation.
They exclude uncertainty in optical inputs, layer resolution and surface physics. [Path diagnostics](bin/sweep.py) · [Published finite-sample and layer checks](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/VALIDATION.md#backward-monte-carlo-reference-1104)

## Dr.Jit zones

Zones returns intensity only.
The `Tracer` constructor raises `ValueError` with the following prefixes for unsupported settings.

| Prefix | Rejected settings |
|---|---|
| `E_DRJIT_CONFIG` | `mode='point'`, an odd `nodes` value or one below two, or a supplied `shells` object that is not a `Shells` built from `opt.z` and `opt.radius`. |
| `E_ZONES_UNSUPPORTED` | `geometry` or `alpha_g` set, `stokes=True`, `components=4`, `aerosol_direct=True`, or an aerosol scattering matrix in `opt.aer_matrix`. |
| `E_DRJIT_GUIDE` | A guide in a nonlocal frame, with tables of another shape than the zones grid, with a negative radiance, or with a table entry that is not finite or exceeds 1e30 in magnitude. |
| `E_DRJIT_PROBABILITY` | A mixture probability, survival probability or reference scale outside its allowed range, or one that rounds to zero or infinity in float32, a reference scale below the smallest normal float32, or a floor that is not finite in float32. |
| `E_DRJIT_BACKEND` | A backend other than `'llvm'`, `'cuda'` or `'metal'`, or one that Dr.Jit cannot load on this machine. |
| `E_DRJIT_PHASE_GRID` | Phase-function cosines `opt.mu` that are no longer strictly increasing after rounding to float32. |

`Tracer` keeps a deep copy of the `Config` it receives, optics and guide included, so later changes to those objects do not affect it.
`run` requires the observer to lie below the top level `opt.z[-1]` after rounding to float32 (`E_OBSERVER`); the NumPy path also accepts an observer on that level.
`run` takes integer seeds in [0, 2⁶⁴) (`E_SEED`); `run_rays` also requires unit vectors `up` and `d` (`E_DIRECTION`), each reference scale to be at least the smallest normal float32 (`E_REF`) and each floor to be finite (`E_FLOOR`).

Zones uses guides built on the CPU with `gmc.build.build(opt, kind)`, including for GPU runs.
`gmc.build.cache_dir()` gives the guide cache directory, and `GUIDED_MC_CACHE` sets its parent directory. [Guide builder](gmc/build.py)

With LLVM, runs with the same configuration, seed and offset repeat their float32 path scores on one machine, and the lane loops give byte-identical scores for each path.
The shell shortcuts of `Tracer` also leave the scores unchanged byte for byte when the levels are at least 3 cm apart and the top is at most 200 km; closer levels, or 3 cm levels under a top of about 250 km or more, can reorder in float32, which may change single paths.
CI checks this on Linux x86-64 and macOS arm64.
Wavefront scores match byte for byte when Dr.Jit sums blocks in the same order; otherwise they agreed within a relative 1e-3 per path in the tests.
CI tests LLVM only and does not test CUDA or Metal; before release the README example printed the same values on all three backends. [Loop choices](METHOD.md#drjit-path-sampling)

For state A at 555.8 nm, the five-pass zones estimate on an NVIDIA GPU with CUDA was compared with the archived NumPy estimate for the Figure 1 view at 0.1 km observer height.
At 105° and 108° respectively, zones differed from NumPy by −0.04% and −0.23% in total intensity and by +0.07% and −0.13% for orders three and higher.
All four differences were within 1.12 combined standard errors, with the uncertainty dominated by the archived NumPy estimates.
The two runs used the same guide at 105° and different guides at 108°. [Archived NumPy summaries](runs/figure1.csv)

## Saddle and ridge worlds

Three checks support the results on these worlds.

1. A separate quadrature of single scattering without ground reflection, for a Sun along one of the axes, matches the NumPy estimator within four standard errors, including a ray that leaves the air and enters it again. [Quadrature](gmc/ridge_ref.py) · [Tests](tests/test_worlds.py) The directly lit guide field converges to the same quadrature. [Bake tests](tests/test_drjit_ridge.py)
2. For one view on a ridge, the Dr.Jit kernel with and without a guide agrees with the guided NumPy estimator within four standard errors in every order. The two share the optical inputs, the phase tables and the design of the estimator. [Tests](tests/test_drjit_ridge.py)
3. The kernel was compared with the transport loop of another renderer of this project, which tracks collisions through a majorant and uses no guide. That renderer was given the same ground and layer coefficients through separately written code. [Values](runs/worlds_cells.csv)

The third comparison covers the open patch and the ridge, the Sun 3° and 6° below the horizon, layer coefficients at 430.5 and 555.8 nm, and 240 directions per case.
The observer stands 0.1 km above the origin, the Sun is at azimuth 90° and the ground albedo is 0.3762377272.
The directions combine 24 azimuths from 7.5° in steps of 15° with elevations of −6, −3, −1, 1, 3, 6, 10, 20, 40 and 70°.
The criteria were fixed before the runs. The directions form eight groups: four 90° quadrants of azimuth centred on 0, 90, 180 and 270°, each split into elevations above and below the horizontal. The mean of each group had to agree within 1% including 3.5 standard errors.

| World | Sun | Wavelength | χ² per direction | Largest \|z\| | Median standard error of the difference |
|---|---|---|---|---|---|
| Open saddle | −3° | 430.5 nm | 1.02 | 3.5 | 0.63% |
| Open saddle | −3° | 555.8 nm | 1.00 | 3.8 | 0.46% |
| Open saddle | −6° | 430.5 nm | 0.97 | 3.4 | 0.55% |
| Open saddle | −6° | 555.8 nm | 1.16 | 3.7 | 0.66% |
| Ridge | −3° | 430.5 nm | 0.95 | 3.2 | 0.66% |
| Ridge | −3° | 555.8 nm | 1.06 | 2.9 | 0.50% |
| Ridge | −6° | 430.5 nm | 0.90 | 2.6 | 0.72% |
| Ridge | −6° | 555.8 nm | 1.11 | 3.4 | 0.64% |

All eight cases passed. One case needed a second batch of paths to reach the required precision, as the plan allowed.
The largest observed group difference is 0.28%.
A deliberate change of the cap radius by 30% failed the same criteria, with a χ² per direction of 247.

- The comparison solves a scalar problem: both phase functions, $\tfrac34(1+\mu^2)$ and Henyey–Greenstein with $g=0.8$, came from the aerosol tables. It does not test the Rayleigh matrix of ordinary runs on these worlds.
- Pooled over all 1,920 directions after the fact, the kernel lies below the other renderer by 0.042 ± 0.010% with inverse-variance weights, 0.037 ± 0.014% with equal weights and 0.023 ± 0.016% in the summed radiance. The cause is unknown.
- Multiple scattering with the Sun deeper than 6° below the horizon has not been compared with independent code on these worlds.
- The other renderer and the layer coefficients of this comparison are not distributed, so only its values can be examined here.

These worlds support intensity only, a collimated Sun, a Lambertian ground and no refraction. `Config` refuses `stokes`, `components=4`, `mode='point'` and `aerosol_direct` for them (`E_GEOMETRY`).
The kernel takes a `Ridge`; an open saddle is a `Ridge` with `seam` at least `L`. It refuses aerosol matrices (`E_RIDGE_CONFIG`), and calls above 16 million paths on CUDA (`E_COUNT`).
Guide tables need the Sun at or below the horizontal plane of the origin, and the default axes need it in a symmetry plane.
The table holds one value per cell and node, which leaves rare bright paths when the Sun is far below the horizon. Increase the paths per pixel and check the errors over several seeds there.
The edges of the patch are part of the world: a larger `L` changes the light that arrives over them.

## Replaying a result

The archived spectra can be pooled directly.
A fresh state A simulation requires optical files whose public acquisition is unverified.
The state luminance archive supplies path allocations.
Reproducing individual seed luminances requires fresh transport or the original scores.
Record the optical fingerprints, guide identity, seed, stream, batch size and numerical environment.
Changing the batch size or rebuilding a guide can change the sequence of sampled paths. [Input manifests](runs/inputs/) · [State allocations](runs/states.csv) · [Reproduction instructions](REPRODUCE.md)
