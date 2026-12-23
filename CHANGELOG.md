# Changelog

## Unreleased

- The archived E4 cells now cover every registered angle at the ground and at 120 km. All pass except the ground at 90°, where the MC intensity lies 0.034 ± 0.008 % below SMART-G and misses the bias limit; unguided transport shows the same offset. The verdict at 60°, 80°, 93° and 96° is unchanged. [E4 comparison](REPRODUCE.md#iprt-phase-iii-e4)

## 0.6.0

Add saddle and ridge worlds: an atmosphere of uniform layers over a curved ground on a finite patch. [Worlds](README.md#saddle-and-ridge-worlds)

- `gmc.surface` has `Saddle` and `Ridge`, and `Config.geometry` selects one for the NumPy estimator.
- `gmc_drjit.ridge` bakes a guide table for a `Ridge` and traces guided paths in one kernel. `Config.alpha_g` guides ground reflections there.
- `gmc.ridge_ref` computes single scattering by a separate quadrature.
- `bin/ridge.py` renders a small picture, and `runs/worlds_cells.csv` holds a comparison with another renderer. [Checks and limits](LIMITATIONS.md#saddle-and-ridge-worlds)

Spherical scores are unchanged byte for byte with NumPy and with the zones tracer on LLVM.

The project is now called guided-backward-mc; it was spherical-backward-mc. The import names `gmc` and `gmc_drjit` stay.

- Uninstall `spherical-backward-mc` before installing this version: both packages own the same import folders.
- The installed examples, runs, tests and scripts are under `share/guided-backward-mc`.
- `GUIDED_MC_CACHE` replaces `SPHERICAL_MC_CACHE`, which still works in this version with a warning.
- The default guide cache is `~/.cache/guided-backward-mc`. Guides in the old folder are not read; they are built again when needed.

## 0.5.0

Add the IPRT E4 comparison: desert dust below 3 km and sulfate at 20–21 km, each with its own scattering matrix. [E4 comparison](REPRODUCE.md#iprt-phase-iii-e4)

- `optics.layers` takes one or two `AerosolBox` objects.
- `e3.py` runs the cases `e4` (ground) and `e4_toa` (sensor at 120 km), and E4 cells can use a guide and another batch size. E1 and E3 cells are unchanged.
- `e3_inputs.py --set e4` extracts the E4 inputs.
- `judge_e3.py` compares the cells with the registered streams, path counts, batch and estimator. Other selections, such as three pooled streams of E3 at 96°, are now labelled as diagnostics and exit with status 4. It also names every component that fails an agreement check. The registered E1 and E3 verdicts are unchanged.

## 0.4.0

The lane loops of the zones tracer take four shortcuts through the atmospheric shells, which matter most for atmospheres with many layers.
They are on by default and leave every score unchanged byte for byte for levels at least 3 cm apart; `Tracer` accepts `skip_empty_prefix`, `stream_masses`, `packet_cursor` and `packet_sun` as keywords to switch each of them off. [Performance](PERFORMANCE.md) still gives the 0.3.1 timings.

Fixes:

- The NumPy estimator cast the solar shadow from the sphere at height zero. An atmosphere whose lowest level lies below zero lost part of its twilight; the shadow now starts at the lowest level. Atmospheres that start at 0 km or above are unaffected. Sweep cells of an affected atmosphere need a fresh output directory, because a resumed sweep reads old cells back; its guides are built anew.
- `gmc.estimator.run` stored the shells of its first run in the caller's `Config`, and a copy of that `Config` with other levels kept using them. The `Config` is now left as it was.
- The zones path range check could wrap for NumPy integers and reuse random streams. `count` and `offset` must now be integers.
- `Tracer` now checks the optical coefficients again when it copies the `Config`, and rejects guides with negative radiance (`E_DRJIT_GUIDE`).
- `sweep.py` gave views less than 0.01° apart the same random stream, and refused two views that agree in their first six digits. Views off the 0.01° grid now enter the key and the file name exactly; keys and names on the grid are unchanged.
- `state_case.py` rejects an export whose solar irradiances do not match the colour weights, `speed.py summarize` rejects a file without rows, and `e3.py --collect` rejects `--stream`, which it ignored.
- `run_rays` rejects `up` and `d` that are not unit vectors (`E_DIRECTION`), `line_of_sight` rejects angles that are not finite (`E_VIEW`), and every `Optics` needs a finite positive radius (`E_OPTICS`). These inputs gave wrong or zero radiances before.

`gmc_drjit.zones.estimator` now holds only `Tracer` and `DEFAULT_LOOP`; its internal functions moved to `segment`, `loops`, `bookkeeping` and `settings` beside it.
With default settings the NumPy scores are unchanged.
The tests now compare the default transport with closed forms, and the zones loop comparisons at 108° use enough paths to contain nonzero scores.
Two rounded figures in the E3 table and the stated bound on the MYSTIC differences are corrected.

## 0.3.1

`bin/speed.py` times the NumPy estimator and the optional Dr.Jit zones tracer on the same case and summarises the timings with paired bootstrap intervals. [Performance](PERFORMANCE.md) gives the measured speedups on two machines, and `runs/speed.csv` holds the per-replicate records behind them.
The tangent-path test of the zones event sampler now builds a last stratum below one ticket, so it checks the reserved ticket again.
The transport code is unchanged; `bin/audit.py` output is bit-for-bit identical to 0.3.0.

## 0.3.0

The optional `gmc_drjit.zones` package adds `gmc_drjit.zones.estimator.Tracer` for LLVM, CUDA and Metal.
The `drjit` extra installs `drjit==1.5.0`.
The tracer returns float32 intensity scores and defaults to the `'refill:65536'` loop. [Usage example](README.md#optional-drjit-estimator)
It rejects point scoring, odd node counts or counts below two, and supplied shells that do not match the optical levels.
It also rejects Stokes output, four-component transport, direct aerosol scoring, aerosol scattering matrices, incompatible guides, invalid sampling probabilities or reference scales, and phase-function grids that float32 cannot resolve. [Error codes](LIMITATIONS.md#drjit-zones)
CI runs the zones tests on LLVM only.
CUDA and Metal are outside CI coverage; the README example printed the same values on LLVM, CUDA and Metal.
The NumPy transport code is unchanged, and `bin/audit.py` produces bit-for-bit identical output to 0.2.1.
`sweep.py` now checks `--alpha`, `--nodes` and `--floor-mult` and the range of `--sza` before it builds any guide, as the 0.2.1 notes already stated; earlier, these settings were rejected only when the first cell started.
`figures.py --help` describes `--theme`.

## 0.2.1

`sweep.py` checks its arguments before any cell starts.
Rejected arguments, unreadable input files and inputs refused with an `E_` code end the run with exit status 2 and the cause on the last line of standard error; cells already written are kept.
`sweep.py` now rejects an empty list item, a path count that is not an integer and lists that name the same cell twice. Earlier versions skipped or truncated them.
A parallel `sweep.py` run no longer waits indefinitely when a solar zenith angle has no path count.
`state_case.py` reports an unusable `--export` before transport starts, and `e3_inputs.py` and `audit_e1.py` name the missing netCDF4 package instead of raising a traceback.
Every script in `bin/` describes itself and its options in `--help`.
The transport code in `gmc/` is unchanged.

## 0.2.0

Add four-component Stokes output and six-element aerosol scattering matrices.
`optics.layers` combines Rayleigh scattering and molecular absorption with a uniform aerosol layer specified by `AerosolBox`.
Add the IPRT E3 input, transport and comparison tools and the archived cell means and standard errors for E3 and its daytime E1 controls.
Add light and dark figures for the archived twilight comparisons and a script to regenerate them.
With default settings the intensity calculation is unchanged: the audit output and the means and standard errors of the README example are bit-for-bit identical to 0.1.0 under the same Python and NumPy versions.
Aerosol matrices with nonzero $P_{34}$ require `components=4`.

## 0.1.0

First source distribution of the spherical backward Monte Carlo reference.
It includes the transport estimators, the archived run summaries for the
twilight comparisons, and a synthetic atmosphere for offline checks.
