# Changelog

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
