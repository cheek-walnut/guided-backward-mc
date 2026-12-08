# Backward Monte Carlo reference for twilight radiance

This code traces light paths backward from an observer through homogeneous spherical shells.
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
The inverse-variance weighted mean differences range from −0.22% to −0.02% across the five solar zenith angles, each within 1.5 standard errors of zero, with χ²/N from 0.75 to 1.08.

Engine comparison in [sosfuse2 v1.10.5 docs/VALIDATION.md Figure 1](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/VALIDATION.md#L12-L19).

**Validation.** The IPRT E1 benchmark checks pure Rayleigh intensity against SMART-G.
In IPRT E3, unguided ground-level $I,Q,U,V$ for desert dust with molecular absorption at 450 nm passed the comparison with published SMART-G values at solar zenith angles of 93° and 96° using the opposite sign for MC $V$.
Daytime checks at 60° and 80° passed for E3 and the Rayleigh-only E1 control. [E3 results and reproduction](REPRODUCE.md#iprt-phase-iii-e3)
The E3 comparison leaves guiding with the aerosol matrix and four-component transport, refraction, wavelengths other than 450 nm, the 120 km sensor and the remaining E3 solar zenith angles untested. [Evidence and limits](LIMITATIONS.md)

MYSTIC provides an external intensity comparison for the Figure 1 view through a solar zenith angle of 105°.
At 108°, the unguided check on orders three and higher covers one wavelength and one view.
There is no independent all-order reference for that case.

**Try it offline.** Run these commands from the source root with Python and NumPy installed.
The first pools archived scores in under one CPU-second.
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

## Licence and data

The source code, the run summaries and allocations under `runs/`, the input fingerprints and the synthetic example under `examples/layers/` are distributed under the [MIT licence](LICENSE).
External optical inputs, reference spectra, benchmark files and archived guide fields are not included. [Data sources and terms](DATA_RIGHTS.md) gives where to obtain each one, its terms and the fingerprint to check it against.
