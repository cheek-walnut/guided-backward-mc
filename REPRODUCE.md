# Reproducing the twilight comparisons

Run the commands from the source root.
Use a fresh output directory for each atmosphere, guide and sampling configuration.
The sweep resumes any existing file with the same cell name. [Sweep runner](bin/sweep.py)
It compares the run settings and the tree folder name, not the file contents, so a changed tree with the same folder name needs a new output directory.

## Offline checks

The archive audit uses the Python standard library.
Transport requires Python 3.11 or later and NumPy 2 or later. [Package requirements](pyproject.toml)

```sh
python bin/audit.py
python bin/sweep.py --tree examples/layers --albedo 0.3 --wl 0 --sza 93 \
  --view 20.25:0.5 --estimator unguided --paths 4000 --seed 7 --out work/example
```

The audit pools 330 run summaries into 180 Figure 1 wavelength–angle pairs.
It also pools the 215 summaries of the earlier deep-angle check.
Look for `108 I -1.680 1.097` among the last three lines of the output.
The last two columns are the percentage difference and its standard error in percentage points.
The audit took less than one CPU-second in a timed run (`env time -p python bin/audit.py`). [Spectral runs](runs/figure1.csv) · [Deep-angle runs](runs/deep_check.csv) · [Audit calculation](bin/audit.py)

The second command runs unguided transport on the bundled synthetic atmosphere.
The example gives $I/E_0\simeq1.52488756\times10^{-3}$ sr⁻¹ with standard error $1.2181\times10^{-5}$ sr⁻¹.
Its reported sampling time is about 0.1 CPU-second.
Read `mean`, `se` and `cpu_seconds` in the output JSON under `work/example/unguided/`.
The first entries of `mean` and `se` (order `total`) are $I/E_0$ and its standard error; `orders` names the other entries.
These values refer to the example command above. [Synthetic optics](examples/layers/) · [Output calculation and timer](bin/sweep.py)

To run the implementation tests offline, use `python -m pytest -q` with pytest installed.
The SMART-G file-reader test also needs netCDF4. [Tests](tests/) · [Optional NetCDF test](tests/test_audit.py)

For the zones and ridge tests, install the test and Dr.Jit extras with `pip install ".[test,drjit]"`.
Run `GMC_REQUIRE_DRJIT=1 python -m pytest -q tests/test_drjit_zones.py tests/test_drjit_megakernel.py tests/test_drjit_speed.py tests/test_drjit_ridge.py tests/test_drjit_ridge_geometry.py` to make a missing Dr.Jit installation or LLVM backend fail the checks instead of skipping them.

## Compare with the published columns

Set `VALIDATION` to the local `docs/validation` directory from the tagged sosfuse2 source.
Use v1.10.5 for Table 22. [v1.10.4 tables](https://github.com/cheek-walnut/sosfuse2/tree/v1.10.4/docs/validation) · [v1.10.5 tables](https://github.com/cheek-walnut/sosfuse2/tree/v1.10.5/docs/validation)

```sh
python bin/audit.py --validation "$VALIDATION"
```

To regenerate the figures from the archived run summaries, install the plotting extra with `python -m pip install ".[plot]"` and use the local validation directory for the MYSTIC comparison. The command writes both themes to `docs/figures` by default. Omit `--validation "$VALIDATION"` to draw the two deep-check figures, and use `--out` to choose a different destination.

```sh
python bin/figures.py --validation "$VALIDATION"
```

| Comparison | Source of the Monte Carlo value | Reference or denominator |
|---|---|---|
| Figure 1 | Path-weighted mean from [spectral summaries](runs/figure1.csv). | [Engine spectrum](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/validation/backward_mc_spectra.csv). |
| Table 19 | The deep-angle row pools [guided and unguided runs](runs/deep_check.csv). The spectral MYSTIC rows reuse Figure 1. | Check the ratio label. The spectral rows use MYSTIC/MC. The luminance rows use MC/MYSTIC. [Published checks](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/VALIDATION.md#backward-monte-carlo-reference-1104). |
| Table 21 | The Figure 1 pool at 555.8 nm supplies the same numerator for each engine grid. | [Engine radiance by grid](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/validation/engine_grid_mc_556nm.csv). |
| Figure 3(d) and Table 20 | Archive mode reads the published MC luminance. The bundled [state file](runs/states.csv) contains path allocations only. | [Default-grid luminance](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/validation/backward_mc_states.csv). |
| Table 22 | Reuses the MC luminances of Table 20. | [Refined-grid luminance](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/validation/backward_mc_states_grid.csv). |

For independent run means $x_i$, path counts $N_i$ and within-run standard errors $s_i$, put $w_i=N_i/\sum_j N_j$.
The pooled mean is $\sum_i w_i x_i$.
Its standard error is $\sqrt{\sum_i(w_i s_i)^2}$.
For independent estimates $a,b$ with standard errors $s_a,s_b$, the first-order standard error of $a/b-1$ is $\sqrt{(s_a/b)^2+(a s_b/b^2)^2}$.
The audit gives equal weight to each wavelength in the mean Figure 1 MC/engine difference.
It uses inverse-variance weights for the Table 19 MYSTIC/MC spectral differences.
Check the reported file and match counts before interpreting a partial comparison. [Audit equations](bin/audit.py) · [Pooling tests](tests/test_audit.py)

For example, the Table 20 mean MC/engine difference at 108° is +0.971%.
With the same MC luminances, Table 22 gives +0.003%.
These values use the published luminance columns in the archive-mode command above. [Default-grid inputs](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/validation/backward_mc_states.csv) · [Refined-grid inputs](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/validation/backward_mc_states_grid.csv) · [Mean over cases](bin/audit.py)

## Inputs for fresh transport

| Calculation | Input and identity check |
|---|---|
| Figure 1 and historical deep check | Set `STATE_A` to the separately supplied state A optical tree. Compare its files with the [state A manifest](runs/inputs/state_A.sha256). Public acquisition of the exact files is unverified. |
| Layer-resolution checks | Use the matching [observer-split](runs/inputs/observer_split.sha256) or [uniform-layer](runs/inputs/uniform_0p1.sha256) manifest. The manifests list file hashes. They do not contain optical depths. The observer-split tree differs from state A only in `species_profile.dat`, in the aerosol densities of the two layers that meet at the 0.1 km observer level. |
| State luminances | Generate the state trees from an optical export. The [state manifests](runs/inputs/) cover the files read by the MC. The export also supplies solar irradiances and photopic weights. |
| IPRT phase III E1 | Set `TAU` to the [450 nm Rayleigh profile](https://www.libradtran.org/iprt/lib/exe/fetch.php?media=intercomparisons:phase_e:tau_rayleigh_450nm_usstd.dat). Set `SMARTG` to `phase3/smartg_ref_res/iprt_phase3_e1.nc` from the [SMART-G reference collection](https://docs.hygeos.com/s/i4QaxtpjSfjwtNk). |

The published comparisons use the vector MYSTIC solver in libRadtran and the SMART-G benchmark results. [MYSTIC](https://doi.org/10.1140/epjconf/e2009-00912-1) · [libRadtran](https://doi.org/10.5194/gmd-9-1647-2016) · [SMART-G](https://doi.org/10.1016/j.jqsrt.2018.10.017)

For the state luminances, prepare the density and O₄ assets in a separate sosfuse2 environment.
Install sosfuse2 1.9.0 in that environment.
Use the export and input scripts from the v1.10.5 source distribution with `ncgen`.
Set `H` to the absolute path of those scripts and `WORK` to a fresh absolute work directory.
Follow the upstream preparation instructions before running the commands below. [Input preparation and version details](https://github.com/cheek-walnut/sosfuse2/tree/v1.10.5/docs/validation/mystic)

```sh
python "$H/export_optics.py" --work "$WORK"
python "$H/inputs.py" --work "$WORK" --no-disort
SNAPSHOT=$PWD
(cd "$WORK/inputs/clear_37" && shasum -a 256 -c "$SNAPSHOT/runs/inputs/clear_37.sha256")
```

Repeat the manifest check for each state used.
For Figure 1, run `(cd "$STATE_A" && shasum -a 256 -c "$SNAPSHOT/runs/inputs/state_A.sha256")` with `SNAPSHOT` set to the MC source root.
For E1, compare `shasum -a 256 "$TAU" "$SMARTG"` with the file identities below.

| E1 input | SHA-256 |
|---|---|
| Rayleigh profile | `5c7550337bc1bacbb3b935d96c5cdc45ba444a4dc644b5398f6f8006d22a23d4` |
| SMART-G reference | `59e2a36a869ddfc88ea70e9d767d5bbdd578638dbf8895144296480f2d5fb199` |

The original state export gives `a7ba66bd42a0d2f32fb171c42cf5aa97b26285c6980e3aa3eaeb098303d64722` for the irradiances and luminance weights under the following SHA-256 calculation. [Spectral columns used by the runner](bin/state_case.py)

```sh
python - "$WORK/out/optics.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
states = json.loads(Path(sys.argv[1]).read_bytes())['states']
columns = {s: [v['solar'], [w[1] for w in v['weights']]] for s, v in states.items()}
encoded = json.dumps(columns, sort_keys=True, separators=(',', ':')).encode()
print(hashlib.sha256(encoded).hexdigest())
PY
```

## Guide fields

Run transport in the MC environment.
The guide labels below are command-line values and output directory names. [Sweep options](bin/sweep.py) · [Projection counts](gmc/build.py) · [Historical guide options](bin/deep_check.py)

| Label | How the estimator samples |
|---|---|
| `unguided` | Segment estimator without a guide. |
| `guided-1pass` | Guide built from direct light followed by one projection and another integration. |
| `guided-3pass` | Same construction with three projections. |
| `guided-5pass` | Same construction with five projections. |
| `guided-10pass` | Same construction with ten projections. |
| `engine-moments` | Historical deep check with a separately supplied engine-moment field. |

For a statistical replay, set `export GUIDED_MC_CACHE="$PWD/work/rebuilt-cache"` before running a guided sweep.
The first sweep builds the field from the optical inputs.
Subsequent cells can reuse it.
The `guide_key` in the spectral archive identifies the build inputs.
It is distinct from the SHA-256 of the resulting field file.
The reported sampling times exclude guide construction. [Cache and field construction](gmc/build.py) · [Sampling timer](bin/sweep.py)

For a replay with a stored field, verify the optical manifest first.
Public acquisition of the archived fields is unverified.
The following example uses the ten-pass `clear_87` field at wavelength index zero.
Set `GUIDE_FILE` to its separately supplied NPZ file.
Use a new cache and a new transport output directory. [State settings](runs/states.csv) · [Cache naming](gmc/build.py)

```sh
export GUIDED_MC_CACHE="$PWD/work/archived-cache"
python - "$WORK/inputs/clear_87" "$GUIDE_FILE" <<'PY'
import hashlib, sys
from pathlib import Path
from gmc import build, optics

tree, source = sys.argv[1], Path(sys.argv[2]).resolve()
with source.open('rb') as stream:
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
if digest != '16d458135be9e7dd06fdebea7359dee8248a2592aa826253b150b65dcbf22ef2':
    raise SystemExit('Archived guide SHA-256 differs')
opt = optics.load(tree, 0, 0.4415600206237286)
target = build.cache_dir() / (build.key(opt, 'p10') + '.npz')
target.parent.mkdir(parents=True, exist_ok=True)
target.symlink_to(source)
PY
python bin/sweep.py --tree "$WORK/inputs/clear_87" --albedo 0.4415600206237286 --stream 7 \
  --wl 0 --sza 99 --view 1.35:0.5 --paths 4000 --batch 4000 --seed 106 --estimator guided-10pass --out work/check-87
```

For a stored Figure 1 field use the state A tree, the chosen wavelength index, albedo 0.3762377272 and the five-pass cache kind `self`.
Verify the digest for that specific field.
For a bitwise replay, the guide bytes, optical arrays, numerical operations, random stream and batch size must also match.
The archive does not identify the complete software environment for every run. [Seed key and batch loop](bin/sweep.py) · [Cache identity tests](tests/test_build.py)

## Figure 1 spectrum and Table 21

The Figure 1 samples were generated by two copies of the transport code whose transport modules and sweep runner are byte-identical.
This distribution starts from a later revision that keeps the five-pass guide and the Figure 1 random-seed mapping.
Pooling the archived samples reproduces the total and higher-order radiances and their standard errors in all 180 published rows to the reported precision. [Audit command](#offline-checks)

At the Figure 1 pixel, the observer is 0.1 km above the surface and looks at elevation 20.25° and azimuth 0.5° relative to the Sun.
Use the state A albedo and the seed, wavelength index and path count of the archived row.
The sweep defaults to 16 score intervals and an analogue share of 0.3 for both mixtures. [Sweep defaults](bin/sweep.py) · [Mixture equations](METHOD.md#sampling-the-next-event)
For the following cell the archived $I/E_0$ is $1.229727862\times10^{-6}$ sr⁻¹ with standard error $1.705024\times10^{-9}$ sr⁻¹.
The recorded sampling cost is 96.6 CPU-seconds. [View definition](gmc/scene.py) · [State A albedo](bin/deep_check.py) · [Archived cell](runs/figure1.csv#L144)

```sh
python bin/sweep.py --tree "$STATE_A" --albedo 0.3762377272 --wl 12 --sza 99 \
  --view 20.25:0.5 --estimator guided-5pass --paths 400000 --seed 2001 --batch 4000 --out work/figure1
```

For the full spectrum, use the schedule below.
Its archived sampling cost is 56.52 CPU-hours, given by $\sum\mathtt{cpu\_seconds}/3600$ over the spectral file.
Table 21 reuses the cell at wavelength index 12 for each solar zenith angle (SZA).
The audit prints the default-grid and combined-grid ratios. [Per-run schedule and times](runs/figure1.csv) · [Grid comparison](bin/audit.py)

```sh
fig1() {
    python bin/sweep.py --tree "$STATE_A" --albedo 0.3762377272 --wl 0-29 --view 20.25:0.5 \
      --sza "$1" --paths "$2" --seed "$3" --batch 4000 --estimator guided-5pass --out work/figure1
}
fig1 93,96,99,102,105,108 93:1400000,96:500000,99:400000,102:1000000,105:900000,108:1000000 2001
fig1 105,108 105:900000,108:1000000 2002
for seed in 2003 2004 2005; do fig1 108 1000000 "$seed"; done
python bin/audit.py --figure1 work/figure1 --validation "$VALIDATION"
```

## State luminances in Figure 3(d) and Tables 19, 20 and 22

Choose a state, solar zenith angle and view from the published case table.
The following command runs one case with its full allocation.
For this case the published reference is $Y=0.5738536546$ cd m⁻² with standard error 0.000405963 cd m⁻². [State allocations](runs/states.csv) · [Published case](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/validation/backward_mc_states.csv#L22) · [Luminance calculation](bin/state_case.py)

```sh
python bin/state_case.py --state clear_37 --tree "$WORK/inputs/clear_37" --export "$WORK/out/optics.json" \
  --sza 99 --view 1.35 0.5 --estimator guided-10pass --out work/states
python bin/audit.py --states work/states --optics "$WORK/out/optics.json" --validation "$VALIDATION"
```

Each state and wavelength has a fixed path count per seed for each solar angle.
The runner uses seeds 101 through 108 with a separate stream index for each state.
For seed $j$, the photopic luminance in cd m⁻² is $Y_j=\sum_k w_{Y,k} E_{0,k}(I/E_0)_{j,k}$.
The case mean is the average of the seed luminances.
Its standard error is their sample standard deviation divided by the square root of the number of complete seeds.
The audit reports incomplete spectra and averages the available matched cases at each angle. [Runner](bin/state_case.py) · [Aggregation tests](tests/test_audit.py)

For Table 20, run each state and view listed in the default-grid file with the ten-pass guide.
Use the five-pass option for the guide comparison.
`audit.py --states` reads only the ten-pass output; `state_case.py` prints the luminance and its standard error for the five-pass and unguided runs.
The Table 22 audit compares the same ten-pass results with the refined engine luminance.
For the 93° check, use the views in the separate sunward luminance file.
For the unguided check on `clear_86`, run `state_case.py` at 93° with `--view 1.35 0.5 --estimator unguided`. [Unguided allocation](bin/state_case.py) · [Published check](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/VALIDATION.md#backward-monte-carlo-reference-1104)

Add `--engine-pixels "$WORK/out/engine_pixels.A0.json"` to the audit for fresh results at this angle.
It supplies the absolute default-grid denominator for the published ratios. [Sunward views and ratios](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/validation/backward_mc_93_luminance.csv) · [Refined-grid cases](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/validation/backward_mc_states_grid.csv) · [Audit options](bin/audit.py)

## IPRT Phase III E3

E3 adds desert dust and molecular absorption to the 450 nm Rayleigh atmosphere over black ground.
The comparison uses unguided ground-level Stokes scores.
E1 supplies a Rayleigh-only daytime control.

**Prepare the inputs.** Download `desert.cdf`, `tau_absorption_450nm_usstd.dat` and `iprt_phase3_e3.nc`, together with the E1 Rayleigh profile `tau_rayleigh_450nm_usstd.dat` and control reference `iprt_phase3_e1.nc`.
Use Python with NumPy and netCDF4, and set `IPRT` to the directory containing the five downloaded files. [Download links and file identities](DATA_RIGHTS.md)

```sh
python bin/e3_inputs.py --iprt "$IPRT" --out work/e3-inputs
```

The extractor checks the file digests against `runs/inputs/e3.sha256` and writes `desert_450nm.dat`, the two optical-depth profiles and `smartg_ground.npz` locally.

**Repeat the comparison from the archived cells.** These commands read the MC means and standard errors from `runs/e3_cells.csv` and the ground-level reference from the prepared inputs.

```sh
judge_cells() {
    python bin/judge_e3.py --cells runs/e3_cells.csv --ref work/e3-inputs/smartg_ground.npz "$@"
}
for sza in 93 96 60; do judge_cells --case e3 --sza "$sza" --stream 0; done
for sza in 60 80; do judge_cells --case e1 --sza "$sza" --stream 0; done
judge_cells --case e3 --sza 80 --stream 0
judge_cells --case e3 --sza 80 --stream 0 1
```

| Case | Solar zenith angle | Stream | Judged cells | Verdict | I | Q | U | V |
|---|---:|---|---:|---|---|---|---|---|
| E3 | 93° | 0 | 342 | **PASS** | PASS | PASS | PASS | PASS |
| E3 | 96° | 0 | 342 | **PASS** | PASS | PASS | PASS | PASS |
| E3 | 60° | 0 | 54 | PASS | PASS | PASS | PASS | PASS |
| E3 | 80° | 0 | 54 | INCONCLUSIVE | PASS | Precision limit exceeded | PASS | PASS |
| E3 | 80° | 0 + 1 | 54 | PASS | PASS | PASS | PASS | PASS |
| E1 | 60° | 0 | 54 | PASS | PASS | PASS | PASS | Exactly zero |
| E1 | 80° | 0 | 54 | PASS | PASS | PASS | PASS | Exactly zero |

**Judging a cell grid.** For each component $X$, use the residual $z=(s\pi X_{\rm MC}-X_{\rm ref})/\sqrt{(\pi\,\mathrm{SE}_{\rm MC})^2+\mathrm{SE}_{\rm ref}^2}$, where the MC score is per unit solar irradiance and $s=-1$ for $V$, $+1$ otherwise.
Give each of the $n$ judged directions equal weight, including repeated zenith views at different azimuths.
Report horizontal views (viewing zenith angle 90°) separately.
The signed bias statistic is the mean of $z$ times $\sqrt{n}$, with an absolute limit of 3.08.
The allowed mean $z^2$ (χ² per cell) is 0.764–1.236 for the twilight grid and 0.41–1.59 for the daytime grid.
The corresponding 95th-percentile limits on $|z|$ are 2.27 and 2.74.
The precision check bounds the 95th percentile of $\pi\,\mathrm{SE}_{\rm MC}/I_{\rm ref}$ for each component.
E1 requires its MC $V$ mean and standard error to be exactly zero in every judged cell.
A precision shortfall gives INCONCLUSIVE and permits another stream on the same cells.
Once precision is sufficient, a failed agreement check gives FAIL.
At E3 80° the Q precision was 0.0535% against a 0.05% limit.
Pooling streams by path count brought it to 0.0378% and all four components passed.
The judge compares the streams, path counts, batch and estimator of the cells with the registered run in the settings file.
Any other selection is printed as a diagnostic and exits with status 4.
A component that fails an agreement check is named even where a precision shortfall in another makes the verdict INCONCLUSIVE.
The case-specific limits are in `runs/e3_settings.json`.

<details>
<summary>Component statistics for the judged cells</summary>

The rows use stream 0 unless marked otherwise.
Relative differences and MC precision are percentages of the reference intensity.
The number in parentheses is the precision limit for that component.

| Case and SZA (°) | Component | Bias | χ²/cell | Median &#124;z&#124; | p95 &#124;z&#124; | Absolute difference / reference I (median · p95 · max) | Precision p95 (limit) |
|---|---|---:|---:|---:|---:|---:|---:|
| E3 93 | I | +0.67 | 1.09 | 0.70 | 1.98 | 0.110 · 0.329 · 0.518 % | 0.164 % (0.30) |
| | Q | +0.59 | 1.03 | 0.74 | 1.95 | 0.055 · 0.175 · 0.287 % | 0.083 % (0.15) |
| | U | −0.57 | 0.88 | 0.61 | 1.83 | 0.033 · 0.118 · 0.248 % | 0.060 % (0.15) |
| | V | −0.04 | 1.02 | 0.62 | 1.99 | 0.0020 · 0.0087 · 0.0204 % | 0.0049 % (0.01) |
| E3 96 | I | +2.30 | 1.14 | 0.73 | 2.02 | 0.52 · 1.50 · 2.42 % | 0.427 % (0.60) |
| | Q | +0.94 | 0.99 | 0.72 | 1.96 | 0.22 · 0.79 · 1.25 % | 0.224 % (0.35) |
| | U | −0.07 | 1.07 | 0.65 | 2.05 | 0.17 · 0.66 · 1.16 % | 0.170 % (0.30) |
| | V | +0.19 | 0.98 | 0.73 | 1.85 | 0.010 · 0.039 · 0.098 % | 0.012 % (0.02) |
| E3 60 | I | −1.48 | 1.28 | 0.89 | 2.10 | 0.067 · 0.202 · 0.285 % | 0.147 % (0.25) |
| | Q | −0.35 | 0.86 | 0.61 | 1.69 | 0.010 · 0.038 · 0.068 % | 0.029 % (0.05) |
| | U | −0.27 | 1.06 | 0.60 | 2.14 | 0.008 · 0.057 · 0.070 % | 0.037 % (0.05) |
| | V | −0.66 | 0.87 | 0.62 | 1.89 | 0.0003 · 0.0018 · 0.0024 % | 0.0012 % (0.002) |
| E3 80 | I | +0.57 | 1.05 | 0.66 | 2.00 | 0.074 · 0.210 · 0.244 % | 0.169 % (0.25) |
| | Q | −1.43 | 0.85 | 0.67 | 1.67 | 0.015 · 0.055 · 0.073 % | **0.0535 % (0.05)** |
| | U | −1.33 | 1.00 | 0.71 | 1.78 | 0.016 · 0.038 · 0.044 % | 0.030 % (0.05) |
| | V | +1.82 | 0.99 | 0.64 | 2.07 | 0.0005 · 0.0023 · 0.0061 % | 0.0019 % (0.002) |
| E1 60 | I | −0.65 | 0.95 | 0.60 | 1.80 | 0.014 · 0.048 · 0.056 % | 0.022 % (0.25) |
| | Q | +0.98 | 1.04 | 0.72 | 1.81 | 0.010 · 0.027 · 0.037 % | 0.014 % (0.05) |
| | U | −0.67 | 0.99 | 0.62 | 1.74 | 0.009 · 0.020 · 0.034 % | 0.013 % (0.05) |
| E1 80 | I | +0.26 | 0.94 | 0.68 | 1.92 | 0.019 · 0.047 · 0.067 % | 0.026 % (0.25) |
| | Q | +0.25 | 0.75 | 0.58 | 1.63 | 0.009 · 0.028 · 0.064 % | 0.020 % (0.05) |
| | U | +0.53 | 0.60 | 0.47 | 1.45 | 0.005 · 0.017 · 0.018 % | 0.013 % (0.05) |
| E3 80, streams 0 + 1 | I | +1.06 | 1.19 | 0.74 | 2.03 | 0.053 · 0.181 · 0.317 % | 0.119 % (0.25) |
|  | Q | −1.11 | 1.20 | 0.73 | 1.86 | 0.012 · 0.058 · 0.081 % | **0.0378 % (0.05)** |
|  | U | −0.84 | 0.97 | 0.66 | 1.91 | 0.011 · 0.030 · 0.039 % | 0.021 % (0.05) |
|  | V | +2.34 | 1.05 | 0.79 | 1.89 | 0.0006 · 0.0018 · 0.0050 % | 0.0013 % (0.002) |

</details>

At E3 96°, additional paths refine the cell means.
The same SMART-G reference supplies most of the comparison variance, so the extra sampling adds little precision to the comparison. [Reference uncertainty](LIMITATIONS.md#external-comparisons-and-sampling-uncertainty)
Streams 1 and 2 add 4,000,000 paths per cell each and are not part of the registered verdict.
With `judge_cells --case e3 --sza 96 --stream 0 1 2` all four components pass as a diagnostic; the intensity bias statistic is +1.80 and over the 342 judged cells the median of $\pi\,\mathrm{SE}_{\rm MC}/I_{\rm ref}$ for intensity falls from 0.284% to 0.163%.

**Repeat the transport.** The twilight runs use the full grid of 361 cells, with 2,000,000 paths per cell at 93° and 4,000,000 at 96°.
The daytime runs use 57 cells at viewing azimuths 10°, 90° and 170°, with 4,000,000 paths per cell and stream.
The runner writes one JSON file per cell and stream.
The archived cells were computed with the same seeds before the code was arranged for this release.
On one of the platforms that produced the archive, this release reproduces the intensity mean of the first 20,000-path batch of five archived E3 cells at 60°, 80° and 96°, covering streams 0 to 2, bit for bit.
Other platforms can differ in the last bits. [Runner and seeds](bin/e3.py)

```sh
run_cells() {
    python bin/e3.py --inputs work/e3-inputs --out work/e3-cells \
      --case "$1" --sza "$2" --grid "$3" --paths "$4" --stream "$5"
}
run_cells e3 93 full 2000000 0
run_cells e3 96 full 4000000 0
for model_case in e3 e1; do
    for sza in 60 80; do run_cells "$model_case" "$sza" day57 4000000 0; done
done
run_cells e3 80 day57 4000000 1
for stream in 1 2; do run_cells e3 96 full 4000000 "$stream"; done
python bin/judge_e3.py --cells work/e3-cells --ref work/e3-inputs/smartg_ground.npz \
  --case e3 --sza 80 --stream 0 1
```

## IPRT Phase III E4

E4 adds sulfate between 20 and 21 km, with an optical depth of 0.05, to the E3 atmosphere.
The case definition asks for $I,Q,U,V$ at the ground and at 120 km, for solar zenith angles of 30°, 60°, 80°, 87°, 90°, 93°, 96° and 99°, 19 viewing zenith angles from 0° to 90° and viewing azimuths from 0° to 180° in 10° steps. [Case definition](https://www.libradtran.org/iprt/doku.php?id=intercomparisons:e4_aerosol_stratos)
A ground view looks up and a view from 120 km looks down.
All angles are those at the sensor.
In the SMART-G files the view from 120 km at azimuth VAA points away from the ground view of the same azimuth, so VAA 180° looks towards the solar side. [View directions](bin/e3.py)

**Prepare the inputs.** Beyond the E3 files, download `sulfate.cdf` and `iprt_phase3_e4.nc`. [Download links and file identities](DATA_RIGHTS.md)

```sh
python bin/e3_inputs.py --set e4 --iprt "$IPRT" --out work/e4-inputs
```

The extractor checks the digests in `runs/inputs/e4.sha256` and writes the two aerosol tables, the optical-depth profiles and the reference radiances at both sensor heights.

**Registered plan.** The following rules were fixed before the runs they judge.

- The verdict rests on the ground cells at 93° and 96° (full grid) and at 60° and 80° (viewing azimuths 10°, 90° and 170°), with the E3 limits and the E3 sign of $V$ unchanged. E4 passes if 93° and 96° pass and neither daytime check fails.
- The other ground angles are an extension. 30° uses the daytime cells and limits, 87° and 90° the limits of 93°, and 99° those of 96°.
- The 120 km sensor is a second extension. It judges the 14 viewing zenith angles up to 81°. Views from 84° to 90° pass above 84 km, where the reference holds zeros and errors of zero, and are reported separately. Each angle keeps its ground precision limits. The χ² and $|z|$ limits follow the E3 rule for the smaller number of cells: $1\pm3.08\sqrt{2/n}$ and $1.96+0.308\sqrt{342/n}$.
- A precision shortfall gives INCONCLUSIVE and permits another stream on the same cells. A FAIL is not rerun with new random numbers, and no cell is removed after its residual is seen.
- Cells below 90° are unguided. From 90° on they use the three-pass guide, because the sulfate layer gives the unguided estimator heavy tails in twilight. The guide changes the sampling probabilities alone. [Why the guide preserves the expectation](METHOD.md#why-the-guide-preserves-the-expectation)

A daytime check also blocks a pass when any single component fails an agreement check, whatever the verdict of the others. This rule was added after the 93° and 96° verdicts, while the 60° cells were still running.

**Correction to the plan, made after the verdicts.** The reason given for setting the 120 km views from 84° to 90° apart holds only in part: the zeros of the reference lie mostly in the 90° views and in $V$, and from 84° to 89° its $I$ and $Q$ and their errors are nowhere zero. These views stay outside the verdict because the plan fixed that before the runs, not because they cannot be compared. Their statistics follow the results.

Pilot runs with other random streams preceded the plan. They set the path counts, chose the estimator and confirmed the view convention at 120 km, and their residuals against SMART-G were seen for views at zenith angles 0°, 48°, 70°, 78°, 81°, 88° and 89° and azimuths 0°, 10°, 90° and 170°.

Each cell is split into streams of 2,000,000 unguided or 1,000,000 guided paths, traced in batches of 2,000 and 1,000.
The registered verdict pools the streams listed here, numbered from 0.

| Solar zenith angle | Estimator | Cells | Paths per cell, ground | Paths per cell, 120 km |
|---:|---|---:|---:|---:|
| 30° | unguided | 57 | 4 × 2,000,000 | 4 × 2,000,000 |
| 60° | unguided | 57 | 4 × 2,000,000 | 4 × 2,000,000 |
| 80° | unguided | 57 | 5 × 2,000,000 | 5 × 2,000,000 |
| 87° | unguided | 361 | 2 × 2,000,000 | 2 × 2,000,000 |
| 90° | guided-3pass | 361 | 3 × 1,000,000 | 2 × 1,000,000 |
| 93° | guided-3pass | 361 | 3 × 1,000,000 | 2 × 1,000,000 |
| 96° | guided-3pass | 361 | 2 × 1,000,000 | 2 × 1,000,000 |
| 99° | guided-3pass | 361 | 2 × 1,000,000 | 2 × 1,000,000 |

**Results.** These commands judge the archived cells and need the prepared inputs for the reference.

```sh
judge_e4() {
    python bin/judge_e3.py --cells runs/e4_cells.csv --ref work/e4-inputs/smartg_ground.npz --case "$@"
}
judge_e4 e4 --sza 93 --stream 0 1 2
judge_e4 e4 --sza 96 --stream 0 1
judge_e4 e4 --sza 60 --stream 0 1 2 3
judge_e4 e4 --sza 80 --stream 0 1 2 3 4
judge_e4 e4 --sza 30 --stream 0 1 2 3
judge_e4 e4 --sza 87 --stream 0 1
judge_e4 e4 --sza 90 --stream 0 1 2
judge_e4 e4 --sza 99 --stream 0 1
judge_e4 e4_toa --sza 30 --stream 0 1 2 3
judge_e4 e4_toa --sza 60 --stream 0 1 2 3
judge_e4 e4_toa --sza 80 --stream 0 1 2 3 4
judge_e4 e4_toa --sza 87 --stream 0 1
judge_e4 e4_toa --sza 90 --stream 0 1
judge_e4 e4_toa --sza 93 --stream 0 1
judge_e4 e4_toa --sza 96 --stream 0 1
judge_e4 e4_toa --sza 99 --stream 0 1
```

| Sensor | Solar zenith angle | Streams | Judged cells | Verdict | I | Q | U | V |
|---|---:|---:|---:|---|---|---|---|---|
| Ground | 93° | 3 | 342 | **PASS** | PASS | PASS | PASS | PASS |
| Ground | 96° | 2 | 342 | **PASS** | PASS | PASS | PASS | PASS |
| Ground | 60° | 4 | 54 | **PASS** | PASS | PASS | PASS | PASS |
| Ground | 80° | 5 | 54 | **PASS** | PASS | PASS | PASS | PASS |
| Ground | 30° | 4 | 54 | **PASS** | PASS | PASS | PASS | PASS |
| Ground | 87° | 2 | 342 | **PASS** | PASS | PASS | PASS | PASS |
| Ground | 90° | 3 | 342 | **FAIL** | FAIL | PASS | PASS | PASS |
| Ground | 99° | 2 | 342 | **PASS** | PASS | PASS | PASS | PASS |
| 120 km | 93° | 2 | 266 | **PASS** | PASS | PASS | PASS | PASS |
| 120 km | 96° | 2 | 266 | **PASS** | PASS | PASS | PASS | PASS |
| 120 km | 60° | 4 | 42 | **PASS** | PASS | PASS | PASS | PASS |
| 120 km | 80° | 5 | 42 | **PASS** | PASS | PASS | PASS | PASS |
| 120 km | 30° | 4 | 42 | **PASS** | PASS | PASS | PASS | PASS |
| 120 km | 87° | 2 | 266 | **PASS** | PASS | PASS | PASS | PASS |
| 120 km | 90° | 2 | 266 | **PASS** | PASS | PASS | PASS | PASS |
| 120 km | 99° | 2 | 266 | **PASS** | PASS | PASS | PASS | PASS |

E4 at the ground passes at solar zenith angles of 60°, 80°, 93° and 96°: every component passes and no agreement check fails.
Of the registered extensions, the ground at 30°, 87° and 99° and the 120 km sensor at all eight angles pass. The ground at 90° fails.

At 90° the MC intensity lies below SMART-G by 3.85 standard errors in the pooled bias, beyond the limit of 3.08; its χ² per cell is 1.03 and $Q$, $U$ and $V$ pass.
The weighted mean difference is −0.034 ± 0.008 % of the intensity. All three streams have the same sign (−0.030, −0.054 and −0.041 %), and the difference is not concentrated in any viewing direction.
The same mean is −0.006 ± 0.008 % at 87°, +0.002 ± 0.010 % at 93°, and −0.014 ± 0.008 % at 90° from 120 km.
The registered cells were not rerun with other random numbers, as the plan requires.
A separate diagnostic with its reading fixed beforehand traced the same views without a guide, in four streams of 2,000,000 paths per view. It agrees with the guided cells (+0.007 ± 0.010 %) and also lies below SMART-G (−0.025 ± 0.009 %), so the guide does not explain the difference.
The cause is not known: these data cannot tell the code shared by both estimators from the reference.

From 120 km the views set apart from 84° to 89°, which carry no verdict, have χ² per cell between 0.03 and 4.7 in all groups but two: $U$ at 89° for the Sun at 90° (35.5 over 19 cells) and $Q$ at 89° for the Sun at 80° (19.7 over 3 cells). At 90° the MC ray leaves the atmosphere at once and returns exactly zero.
As in E3, the comparison uses $-V_{\rm MC}$.

At 60° the χ² per cell of $I$, $Q$ and $U$ is 1.39–1.49, inside the limit of 1.59 but high in all three.
Four further streams on the same cells, run as a diagnostic after the verdict and archived as streams 4 to 7, agree with the registered ones (χ² per cell 0.75–1.12 between the two sets) and alone give 1.17, 1.14 and 0.69 against SMART-G, so the MC standard errors hold and most of the excess does not repeat.
What repeats is largest in $Q$, where the common residual has about twice the variance quoted for the reference (one chance in a hundred for this component alone); its largest values lie at the views (65°, 90°) and (48°, 170°), and these data cannot tell an underestimated reference error from a small systematic difference of a few hundredths of a percent of the intensity.

<details>
<summary>Component statistics for the judged E4 cells</summary>

Relative differences and MC precision are percentages of the reference intensity.
The number in parentheses is the precision limit for that component.

| Sensor and SZA (°) | Component | Bias | χ²/cell | Median &#124;z&#124; | p95 &#124;z&#124; | Absolute difference / reference I (median · p95 · max) | Precision p95 (limit) |
|---|---|---:|---:|---:|---:|---:|---:|
| Ground 93 | I | −0.01 | 1.07 | 0.69 | 2.08 | 0.136 · 0.456 · 0.697 % | 0.210 % (0.3) |
| | Q | +0.68 | 0.99 | 0.65 | 2.00 | 0.053 · 0.206 · 0.308 % | 0.074 % (0.15) |
| | U | +0.23 | 1.05 | 0.63 | 2.01 | 0.042 · 0.168 · 0.325 % | 0.051 % (0.15) |
| | V | +1.17 | 0.96 | 0.63 | 1.94 | 0.0028 · 0.0112 · 0.0266 % | 0.0047 % (0.01) |
| Ground 96 | I | +0.40 | 1.08 | 0.66 | 2.05 | 0.568 · 2.009 · 4.054 % | 0.287 % (0.6) |
| | Q | −1.31 | 1.03 | 0.71 | 1.98 | 0.288 · 0.949 · 2.086 % | 0.109 % (0.35) |
| | U | +0.51 | 0.89 | 0.63 | 1.77 | 0.218 · 0.774 · 1.617 % | 0.078 % (0.3) |
| | V | +0.15 | 1.02 | 0.70 | 1.89 | 0.0154 · 0.0560 · 0.1426 % | 0.0066 % (0.02) |
| Ground 60 | I | −0.23 | 1.41 | 0.92 | 1.93 | 0.057 · 0.155 · 0.194 % | 0.101 % (0.25) |
| | Q | −0.51 | 1.39 | 0.97 | 2.01 | 0.013 · 0.042 · 0.061 % | 0.022 % (0.05) |
| | U | −0.97 | 1.49 | 0.81 | 2.29 | 0.009 · 0.048 · 0.066 % | 0.027 % (0.05) |
| | V | +1.23 | 1.00 | 0.82 | 1.69 | 0.0004 · 0.0016 · 0.0020 % | 0.0009 % (0.002) |
| Ground 80 | I | +0.12 | 1.27 | 0.82 | 2.29 | 0.057 · 0.193 · 0.230 % | 0.107 % (0.25) |
| | Q | −1.92 | 1.05 | 0.65 | 2.11 | 0.012 · 0.050 · 0.113 % | 0.034 % (0.05) |
| | U | +0.13 | 0.82 | 0.54 | 1.71 | 0.008 · 0.038 · 0.054 % | 0.022 % (0.05) |
| | V | −0.41 | 0.94 | 0.71 | 1.79 | 0.0008 · 0.0023 · 0.0028 % | 0.0016 % (0.002) |
| Ground 30 | I | −0.77 | 0.92 | 0.67 | 1.65 | 0.030 · 0.101 · 0.169 % | 0.073 % (0.25) |
| | Q | −0.91 | 1.05 | 0.65 | 1.91 | 0.005 · 0.027 · 0.062 % | 0.022 % (0.05) |
| | U | −0.54 | 0.78 | 0.53 | 1.78 | 0.004 · 0.024 · 0.055 % | 0.020 % (0.05) |
| | V | −1.70 | 0.86 | 0.65 | 1.65 | 0.0002 · 0.0012 · 0.0024 % | 0.0007 % (0.002) |
| Ground 87 | I | −0.85 | 1.12 | 0.69 | 2.22 | 0.101 · 0.334 · 0.616 % | 0.201 % (0.3) |
| | Q | −0.46 | 0.98 | 0.70 | 1.85 | 0.035 · 0.123 · 0.243 % | 0.080 % (0.15) |
| | U | −1.42 | 1.12 | 0.73 | 2.10 | 0.031 · 0.103 · 0.216 % | 0.073 % (0.15) |
| | V | +1.42 | 1.07 | 0.68 | 2.19 | 0.0016 · 0.0060 · 0.0114 % | 0.0044 % (0.01) |
| Ground 90 | I | −3.85 | 1.03 | 0.72 | 1.90 | 0.107 · 0.321 · 0.593 % | 0.241 % (0.3) |
| | Q | +0.32 | 1.14 | 0.69 | 2.09 | 0.037 · 0.135 · 0.255 % | 0.070 % (0.15) |
| | U | −0.96 | 1.05 | 0.62 | 2.15 | 0.027 · 0.101 · 0.169 % | 0.051 % (0.15) |
| | V | +1.48 | 1.02 | 0.77 | 1.92 | 0.0020 · 0.0070 · 0.0152 % | 0.0046 % (0.01) |
| Ground 99 | I | +1.06 | 1.06 | 0.70 | 2.02 | 3.298 · 10.560 · 20.855 % | 0.431 % (0.6) |
| | Q | +2.54 | 1.07 | 0.75 | 1.99 | 1.438 · 5.336 · 8.771 % | 0.167 % (0.35) |
| | U | +0.34 | 1.12 | 0.70 | 1.98 | 1.166 · 4.899 · 7.616 % | 0.148 % (0.3) |
| | V | +1.04 | 0.98 | 0.68 | 1.94 | 0.0731 · 0.2729 · 0.6321 % | 0.0097 % (0.02) |
| 120 km 93 | I | −1.73 | 0.93 | 0.61 | 1.89 | 0.106 · 0.397 · 1.122 % | 0.129 % (0.3) |
| | Q | −1.57 | 1.04 | 0.68 | 2.12 | 0.043 · 0.186 · 0.363 % | 0.059 % (0.15) |
| | U | +1.18 | 0.93 | 0.70 | 1.88 | 0.033 · 0.150 · 0.306 % | 0.055 % (0.15) |
| | V | +0.04 | 1.05 | 0.77 | 1.95 | 0.0018 · 0.0071 · 0.0122 % | 0.0028 % (0.01) |
| 120 km 96 | I | +0.46 | 0.85 | 0.63 | 1.81 | 0.417 · 1.862 · 7.863 % | 0.224 % (0.6) |
| | Q | −0.02 | 0.89 | 0.67 | 1.62 | 0.208 · 0.943 · 1.435 % | 0.093 % (0.35) |
| | U | +0.79 | 0.91 | 0.63 | 1.89 | 0.138 · 0.641 · 2.032 % | 0.078 % (0.3) |
| | V | −1.30 | 0.96 | 0.67 | 1.96 | 0.0081 · 0.0354 · 0.0616 % | 0.0044 % (0.02) |
| 120 km 60 | I | +1.67 | 0.79 | 0.59 | 1.56 | 0.034 · 0.117 · 0.134 % | 0.075 % (0.25) |
| | Q | +0.46 | 0.72 | 0.61 | 1.53 | 0.014 · 0.035 · 0.065 % | 0.030 % (0.05) |
| | U | −1.72 | 0.98 | 0.69 | 1.85 | 0.011 · 0.037 · 0.047 % | 0.023 % (0.05) |
| | V | +0.01 | 1.45 | 0.97 | 2.08 | 0.0007 · 0.0020 · 0.0022 % | 0.0008 % (0.002) |
| 120 km 80 | I | −0.82 | 1.11 | 0.65 | 1.98 | 0.046 · 0.191 · 0.259 % | 0.087 % (0.25) |
| | Q | +0.95 | 1.39 | 0.68 | 2.30 | 0.016 · 0.103 · 0.155 % | 0.045 % (0.05) |
| | U | −0.64 | 0.97 | 0.59 | 1.76 | 0.010 · 0.049 · 0.071 % | 0.030 % (0.05) |
| | V | −0.92 | 1.02 | 0.74 | 1.75 | 0.0006 · 0.0020 · 0.0021 % | 0.0009 % (0.002) |
| 120 km 30 | I | +1.91 | 1.08 | 0.77 | 1.86 | 0.039 · 0.102 · 0.126 % | 0.050 % (0.25) |
| | Q | −1.71 | 1.17 | 0.77 | 1.92 | 0.012 · 0.039 · 0.070 % | 0.020 % (0.05) |
| | U | −1.68 | 1.06 | 0.73 | 2.24 | 0.010 · 0.030 · 0.048 % | 0.018 % (0.05) |
| | V | +0.94 | 1.37 | 0.79 | 2.25 | 0.0005 · 0.0014 · 0.0022 % | 0.0007 % (0.002) |
| 120 km 87 | I | +0.14 | 0.87 | 0.69 | 1.86 | 0.091 · 0.268 · 0.546 % | 0.191 % (0.3) |
| | Q | +0.35 | 0.81 | 0.55 | 1.80 | 0.026 · 0.153 · 0.231 % | 0.113 % (0.15) |
| | U | −0.53 | 1.02 | 0.60 | 1.98 | 0.021 · 0.146 · 0.325 % | 0.108 % (0.15) |
| | V | +0.34 | 0.93 | 0.62 | 1.92 | 0.0008 · 0.0036 · 0.0059 % | 0.0021 % (0.01) |
| 120 km 90 | I | −1.20 | 0.99 | 0.70 | 1.82 | 0.088 · 0.267 · 0.406 % | 0.154 % (0.3) |
| | Q | +1.20 | 0.94 | 0.64 | 1.82 | 0.029 · 0.130 · 0.221 % | 0.071 % (0.15) |
| | U | +1.86 | 0.96 | 0.71 | 1.78 | 0.027 · 0.104 · 0.162 % | 0.068 % (0.15) |
| | V | +0.06 | 1.10 | 0.79 | 2.08 | 0.0016 · 0.0049 · 0.0079 % | 0.0026 % (0.01) |
| 120 km 99 | I | +0.78 | 1.07 | 0.71 | 1.98 | 2.988 · 13.216 · 54.964 % | 0.528 % (0.6) |
| | Q | +2.83 | 1.15 | 0.75 | 1.99 | 1.425 · 6.144 · 16.962 % | 0.220 % (0.35) |
| | U | +0.77 | 0.86 | 0.64 | 1.73 | 0.981 · 4.478 · 11.390 % | 0.176 % (0.3) |
| | V | +0.85 | 0.88 | 0.67 | 1.71 | 0.0494 · 0.2138 · 1.1783 % | 0.0076 % (0.02) |

</details>

**Repeat the transport.** The path counts, streams and batches are those of the plan.
The first guided cell builds the guide, which takes about a CPU-minute, and later cells read it from the cache.
A finished cell is skipped when the command is repeated.

```sh
run_e4() {  # case, solar zenith angle, grid, estimator, paths, batch, streams
    for stream in $(seq 0 $(($7 - 1))); do
        python bin/e3.py --inputs work/e4-inputs --out work/e4-cells --case "$1" --sza "$2" --grid "$3" \
          --estimator "$4" --paths "$5" --batch "$6" --stream "$stream"
    done
}
run_e4 e4 30 day57 unguided 2000000 2000 4
run_e4 e4 60 day57 unguided 2000000 2000 4
run_e4 e4 80 day57 unguided 2000000 2000 5
run_e4 e4 87 full unguided 2000000 2000 2
run_e4 e4 90 full guided-3pass 1000000 1000 3
run_e4 e4 93 full guided-3pass 1000000 1000 3
run_e4 e4 96 full guided-3pass 1000000 1000 2
run_e4 e4 99 full guided-3pass 1000000 1000 2
run_e4 e4_toa 30 day57 unguided 2000000 2000 4
run_e4 e4_toa 60 day57 unguided 2000000 2000 4
run_e4 e4_toa 80 day57 unguided 2000000 2000 5
run_e4 e4_toa 87 full unguided 2000000 2000 2
run_e4 e4_toa 90 full guided-3pass 1000000 1000 2
run_e4 e4_toa 93 full guided-3pass 1000000 1000 2
run_e4 e4_toa 96 full guided-3pass 1000000 1000 2
run_e4 e4_toa 99 full guided-3pass 1000000 1000 2
python bin/judge_e3.py --cells work/e4-cells --ref work/e4-inputs/smartg_ground.npz --case e4 --sza 96 --stream 0 1
```

The case `e4_toa` selects the sensor at 120 km. [Runner](bin/e3.py)

## Other Table 19 checks

**IPRT E1.** Begin with the fingerprinted Rayleigh profile and SMART-G reference above.
The following example traces the zenith view at SZA 93°.
The transport JSON contains $I/E_0$.
The console and the SMART-G comparison use $\pi I/E_0$. [E1 runner](bin/e1.py) · [Unit and reference tests](tests/test_audit.py)

```sh
python bin/e1.py --tau "$TAU" --sza 93 --view 0 0 --out work/e1
python bin/audit_e1.py --runs work/e1/unguided --smartg "$SMARTG"
```

For the full comparison, run the following.
`audit_e1.py` reads the SMART-G file with netCDF4, so this comparison and the example above both need it.
The runner sets the sample counts, batches and seed schedule for each direction.
The audit reads ground-level Stokes $I$ and excludes horizontal directions from the weighted mean. [Direction grid](bin/e1.py) · [SMART-G weights and exclusions](bin/audit_e1.py) · [Published E1 results](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/VALIDATION.md#backward-monte-carlo-reference-1104)

```sh
for sza in 93 96; do
    python bin/e1.py --tau "$TAU" --sza "$sza" --out work/e1
    python bin/e1.py --tau "$TAU" --sza "$sza" --guided --out work/e1
done
python bin/audit_e1.py --runs work/e1/unguided --smartg "$SMARTG"
python bin/audit_e1.py --runs work/e1/guided-5pass --smartg "$SMARTG"
```

**Historical deep-angle runs.** The example below selects one unguided row.
To replay another row, take its SZA, estimator, analogue share, path count, batch size and seed from the deep-angle CSV.
An engine-moment row requires the additional argument `--field "$GUIDE_FILE"` with the historical field of SHA-256 `2d44b59f4f9124168721915673834505feaa58e753675e1ca068a0609a5351ca`.
The archived sampling cost over all rows is 75.21 CPU-hours, given by $\sum\mathtt{cpu\_seconds}/3600$.
The historical estimator restarts reflected paths slightly above the surface. [Deep-angle runs](runs/deep_check.csv) · [Field reader](bin/deep_check.py) · [Historical transport](historical/estimator.py)

```sh
python bin/deep_check.py --tree "$STATE_A" --sza 108 --estimator unguided \
  --alpha 0.3 --paths 12000000 --batch 4000 --seed 101
```

**Second-order quadrature.** With the same state A inputs, integrate the atmospheric second order at 108°.
Compare the `second_order` values from successive quadrature resolutions.
The JSON reports elapsed seconds.
The archive does not include the quadrature output. [Integrand and resolution options](bin/direct2.py) · [Published refinement check](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/VALIDATION.md#backward-monte-carlo-reference-1104)

```sh
for n2 in 64 128; do
    python bin/direct2.py --tree "$STATE_A" --sza 108 --n1 192 --sub 8 --az 192 --n2 "$n2" --out work/quad
done
```

**Layer resolution.** Use separate output directories for the state A, observer-split and uniformly refined trees.
Compare the observer-split spectra at 93° and 96°.
Compare the uniform-layer intensities at 555.8 nm at 93°, 105° and 108°.
The distribution supplies the input fingerprints.
The published validation gives the layer-study results.
The auxiliary per-run scores and sampling times are absent from the spectral archive. [Input manifests](runs/inputs/) · [Archived spectral schedule](runs/figure1.csv) · [Published layer study](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/VALIDATION.md#backward-monte-carlo-reference-1104)

Use the Figure 1 sweep with the settings below to repeat the auxiliary checks.
Seeds in a range are inclusive.
Each path count applies to one seed at one wavelength.

| Optical tree | Estimator | Wavelength index | SZA | Seeds | Paths |
|---|---|---|---|---|---:|
| State A | Unguided | 0–29 | 93°, 96° | 2201 | 1,400,000 at 93°, 1,500,000 at 96° |
| Observer split | Five passes | 0–29 | 93°, 96° | 2101 | 1,400,000 at 93°, 500,000 at 96° |
| Uniform 0.1 km | Five passes | 12 | 93°, 108° | 401–410 | 1,000,000 |
| Uniform 0.1 km | Five passes | 12 | 105° | 401–406 | 1,000,000 |
| State A | Five passes | 12 | 93° | 501–504 | 1,000,000 |
| State A | Five passes | 12 | 93° | 1 | 3,000,000 |
| State A | Five passes | 12 | 105° | 501–506 | 1,000,000 |
| State A | Five passes | 12 | 108° | 101–130 | 1,000,000 |

The table supplies replay parameters for these checks.
The run-by-run auxiliary schedule has no separate manifest in this distribution. [Available records](runs/)

## Dr.Jit speed measurements

The [performance tables](PERFORMANCE.md) come from `bin/speed.py` with the Dr.Jit extra installed.
Each `measure` command times one case and appends its rows to a CSV file; `summarize` turns the rows into the tables.
Set `GUIDED_MC_CACHE` to an empty directory first so that the guide build of each input is timed once; later cases on the same input read the cached guide. [Measurement script](bin/speed.py) · [Recorded rows](runs/speed.csv)

```sh
export GUIDED_MC_CACHE="$PWD/work/speed-cache"
LABEL="describe the machine"
GPU=metal  # or cuda
T=10       # LLVM threads for the multithreaded row
speed() {
    python bin/speed.py measure --label "$LABEL" --reps 12 --out work/speed.csv "$@"
}
speed --case C1 --tree examples/layers --wl 0 --albedo 0.3 --sza 102 --estimator guided-5pass \
  --paths numpy=131072,llvm:1=1048576,llvm:$T=8388608,$GPU=67108864 --numpy-batch 4000
speed --case C2 --tree examples/layers --wl 0 --albedo 0.3 --sza 96 --estimator unguided \
  --paths numpy=1048576,llvm:1=2097152,llvm:$T=8388608,$GPU=67108864 --numpy-batch 65536
speed --case C3 --tree "$STATE_A" --wl 12 --albedo 0.3762377272 --sza 105 --estimator guided-5pass \
  --paths numpy=65536,llvm:1=524288,llvm:$T=2097152,$GPU=16777216 --numpy-batch 16384
speed --case C4 --tree "$STATE_A" --wl 12 --albedo 0.3762377272 --sza 108 --estimator guided-5pass \
  --paths numpy=65536,llvm:1=524288,llvm:$T=2097152,$GPU=16777216 --numpy-batch 4000
python bin/speed.py summarize work/speed.csv
```

These are the settings of the Apple silicon rows.
The path counts and NumPy batch sizes of the other machine are in its rows of [runs/speed.csv](runs/speed.csv) (`paths`, `call` and `plan` columns).
The NumPy batch for each case and machine was the fastest of 4,000, 16,384 and 65,536 paths per call in a short pilot run.
`python bin/speed.py summarize runs/speed.csv` prints the published tables from the recorded rows.
Cases C3 and C4 need the state A tree checked against its [manifest](runs/inputs/state_A.sha256), as described under [Inputs for fresh transport](#inputs-for-fresh-transport).
