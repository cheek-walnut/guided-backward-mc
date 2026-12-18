# Performance

This page compares the sampling speed of the optional Dr.Jit zones tracer with that of the NumPy estimator, which was the only estimator up to 0.2.1.
Both run the same segment estimator with the same guide.
The timings are those of version 0.3.1. Later versions shorten the shell loops of the tracer without changing its scores and have not been timed here. [Measurement script](bin/speed.py) · [Recorded rows](runs/speed.csv) · [Reproduction](REPRODUCE.md#drjit-speed-measurements)

## Cases and machines

| Case | Input | Wavelength index, albedo | Estimator | SZA |
|---|---|---|---|---|
| C1 | Synthetic atmosphere `examples/layers` (9 layers) | 0, 0.3 | Five-pass guide | 102° |
| C2 | Synthetic atmosphere `examples/layers` | 0, 0.3 | Unguided | 96° |
| C3 | State A (161 layers) | 12, 0.3762377272 | Five-pass guide | 105° |
| C4 | State A | 12, 0.3762377272 | Five-pass guide | 108° |

The view is the Figure 1 pixel: observer 0.1 km above the surface, elevation 20.25°, azimuth 0.5° from the Sun.
Both estimators use the `sweep.py` sampling defaults.

| Machine | CPU threads used | GPU backend |
|---|---|---|
| Apple silicon (macOS arm64) | 10 | Metal, Apple silicon GPU with 16 GB unified memory |
| x86-64 (Linux) | 22 | CUDA, 10 GB NVIDIA GPU |

## Speedup over one NumPy worker

Each entry is the number of paths sampled per wall second divided by that of NumPy on the same machine and case, with a 95 % interval in parentheses.

| Case | Machine | NumPy paths/s | LLVM, 1 thread | LLVM, 10 or 22 threads | GPU |
|---|---|---:|---|---|---|
| C1 | Apple silicon | 12,328 | 25.1 (24.6–25.5) | 152 (145–157) | 1,620 (1,610–1,620) |
| C1 | x86-64 | 10,125 | 28.5 (28.4–28.7) | 346 (344–348) | 4,850 (4,820–4,880) |
| C2 | Apple silicon | 98,497 | 3.7 (3.55–3.8) | 20.5 (19.5–21.3) | 247 (243–252) |
| C2 | x86-64 | 56,447 | 6.2 (6.18–6.21) | 83.3 (83–83.7) | 1,030 (1,020–1,030) |
| C3 | Apple silicon | 5,685 | 14.2 (14.1–14.3) | 87.3 (85.6–89) | 869 (866–872) |
| C3 | x86-64 | 5,798 | 13.3 (13.2–13.3) | 180 (179–181) | 2,870 (2,860–2,880) |
| C4 | Apple silicon | 5,591 | 14.4 (14.2–14.6) | 88.5 (86.9–90.1) | 878 (871–885) |
| C4 | x86-64 | 5,656 | 13.6 (13.5–13.6) | 184 (184–184) | 2,940 (2,930–2,940) |

- The denominator is one NumPy worker on one thread.
  Running N NumPy workers on separate cells with `sweep.py --jobs N` divides these factors by up to N.
- The timer covers only the sampling calls, `estimator.run` for NumPy and `Tracer.run` for Dr.Jit, after one untimed warm-up call.
  The Dr.Jit time includes the return of the scores to host memory.
  The NumPy batch is the fastest of 4,000, 16,384 and 65,536 paths per call in a short pilot on each machine and case.
- The factors compare the two implementations, not only the hardware.
  The tracer returns float32 scores and uses its own random streams and lane scheduling; NumPy returns float64 scores.
- These are wall-clock factors.
  The guide efficiencies near the top of the [README](README.md) use sampling CPU seconds instead.
- The four cases are examples of workloads.
  C1 and C2 differ in the solar zenith angle as well as in guiding, so their ratio does not isolate the effect of the guide.
- With the five-pass guide, a Dr.Jit path on state A (C3, C4) costs three to four times as much as on the synthetic atmosphere (C1), while a NumPy path costs about twice as much, so the guided factors are smaller on state A.

## Speedup at equal precision

The time to reach a given relative standard error also depends on the variance per path.
Dividing the speedup by the ratio of relative variances per path gives the ratio of times to reach the same relative standard error.
Without a guide both estimators follow the same sampling laws, so the underlying variance ratio is one apart from rounding.
With a guide the tracer picks directions in two stages, which changes the variance per path but not the mean. [Direction sampling](METHOD.md#drjit-path-sampling)
The table gives the ratio estimated from the replicates.

| Case | Machine | LLVM, 1 thread | LLVM, 10 or 22 threads | GPU | Variance ratio, GPU |
|---|---|---|---|---|---|
| C1 | Apple silicon | 22.2 (20.4–24.1) | 140 (129–152) | 1,490 (1,390–1,600) | 1.08 (1.01–1.16) |
| C1 | x86-64 | 25.3 (23.3–27.4) | 320 (298–341) | 4,470 (4,170–4,770) | 1.09 (1.01–1.17) |
| C2 | Apple silicon | 3.76 (3.59–3.93) | 20.7 (19.6–21.6) | 248 (242–255) | 0.996 (0.979–1.02) |
| C2 | x86-64 | 6.23 (6.01–6.5) | 82.8 (80.3–85.9) | 1,020 (991–1,050) | 1.01 (0.977–1.04) |
| C3 | Apple silicon | not stable | not stable | not stable | 1.04 (0.772–1.5) |
| C3 | x86-64 | not stable | not stable | not stable | 0.725 (0.349–1.83) |
| C4 | Apple silicon | not stable | not stable | not stable | 0.713 (0.389–1.45) |
| C4 | x86-64 | not stable | not stable | not stable | 0.715 (0.393–1.45) |

On state A the variance ratio is not stable enough to report: a single NumPy path held 10–48 % of the summed squared scores, so the NumPy variance rests on a few paths.
At C1 the ratio lies slightly above one, together with the low NumPy mean described below; both are what a NumPy sample that missed some rare large paths would show.
The table shows an equal-precision speedup only where no single path holds 5 % of the summed squares in either estimator and leaving out any one replicate moves the variance ratio by at most 30 %.

## Agreement of the means

The pooled mean intensity of every Dr.Jit backend agreed with that of NumPy within 3.1 standard errors in all 24 comparisons.
The largest differences, from 2.8 to 3.1 standard errors, are at C1, where all six tracer rows lie about 0.48 % above the same NumPy mean of 1.57 million paths.
In C1 both machines drew the same random streams with the same NumPy batch, so their two NumPy samples agree to about 15 digits and all six rows are in effect compared with one NumPy sample.
A separate larger run of C1 with LLVM and other random streams, 12 million NumPy paths against 120 million tracer paths, gave a difference of −0.09 % ± 0.06 %, so the 0.48 % is not a bias of the tracer.
The other 18 comparisons agree within 1.3 standard errors.

## Fixed costs

| Five-pass guide build (NumPy, one thread, wall) | Apple silicon | x86-64 |
|---|---:|---:|
| Synthetic atmosphere | 33 s | 74 s |
| State A | 103 s | 202 s |

The guide is built once for each state and wavelength and cached; the tracer uses the same guide.
The first call of each backend in a case was not timed.

## Method

- Each case ran 12 replicates with the default `--seed 1`.
  A replicate runs every backend once with its own random stream, in the order of one row of a Williams design, so that every backend takes every position equally often and follows every other backend equally often.
- Throughput is pooled over replicates as total paths over total wall seconds.
- Intervals are 95 % percentile bootstrap intervals with 10,000 resamples of whole replicates, so each resample keeps the backends of one replicate together.
- `summarize` also reports the range of each ratio when one replicate is left out, the largest single path's share of the summed squares and the z score of each mean against NumPy.
  It stops with an error if a planned replicate or backend is missing or repeated.
