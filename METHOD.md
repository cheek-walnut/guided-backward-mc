# Estimating twilight intensity

The observable is the radiance in the observer's viewing direction divided by the normal-incidence solar irradiance $E_0$.
The Sun is a collimated, unpolarised source.
The estimator follows straight rays through layers of uniform optical properties: concentric shells, unless a [saddle or ridge world](#saddle-and-ridge-worlds) is chosen.
By default a path carries an adjoint Stokes row $a=(a_I,a_Q,a_U)$ starting at $(1,0,0)$ to measure intensity.
With `components=4` the row also carries $a_V$ through every scattering.
Aerosol matrices with nonzero $P_{34}$ couple $V$ back into $I$, $Q$ and $U$, so they require `components=4`.
With `stokes=True`, `observer_rows` starts one analyser per requested Stokes component and `run` returns a score per path, scattering order and analyser.
The positive $Q$ axis lies in the observer's local meridian.
At zenith or nadir, `meridian_rotation` gives the rotation from the fallback meridian to the requested viewing azimuth. [Observer frame](gmc/phase.py) · [Viewing geometry](gmc/scene.py)

The default Rayleigh depolarisation factor is 0.03.
The code rotates the Stokes row into and out of the scattering plane at each event.
The original optical trees supply only aerosol $P_{11}$ and those aerosols depolarise the scattered light.
For E3 and E4, `optics.layers` combines Rayleigh scattering and molecular absorption with uniform extinction inside one `AerosolBox` (E3) or two (E4), each with its own matrix.
Two tables must share their scattering angles.
The solver interpolates $P_{11},P_{12},P_{22},P_{33},P_{34},P_{44}$ linearly in scattering angle and divides all six elements by the spherical mean of the interpolated $P_{11}$.
This unit-mean normalisation matched the daytime comparisons, where using the unnormalised table for direct sunlight gave large discrepancies. [Phase matrices](gmc/phase.py) · [Optical inputs](gmc/optics.py)

The IPRT file's fourth phase element enters the Mueller matrix at $(3,4)$ with its tabulated sign and at $(4,3)$ with the opposite sign.
MC $V$ and the published SMART-G $V$ have opposite signs, so the E3 and E4 comparisons use $-V_{\rm MC}$.
An independent reference with a documented handedness convention is needed to settle the sign. [E3 comparison](REPRODUCE.md#iprt-phase-iii-e3) · [E4 comparison](REPRODUCE.md#iprt-phase-iii-e4)

## Light received from one segment

Let $t$ be distance along the current look direction $\hat d$, up to the next boundary at distance $D$.
Let $T(t)=\exp[-\tau(t)]$ be transmittance back to the segment origin.
Let $T_\odot(t)$ be transmittance from the point to the Sun in direction $\hat s$.
The Earth's shadow gives $T_\odot=0$.
Write $\beta_s$ for the total scattering coefficient and $M$ for the scattering-fraction-weighted Mueller matrix.
Its intensity phase function has mean one over solid angle.
With $e_I$ the unit vector selecting the intensity component of the incident sunlight, scattering into the segment contributes

$$
\int_0^D T(t)\,\beta_s(t)\,T_\odot(t)\,
       a M(-\hat s,-\hat d)e_I\,\frac{dt}{4\pi}.
$$

Cuts in distance and in integrated scattering coefficient divide the segment into intervals.
A uniform draw in each interval estimates its integral as width times integrand.
At a Lambertian ground endpoint the direct score also includes
$a_I T(D) A \max(0,\hat n\cdot\hat s)T_\odot(D)/\pi$.
Here $A$ is ground albedo and $\hat n$ is the surface normal.
A ray leaving the atmosphere has no boundary score. [Segment and surface scores](gmc/estimator.py) · [Interval construction](gmc/guide.py)

## Sampling the next event

For interval $j=[l_j,h_j]$, the analogue collision mass is $m_j=T(l_j)-T(h_j)$.
A ground endpoint has mass $T(D)$.
A top endpoint has mass zero.
Normalising these masses gives event probabilities $p^a$, conditional on collision for a ray leaving the atmosphere.
The guide weights each interval by its width times $T\beta_s$ times the estimated source at the sampled point.
Its ground weight is $T(D)A$ times an estimated mean radiance.
Normalising these weights gives $p^g$.
The actual probability of event $j$ is $p_j=\alpha_s p^a_j+(1-\alpha_s)p^g_j$.
The sampler uses $p^a$ alone when the guide weights sum to zero. [Event probabilities](gmc/estimator.py)

Within a selected interval, the conditional density is $T(t)\beta_e(t)/m_j$, where $\beta_e$ is extinction.
Dividing the physical scattering density $T(t)\beta_s(t)$ by the full sampling density gives $(\beta_s/\beta_e)m_j/p_j$.
The discrete ground weight is $T(D)A/p_{\rm ground}$.
Reflection retains the intensity component and draws the next direction from the Lambert cosine law. [Continuation weights](gmc/estimator.py)

At a scattering event, the guide gives direction cell $c$ a mass proportional to its central $P_{11}$, stored radiance and solid angle $\Omega_c$.
The sampler draws uniformly in solid angle within the selected cell.
For normalised cell mass $b_c$, the density at the new look direction $\omega$ is

$$
q(\omega)=\alpha_d q_{\rm phase}(\omega)+(1-\alpha_d)b_c/\Omega_c .
$$

Both sampling branches evaluate this full density at the direction drawn.
The angular update multiplies the path row by $M(-\omega,-\hat d)/(4\pi q(\omega))$.
For aerosols, linear inversion of the tabulated cumulative probability gives a piecewise constant sampling density in scattering cosine.
The physical phase matrix uses the interpolated phase function.
A dark guide uses the phase sampler alone. [Direction sampler](gmc/estimator.py) · [Phase density](gmc/phase.py) · [Density tests](tests/test_phase.py)

## Why the guide preserves the expectation

The Figure 1 and Figure 3(d) guides start from the solver's own single-scattering field with direct ground light.
Each pass projects that field onto six real spherical harmonics through degree two.
It then integrates the resulting source along rays.
Figure 1 uses five passes.
Figure 3(d) uses ten.
The E4 cells at solar zenith angles of 90° and beyond use three. [Field projection](gmc/guide.py) · [Pass counts](gmc/build.py) · [Published comparison](https://github.com/cheek-walnut/sosfuse2/blob/v1.10.5/docs/VALIDATION.md#backward-monte-carlo-reference-1104)

Only the earlier deep-angle comparison offers an engine-moment guide read from a separate file.
The transport code never imports sosfuse2.
Conditional on a path and its sampled segment points, let $P$ be the actual continuation law and $K$ the physical transport kernel.
Positive analogue and phase shares give $P$ support wherever $K$ contributes.
Sampling with weight $dK/dP$ then gives $\mathbb{E}_P[(dK/dP)F]=\int F\,dK$ for the remaining path score $F$.
Roulette with survival probability $r>0$ has mean multiplier $r(1/r)=1$.
The direct segment score integrates to its physical value in expectation.
Iteration recovers the scattering series for finite expected radiance.
An engine field can therefore change sampling variance without changing the expected intensity. [Historical field reader](bin/deep_check.py) · [Historical weights](historical/estimator.py) · [Tests with deliberately inaccurate guides](tests/test_estimator.py)

The guided sweep sets its roulette scale $R$ to the guide radiance in the initial view, or to 0.25 where that radiance is zero.
Its default survival probability is $r=\mathrm{clip}(a_I(L_{\rm guide}+0.001R)/R,0.05,1)$ after the event.
The unguided sweep uses $r=\mathrm{clip}(a_I/0.25,0.05,1)$.
The current estimator raises an error if a path survives the default limit of 400 events. [Sweep parameters](bin/sweep.py) · [Survival law and limit](gmc/estimator.py)

The historical runner reports the number of capped paths.
The archived summaries omit this count. [Event-limit test](tests/test_estimator.py) · [Historical runner](bin/deep_check.py) · [Archived columns](runs/deep_check.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/guide-efficiency-dark.png">
  <img src="docs/figures/guide-efficiency-light.png" alt="Sampling efficiency at 105 and 108 degrees for the unguided estimator and the one-pass and five-pass guides">
</picture>

Efficiency is $1 / [(\mathrm{SE}(I)/I)^2 t_{\mathrm{CPU}}]$. [Deep-angle runs](runs/deep_check.csv)

## Related methods

Backward Monte Carlo for the polarised twilight sky in a spherical atmosphere goes back to [Collins et al. (1972)](https://doi.org/10.1364/AO.11.002684) and [Blättner et al. (1974)](https://doi.org/10.1364/AO.13.000534).
Guiding the free path, the scattering direction and the roulette with an approximate radiance field follows deterministic importance methods such as CADIS in neutron transport ([Wagner and Haghighat, 1998](https://doi.org/10.13182/NSE98-2)) and volume path guiding in rendering ([Herholz et al., 2019](https://doi.org/10.1145/3230635)).
Twilight-specific variance reduction also appears in the spherical model MCC++ ([Postylyakov, 2004](https://doi.org/10.1016/j.jqsrt.2004.01.009)) and in an open-source deep-twilight code ([Muno459/twilight](https://github.com/Muno459/twilight/tree/411c293f518f75b8f69c98d5401aa32c87aeb0f6)).
This code applies these ideas with a guide built from its own single-scattering field and evaluates them for ground-based views at solar zenith angles up to 108°.

## Dr.Jit path sampling

The zones tracer uses the same stratified direct score, single event distribution, mixture of phase and guide directions, and Russian roulette as NumPy with `mode='segment'`.
The guide affects only the sampling probabilities.
Zones evaluates the phase function once for each of twelve groups of guide cells, at the mean guide direction of the group, and then picks a cell inside the group by its guide radiance times its solid angle; NumPy evaluates it at every cell centre.
Zones also turns the event, direction and roulette probabilities into integer counts out of 2²³ and divides by the counts it used, so both tracers estimate the same radiance, with a different variance per path when a guide is used.
Zones traces paths in float32 and NumPy traces them in float64.

Philox generates random draws keyed by path, depth and stratum.
In `tracer.run(count, seed, offset=0, *, loop=DEFAULT_LOOP)`, path `i` uses counter `offset + i`.
For successive calls with one seed, advance the offset by the number of paths already traced.
An `offset + count` above 2³² raises `E_ZONES_COUNT`.
Continue with a new seed and offset zero when the counters run out.

The default loop, `'refill:65536'`, traces paths in one kernel with a fixed pool of up to 65,536 lanes.
Each lane takes the next path when its current path ends.
The refill loop also accepts `'refill'` (32,768 lanes) or an explicit lane limit with `'refill:L'`.
The `'symbolic'` loop also traces paths in one kernel, and `'chunked:K'` runs the lane loop in chunks.
The `'wavefront'` loop launches a kernel at each depth.
The lane loops skip or group atmospheric shells that cannot change the result. `Tracer` keywords switch these shortcuts off without changing a score when the levels are at least 3 cm apart and the top is at most 200 km.
The `validate`, `skip_zero_shells` and `metrics` options of `run` apply to the lane loops; `'wavefront'` ignores them.
Choose a path count per call that fits device memory. [Score reproducibility](LIMITATIONS.md#drjit-zones)

## Saddle and ridge worlds

The ground is $z=f(x,y)$ for $|x|,|y|\le L$, and the optical properties depend on the vertical offset $h=z-f(x,y)$ alone.
The world is therefore a curved but layered atmosphere, and it has no horizontal variation at fixed height.
`Saddle` uses $f=x^2/a^2-y^2/b^2$ with $a^2=b^2=12742$ km and $L=1200$ km by default.
`Ridge` keeps this surface for $|x|\le1200$ km and continues it with matching slope by parabolas of radius of curvature 6,371 km, with $L=4800$ km.
Outside the patch there is vacuum, so light enters and leaves through its sides. A ray can leave the air, cross vacuum and enter the air again. [Geometry](gmc/surface.py)

The transport equations are those of the sphere; the local vertical is the normal of the level surface.
A guide table holds the radiance and nine real spherical harmonics through degree two on nodes in $x$, $y$ and $h$, for one direction of the Sun.
By default the nodes follow the edge of the shadow in height steps of 5 km. [Table and lookups](gmc/guide_patch.py)
`gmc_drjit.ridge.bake` fills the table on the CPU or a GPU, starting from the directly lit field and adding one order per pass. [Bake](gmc_drjit/ridge/bake.py)

The kernel samples events, directions and roulette like the zones tracer, with 12 sectors of guide cells.
Inside the chosen cell it draws a point from a slightly enlarged rectangle and redraws, at most 32 times, until the point falls in the cell after rounding; a path that never succeeds stops the run with an error. In this way every direction up to the immediate surroundings of the local vertical has a positive guide density.
With `alpha_g` set, ground reflections follow the cosine law with that share and otherwise the table, with the matching weight. [Kernel](gmc_drjit/ridge/estimator.py) · [Directions](gmc_drjit/ridge/guide.py)

## Reading the scores

The total includes atmospheric scattering and ground reflection.
The column `a3p` gives the intensity from at least three atmospheric scatterings without ground reflection.
The corresponding contribution from paths with ground reflection is `g3p`.
The sweep adds these contributions per path before estimating their combined standard error.
The spectral archive calls the combined mean `high_I`. [Order assignment](gmc/estimator.py) · [Per-path sum](bin/sweep.py) · [Archived columns](runs/figure1.csv)

| Check | Quantity tested |
|---|---|
| [Geometry](tests/test_geometry.py) | Slant columns against distance stepping, partial-column inversion and rays leaving the surface. |
| [Scattering](tests/test_phase.py) | Intensity after two Rayleigh scatterings, rotation invariance and the angular sampling density. |
| [Estimator](tests/test_estimator.py) | Directional moments, guided and unguided means, point and segment scores, and surviving weights on a second segment. |
| [Guide and sweep](tests/test_build.py) | Guide-cache identity, repeated projection, fixed path counts and repeatability. |
| [Aggregation](tests/test_audit.py) | Path-weighted spectra, complete seed luminances, choice of engine denominator and E1 intensity units. |
