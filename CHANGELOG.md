# Changelog

## 0.2.0

Add four-component Stokes output and six-element aerosol scattering matrices.
`optics.layers` combines Rayleigh scattering and molecular absorption with a uniform aerosol layer specified by `AerosolBox`.
Add the IPRT E3 input, transport and comparison tools and the archived cell means and standard errors for E3 and its daytime E1 controls.
Add light and dark figures for the archived twilight comparisons and a script to regenerate them.
With default settings the intensity calculation is unchanged: the audit output and the means and standard errors of the README example are bit-for-bit identical to 0.1.0.
Aerosol matrices with nonzero $P_{34}$ require `components=4`.

## 0.1.0

First source distribution of the spherical backward Monte Carlo reference.
It includes the transport estimators, the archived run summaries for the
twilight comparisons, and a synthetic atmosphere for offline checks.
