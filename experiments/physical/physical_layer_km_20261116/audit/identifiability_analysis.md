# Parameter identifiability

The finite-layer core depends on a=1+K/S and optical depth u=t sqrt(K(K+2S)). For any positive c, replacing (K,S,t) by (cK,cS,t/c) preserves K/S and u. The complete predicted spectrum is identical. Absolute K, S and physical t therefore cannot all be recovered without an independent scale constraint.

Even a known matched substrate gives only one backed-reflectance observation per wavelength. A state with L reflectance bands has 2L unknown coefficient values plus an unknown shared thickness. Fixing thickness still leaves L observations for 2L coefficient values. Smoothness or priors can select an estimate but do not independently establish the actual material coefficients. If R is truly R_infinity, K/S can be inferred, while S and thickness remain unresolved.

## Synthetic evidence

results/scale_nonidentifiability.csv uses five exact scale transformations. Their maximum spectral differences are at floating-point precision. results/single_wavelength_nonidentifiability.csv changes K/S as well as thickness on a fixed substrate and fixed S, reproducing the same reflectance through four distinct parameter sets. The latter is a synthetic algebraic example, with no CSP fitting or test-label use. The local Jacobian with respect to log(K),log(S),log(t) has rank1 and a two-dimensional nullspace for a single scalar reflectance.

## What is required for forward prediction

Absolute micrometer thickness is not always essential if independently calibrated dimensionless optical-layer parameters Kt and St, or equivalent free-layer reflectance/transmittance, are available for a reproducible application. The current dataset has neither independently calibrated Kt/St nor paired R/T or matched-background records. Candidate silk reflectance reduces one potential unknown only after backing and geometry matching are established. It does not separate layer absorption, scattering and thickness.

## Training-calibrated alternatives

Multiple combination spectra could constrain a carefully defined effective model under verified preparation rules, matched substrates and explicit scale/regularization assumptions. Observation counts alone do not validate those assumptions. Current layer order and thickness metadata are incomplete. A future training-only calibrated physical model would be a separate experiment, with validation-based choices and one final test. This stage selects feasibility branch C and performs no such calibration.
