# Covariance tests

## Table of contents

1. [Overview of the tests](#the_tests)
2. [Running the tests](#running)
3. [How much does the covariance change the forecast?](#convergence)
4. [Which errors can the component tests catch?](#checks)
5. [Reading a run and resuming it](#records)

## Overview of the tests <a name="the_tests"></a>

The shared test units README of Cosmolike Core, section "Covariance
tests", explains what these tests share with the other projects: the
covariance terms G, SSC and cNG, the commands, the fixed-derivative
forecast, the matrix checks, the goodness-of-fit comparison and the
records of a run. This guide calls it the shared section, names its parts
by their titles, and gives the DES Y1 × Planck survey facts and results.

The [data-vector tests](../data_vector/README.md) measure errors in the
mean prediction. These tests measure how numerical errors in the optical
3×2pt covariance change the constraints on cosmological parameters. The
run compares three numerical profiles of the covariance (MCMC, Midpoint
and Postprocessing) and two finer halo integrals added to Postprocessing,
with one set of derivatives and the same simulated noise. The results are
advisory: no threshold selects a setting, and the covariance used for
inference stays unchanged.

## Running the tests <a name="running"></a>

First compile the project with covariance support
([build instructions](../../covariance/README.md#running)). Run the
commands of the shared test units README of Cosmolike Core, section
"Running the covariance tests", with `COCOA_PROJECT=desy1xplanck`.

The runs write into the project's `projects/desy1xplanck/chains/`
folder; the paths below start at `chains/`. On a cluster, follow the
shared section's FAQ "How do I run the covariance tests on a cluster?"
with the same key. This project's [UofA example](run_uofa.sbatch) asks
for one node for five hours: ten MPI ranks with nine threads each, five
per socket, compute the derivatives, and two ranks with 45 threads each
build the matrices.

## How much does the covariance change the forecast? <a name="convergence"></a>

### Hold the data-vector derivatives fixed

The [accuracy driver](check_accuracy.py) computes the full optical 3×2pt
derivative matrix once, in 33 columns, at the **Highest** setting of the
[data-vector Fisher ladder](../check_fom_convergence.py), with both
non-Limber early exits off:

    accuracyboost: 3
    integration_accuracy: 2
    nonlimber_accuracyboost: 32
    CAMB AccuracyBoost: 3
    CAMB k_per_logint: 75

The optical 3×2pt Evaluate case has a neutrino mass of 0.06 eV and varies
both dark-energy coordinates around ΛCDM. The
[production covariance](../../covariance/README.md) uses its own
fiducial, with massless neutrinos and zero intrinsic alignment. The
shared section, "Holding the data-vector derivatives fixed", explains why
only the relative FoM changes measure numerical accuracy.

### Which numerical settings change?

The [profile reader](accuracy_profiles.py) resolves the
[committed MCMC4 baseline](../baseline_yamls/mcmc/EXAMPLE_MCMC4.yaml). It
checks the exact ordinary controls against the
[committed broad-point measurement](../data_vector/figures/postprocess_broad/summary.json)
and verifies that record's input hash. The measured postprocessing input is
`level10_likelihood` with `ordinary_camb`; the record's `refined_likelihood`
and `refined_camb` describe its comparison reference. That measurement is
for the NLA 6×2pt mean vector. This covariance test takes the common
optical numerical inputs and computes only the galaxy/shear 3×2pt
covariance. It has no measured postprocessing accuracy for 6×2pt
covariance or a certified w0wa setting.

**Table 1.** MCMC, Midpoint and Postprocessing vary only the common
Gaussian radial quadrature. The names place the trials next to the
measured ordinary and level-10 optical inputs; a covariance Gauss–Legendre
level is not the same control as the native likelihood's integration level.
All three retain the production survey, noise and
[base integration settings](../../covariance/default.yaml).

| Setting | MCMC | Midpoint | Postprocessing |
| --- | ---: | ---: | ---: |
| Shared core table factor `core_accuracyboost` | 1 | 1 | 1 |
| Gaussian radial level `integration_accuracy_limber` | 1 | 2 | 3 |
| Gaussian nodes per radial panel | 128 | 256 | 512 |
| Halo level `integration_accuracy_halo`, inherited | 0 | 0 | 0 |
| Signal cutoff `ell_max` | 75,000 | 75,000 | 75,000 |
| Data-vector exclusive non-Limber cap | 150 | 150 | 150 |
| Covariance last corrected multipole `nonlimber_lmax` | 149 | 149 | 149 |
| FFTLog distance factor `nonlimber_accuracyboost` | 1 | 1 | 1 |
| FFTLog distance samples | 4,097 | 4,097 | 4,097 |
| CAMB `AccuracyBoost` | 1.05 | 1.05 | 1.05 |
| CAMB `k_per_logint` | 10 | 10 | 10 |
| CAMB input `kmax` in inverse Mpc | 10 | 10 | 10 |
| Likelihood `kmax_boltzmann` in inverse Mpc | 7.5 | 7.5 | 7.5 |
| Effective CAMB range in inverse Mpc | 10 | 10 | 10 |

**How to read Table 1.** Only the Gaussian radial rule changes between
the three profiles. It is one rule for every galaxy and shear pair, so the
three profiles measure the sensitivity to one shared covariance integral;
the shared section, "The three profiles and the halo refinements", says
what each control does. The non-Limber correction runs through multipole
149 without the likelihood's early exits. CAMB, the FFTLog grid and all
physical inputs are fixed.

### How much does the halo quadrature matter?

The three profiles of Table 1 all use 96 halo nodes. Two more covariances
repeat Postprocessing with only `integration_accuracy_halo` raised. The
shared section, "The three profiles and the halo refinements", lists what
this control refines and how to read each pair.

**Table 2.** The halo check reuses the Postprocessing matrix from Table 1
and adds two finer integration rules.

| Matrix | Halo level | Nodes per radial, mass and tree panel | Tree panels |
| --- | ---: | ---: | ---: |
| `postprocessing` | 0 | 96 | 20 |
| `halo_128` | 1 | 128 | 21 |
| `halo_256` | 2 | 256 | 22 |

### Check the covariance before solving

The real-space covariance has 1,500 optical rows: 30 angular bins for
10 source pairs in each of ξ₊ and ξ₋, 24 lens–source pairs in γₜ and six
lens bins in galaxy clustering. The native dataset has 1,809 rows, including
309 CMB-lensing rows that this covariance does not model. Its 3×2pt
likelihood retains 635 optical rows. The
[mask test](test_fom_mask.py) checks optical pair identities and angular
bins before the same indices are applied on both covariance axes. The
full run checks this mapping against the initialized likelihood. The
shared section, "Checking the covariance before solving", lists the
matrix checks; a nonpositive mode in the total stops the test.

### Read the FoM comparison

The run reports the signed changes of the three FoMs that the shared
section, "Reading the FoM comparison", defines: $`(w_0,w_a)`$, and
$`(10^9A_s,\Omega_m)`$ with dark energy free and in ΛCDM. A run writes
them for the six pairs of covariances, with the largest change of a
marginalized error, to `convergence.md` and `convergence.json` in its
folder.

### Would the same data pass a goodness-of-fit check?

Every covariance scores the same Gaussian mocks, drawn from
Postprocessing. The reference $`\chi^2`$ distribution has 635 degrees of
freedom, one per retained optical row. The shared section, "The
goodness-of-fit comparison", defines the statistic, the probability to
exceed (PTE) and the component replacements, which look for changes of
G, SSC and cNG that cancel in the total.

## Which errors can the component tests catch? <a name="checks"></a>

The component tests check single covariance terms on small test surveys.
The shared section, "Which errors can the component tests catch?", pairs
each test file of this folder with the error it catches. The forecast
comparison of Table 1 uses the full optical survey and its 3×2pt
likelihood mask, and the [forecast test](test_forecast.py) runs the
project forecast check of the Cosmolike Core README with the project's
covariance adapter.

## Reading a run and resuming it <a name="records"></a>

Each run keeps its records in `chains/covariance_tests/<run>`; the FoM
and goodness-of-fit results are in `convergence.md` and
`convergence.json` there. Run the commands of the shared test units
README of Cosmolike Core, section "Reading a run and resuming it", with
`COCOA_PROJECT=desy1xplanck`.
