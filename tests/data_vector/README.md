# Data-vector and likelihood tests

[View all saved plots](FIGURES.md).

The tests compare against a saved snapshot of the project, the folder
`frozen/`. In this guide, "frozen" means "stored in that snapshot". The
snapshot and its checksum list `manifest_sha256.json` are in the parent
`tests/` directory. "Native" means the CosmoLike C library, as opposed
to CAMB and the Python wrappers.

The tests check three things:

- the DES Y3 × Planck PR4 likelihood reads its inputs correctly;
- a change of a parameter or a setting updates the prediction;
- the numerical settings are accurate enough for the 6×2pt data vector.

Separate comparisons test the hybrid emulator pipeline against CAMB.
In this pipeline, called EMUL2, neural-network emulators replace CAMB
and CosmoLike still computes the projections.

The tests measure numerical accuracy with the prediction distance:

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested prediction minus the reference
prediction, on the data rows kept by the scale-cut mask, and $`C`$ is
the measurement covariance. A numerical setting passes when
$`\Delta\chi^2 < 0.2`$ at every tested point.

The frozen-reference checks also catch race conditions. A race
condition is a bug where evaluating several points in a row corrupts a
later result through leftover internal state or colliding OpenMP
threads.

The broad-prior accuracy diagnostics and the E5 hybrid-emulator
comparison are advisory: they report distances without requiring every
point to pass. The focused native check and the all-settings check
(every CAMB and CosmoLike setting at its MCMC value against every
setting refined) require every one of their 25 points to stay below the
stated limit.
E1–E4 pin frozen emulator scores and repeatability. The other checks
assert their stated conditions.

The CosmoLike core describes how each shared check works, in
its README, section "The shared data-vector checks".
This guide records what DES Y3 × Planck PR4 runs and what it measured.

The frozen-reference, race-condition and accuracy checks build their
models in worker processes. The photo-z, non-Limber and cache checks
build models inside pytest. The isolation keeps successive
compiled-library states from affecting unrelated checks.

The appendix section [FAQ: What do the terms of this guide mean?](#terms) defines the terms this guide uses.

# Table of contents

1. [Running the tests](#run_tests)
    1. [End-to-end run](#end_to_end)
    2. [Numerical selections](#numerical_selections)
    3. [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)
2. [The tests](#the_tests)
    1. [CAMB settings of the checks](#camb_baseline)
    2. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
        1. [Accuracy of the FAST-PT grids](#fastpt_minimum)
    3. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
    4. [The EE2 modification tests](#ee2_tests)
    5. [The EE2 race-condition test](#ee2_race)
    6. [Frozen emulator checks](#advisory_checks)
    7. [Scale-cut diagnostics](#scale_cut_diagnostics)
        1. [Clustering windows](#clustering_windows)
    8. [Native integration accuracy](#native_integration_accuracy)
        1. [Cosmologies and nuisance parameters](#native_integration_points)
        2. [Broad-prior stress points](#native_integration_broad)
        3. [Running the native integration check](#native_integration_running)
    9. [Accuracy checks](#accuracy_checks)
        1. [All MCMC settings at focused points](#focused_full_accuracy)
        2. [All-settings cost diagnostic](#accuracy_cost)
    10. [The N-random-models check](#nmodels_check)
        1. [Running the N-random-models check](#nmodels_running)
        2. [How the points are drawn](#nmodels_draw)
        3. [The N-random-models figure](#nmodels_figure)
        4. [Measured N-random-models results](#nmodels_results)
    11. [Baryonic feedback checks](#baryon_checks)
    12. [The photo-z convention checks](#photoz_conventions)
        1. [Redshift-table state (`test_nz_cache_roundtrip.py`)](#nz_cache_roundtrip)
    13. [The non-Limber checks](#nonlimber_checks)
    14. [The sector-ladder cache check](#cache_ladder)
    15. [Setting sequences](#setting_sequences)
    16. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
3. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
    1. [Analysis and emulator bounds](#emulator_training_range)
    2. [Saved comparison figures](#emulator_figures)
    3. [Benchmarks and the physics guard](#emulator_benchmarks)
    4. [Running the comparison](#emulator_running)
    5. [Plot a saved comparison](#emulator_plot)
    6. [Regenerating the saved reference](#fisher_reference_regeneration)
4. [FoM convergence](#fom-convergence)
    1. [FoM changes along the ladder](#fom_ladder_results)
    2. [What the FoM measures](#fom_definition)
    3. [Why one full Fisher calculation is enough](#fom_noise_model)
    4. [Quick screen](#fom_quick_screen)
    5. [Running the FoM checks](#fom_running)
5. [Appendix](#appendix)
    1. [FAQ: What do the terms of this guide mean?](#terms)
    2. [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)
    3. [FAQ: What does this project's snapshot hold?](#frozen_copy)
    4. [FAQ: How can maintainers refresh the snapshot?](#refreeze)
    5. [FAQ: Why does the non-Limber galaxy clustering use separable growth?](#gg_growth_fix)

## Running the tests <a name="run_tests"></a>

Every output of the tests goes below the project's `chains/` folder,
`projects/desy1xplanck/chains/`, which the repository does not track. This
guide writes output paths from `chains/` on, for example
`chains/data_vector_tests/`; commands keep the full path, because they
run from `Cocoa/`.

Use Bash in the main `cocoa/Cocoa/` directory with the Cocoa Conda
environment activated.

**Step :one:**: Load Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :three:**: Run the data-vector tests.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector
```

The standalone commands below use the same setup. The pytest options
do the following:

- `-s`: show the diagnostics that a check prints;
- `-v`: print the name and status of each test.

Some checks run in a child process. The parent test checks the exit
status and the assertions. An error message from the C library alone
proves nothing.

**Step :four:** (optional): Run only the unittest classes. The pytest command
above also runs the standalone and parameterized tests.

```bash
python -m unittest discover -s projects/desy1xplanck/tests/data_vector -v
```

### Run the end-to-end tests <a name="end_to_end"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads per MPI rank, two MPI ranks and
one BLAS thread. `COCOA_RANKS` is the number of MPI processes of the
steps that scale; without it, the run uses `SLURM_NTASKS` in a Slurm
allocation or two ranks outside Slurm.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 COCOA_RANKS=2 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 COCOA_RANKS=2 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Check the scripts and the survey inputs without running
the accuracy scans ([check_end_to_end.sh](check_end_to_end.sh)).

```bash
source projects/desy1xplanck/tests/data_vector/check_end_to_end.sh
```

**Step :three:**: Run the numerical checks, the frozen regression and the
hybrid-emulator comparison with the [end-to-end script](run_end_to_end.sh).
Run one of these alternatives.

With the saved Fisher inputs, without the FoM screens:

```bash
source projects/desy1xplanck/tests/data_vector/run_end_to_end.sh
```

With the Fisher summaries recomputed and the FoM convergence checks
(`--with-fisher`):

```bash
source projects/desy1xplanck/tests/data_vector/run_end_to_end.sh --with-fisher
```
The [covariance tests](../covariance/README.md) have a separate runner.
They hold the data-vector derivatives fixed and vary the covariance.

### What the numerical selections measure <a name="numerical_selections"></a>

The four checks use **cosmic shear, 2×2pt, 3×2pt and 6×2pt**.
The 6×2pt check changes galaxy × CMB lensing (`integration_accuracy_gk`),
shear × CMB lensing (`integration_accuracy_ks`) and CMB lensing auto
(`integration_accuracy_kk`) separately. The projection of those three
spectra uses Limber. Changing the integration grid tests the integral
within that approximation. CosmoLike has no non-Limber calculation of
galaxy × CMB lensing.

The additional TATT tests use the project's specified alignment amplitudes
for coordinates fixed by the example. A fixed TATT coefficient tests the
model response at that value. It does not measure a forecast marginalized
over that coefficient.

**Which points set the accuracy?** Each probe uses 25 focused points and
25 broad points. The focused draws vary cosmology and nuisance parameters
near the Fisher center. The broad draws range across the prior. The prior
cuts apply to both sets. A 2×2pt diagnostic uses the 3×2pt controls and
its own masked data vector. No separate 2×2pt Fisher calculation is needed.

When a matching Fisher matrix is unavailable, `points.json` identifies the
source of the proposal, any shift of its center and the nuisance parameters
drawn from their priors. Its contours then describe how the points were
chosen. They do not measure the forecast of a different likelihood.

**How are the settings compared?** For a prediction difference $`\delta d`$
and the inverse covariance $`P`$ on the retained rows, the test computes
$`\Delta\chi^2=\delta d^\mathsf{T}P\delta d`$. A focused point passes
when the result is strictly below 0.2. The [numerical runner](run_numerical_accuracy.sh)
keeps the same points across trials and gathers them in their original order.

**Table 1.** What each comparison of the numerical selections changes, and the record that holds its result.

| Question | What changes | Where to read the result |
| --- | --- | --- |
| Which observable is sensitive to integration? | One local multiplier changes at a time. Other blocks must keep their original predictions in the block check. | `blocks.json` and `grid_selection.json` |
| Is Limber accurate enough? | Compare Limber with a low-multipole non-Limber calculation for galaxy clustering and galaxy–shear where present. The cluster cases also test cluster clustering and cluster–galaxy clustering separately. Only galaxy clustering uses the SVD comparison. | `projection_checks.json` |
| Is the target accurate enough? | Compare the reference prediction with a second, more finely sampled prediction at the same physical point. This measures how much the target itself moved. | `distances.json`, `reference_to_finer` |
| Is the MCMC setting accurate enough? | Compare each candidate with the more finely sampled prediction. Report focused and broad errors separately. | `results.json` and `accuracy.png` |
| What does the improvement cost? | Pair the baseline and candidate on the same MPI rank for each timing point. Measure CosmoLike and CAMB separately. | `table1_paired.md` in the run's `tests/data_vector/survey_accuracy/` folder |

The grid test reuses CAMB predictions when only the native calculation
changes. It measures the ordinary and doubled resolutions against ×4 and
×8. The two reference predictions must also agree. The full-setting
comparison checks the combined choices. It measures paired costs after
warm-up on ten changing points per configuration. A higher setting must
improve the focused or broad median by at least 0.1 and cost less than 10%
extra or less than 0.01 s extra in each component to replace a passing base.
Broad errors guide the postprocessing setting used to reweight chains.

For a w₀wₐ MCMC example, the first candidate uses the matching ΛCDM
selection. The separate native postprocessing calculation keeps the CAMB
options fixed. It records the wavenumber range that CosmoLike requests
from CAMB, since changing a native control can extend that range.
The combined postprocessing calculation checks both sets of controls
against the same more finely sampled prediction. See
`native_postprocessing.json` and `combined_postprocessing.json`.

The [N-random-models check](run_nmodels.sh) uses 25 focused and 50 broad
points. The [quadratic-bias comparison](run_bias_study.sh) checks the
clustering approximation separately. Use `--with-fisher` for the full free-bias calculation when its local Fisher inputs are absent.

### How the run works <a name="how-the-run-works"></a>

**Before the run.** [check_end_to_end.sh](check_end_to_end.sh) checks
that the scripts parse and answer `--help`, runs the steps that have a
no-model mode and redraws the committed records. It prints the number
of failed checks.

**Settings.** `COCOA_RANKS`, `OMP_NUM_THREADS`, `COCOA_RUN_NAME` and
`LAST_STAGE`; the header of [run_end_to_end.sh](run_end_to_end.sh)
explains them and the options.

The standard one-node Puma allocation provides 45 cores per socket.
Most steps use 18 MPI ranks with five OpenMP threads each. The finest
non-Limber tables occupy memory in every MPI process. The survey thread
checks, block checks, paired timings, accuracy scores, 75-model evaluation,
native postprocessing and cost comparisons use six ranks with 15 threads
each. Three ranks use 45 cores on each socket. The runner checks both
layouts at every start.

When resuming before the ordinary choices have been applied, a change of
survey thread count repeats the ordinary checks, timings and scores together.
It keeps the Fisher calculations, saved points and projection scans.
After the choices have been applied, keep the same survey thread count
or start a new run.

**Resuming a run.** The runner prints the run folder under
`chains/data_vector_tests/`; `--resume RUN_FOLDER` runs its
unfinished steps in order. The worker preflight check runs at every start, since a
resume can sit on a new allocation. To rerun a finished step:

1. Set its `1` to `0` in `progress.txt`, or delete its lines.
2. If the step crashed, delete the output folder it left.
3. Source `run_end_to_end.sh --resume RUN_FOLDER` again (with
   `--with-fisher` when the run uses it).

**When the run stops.**

- A failed setup step (one whose output later steps read, such as the
  run's yaml copies) stops the run.
- A failed test is recorded in `summary.txt`; the run continues.

**What the run writes.** Everything goes into the run folder. The
numerical records sit under its `tests/data_vector/survey_accuracy/<probe>/`;
the paired timing files belong to the run and are never read from
another run.

**Table 2.** The bookkeeping files of a run folder.

| File | What it holds |
| --- | --- |
| `summary.txt` | the commits of each start, then one line per step: stage, name, status, seconds |
| `progress.txt` | `<step> 1` (finished) or `<step> 0` lines; the last line of a step is its state |
| `logs/<step>.log` | the output of each step |

**Notes.** The scripts read the yaml copies and records from the run
folder, never from the repository: `git status` stays clean after the
run. Selections change only the run's yaml copies;
`recommended_settings.tsv` lists the differences from the baseline, and
[publication](publish_run.sh) is a separate developer step after
reviewing a finished run. Never start two runs of the same project at
the same time. The SLURM log file name contains the job ID.

## The tests <a name="the_tests"></a>

The standard configurations get four tests each: the frozen-reference
drift check and the race-condition check, in NLA and in TATT
(mechanism and pass limits: the CosmoLike core README, section "Frozen references and the race check").
The TATT variants set the values of Table 3.

**Table 3.** The settings of the TATT variants.

| Setting | Value |
| --- | ---: |
| `IA_model` | 1 |
| `DES_A2_1` | 0.05 |
| `DES_BTA_1` | 0.05 |
| `DES_A2_2` | -1.51541 |

The frozen data and reference values are the inputs of the regression
and numerical checks:

```mermaid
flowchart TD
  A["generate_frozen_reference.py"] --> B["frozen/: configurations, data, reference fit chi-squared"]
  B --> C["Regression: frozen fit and repeatability"]
  B --> D["Numerical: accuracy, power-model and emulator comparisons"]
```

The test modules group related calculations. Table 4 lists this
project's configurations and test numbers.

**Table 4.** The pytest numbers of the regression, FAST-PT and EE2 tests, per configuration.

| File | Configuration and check | Test |
|---|---|---|
| `test_examples.py` | Cosmic shear, NLA frozen fit | 1 |
| `test_examples.py` | Cosmic shear, NLA repeatability | 2 |
| `test_examples.py` | Cosmic shear, TATT frozen fit | 3 |
| `test_examples.py` | Cosmic shear, TATT repeatability | 4 |
| `test_examples.py` | 6×2pt, NLA frozen fit | 5 |
| `test_examples.py` | 6×2pt, NLA repeatability | 6 |
| `test_examples.py` | 6×2pt, TATT frozen fit | 7 |
| `test_examples.py` | 6×2pt, TATT repeatability | 8 |
| `test_examples.py` | 2×2pt, NLA frozen fit | 11 |
| `test_examples.py` | 2×2pt, NLA repeatability | 12 |
| `test_examples.py` | 2×2pt, TATT frozen fit | 13 |
| `test_examples.py` | 2×2pt, TATT repeatability | 14 |
| `test_matter_power.py` | Cosmic-shear CFASTPT sweep | 15 |
| `test_matter_power.py` | 6×2pt CFASTPT sweep | 16 |
| `test_matter_power.py` | 2×2pt CFASTPT sweep | 17 |
| `test_matter_power.py` | EE2 repeatability | 18 |

Tests 9 and 10 are not used: the numbering follows the shared
convention, where they are the frozen FAST-PT reference checks
this project does not ship.

Table 5 says what each file does. The non-Limber and cache
checks are explained where their measured results appear later in this
guide.

**Table 5.** What each test file does.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Compare the frozen cosmic-shear, 2×2pt and 6×2pt fit $`\chi^2`$ values; repeat the fiducial after other points. |
| [test_native_likelihood.py](test_native_likelihood.py) | Rebuild the retained covariance and likelihood score independently from the dataset files. |
| [test_accuracy_controls.py](test_accuracy_controls.py) | Accept valid native integration levels and reject invalid ones before computing cosmology. |
| [test_accuracy.py](test_accuracy.py) | Compare predictions with every setting at its MCMC value and with every setting refined, at 25 focused points. |
| [test_accuracy.py](test_accuracy.py) | Verify the joint dark-energy MCMC examples use the tested priors and numerical controls. |
| [test_accuracy.py](test_accuracy.py) | Measure six optical and CMB-lensing integration multipliers at focused and broad-prior points. |
| [test_matter_power.py](test_matter_power.py) | Compare the C and Python FAST-PT calculations. |
| [test_matter_power.py](test_matter_power.py) | Compare HMCode2020 with EuclidEmulator2. |
| [test_matter_power.py](test_matter_power.py) | Compare baryonic-feedback predictions with refined settings and frozen vectors. |
| [test_nonlimber.py](test_nonlimber.py) | Split clustering spectra at a wavenumber cut and check retained angular bins. |
| [test_nonlimber.py](test_nonlimber.py) | Compare Limber and non-Limber galaxy–shear and clustering projections. |
| [test_nonlimber.py](test_nonlimber.py) | Compare FKEM with the low-rank SVD clustering projection. |
| [test_nonlimber.py](test_nonlimber.py) | Change the early-exit tolerance and measure prediction and derivative noise. |
| [test_scale_cut_diagnostics.py](test_scale_cut_diagnostics.py) | Check the Fourier and angular shear responses to matter-power wavenumber and their cumulative fractions. |
| [test_nonlimber_endpoint.py](test_nonlimber_endpoint.py) | Change the non-Limber radial endpoint and compare with a fresh process. |
| [test_photoz_conventions.py](test_photoz_conventions.py) | Change redshift-table interpolation and z-column conventions. |
| [test_projection_quadrature.py](test_projection_quadrature.py) | Check that probe-specific quadrature factors round trip and reject invalid factors. |
| [test_nz_cache_roundtrip.py](test_nz_cache_roundtrip.py) | Change redshift-table preparation and require a bit-for-bit restoration. |
| [test_cache_consistency.py](test_cache_consistency.py) | Walk the setting ladder forward and in reverse, comparing each final vector with a fresh process. |
| [test_cache_transitions.py](test_cache_transitions.py) | Change loaded data, angular binning, baryon PCs and FAST-PT table ownership within one process; require restoration or a named refusal. |
| [test_fisher_noise.py](test_fisher_noise.py) | Check the Fisher noise and bounded-sampling formulas on analytic and synthetic models, without building a likelihood. |
| [test_emul2.py](test_emul2.py) | Require source EMUL2 YAMLs to use emulator providers and no CAMB. |
| [test_emul2.py](test_emul2.py) | Compare E1 and E3 frozen EMUL2 scores with their references. |
| [test_emul2.py](test_emul2.py) | Check E2 and E4 repeatability after other evaluations. |
| [test_emul2.py](test_emul2.py) | Compare E5 saved broad and focused benchmark points with CAMB. |

The checks fall into three groups:

- input and state-update checks catch implementation errors;
- numerical convergence checks test the $`\Delta\chi^2<0.2`$ target;
- comparisons between different physical models, such as HMCode2020
  and EuclidEmulator2, report their differences without applying the
  numerical-error tolerance.

**Step :one:**: Run the twelve frozen regression tests for cosmic shear,
2×2pt and 6×2pt.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_examples.py
```

Each test compares the fit χ² with the frozen value at the same
parameters, requiring a drift below 0.2. It also compares the fiducial
evaluated alone and after nine other points, requiring a drift below
10⁻⁴. The second comparison detects evaluation-order dependence.

**Step :two:**: Check the dataset mask, data vector and retained covariance independently.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_native_likelihood.py
```

The first check solves the retained covariance system with NumPy for a
known residual and compares its χ² with the compiled likelihood. For
the nine CMB-lensing auto bandpowers, it scales the inverse covariance
by the dataset's Hartlap factor
$`(480-9-2)/(480-1)=469/479`$, correcting for covariance estimation from
480 simulations. The second check scores the theory vector again and
requires the same Cobaya log-likelihood.

### CAMB settings of the checks <a name="camb_baseline"></a>

These checks use the CAMB settings of the examples
(`EXAMPLE_EVALUATE1.yaml` for cosmic shear, `EXAMPLE_EVALUATE2.yaml`
for 6×2pt), listed as the MCMC settings:

- the frozen configurations;
- the fiducial accuracy checks;
- the N-random-models check, which repeats the accuracy comparison at
  many random points of cosmology and nuisance parameters;
- the hybrid-emulator benchmark;
- the default row of the FoM convergence check.

The refined side of the accuracy and N-random-models checks raises
`AccuracyBoost` to 2, `k_per_logint` to 50 and `kmax` to 50 Mpc⁻¹.
The refined likelihood requests matter power up to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹, and this product
sets the effective CAMB transfer cutoff.

**Table 6.** The CAMB settings of the examples (the MCMC settings).

| Setting | MCMC setting |
| --- | ---: |
| `halofit_version` | `mead2020` |
| `AccuracyBoost` | 1.05 |
| `k_per_logint` | 10 |
| `kmax` (Mpc⁻¹) | 10 |
| `lens_potential_accuracy` | 1 |
| `nnu` | 3.046 |
| `standard_neutrino_neff` | 3.046 |
| `num_massive_neutrinos` | 1 |
| `mnu` (eV) | 0.06 |

### The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

The sweep mechanism, the zero-baseline construction and the
`--high`/`--mask` options are in
the shared checks (the CosmoLike core README, section "The CFASTPT vs FAST-PT sweep").
Test 15 runs the sweep on cosmic shear, test 16 on the 6×2pt
likelihood, and test 17 on the 2×2pt likelihood.

- In test 16, TATT terms also enter galaxy-galaxy lensing. The frozen
  configuration fixes the one-loop bias amplitudes (`DES_B2_*`) at zero,
  so the one-loop galaxy-bias tables multiply by zero. The CMB-lensing
  crosses carry only the linear (A1) alignment term. The sweep therefore
  scores the intrinsic-alignment tables on the wider data vector.
- In test 17, clustering carries no intrinsic alignment. TATT tables
  enter through galaxy-galaxy lensing alone, under the 2×2pt masked
  inverse covariance.

The `--mask=frozen` default keeps 738 of the 1,809 data points.
`--mask=ones` keeps every point. The 6×2pt sweep cannot use that
unmasked covariance, as explained below.

#### Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

The saved comparison holds the projection settings fixed and varies
TATT parameters over 30 points shared by CFASTPT and FAST-PT. The
refined grid doubles the two grid boosts of the Python FAST-PT
calculation from 1 to 2: `accuracyboost`, the density of its output
table, and `internal_accuracyboost`, the density of its convolution
grid. Each entry of Table 7 is the largest prediction distance from
CFASTPT over the 30 points with the frozen mask.

**Table 7.** Largest distance from CFASTPT over the 30 TATT points, at the MCMC and at the raised CAMB and CosmoLike settings, with the default and the refined FAST-PT grids.

| Probe | MCMC settings, default grid max Δχ² | MCMC settings, refined grid max Δχ² | Raised settings, default grid max Δχ² | Raised settings, refined grid max Δχ² |
| --- | ---: | ---: | ---: | ---: |
| Cosmic shear | 2.46×10⁻⁴ | 1.77×10⁻⁴ | 1.18×10⁻⁴ | 6.9×10⁻⁵ |
| 6×2pt | 2.51×10⁻⁴ | 1.81×10⁻⁴ | 1.21×10⁻⁴ | 7.1×10⁻⁵ |
| 2×2pt | 8×10⁻⁶ | 6×10⁻⁶ | 4×10⁻⁶ | 2×10⁻⁶ |

[Saved 30-point distances under both CAMB and CosmoLike settings](figures/fastpt_grid_comparison.json)

![CFASTPT versus default and refined FAST-PT grids at 30 TATT points under MCMC and raised settings](figures/fastpt_grid_comparison.png)

Every recorded distance is below the Δχ² = 0.2 accuracy threshold.
Raising the settings and refining the FAST-PT grid both reduce the
largest distances. Values printed as zero are shown at
$`5\times10^{-7}`$ in the figure. CFASTPT (`IA_code: 0`) supplies the
comparison vector at each point.

> [!Warning]
> The 6x2pt sweep cannot run under `--mask=ones`. With every point
> unmasked, the measured 6x2pt covariance is not positive definite: the
> full 1,809-point matrix has 67 non-positive eigenvalues, while under
> the frozen 738-point mask it is positive definite. CosmoLike then
> stops the model build (`IP::set_inv_cov`). Test 16 therefore fails
> under this mask; tests 15 and 17 run.

> [!NOTE]
> The FAST-PT default grid meets the threshold; the raised grid checks
> convergence. Run both sweeps from the activated `Cocoa/` directory.

**Step :one:**: Compare the implementations at the MCMC CAMB and
CosmoLike settings, saving the printed point distances.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_matter_power.py -k TestCfastptVsFastptSweep > /tmp/desy1xplanck_fastpt_default.log
```

**Step :two:**: Repeat with the raised CAMB and CosmoLike settings.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_matter_power.py -k TestCfastptVsFastptSweep --high=1 > /tmp/desy1xplanck_fastpt_raised.log
```

**Step :three:**: Save the checked six-sweep record.

```bash
python projects/desy1xplanck/tests/data_vector/save_fastpt_grid_comparison.py /tmp/desy1xplanck_fastpt_default.log /tmp/desy1xplanck_fastpt_raised.log projects/desy1xplanck/tests/data_vector/figures/fastpt_grid_comparison.json
```

**Step :four:**: Redraw the figure from that record.

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_fastpt_sweep.py projects/desy1xplanck/tests/data_vector/figures/fastpt_grid_comparison.json projects/desy1xplanck/tests/data_vector/figures/fastpt_grid_comparison.png
```


### HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

Mechanism: the CosmoLike core README, section "Nonlinear matter power
from HMCode2020 and EuclidEmulator2". NL1 evaluates the cosmic-shear
data vector and NL2 the 6x2pt one (`desy1xplanck.combo_6x2pt`), each
with both nonlinear-power sources at the ten shared cosmologies:

- `non_linear_emul: 2` selects CAMB's nonlinear model, HMCode2020
  (`halofit_version: mead2020`), the setting of the frozen
  configurations;
- `non_linear_emul: 1` selects EuclidEmulator2.

At each cosmology the run prints
$`\Delta\chi^2 = \delta^{\mathsf{T}} C^{-1} \delta`$, where $`\delta`$ is the
difference between the two data vectors after the mask and $`C`$ the
covariance.

The `--mask` option applies, with the masks of the CFASTPT section. NL2
cannot run under `ones`: the fully unmasked 6x2pt covariance is not
positive definite, and CosmoLike stops the model build
(`IP::set_inv_cov: masked cov not positive definite`), as the warning
in the CFASTPT section describes for test 16.

With the frozen scale cuts, the largest distances over ten cosmologies
are 6.77 (shear) and 29.41 (6×2pt) for gravity-only HMCode2020, and
29.29 and 48.85 with feedback. These are differences between physical
nonlinear-power prescriptions, so this comparison is advisory rather
than a numerical-accuracy pass test. The saved tables give every score.

![DES Y3 × Planck PR4 shear and 6×2pt distances between HMCode2020 and EE2](figures/hmcode2020_vs_ee2/hmcode2020_vs_ee2.png)

[Shear scores](figures/hmcode2020_vs_ee2/nonlinear_example1.txt) ·
[6×2pt scores](figures/hmcode2020_vs_ee2/nonlinear_example2.txt)

**Step :one:**: Evaluate both probes under the frozen scale cuts.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_matter_power.py -k TestHalofitVsEE2
```

**Step :two:**: Copy the measured tables into the published figure folder.

```bash
cp projects/desy1xplanck/chains/nonlinear_comparison/frozen/nonlinear_example{1,2}.txt projects/desy1xplanck/tests/data_vector/figures/hmcode2020_vs_ee2/
```

**Step :three:**: Redraw the panels from those tables.

```bash
python projects/desy1xplanck/tests/data_vector/test_matter_power.py --redraw projects/desy1xplanck/tests/data_vector/figures/hmcode2020_vs_ee2
```

An all-rows comparison is available for shear alone. The fully
unmasked 6×2pt covariance is not positive definite, so NL2 refuses
that mask before it can make a physical comparison.


### The EE2 modification tests <a name="ee2_tests"></a>

Cocoa runs a modified EuclidEmulator2 build. The original code:

- rebuilt the emulator at every call;
- ran its interpolation loops serially;
- could not hold the 111 redshifts the likelihood requests in its fixed
  101-redshift buffer;
- leaked memory.

The Cocoa build constructs the emulator once, caches its data,
evaluates in parallel and interpolates bilinearly instead of
bicubically. The change of interpolation is why the test compares the
final shear prediction of that build with the original code. The
README of the modified build, `external_modules/code/euclidemu2/README.md`,
section "Cocoa modifications to EuclidEmulator2", has the details.

The matched comparison evaluates ten shear cosmologies with Cocoa's
parallel EE2 implementation and the original serial implementation.
It compares the final masked predictions with the survey covariance.
The largest measured distance is $`\Delta\chi^2=7.16\times10^{-7}`$,
below the 0.2 limit. The two builds use identical training data and a
grid of 111 redshifts by 1,500 wavenumbers. The largest relative
difference from the original boost was 0.643%.

![Ten DES Y3 × Planck PR4 shear comparisons with the original EE2](figures/ee2_modifications/ee2_modifications.png)

**Step :one:**: Repeat the matched comparison in a new directory.

```bash
python projects/desy1xplanck/tests/data_vector/test_matter_power.py --ee2-benchmark /tmp/desy1xplanck_ee2
```

**Step :two:**: Redraw from the saved record.

```bash
python projects/desy1xplanck/tests/data_vector/test_matter_power.py --redraw-ee2 /tmp/desy1xplanck_ee2
```

[Matched timing table](figures/ee2_modifications/ee2_speed.tsv) ·
[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

### The EE2 race-condition test <a name="ee2_race"></a>

Mechanism and the pinned EE2 modifications (the CosmoLike core README, section "The EE2 modification tests"):
test 18 repeats the fiducial after nine other cosmologies with the
nonlinear $`P(k)`$ from EE2, whose calculation uses OpenMP threads.

Measured values:

- Test 18 requires the fiducial evaluated alone and after nine other
  points to agree within $`10^{-4}`$ in fit χ².

### Frozen emulator checks (`test_emul2.py`, E1–E4) <a name="advisory_checks"></a>

At the frozen NLA fiducials, E1 (cosmic shear) and E3 (6×2pt) compare
the EMUL2 fit χ² with its own frozen score. E2 and E4 evaluate the
same point alone and again after nine other evaluations, with the
configured OpenMP threads. The frozen-score drift must be below 0.2;
the two repeatability scores must agree within $`10^{-4}`$.

**Step :one:**: Run the frozen emulator checks.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_emul2.py::TestEmul2Advisory
```

If a frozen-score check fails, inspect the [reference scores](../frozen/reference_chi2.json),
installed emulator weights, likelihood settings and frozen input before
replacing a reference. E5 below compares EMUL2 and CAMB **prediction
vectors** at matched points; E1–E4 protect the emulator route's saved
score and repeatability.

### Scale-cut diagnostics (`test_scale_cut_diagnostics.py`) <a name="scale_cut_diagnostics"></a>

The shear response measures how much the spectrum and angular
correlations change when matter power changes at one wavenumber.
The cumulative response adds the absolute contribution below a
wavenumber cut. These are diagnostics of sensitivity; running them
removes no bins from the likelihood.

**Step :one:**: Run the four scalar-versus-batch and cumulative-response
checks on the frozen TATT shear point.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_scale_cut_diagnostics.py
```

**Step :two:**: Save a figure and its arrays from the same frozen point.

```bash
python projects/desy1xplanck/tests/data_vector/test_scale_cut_diagnostics.py --plot /tmp/desy1xplanck_scale_cut_responses.png
```

**Step :three:**: Redraw the figure without evaluating a model.

```bash
python projects/desy1xplanck/tests/data_vector/test_scale_cut_diagnostics.py --redraw /tmp/desy1xplanck_scale_cut_responses.png
```

![DES Y3 × Planck PR4 TATT shear responses to matter-power scales](figures/scale_cut_responses.png)

The top panels show signed responses divided by their largest absolute
value over the plotted range. The lower panels show the cumulative
fraction of the absolute response from low to high wavenumber. At
$`k=0.2\,h\,\mathrm{Mpc}^{-1}`$, modes below the cut provide 19.0% of
the absolute $`\xi_+`$ response at 5.7 arcmin and less than 0.001% of
$`\xi_-`$ at the same angle. The small-angle shear correlations
remain sensitive to higher matter-power wavenumbers. The plotted
points use source bins 1 and 2 of the frozen TATT shear model.
[Saved response arrays](figures/scale_cut_responses.npz)

#### Clustering windows <a name="clustering_windows"></a>

The UV-fraction scale cut separates each galaxy-clustering prediction
into modes below and above $`k_{\mathrm{cut}}/D(z)`$, where $`D(z)`$ is the
linear growth factor normalized at zero redshift. The window study
evaluates FKEM and rank-16 SVD at the same TATT point. The live Evaluate
example fixes its quadratic galaxy biases at zero, so this study sets
the four active lens-bin biases to the nonzero coevolution values
$`b_2=0.412-2.143b_1+0.929b_1^2+0.008b_1^3`$, holding the linear-bias
fiducial fixed. Both engines use non-Limber cap 150 and have their early
exits off.

For each angular bin, it plots $`|\mathrm{UV}|/(|\mathrm{IR}|+|\mathrm{UV}|)`$
over 513 logarithmically spaced cuts from 0.015 to
$`4\,h\,\mathrm{Mpc}^{-1}`$. The stored arrays retain all six clustering
bins. At every cut, the script checks that IR and UV reconstruct the
full signal to the tolerance of the native scale-cut test.

![DES Y3 × Planck PR4 clustering-window UV fractions and FKEM–SVD differences at matched non-Limber cap 150](figures/clustering_windows/clustering_windows.png)

For the third clustering bin at $`k_{\mathrm{cut}}=0.199\,h\,\mathrm{Mpc}^{-1}`$,
the FKEM UV fraction is 42.1% at 4.49 arcmin, 9.86% at 28.36 arcmin
and 9.70% at 89.68 arcmin. The corresponding rank-16 SVD fractions
differ by at most 0.003 percentage points. The angular signal retains
a 42.1% high-wavenumber contribution at 4.49 arcmin. [Measured fractions](figures/clustering_windows/clustering_windows_summary.json) ·
[window arrays and configuration hashes](figures/clustering_windows/clustering_windows.npz)

**Step :one:**: Run the window study in a fresh directory. It saves
checkpoints and resumes after interruption.

```bash
python projects/desy1xplanck/tests/data_vector/plot_clustering_windows.py \
  --output /tmp/desy1xplanck_clustering_windows
```

**Step :two:**: Redraw from the saved arrays without evaluating a model.

```bash
python projects/desy1xplanck/tests/data_vector/plot_clustering_windows.py \
  --redraw /tmp/desy1xplanck_clustering_windows
```

### Native integration accuracy (`test_accuracy.py`) <a name="native_integration_accuracy"></a>

**Mechanism** (the CosmoLike core README, section "Accuracy checks").
The native scan holds CAMB's power grid, the physical parameters and
the survey covariance fixed while changing only the line-of-sight
integration nodes. It resolves the live Evaluate YAMLs. The
6×2pt vectors include shear, galaxy–shear, clustering, galaxy–CMB
lensing, shear–CMB lensing and CMB-lensing auto terms.

The 25 focused points determine the MCMC setting. Broad-prior points
guide postprocessing. The candidate scan changes only the native radial
integration, leaving CAMB, cosmology, nuisance values and covariance
fixed within each comparison.

`integration_accuracy` raises the global node count. Six multipliers
then refine individual observables. A multiplier of 1 is the MCMC
setting in each class YAML. The comparison reference uses global
level 10 and local ×2; an independent level-10 local ×4 calculation
checks that reference.

**Table 8.** The integration keys of the native check, with their MCMC and reference values.

| Observable | Integration control | MCMC setting | Reference |
| --- | --- | ---: | ---: |
| All terms | `integration_accuracy` | 0 | 10 |
| Cosmic shear | `integration_accuracy_ss` | 1 | 2 |
| Galaxy–shear | `integration_accuracy_gs` | 1 | 2 |
| Galaxy clustering | `integration_accuracy_gg` | 1 | 2 |
| Galaxy–CMB lensing | `integration_accuracy_gk` | 1 | 2 |
| Shear–CMB lensing | `integration_accuracy_ks` | 1 | 2 |
| CMB-lensing auto | `integration_accuracy_kk` | 1 | 2 |

#### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

**Focused-point MCMC check.** <a name="native_integration_focused"></a>

The primary bank matches the tested ΛCDM [shear](../../EXAMPLE_EVALUATE1.yaml)
and [6×2pt](../../EXAMPLE_EVALUATE2.yaml) examples: it fixes
$`w=-1`$ and $`w_0+w_a=-1`$. It draws 25 cosmology and nuisance
points from each HMCode2020 bounded Fisher reference, conditional on
those fixed values. The generator keeps drawing until 25 distinct
points pass every relevant live prior. The 2×2pt test takes its sampled
coordinates from the 6×2pt bank. Each bank records source hashes and
accepted proposal indices; the test refuses changed sources or an
incomplete bank.
[Shear bank and provenance](../fisher_reference/native_focused_provenance.json) ·
[Joint bank and provenance](../fisher_reference/6x2pt/native_focused_provenance.json)

The optional w0wa bank tests the separate
[shear](../../EXAMPLE_EVALUATE3.yaml) and
[6×2pt](../../EXAMPLE_EVALUATE4.yaml) dark-energy examples. Those
examples keep the ΛCDM numerical controls while sampling both dark-energy
coordinates. Their [shear](../fisher_reference/w0wa_native_focused_provenance.json)
and [joint](../fisher_reference/6x2pt/w0wa_native_focused_provenance.json)
banks and scores are preserved separately. A check of
`test_accuracy.py` (Table 5) confirms that the corresponding MCMC
examples and proposal blocks use the tested priors and numerical
controls.

**Regenerate the point banks** after rebuilding the Fisher references.

**Step :one:**: Regenerate the ΛCDM banks.

```bash
python projects/desy1xplanck/tests/fisher_reference/prepare_native_integration_points.py --model lcdm
```

**Step :two:**: Regenerate the separate w0wa banks.

```bash
python projects/desy1xplanck/tests/fisher_reference/prepare_native_integration_points.py --model w0wa
```

For each of the six likelihood families, the focused check
compares the effective MCMC setting with both the level-10 local-×2
reference and the independent local-×4 reference at all 25 rows.
The two references must also agree. Every measured
$`\Delta\chi^2`$ must be below 0.2. The test fails on an incomplete bank,
changed inputs, a nonfinite prediction, or a failed distance; it does
not omit an unsupported point.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The focused
check measures no times.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Run the focused check.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_accuracy.py::TestFocusedNativeAccuracy
```

All six ΛCDM families pass at every focused point. The largest
reference-to-finer distance is $`1.09\times10^{-8}`$. Table 9 gives
the largest $`\Delta\chi^2`$ over each 25-point bank; the MCMC
setting is global level 0 with all six local multipliers at 1.

**Table 9.** The focused native check: the largest Δχ² of the MCMC setting over each 25-point bank, against the reference (level 10, local ×2) and the finer reference (local ×4).

| Probe and IA model | MCMC versus reference, max $`\Delta\chi^2`$ | MCMC versus finer, max $`\Delta\chi^2`$ | Saved rows |
| --- | ---: | ---: | --- |
| Cosmic shear, NLA | 0.01274 | 0.01274 | [25 points](figures/focused_shear_nla.txt) |
| Cosmic shear, TATT | 0.01298 | 0.01299 | [25 points](figures/focused_shear_tatt.txt) |
| 2×2pt, NLA | 0.04681 | 0.04681 | [25 points](figures/focused_2x2pt_nla.txt) |
| 2×2pt, TATT | 0.04632 | 0.04632 | [25 points](figures/focused_2x2pt_tatt.txt) |
| 6×2pt, NLA | 0.05280 | 0.05280 | [25 points](figures/focused_6x2pt_nla.txt) |
| 6×2pt, TATT | 0.05227 | 0.05227 | [25 points](figures/focused_6x2pt_tatt.txt) |

The separate w0wa bank also passes all 25 points in each family; its
largest native distance is 0.04531 in the
[6×2pt NLA record](figures/w0wa_focused_6x2pt_nla.txt). The other five
saved records use the same `w0wa_` prefix.

**Step :three:**: Repeat the focused check on the w0wa examples.

```bash
COCOA_FOCUSED_MODEL=w0wa python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_accuracy.py::TestFocusedNativeAccuracy
```

#### Broad-prior stress points <a name="native_integration_broad"></a>

The broad scan selects 25 reproducible points from the 50 saved
6×2pt prior draws:

- five with the largest galaxy-amplitude ratio;
- three with the largest remaining NLA redshift exponent;
- two with the largest remaining primordial amplitude;
- 15 more in the seeded bank order.

It adds the two shear-only baryon-PC coordinates from the
correspondingly numbered shear draws. Each model gets every coordinate
it samples, and the CMB-lensing channels are tested in the same joint
6×2pt vectors.

Each candidate is compared against both references in $`\Delta\chi^2`$;
if one passes, the gray band of the saved figure marks the least costly
candidate passing all included broad points. A broad-prior recommendation
guides postprocessing. Focused-point checks decide the MCMC setting.

> [!Warning]
> The reference and finer-reference integration settings need far more
> memory than the MCMC settings:
>
> - On a cluster node, run the steps that compute these references with
>   fewer MPI ranks and more OpenMP threads per rank, and request the
>   node's whole memory. A job that Slurm stops with `OUT_OF_MEMORY`
>   needs fewer ranks per node and a longer time limit.
> - On a laptop, run these steps with one or two ranks.
>
> The largest table is the galaxy–galaxy lensing table
> (`C_gs_tomo_limber_work` in `cosmolike/cosmo2D.c`). Each MPI rank holds
> 10 × (lens bins) × (multipoles) × (nodes) double-precision numbers in
> it. From integration level 7 up, each radial panel holds 8,192
> Gauss–Legendre nodes, times the observable's multiplier, and a lens
> bin can use two panels.
>
> With multiplier 4 that is 5.2 MB per lens bin and multipole. The
> appendix section [Before you submit: check the memory](#memory_estimate)
> prints the estimate for this project's six lens bins and multipoles.

#### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set eight OpenMP threads and one BLAS thread for the timing
comparison.

- Linux

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Run the 25-point, six-family scan into a fresh directory.

```bash
python projects/desy1xplanck/tests/data_vector/test_accuracy.py \
  --native-output /tmp/desy1xplanck_native_scan
```

**Step :three:**: Redraw its figure from the saved table.

```bash
python projects/desy1xplanck/tests/data_vector/test_accuracy.py \
  --redraw-native /tmp/desy1xplanck_native_scan
```

All 22 candidates were scored at 25 broad points in each of the six
families. The level-10 local-×2 reference agrees with the independent
local-×4 calculation to at most $`\Delta\chi^2=0.00285`$.
Global level 6 with unit local multipliers stays below 0.2 against
the first reference, but reaches $`\Delta\chi^2=0.21444`$ against the
finer reference in 6×2pt TATT, so it fails the two-reference rule.

**Postprocessing choice.** The gray band marks global level 10 with
all six local multipliers at 1. Its largest distance across all
families and broad points is $`\Delta\chi^2=0.04542`$ against the first
reference and $`0.03597`$ against the finer reference. The sum of the
six per-family mean native times is 5.331 seconds, 47.9% below the first
reference.

Levels 7 and 8 with unit multipliers also pass. Level 10 costs 0.5%
more than level 7 on these paired ten-point timings and 1.3% more than
level 8, the passing level with the lowest measured time. It is the
stricter comparable setting inside the 5% timing tie and has a lower
largest measured error.

The [focused check](#native_integration_focused) still supports level 0
for MCMC; the broad points set this postprocessing choice. The
[all-settings broad check](#nmodels_results) also passes all 50 points
at level 10 against two refined predictions.

<img src="figures/native_integration_candidates.png" width="900" alt="DES Y3 × Planck PR4: six-family native integration distances and times for 22 settings; the gray band marks global level 10 with unit local multipliers">

[Selection and summed timings](figures/native_integration_selection.txt) ·
[Both-reference distances](figures/native_reference_stability.tsv) ·
[6×2pt NLA points](figures/native_integration_6x2pt_nla.txt) ·
[6×2pt TATT points](figures/native_integration_6x2pt_tatt.txt).
The other four per-family point tables are saved beside them.

### Accuracy checks (`test_accuracy.py`) <a name="accuracy_checks"></a>

Mechanism, setting meanings and cost order: the CosmoLike core README,
section "Accuracy checks". The checks first change one accuracy setting
at a time on the 6x2pt NLA configuration. They keep an
`accuracyboost: 5` entry as a stress value: it would expose a CosmoLike
table whose size does not follow the boost. Checks A1-A6, the
all-settings checks, then evaluate cosmic shear, 6x2pt and 2x2pt again,
with NLA and TATT, with every setting refined at once. Table 10 lists
this project's refined values.

**Table 10.** The refined values of the all-settings checks.

| setting | raised to |
|---------|-----------|
| `accuracyboost` (cosmolike) | 3 |
| `integration_accuracy` (cosmolike) | 10 |
| `internal_accuracyboost` (cosmolike) | 2 |
| `lmax` (cosmolike) | 200000 |
| `kmax_boltzmann` (cosmolike) | 40 |
| `AccuracyBoost` (CAMB) | 2 |
| `k_per_logint` (CAMB) | 50 |
| `kmax` (CAMB) | 50 |

The 6×2pt one-setting diagnostic also raises each radial-integration
multiplier independently to 2 and 4. `ss`, `gs`, and `gg` cover the
optical shear, galaxy–shear, and clustering terms; `gk`, `ks`, and `kk`
cover galaxy–CMB-lensing, shear–CMB-lensing, and CMB-lensing auto terms.
At the frozen 6×2pt NLA point, Table 11 gives the measured
covariance-weighted prediction distances from the unmodified vector.

**Table 11.** Distance of the 6×2pt prediction from the unmodified vector when one integration multiplier is raised to 2 or to 4, at the frozen 6×2pt NLA point.

| Integration multiplier | At ×2: $`\Delta\chi^2`$ | At ×4: $`\Delta\chi^2`$ |
| --- | ---: | ---: |
| `integration_accuracy_ss` | 0.000440 | 0.000373 |
| `integration_accuracy_gs` | 0.00593 | 0.00531 |
| `integration_accuracy_gg` | 0.00194 | 0.00192 |
| `integration_accuracy_gk` | 0.0000732 | 0.0000964 |
| `integration_accuracy_ks` | 0.000523 | 0.000822 |
| `integration_accuracy_kk` | 0.000104 | 0.0000836 |

These are changes from the MCMC baseline at one point, not errors
against a converged reference. They establish that the three CMB
lensing controls affect the 6×2pt vector and must be included in the
focused-point and broad-prior integration scans before choosing an
accuracy setting. [Saved diagnostic values](figures/integration_probe_knobs.tsv)
record the frozen-configuration hash and CAMB controls 1.05/10/10.

**Step :one:**: Remeasure the twelve one-control distances into a fresh file.

```bash
python projects/desy1xplanck/tests/data_vector/measure_integration_probe_knobs.py --output /tmp/desy1xplanck_integration_probe_knobs.tsv
```

The nested redshift-grid construction that `accuracyboost` refines is
commented in `likelihood/_cosmolike_prototype_base.py`.
`internal_accuracyboost` sets the grid of the CFASTPT convolutions as a
multiple of the output grid, so a higher value is finer. The default
`internal_accuracyboost: 1.0` runs the convolutions on the output grid
itself. The grid comparison above measures the effect of
changing those choices in this project.

**Why these accuracy defaults?** <a name="accuracy_defaults"></a>

The all-settings check below tests the MCMC defaults at 25 focused
draws in each of the six probe and alignment families. The broad-prior
native scan above determines the separate postprocessing integration
setting. The `accuracyboost` comments in the project YAMLs describe a
synthetic fiducial comparison with boost 16; that one-point comparison
does not establish accuracy across the sampled region. Values above 3
remain supported because the CosmoLike core scales FFTLog zero-padding
with the radial grid (`external_modules/code/cosmolike/cosmo2D.c`).

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Run the tests. Run one of these alternatives.

The accuracy checks only:

```bash
python -m pytest -s projects/desy1xplanck/tests/data_vector/test_accuracy.py
```

The other data-vector tests:

```bash
python -m pytest -s projects/desy1xplanck/tests/data_vector \
  --ignore projects/desy1xplanck/tests/data_vector/test_accuracy.py
```

#### All MCMC settings at focused points <a name="focused_full_accuracy"></a>

The all-settings focused check uses the 25 ΛCDM Fisher draws matching
each tested example. At each point it computes the prediction with
every CAMB and CosmoLike setting at its MCMC value, and two independent
refined predictions with local factors ×2 and ×4. The refined models
also use the raised CAMB and CosmoLike values of Table 10.

The test scores each MCMC vector against both refined vectors with the
same masked precision. Both distances must stay below 0.2; the two
refined references must agree within 0.02. It checks all 25 points
and fails on a missing or unsupported result. Its six saved tables
include the Fisher proposal index, all paired distances, and the
per-evaluation wall time after one warm-up. A routine pytest run writes
these tables to `chains/focused_full_accuracy/`; it does not overwrite
the published records.

**Step :one:**: Run the focused comparison.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_accuracy.py::TestFocusedFullAccuracy
```

**Step :two:**: After reviewing all six results, deliberately refresh the
published tables.

```bash
cp projects/desy1xplanck/chains/focused_full_accuracy/focused_full_*.txt projects/desy1xplanck/tests/data_vector/figures/
```

All six families passed at every one of their 25 focused points.
Table 12 gives the largest distance among those points. Times are means
per evaluation after one warm-up, with four OpenMP threads and one
BLAS thread; the saved tables also report the local-×2 times.

**Table 12.** The all-settings focused check: the largest Δχ² over the 25 focused points of each family, and the mean time of one evaluation.

| Probe and alignment | MCMC versus refined ×2, max $`\Delta\chi^2`$ | MCMC versus refined ×4, max $`\Delta\chi^2`$ | Refined ×2 versus ×4, max $`\Delta\chi^2`$ | MCMC / refined ×4 time (s) |
| --- | ---: | ---: | ---: | ---: |
| [Cosmic shear, NLA](figures/focused_full_shear_nla.txt) | 0.013138 | 0.013141 | $`1.08\times10^{-8}`$ | 1.44 / 18.50 |
| [Cosmic shear, TATT](figures/focused_full_shear_tatt.txt) | 0.013393 | 0.013396 | $`1.09\times10^{-8}`$ | 1.71 / 19.57 |
| [2×2pt, NLA](figures/focused_full_2x2pt_nla.txt) | 0.049293 | 0.049293 | $`2.70\times10^{-10}`$ | 1.85 / 41.94 |
| [2×2pt, TATT](figures/focused_full_2x2pt_tatt.txt) | 0.048805 | 0.048804 | $`2.71\times10^{-10}`$ | 2.17 / 39.45 |
| [6×2pt, NLA](figures/focused_full_6x2pt_nla.txt) | 0.067435 | 0.067434 | $`3.01\times10^{-10}`$ | 1.52 / 41.92 |
| [6×2pt, TATT](figures/focused_full_6x2pt_tatt.txt) | 0.066889 | 0.066888 | $`3.02\times10^{-10}`$ | 1.47 / 38.14 |

The largest ΛCDM MCMC distance, 0.067435, is below the 0.2 target against
both references. The two refined grids differ only in local integration
multipliers; their agreement, at least seven orders of magnitude below
the target, checks native convergence of the reference.
These ΛCDM focused results support the MCMC
settings near the Fisher region; the [broad-prior native scan](#native_integration_broad)
sets the separate postprocessing integration choice.

The separate w0wa examples also pass the all-settings check in all six
families, at 25 points each. Their largest MCMC-to-refined distance is 0.056607;
the largest refined-grid distance is $`4.68\times10^{-10}`$.
The [6×2pt NLA](figures/w0wa_focused_full_6x2pt_nla.txt) and
[6×2pt TATT](figures/w0wa_focused_full_6x2pt_tatt.txt) records contain
the largest distances of the all-settings check. The matching shear and 2×2pt
records retain the same `w0wa_` prefix.

**Step :three:**: Repeat the all-settings check for the w0wa examples.

```bash
COCOA_FOCUSED_MODEL=w0wa python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_accuracy.py::TestFocusedFullAccuracy
```

#### All-settings cost diagnostic <a name="accuracy_cost"></a>

The one-setting scan above compares changes with the MCMC vector. This
diagnostic instead compares 6×2pt predictions, each with every CAMB and
CosmoLike setting of its configuration, with one fully refined
prediction at a broad-prior stress point. It varies
CosmoLike and CAMB controls individually, including all six radial
integration multipliers. Each configuration is timed after a warm-up
on ten changing joint $`w_0`$–$`w_a`$ focused points, with one BLAS thread.
The [saved inputs](figures/accuracy_diagnostic_inputs/provenance.json)
use broad seed 153 and the first ten supported joint Fisher rows.

<img src="figures/accuracy_diagnostic/accuracy_cost.png" alt="DES Y3 × Planck PR4 6×2pt all-settings accuracy and cost at broad-prior seed 153" width="900">

In the left panel, blue circles meet the 0.2 distance bound against
both refined grids, orange crosses exceed it, and the dashed line is
the bound. The other panels show each mean time as a percentage change
from the fully refined reference (vertical zero). The two times have
different denominators: the blue circles are end-to-end times relative
to the end-to-end time of the reference, and the orange triangles are
CosmoLike times relative to the CosmoLike time of the reference. The
two percentages therefore cannot be subtracted from each other.

"High controls, local ×1" and "native L10(1,1,1,1,1,1) + raised
other controls" specify identical numerical controls; both rows are
shown because they arose through separate candidate paths in the scan.

The [measured record](figures/accuracy_diagnostic/diagnostic.json) and
[vectors](figures/accuracy_diagnostic/vectors.npz) show that the MCMC
baseline differs from the refined prediction at this broad point by
$`\Delta\chi^2=54.67`$. Global integration level 6 passes against
both reference grids ($`\Delta\chi^2=0.1361`$ and 0.1279), as does
native boost 3 at level 6 (0.0659 and 0.0580). Their measured wall
times are 2.69 and 4.63 seconds per point.

Level 10 also passes at this point (0.0967 and 0.0980) and takes 3.57
seconds per point, 1.99 times the 1.80-second MCMC baseline. Its
CosmoLike component takes 1.84 seconds versus 0.067 seconds for the
baseline. Level 6 fails elsewhere in the
[25-point broad native scan](#native_integration_broad) with a maximum
distance of 0.2144 against the finer native reference; that scan
selects level 10 with all six local multipliers at 1.

Raising the other controls with level 10 reduces the two distances at
seed 153 to 0.0266 and 0.0279. The two reference grids differ by
$`\Delta\chi^2=0.00142`$ in native integration.

The [repeat timing record](figures/accuracy_diagnostic/timing_recheck.json)
uses an Apple M2 Pro MacBook Pro with 12 cores, AC power, four OpenMP
threads and one BLAS thread. The two MCMC passes take 1.801 and 1.797
seconds per point; the two level-10 passes take 3.569 and 3.577 seconds.
Their respective mean wall times vary by 0.21% and 0.24% between
passes, and each pair gives identical target-vector hashes. Level 10
therefore costs about twice the MCMC setting on this measured sequence.
The [six-family focused comparison](#focused_full_accuracy) checks
the MCMC settings near the Fisher region.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). Choose fresh output directories.

**Refresh the inputs** after an intentional Fisher-reference change,
before running the cost diagnostic. The generator checks the 25-point
bank and writes a new directory.

**Step :one:**: Generate candidate inputs.

```bash
python projects/desy1xplanck/tests/data_vector/prepare_accuracy_cost_inputs.py --output /tmp/desy1xplanck_cost_inputs
```

**Step :two:**: Inspect the source hashes and selected rows.

```bash
cat /tmp/desy1xplanck_cost_inputs/provenance.json
```

**Step :three:**: Replace the published inputs after reviewing them.

```bash
cp /tmp/desy1xplanck_cost_inputs/point.yaml /tmp/desy1xplanck_cost_inputs/timing_points.txt /tmp/desy1xplanck_cost_inputs/provenance.json projects/desy1xplanck/tests/data_vector/figures/accuracy_diagnostic_inputs/
```

**Measure the candidates.**

**Step :one:**: Set five OpenMP threads and one BLAS thread for the
timing comparison. The measured runs (Steps :three: and :eight:) refuse
another count; on a machine with fewer than five cores, set the counts
to the number of cores. `OMP_THREAD_LIMIT` keeps every OpenMP team at
that count. The published record was timed with four threads.

- Linux

      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_THREAD_LIMIT=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_THREAD_LIMIT=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Check the saved point, timing rows and all 36 candidate
settings without building a model.

```bash
python projects/desy1xplanck/tests/data_vector/test_accuracy.py diagnose --config projects/desy1xplanck/EXAMPLE_EVALUATE4.yaml --point projects/desy1xplanck/tests/data_vector/figures/accuracy_diagnostic_inputs/point.yaml --timing-points projects/desy1xplanck/tests/data_vector/figures/accuracy_diagnostic_inputs/timing_points.txt --dry-run
```

**Step :three:**: Measure the candidate vectors and their ten-point costs.

```bash
python projects/desy1xplanck/tests/data_vector/test_accuracy.py diagnose --config projects/desy1xplanck/EXAMPLE_EVALUATE4.yaml --point projects/desy1xplanck/tests/data_vector/figures/accuracy_diagnostic_inputs/point.yaml --timing-points projects/desy1xplanck/tests/data_vector/figures/accuracy_diagnostic_inputs/timing_points.txt --output /tmp/desy1xplanck_cost_base
```

**Step :four:**: Set two OpenMP threads for the accuracy-only references.

```bash
export COCOA_TEST_OMP_THREADS=2 OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2
```

**Step :five:**: Measure the high-controls local-×4 reference at the same
target point. This accuracy-only run limits the large 6×2pt working
arrays; it does not contribute to the timing comparison.

```bash
python projects/desy1xplanck/tests/data_vector/test_accuracy.py diagnose --config projects/desy1xplanck/EXAMPLE_EVALUATE4.yaml --point projects/desy1xplanck/tests/data_vector/figures/accuracy_diagnostic_inputs/point.yaml --timing-points projects/desy1xplanck/tests/data_vector/figures/accuracy_diagnostic_inputs/timing_points.txt --reference-only-local 4 --output /tmp/desy1xplanck_cost_local4
```

**Step :six:**: Measure an independent high-controls local-×5 vector.

```bash
python projects/desy1xplanck/tests/data_vector/test_accuracy.py diagnose --config projects/desy1xplanck/EXAMPLE_EVALUATE4.yaml --point projects/desy1xplanck/tests/data_vector/figures/accuracy_diagnostic_inputs/point.yaml --timing-points projects/desy1xplanck/tests/data_vector/figures/accuracy_diagnostic_inputs/timing_points.txt --reference-only-local 5 --output /tmp/desy1xplanck_cost_local5
```

**Step :seven:**: Restore five OpenMP threads for the timing comparison.

```bash
export COCOA_TEST_OMP_THREADS=5 OMP_NUM_THREADS=5 OMP_THREAD_LIMIT=5
```

**Step :eight:**: Rescore every saved candidate against both references and
time the setting selected by the six-family native scan with the other
controls raised.

```bash
python projects/desy1xplanck/tests/data_vector/test_accuracy.py diagnose \
  --config projects/desy1xplanck/EXAMPLE_EVALUATE4.yaml \
  --point projects/desy1xplanck/tests/data_vector/figures/accuracy_diagnostic_inputs/point.yaml \
  --timing-points projects/desy1xplanck/tests/data_vector/figures/accuracy_diagnostic_inputs/timing_points.txt \
  --refine-from /tmp/desy1xplanck_cost_base \
  --native-selection projects/desy1xplanck/tests/data_vector/figures/native_integration_selection.txt \
  --accuracy-only-anchor /tmp/desy1xplanck_cost_local4 \
  --accuracy-only-finer /tmp/desy1xplanck_cost_local5 \
  --output /tmp/desy1xplanck_cost_refined
```

**Step :nine:**: Redraw the panels from the saved record without evaluating
a model. The published directory above is also a valid `--replot`
input.

```bash
python projects/desy1xplanck/tests/data_vector/test_accuracy.py diagnose --replot /tmp/desy1xplanck_cost_refined
```

**Publish the result.**

**Step :one:**: After reviewing the refined result, publish its record,
vectors and plot together.

```bash
cp /tmp/desy1xplanck_cost_refined/diagnostic.json /tmp/desy1xplanck_cost_refined/vectors.npz /tmp/desy1xplanck_cost_refined/accuracy_cost.png projects/desy1xplanck/tests/data_vector/figures/accuracy_diagnostic/
```

**Repeat the timings.**

**Step :one:**: Set four OpenMP threads and one BLAS thread. The repeat
timing script compares with the published record, timed with four
threads, and refuses another count.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_THREAD_LIMIT=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_THREAD_LIMIT=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Repeat the MCMC and selected native timings on an otherwise
idle machine. The record includes the machine, power state, per-point
times and repeated target-vector hashes.

```bash
python projects/desy1xplanck/tests/data_vector/remeasure_cost_timing.py --output /tmp/desy1xplanck_cost_retime
```

**Step :three:**: After reviewing the repeat timings, publish their record.

```bash
cp /tmp/desy1xplanck_cost_retime/timing.json projects/desy1xplanck/tests/data_vector/figures/accuracy_diagnostic/timing_recheck.json
```

### The N-random-models check <a name="nmodels_check"></a>

**Mechanism** (the CosmoLike core README, section "The N-random-models check").
Use DES Y3 × Planck PR4 6×2pt as `EXAMPLE_EVALUATE2.yaml` runs it in
its samplers (IA modeling: NLA), with its priors.
Draw 50 points over the 31 sampled ΛCDM and nuisance parameters.
Model $`m`$ uses seed $`137+m`$, with $`m=0`$ for the first model.
A draw that fails a joint prior cut is replaced
using the same seed's random stream. The priors enforce
$`\Omega_b h^2<0.035`$.
The joint `amplitude_cut` also requires
$`\max_i[A_s b_i^2/(A_s b_i^2)_{\mathrm{fid}}]\leq 8`$, with each lens bin
normalized by its fiducial amplitude in the evaluation YAML.

Compare each ordinary prediction with the saved prediction at the same
point using the [combined refinements](#accuracy_checks). The predictions
use the same 738 retained rows and survey covariance. The advisory
accuracy target is Δχ² < 0.2.

The ordinary prediction keeps the CAMB settings of the evaluation YAML,
as its samplers run them:

**Table 13.** The CAMB settings of the ordinary prediction of the N-random-models check.

| Ordinary CAMB control | Value |
| --- | ---: |
| `AccuracyBoost` | 1.05 |
| `k_per_logint` | 10 |
| Requested `kmax` (Mpc⁻¹) | 10 |

The effective ordinary cutoff is 10 Mpc⁻¹.
The refined model takes each numerical CAMB control as the larger of the
example's value and the refined one, so it never lowers a control. It
requests `kmax: 50` Mpc⁻¹ in CAMB and reaches 120 Mpc⁻¹ because
CosmoLike requests power to `kmax_boltzmann × accuracyboost`.
This refined reference retains the MCMC non-Limber cap of 150, the
non-Limber early exit, radial boost 1, and the six probe-specific
integration multipliers at 1. This N-models comparison therefore does
not test those projection controls; the focused native and non-Limber
checks do.

`tests/frozen/nmodels_example2.npz` stores the accepted points, the
refined predictions and the masked precision. Each test run evaluates
the ordinary predictions and reads that saved file.

The [saved 50-point bank](../frozen/nmodels_example2.npz) records the
ordinary 1.05/10/10 CAMB settings and the refined 2/50/50 settings,
both with HMCode2020 and $`N_\mathrm{eff}=3.046`$.

#### Running the N-random-models check <a name="nmodels_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The check
measures no times.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Compare the ordinary predictions with the saved vectors.

```bash
python -m pytest -s projects/desy1xplanck/tests/data_vector/test_accuracy.py -k nmodels
```

The run prints where it wrote the figure and its plotted values.
`COCOA_ACCURACY_NMODELS_FIGURES` can set that directory.

**Refresh the saved vectors** (on purpose only). These steps use the
threads set at the start of this section.

**Step :one:**: Recompute and save the 50 refined predictions.

```bash
python projects/desy1xplanck/tests/generate_frozen_reference.py --nmodels
```

#### How the points are drawn <a name="nmodels_draw"></a>

The 50 rows use numbered streams with seeds 137–186. A row that fails
the resolved prior or the joint amplitude cut is replaced within its
own stream. Every sampled coordinate varies; the broad bank has no
held-coordinate group. The independent
[focused all-settings check](#focused_full_accuracy) tests 25
conditional ΛCDM Fisher draws for all six probe and alignment families.

#### The N-random-models figure <a name="nmodels_figure"></a>

Circles mark the 50 broad-prior draws from the ΛCDM 6×2pt example;
triangles mark the 25 conditional ΛCDM Fisher draws used by its
focused accuracy check. Cosmology and nuisance coordinates vary
together within each bank while $`w=-1`$ and $`w_0+w_a=-1`$ stay fixed.
The amplitude axis shows the
largest $`A_s b_i^2/(A_s b_i^2)_{\rm fid}`$ among the six lens bins,
with $`b_i`$ the linear galaxy bias of lens bin $`i`$.
The dashed line marks $`\Delta\chi^2=0.2`$, and the color scale stops at 1.

The upper-middle panel overlays the 68% and 95% marginalized
$`(\Omega_m,10^9 A_s)`$ [conditional ΛCDM Fisher contours](figures/lcdm_accuracy_contours.json),
centered on the fiducial; the upper-right panel shows them on tighter
axes. The broad circles compare the MCMC vector with the saved refined
N-models reference. The focused triangles compare it with the local-×4
refined reference; the [local-×2 check](#focused_full_accuracy) gives
the same conclusion to much better than the 0.2 target.

<img src="figures/accuracy_nmodels75_example2_seed137.png" width="900" alt="DES Y3 × Planck PR4 6×2pt ΛCDM MCMC accuracy: 50 broad-prior circles and 25 conditional ΛCDM Fisher-focused triangles with matching contours">

The ΛCDM focused bank spans $`0.271\leq\Omega_m\leq0.327`$ and
$`1.728\leq10^9 A_s\leq2.489`$. In the marginalized plane, 16 of its
25 points lie inside the 68% ellipse and all 25 inside the 95% ellipse.
The 25 points were selected in the full Fisher space, so a projection
outside the 95% ellipse is allowed.

[All 75 plotted values](figures/accuracy_nmodels75_example2_seed137.txt)

The separate w0wa stress figure uses the same broad circles, 25 w0wa
focused triangles, and [w0wa Fisher contours](figures/w0wa_accuracy_contours.json).
It does not define the MCMC bank of the ΛCDM 6×2pt example. All 25
w0wa points pass the $`\Delta\chi^2 < 0.2`$ target.

<img src="figures/w0wa_accuracy_nmodels75_example2_seed137.png" width="900" alt="DES Y3 × Planck PR4 6×2pt w0wa stress check: broad ΛCDM circles, w0wa focused triangles, and matching w0wa contours">

[All 75 w0wa stress values](figures/w0wa_accuracy_nmodels75_example2_seed137.txt)

**Redraw the figures** without evaluating a model.

**Step :one:**: Redraw from the saved 50-point bank and six-family
focused record into a fresh directory.

```bash
python projects/desy1xplanck/tests/data_vector/plot_nmodels75.py --output /tmp/desy1xplanck_nmodels75
```

**Step :two:**: Redraw the separate w0wa stress figure.

```bash
python projects/desy1xplanck/tests/data_vector/plot_nmodels75.py --model w0wa --output /tmp/desy1xplanck_nmodels75_w0wa
```

#### Measured N-random-models results <a name="nmodels_results"></a>

The ordinary and refined 6×2pt predictions differ by a median
$`\Delta\chi^2=0.225`$ across the 50 broad draws. **27/50 exceed 0.2**;
the maximum is $`249.1`$ at seed 146. These broad-prior differences
are a majority of the broad sample. All 25 conditional ΛCDM focused draws
pass. The [focused all-settings check](#focused_full_accuracy) decides
the MCMC setting near the Fisher region. The broad failures require
greater precision when those points are used for postprocessing.
[All 50 MCMC distances](figures/accuracy_nmodels_example2_seed137.txt)

For postprocessing, raising only global native `integration_accuracy`
to 10 passes **all 50** broad points against both the saved refined
reference, with every setting raised, and an independent reference with all six local
integration multipliers at 4. The maximum distance is
$`\Delta\chi^2=0.14413`$ in both comparisons, at seed 174; the median
against the saved reference is 0.02606. The two refined references
themselves differ by at most $`\Delta\chi^2=0.03524`$ across this bank.
Level 10 is a postprocessing choice measured against these
all-settings references on the 50 points, beyond the
[native-only scan](#native_integration_broad).
[All 50 paired distances](figures/postprocess_broad/level10_vs_refined.tsv) ·
[Settings and counts](figures/postprocess_broad/summary.json)

**Remeasure the postprocessing comparison.** Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Remeasure both reference comparisons in a fresh
directory.

```bash
python projects/desy1xplanck/tests/data_vector/measure_broad_postprocess.py --finer-local 4 --output /tmp/desy1xplanck_postprocess_broad
```

### Baryonic feedback checks <a name="baryon_checks"></a>

**Accuracy checks (`test_matter_power.py`).** <a name="baryon_accuracy_checks"></a>

Mechanism: the CosmoLike core README, section "Baryonic feedback:
accuracy and drift". One advisory check per feedback method (the three
SP(k) fb relations, BCEmu, Flamingo, BACCOemu, and BCemu2025) repeats
the default-versus-high accuracy comparison with the `bfmt` theory
block switched on. The check BF0 also runs the one-setting-at-a-time
scan with the Akino SP(k) feedback on, so a large change names the
setting that causes it.

These checks, and the drift tests below, need the `bfmt` theory block
and the emulators of its methods, which Cocoa's setup installs unless
`IGNORE_BFMT_CODE`, `IGNORE_PYSPK_CODE`, `IGNORE_BCEMU_CODE`,
`IGNORE_FBRE_CODE` or `IGNORE_BACCOEMU_CODE` is set in
`set_installation_options.sh` (see the
[baryonic feedback section](../../README.md#desy1xplanck_baryonic_feedback)
of the project README). The section *Baryonic feedback from the `bfmt`
theory block* of [EXAMPLE_EVALUATE1.ipynb](../../EXAMPLE_EVALUATE1.ipynb)
runs six of these methods outside the tests and tabulates their
$`\chi^2`$ against the measured data.

Every checked configuration is measurable by construction. The
BACCOemu check evaluates with `omegab: 0.049`, inside that
emulator's baryon-density training box, whose floor sits exactly
above the fiducial `omegab: 0.04`; and the double-power-law point is
chosen to keep the baryon fraction inside SP(k)'s calibrated band
over the full redshift grid.

**Step :one:**: Run the accuracy checks.

```bash
python -m pytest projects/desy1xplanck/tests/data_vector/test_matter_power.py \
  -k TestBaryonAccuracyAdvisory
```


**Drift tests (`test_matter_power.py`).** <a name="baryon_drift_tests"></a>

Mechanism: the CosmoLike core README, section "Baryonic feedback:
accuracy and drift". Each feedback method has one drift test against
the default-settings vector stored at freeze time
(`generate_frozen_reference.py --baryons`). A frozen-fit $`\chi^2`$
drift above the tolerance means CosmoLike or the `bfmt` theory block
changed its prediction since the freeze.

**Step :two:**: Run the drift tests.

```bash
python -m pytest projects/desy1xplanck/tests/data_vector/test_matter_power.py \
  -k TestBaryonDrift
```


### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

Mechanism (the CosmoLike core README, section "Photo-z convention checks"):
the test changes one convention for reading the source and lens
redshift distributions and compares the prediction with the default
using $`\Delta\chi^2`$. The cosmology and nuisance parameters stay
fixed. Restoring the default must recover the original vector to
nine significant digits in the same process.

**Table 14.** The photo-z conventions of the check: the default and each alternative tested.

| Setting | DES Y3 × Planck PR4 default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

By default, the code reads the z column of each n(z) file as left bin
edges and places the tabulated value at the bin center. The sample-point
alternative places each value at the listed redshift, half a bin width
lower. The check evaluates the frozen cosmic-shear fiducial under the
default, each alternative, and the default again.

**Table 15.** Distance of each photo-z convention from the default at the frozen cosmic-shear fiducial.

| Convention | Measured result |
| --- | --- |
| default | fit $`\chi^2 = 0.000000`$, equal to the frozen reference |
| linear | $`\Delta\chi^2 = 1.199\times10^{-3}`$ |
| Steffen | $`\Delta\chi^2 = 5.442\times10^{-5}`$ |
| Z_MID | $`\Delta\chi^2 = 0.3950`$, above the 0.2 accuracy target |

The [saved vectors, mask and inverse covariance](photoz_conventions_dxi.npz)
reproduce these distances. The calculation uses the frozen HMCode2020
configuration and the 400 retained cosmic-shear rows.

**Step :one:**: Run the scored round-trip check.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_photoz_conventions.py
```

The figures below are regenerated by
`generate_photoz_convention_figure.py`:

**Step :two:** (optional): Regenerate both figures in a fresh directory.

```bash
python projects/desy1xplanck/tests/data_vector/generate_photoz_convention_figure.py \
  --output-dir /tmp/desy1xplanck_photoz
```

The command builds the four NLA cosmic-shear variants and writes
`/tmp/desy1xplanck_photoz/photoz_zmid_dxi.png` and
`/tmp/desy1xplanck_photoz/photoz_interp_dxi.png`. Without
`--output-dir`, it overwrites the two published PNGs beside the script.

![The Z_LOW vs Z_MID reading of the n(z) z column](photoz_zmid_dxi.png)

![Linear and Steffen n(z) interpolation vs cubic spline](photoz_interp_dxi.png)

#### Redshift-table state (`test_nz_cache_roundtrip.py`) <a name="nz_cache_roundtrip"></a>

**Step :one:**: Run the synthetic histogram and interpolation checks without CAMB.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_nz_cache_roundtrip.py
```

Changing a reading or reconstruction setting must update the sampled
redshift curves and their bin means. Restoring it must recover the
original values bit for bit.

### The non-Limber checks <a name="nonlimber_checks"></a>

**Galaxy-galaxy lensing (`test_nonlimber.py`).** <a name="nonlimber_ggl"></a>

Mechanism and assertions: the CosmoLike core README, section
"Non-Limber checks". In this project galaxy-galaxy lensing defaults to
Limber (`adopt_limber_gs: 1`), because its lensing kernel is broad. The
test evaluates the frozen 6x2pt fiducial with Limber, non-Limber, and
Limber again, and prints the contribution of each lens-source pair.

Measured values (the test pins $`\Delta\chi^2 = 0.00386566677348`$ to
5%):

- $`\Delta\chi^2 = 0.0039`$ for the 6×2pt data vector, below the
  0.2 accuracy threshold; the largest pair, (3,2), contributes
  $`\Delta\chi^2 = 0.0019`$.

The measured value is a fiducial diagnostic. The focused and broad
non-Limber setting scans below evaluate the setting over joint
cosmology and nuisance draws.

**Galaxy clustering (`test_nonlimber.py`).** <a name="nonlimber_gg"></a>

Mechanism and assertions: the CosmoLike core README, section
"Non-Limber checks". Galaxy clustering defaults to non-Limber
(`adopt_limber_gg: 0`) in this project; the test evaluates the frozen 6x2pt fiducial with the
default, the other setting, and the default again, and prints the
contribution of each lens bin.

Measured values:

- $`\Delta\chi^2 = 6.58`$ for the 6x2pt data vector (the test pins
  6.57917770386 to 5%), against $`\Delta\chi^2 = 0.0039`$ for the same
  comparison in galaxy-galaxy lensing.
- Lens bins 3, 2, 1, 0 contribute $`\Delta\chi^2`$ = 4.40, 2.01, 0.18,
  0.07 (each bin's block alone).

[The fiducial diagnostic record](figures/nonlimber_fiducial_diagnostic.txt)
gives the clustering, galaxy–shear and FKEM–SVD distances at full
precision, per-bin contributions, input hashes and the rerun command.

**Low-rank clustering.** The SVD method computes a non-Limber
clustering projection using a limited number of basis functions.
The test switches the frozen 6×2pt NLA point from FKEM to rank-5 SVD
at cap 150, then back:

**Step :one:**: Run the low-rank clustering check.

```bash
python -m pytest -s -v \
  projects/desy1xplanck/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG
```

At the fiducial their measured distance is
$`\Delta\chi^2=1.37903676785\times10^{-5}`$; the test checks it within
10%. Only clustering entries may change, and the
restored FKEM vector must be bitwise identical.

**Clustering UV-fraction cut.** The scale-cut test reconstructs the
angular clustering windows, checks that larger wavenumber thresholds
leave nested contributions, and requires the original prediction after
restoring the cut:

**Step :two:**: Run the clustering scale-cut check.

```bash
python -m pytest -s -v \
  projects/desy1xplanck/tests/data_vector/test_nonlimber.py::TestWggScaleCut
```

**Radial endpoint.** The project sets the non-Limber radial endpoint
to redshift 4.0. This check tests valid moves between 4.0, 5.0 and 4.5,
refuses invalid endpoints, and compares each result with a fresh
process for both alignment models and both clustering engines:

**Step :three:**: Run the radial-endpoint check.

```bash
python -m pytest -s -v \
  projects/desy1xplanck/tests/data_vector/test_nonlimber_endpoint.py::TestNonLimberEndpoint
```

### The sector-ladder cache check (`test_cache_consistency.py`) <a name="cache_ladder"></a>

The deterministic mixed-update ladder and its bitwise assertions are
described in
the shared checks (the CosmoLike core README, section "The sector-ladder cache check");
this project walks it on the 6x2pt configuration (`example2`, where
every sector of the ladder is sampled), in both intrinsic-alignment
models.

**Step :one:**: Run the sector-ladder cache check.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_cache_consistency.py -k TestCacheConsistency
```

### Setting sequences <a name="setting_sequences"></a>

Mechanism (the CosmoLike core README, section "Setting sequences"):
the test changes settings in an initialized likelihood, as a notebook
does between evaluations, and compares the prediction bit for bit with
a fresh process that received only the final settings. If a changed
setting is incompatible with the loaded data layout, the native code
must refuse it with the required reinitialization message.

The sequences use four source bins in the cosmic-shear example and
six lens bins in the joint example, with NLA and TATT. They change
redshift-bin counts, intrinsic alignment, galaxy bias, power-spectrum
choices and the `antilles-2` baryonic scenario. This project also
checks the CMB-lensing × shear response when the source-bin count
changes within one process.

**Step :one:**: Run the setting-sequence check.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_cache_consistency.py -k TestSettingSequences
```

### The non-Limber early-exit tolerance checks (`test_nonlimber.py`) <a name="nonlimber_tolerance"></a>

The non-Limber $`C_\ell`$ of $`w(\theta)`$ (and of $`\gamma_t`$ where
`adopt_limber_gs: 0`) are computed in blocks of 16 multipoles. After a
block, a clustering lens bin or lens-source pair can take the Limber
values when its $`C_\ell`$ agrees with Limber within the tolerance. This
is the early exit. Its switch multipole moves with the parameters; a
finite-difference stencil crossing the switch sees a step that a Fisher
matrix reads as information.

The likelihood keys `nonlimber_tolerance_gg: 0.002` and
`nonlimber_tolerance_gs: 0.01` set those tolerances. Setting them to 0
removes the early exit, as Fisher derivatives do. When `accuracyboost`
is above 1, the effective tolerance is divided by
$`1 + 2\,(\mathrm{boost} - 1)`$. Fourier data vectors
(`C_gg_tomo_ells`, `C_gs_tomo_ells`) never take this exit.

This project keeps the early exit at the core defaults in its MCMC setting:
at the fiducial it moves the vector by $`\delta^{\mathsf T} C^{-1}\delta`$ =
1.915e-4, below the 0.2 band.

Fisher derivatives and stencil-noise measurements run with both
tolerances at 0, because the switch multipole puts steps into
finite-difference derivatives: the $`w_0`$ column of Table 16 drops from
1.880e-3 to 1.006e-3. The derivative helpers of
`cosmolike_notebook_utils/fisher.py` switch the exit off for each
evaluation and restore the yaml values afterwards.

The MCMC setting uses `lmax_nonlimber: 150`. On the 25 saved focused
joint draws, the MCMC cap and tolerances differ from a cap-600,
exit-off calculation by at most $`\Delta\chi^2=0.00755`$.
[The focused setting record](figures/nonlimber_settings_scan_focused.txt)
names every control, the point-bank hash, the timing setup and the
MCMC pass verdict. On all 50 broad-prior draws, the same MCMC cap and
tolerances stay below $`\Delta\chi^2=0.158`$ against the cap-600,
exit-off reference. The passing choice of the broad scan with the
lowest measured time is the MCMC setting, so this non-Limber control does not require a
separate postprocessing change on those points.
[Broad-prior setting record](figures/nonlimber_settings_scan_broad.txt)

**Step :one:**: Rescore the focused Fisher bank into a fresh record.

```bash
python projects/desy1xplanck/tests/data_vector/nonlimber_settings_scan.py \
  --bank focused --output /tmp/desy1xplanck_nonlimber_focused.txt
```

**Step :two:**: Rescore the broad-prior bank separately.

```bash
python projects/desy1xplanck/tests/data_vector/nonlimber_settings_scan.py \
  --bank broad --output /tmp/desy1xplanck_nonlimber_broad.txt
```

`test_nonlimber.py` builds the live CPL 6×2pt NLA Fisher benchmark
once. The frozen MCMC example is ΛCDM and has no sampled $`w_0`$ or
$`w_a`$; the CPL benchmark supplies the derivative columns this check
needs. It runs the shared tolerance checks of the CosmoLike core
(`shared_test_units/suites.py`):

1. tests 1-2: the native $`\chi^2`$, the documented defaults and a
   bit-for-bit tolerance round trip;
2. test 3: tolerance 0 moves only $`\gamma_t`$ and $`w(\theta)`$, by a
   bounded $`\delta^{\mathsf T} C^{-1}\delta`$;
3. test 4: the stencil noise of the $`w_0`$, $`w_a`$ and `DES_B1_4`
   derivative columns, with and without the early exit;
4. test 5: the FKEM hand-off at the caps `lmax_nonlimber` = 150 and 200;
5. test 6: the low-rank (SVD) engine next to FKEM at caps 150 and 200,
   with the galaxy-shear cap matched between the engines in each pair;
6. test 7: a negative or nonfinite tolerance is refused;
7. test 8: the accuracy-boost scaling of the tolerances in use;
8. test 9: the MCMC state returns bit for bit.

In test 5, a step at the hand-off would raise the noise at the lower
cap, where the FKEM-Limber difference is largest.

The noise $`\sigma`$ is the stencil-noise estimate of
`cosmolike_notebook_utils/fisher.py`: the jitter one evaluation adds to
a derivative column. It takes the fourth difference
$`\Delta^4 d = d_{+2} - 4\,d_{+1} + 6\,d_0 - 4\,d_{-1} + d_{-2}`$ of the
five predicted data vectors $`d_n`$ at the parameter values
$`\theta_0 + n\,\epsilon`$, $`n = -2, \dots, 2`$. The step is
$`\epsilon = h\,\theta_0`$ with $`h = 0.025`$ for a nonzero fiducial value
$`\theta_0`$, and $`\epsilon = h`$ when $`\theta_0`$ is zero. With
independent noise of the same size in each prediction, the fourth
difference carries $`\sqrt{1+16+36+16+1} = \sqrt{70}`$ times that noise,
so

```math
\sigma = \sqrt{\frac{(\Delta^4 d)^{\mathsf T}\,C^{-1}\,\Delta^4 d}{70}} ,
```

in $`\sqrt{\chi^2}`$ units, with $`C`$ the data covariance.

Table 16 gives $`\sigma`$, measured with four OpenMP threads.

**Table 16.** Stencil noise σ of three derivative columns, with the MCMC early exit and with the exit off (tolerance 0), in √χ² units.

| stencil noise σ | w₀ | wₐ | `DES_B1_4` |
|---|---|---|---|
| default tolerances, cap 150 (MCMC) | 1.880e-3 | 1.017e-4 | 4.038e-12 |
| tolerance 0, cap 150 | 1.006e-3 | 1.026e-4 | 4.001e-12 |
| tolerance 0, cap 200 | 1.006e-3 | 1.023e-4 | 3.920e-12 |

$`\gamma_t`$ is Limber here (`adopt_limber_gs: 1`), so only the
clustering tolerance acts; test 3 also asserts that the CMB-cross
blocks of the 6x2pt vector stay bitwise. Turning the exit off moves
the fiducial vector by $`\delta^{\mathsf T} C^{-1}\delta`$ = 1.915e-4
($`w(\theta)`$ only; test 3 bound 0.1). The largest
$`|C_\ell^{\mathrm{FKEM}}/C_\ell^{\mathrm{Limber}} - 1|`$ over the lens bins
is 2.92e-3 / 1.13e-3 at $`\ell`$ = 149 / 199. The bounds:

- test 4 bounds every tolerance-0 column by 2e-3;
- test 5 allows cap 150 at most 1.1 times cap 200;
- test 6 allows the SVD noise at most 1.2 times FKEM with the
  galaxy-shear cap matched (the largest measured ratio is 1.033, in
  $`w_a`$ at cap 200).

**Run the tolerance checks.**

**Step :one:**: Run the tolerance checks alone.

```bash
python -m pytest projects/desy1xplanck/tests/data_vector/test_nonlimber.py \
  -k TestNonLimberTolerance -s
```

**Does the clustering-engine difference persist with quadratic galaxy bias?**
This study varies the four active lens-bin quadratic biases independently,
along with the other sampled cosmological and nuisance parameters. It uses
25 broad draws and 25 bounded joint Fisher draws. FKEM and SVD ranks 5 and
16 share the clustering non-Limber cap 150, radial boost 1 and disabled
early exit; only the clustering prediction changes between engines. The
distance uses the full 6×2pt survey precision.

![DES Y3 × Planck PR4 FKEM versus rank-16 SVD with quadratic galaxy bias](figures/nonlimber_bias150/bias_comparison.png)

Circles mark broad draws and diamonds mark focused draws. Color gives the
FKEM–rank-16 $`\Delta\chi^2`$; solid and dashed curves show the 68% and
95% marginalized Fisher contours.

All 25 points in each group pass
$`\Delta\chi^2<0.2`$. The largest FKEM–rank-16 distance is
$`1.93\times10^{-3}`$ on broad draws and $`1.01\times10^{-4}`$ on focused
draws. The largest rank-5–rank-16 distance is
$`1.11\times10^{-5}`$. Doubling the radial sampling at the worst broad
point leaves the FKEM–rank-16 distance at $`1.93\times10^{-3}`$.
This shows close agreement between engines over the measured points; it
does not establish either engine's absolute accuracy.
[Point coordinates](figures/nonlimber_bias150/bias_points.npz) ·
[Engine distances](figures/nonlimber_bias150/bias_comparison.json) ·
[Radial refinement](figures/nonlimber_bias150/radial_comparison.json) ·
[Calculation settings](figures/nonlimber_bias150/numerical_settings.txt)

<details><summary>Reproduce the engine comparison</summary>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). Use a fresh output directory.

**Step :one:**: Set four OpenMP threads and one BLAS thread. The study
measures no times.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Check the model and priors.

```bash
python projects/desy1xplanck/tests/data_vector/test_nonlimber.py --bias-study preflight --output /tmp/desy1xplanck_bias150
```

**Step :three:**: Check the four quadratic-bias derivatives.

```bash
python projects/desy1xplanck/tests/data_vector/test_nonlimber.py --bias-study steps --output /tmp/desy1xplanck_bias150
```

**Step :four:**: Build the local Fisher matrix.

```bash
python projects/desy1xplanck/tests/data_vector/test_nonlimber.py --bias-study fisher --output /tmp/desy1xplanck_bias150
```

**Step :five:**: Draw the broad and focused points.

```bash
python projects/desy1xplanck/tests/data_vector/test_nonlimber.py --bias-study points --output /tmp/desy1xplanck_bias150
```

**Step :six:**: Draw the bounded marginalized Fisher contours.

```bash
python projects/desy1xplanck/tests/data_vector/test_nonlimber.py --bias-study contours --output /tmp/desy1xplanck_bias150
```

**Step :seven:**: Compare the engines on the same rows.

```bash
python projects/desy1xplanck/tests/data_vector/test_nonlimber.py --bias-study compare --output /tmp/desy1xplanck_bias150
```

**Step :eight:**: Check radial refinement at the two worst points.

```bash
python projects/desy1xplanck/tests/data_vector/test_nonlimber.py --bias-study radial --output /tmp/desy1xplanck_bias150
```

**Step :nine:**: Redraw the comparison from saved scores.

```bash
python projects/desy1xplanck/tests/data_vector/test_nonlimber.py --bias-study redraw-comparison --output /tmp/desy1xplanck_bias150
```

</details>


## Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a><a name="matter_emulator_prior"></a>

The static configuration check confirms that each source EMUL2 YAML
uses emulator providers for distances, matter power and σ₈ and contains
no CAMB theory block:

**Step :one:**: Check that EMUL2 YAMLs contain no CAMB provider.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_emul2.py::TestEmul2YamlsUseOnlyEmulators
```

**Mechanism.** Compare the candidate emulator's predictions with CAMB at
the same saved cosmologies and nuisance values. Score the prediction
differences using the benchmark mask and covariance.

CAMB supplies the reference distances and matter power. EMUL2 supplies
its own distances, matter power, sound horizon and σ₈. Both routes use
the H₀ values in the saved point tables.

[compare_emulator_camb.py](../compare_emulator_camb.py) reads the saved
[benchmark](../fisher_reference/) and its 25 broad and 25 focused cosmologies,
applies $`0.2 < \Omega_m < 0.475`$ and $`0.89 \le n_s \le 1.04`$,
with $`\sum m_\nu=0.06`$ eV.
Both broad and focused tables vary cosmological and nuisance parameters
together. The focused table holds the two TATT-only amplitudes at their
NLA benchmark values. Both routes use `mead2020`.

### Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison intersects the sampled priors with the analysis limits
below and the emulator support cuts. Archived points and plots retain the
ranges recorded when they were generated.

**Table 17.** The analysis limits of the EMUL2 against CAMB comparison.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

Both benchmarks also carry the support caps of the EMUL2 examples
(Table 18), and the test folds them into the same box.

**Table 18.** The support caps of the EMUL2 examples.

| Cap | Condition |
| --- | --- |
| `emulator_ns_cap` | $`n_s \le 1.0625`$ |
| `emulator_w_cap` | $`w_0 \ge -1.35`$ |
| `emulator_w0pwa_cap` | $`w_0 + w_a \le -0.7`$ |

The Fisher matrix, its bounded samples, the contours and the focused
points therefore stay inside the emulator range. Other sampled
coordinates retain the project priors. A supplied point table with a row
outside the box, caps included, is refused. Rows outside the other EMUL2
support cuts, or with CAMB $`\sigma_8`$ outside $`[0.6, 1.0]`$, are
listed as not scored; random and focused draws outside them are drawn
again.

### Saved comparison figures <a name="emulator_figures"></a>

In both figures, open symbols show broad draws and filled symbols show
focused draws. Solid and dashed curves show the saved 68% and 95%
nuisance-marginalized Fisher regions. Both routes use HMCode2020 and
one massive neutrino species with $`\sum m_\nu=0.06`$ eV. The CAMB
reference route uses the MCMC CAMB controls 1.05/10/10; the EMUL2
candidate has no CAMB provider. All 100 matched comparisons were finite and
inside the support and $`\sigma_8`$ cuts. Each row contains 25 draws.

**Table 19.** EMUL2 against CAMB: the distance at the 25 broad and the 25 focused draws of each probe.

| Probe and draws | Median $`\Delta\chi^2`$ | Maximum $`\Delta\chi^2`$ | Draws with $`\Delta\chi^2<0.2`$ | Draws with $`\Delta\chi^2<1`$ |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.0125 | 0.373 | 22 | 25 |
| Shear, focused | 0.00350 | 0.0469 | 25 | 25 |
| 6×2pt, broad | 0.205 | 4.30 | 12 | 22 |
| 6×2pt, focused | 0.0383 | 0.268 | 24 | 25 |

All focused EMUL2–CAMB distances pass the E5 bound of 1. Three broad
6×2pt draws exceed it; the largest focused 6×2pt distance also exceeds
0.2. These are emulator-route differences at matched MCMC settings.
The [focused native test](#native_integration_focused) instead changes
only integration settings. [Shear scores and inputs](figures/emulator_shear/summary.txt) ·
[6×2pt scores and inputs](figures/emulator_6x2pt/summary.txt)

**Cosmic shear**

![DES Y3 × Planck PR4 cosmic-shear EMUL2 versus CAMB distances](figures/emulator_shear/emulator_fisher.png)

**Full 6×2pt** <a name="emulator_6x2pt"></a>

![DES Y3 × Planck PR4 6×2pt EMUL2 versus CAMB distances](figures/emulator_6x2pt/emulator_fisher.png)

The [6×2pt benchmark](../fisher_reference/6x2pt/) retains 635 optical
and 103 CMB-lensing rows. The candidate's CMB-lensing calculation uses
emulated distances and matter power. Add `--probe 6x2pt` to the
standalone command in [Running the comparison](#emulator_running) to
repeat this comparison.


### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

E5, the pytest wrapper of this comparison in `test_emul2.py`, reads the
saved `benchmark.yaml` in [fisher_reference/](../fisher_reference/).
The benchmark fixes the likelihood, data selection, sampled parameters,
fiducial and normal numerical controls. It follows `EXAMPLE_EVALUATE1.yaml`
with the baryon PCA on: it samples `DES_BARYON_Q2` and fixes
`DES_BARYON_Q1` at 0, as every Fisher calculation does.

**Physics guard.** Each benchmark carries the CAMB block of its example:
plain `mead2020` with `nnu: 3.046` and `standard_neutrino_neff: 3.046`.
Before any model is built, E5, the [FoM screen](#fom-convergence) and the
[regeneration](#fisher_reference_regeneration) refuse a benchmark whose
CAMB block differs. E5 also refuses a saved reference, or a focused
table taken from one, whose recorded physics differs or is missing. The
error names the file, each difference and the regeneration command.

The accuracy test evaluates CAMB and the candidate at the saved
[25 broad and 25 focused points](../fisher_reference/) and stores both
vectors, the covariance-weighted error, and point status. Missing CAMB
predictions or a comparison
with no valid vectors fails E5. The E5 adapter treats large prediction errors
as advisory. The strict standalone command also checks the error threshold.

**Step :one:**: Run the saved-point E5 comparison.

```bash
python -m pytest projects/desy1xplanck/tests/data_vector/test_emul2.py -k e5
```

### Running the comparison <a name="emulator_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).
The installed emulator code and trained models are used by default.
Steps :two: and :three: select separate candidate checkouts. The
nonlinear files must exist under `emulmps/w0wa_mead2020/` in the
selected data checkout.

**Step :one:**: Set four OpenMP threads and one BLAS thread. The driver
keeps BLAS at one thread and sets TensorFlow before importing the
numerical libraries. The comparison measures no times.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:** (optional): Select the candidate code checkout.

```bash
export EMULATOR_CODE_DIR=/path/to/candidate_code
```

**Step :three:** (optional): Select the candidate model-data checkout.

```bash
export EMULATOR_DATA_DIR=/path/to/emulators_data_lcdm
```

**Step :four:**: Run the comparison.

```bash
python projects/desy1xplanck/tests/compare_emulator_camb.py --advisory
```

A custom draw uses seed $`137+i`$ for row $`i`$. Use `--seed` and `--models`
to request a new draw. The selected examples disable HOD galaxy spectra
and halo-model intrinsic alignments, so the observables use total matter.
The prediction difference includes the emulated distances and power, as
well as any differences in wavenumber coverage and extrapolation.

The comparison statistic is the squared difference between predictions
weighted by the project's masked precision matrix,
$`\delta m^{\mathsf T} C^{-1}\delta m`$. Omit `--advisory` to enforce the standalone
threshold of $`\Delta\chi^2 < 1`$.
Failed evaluations keep their original point indices.

The driver writes these files under a new `chains/matter_emulator_points/` run directory.
`points.txt`, the two prediction arrays, `precision.npy`, `status.txt`,
`distances.txt`, `likelihood_relevance.txt`, and `summary.txt`. The source
YAML, effective reference YAML and provenance identify the inputs.
An explicit output directory resumes the same comparison checkpoints. Agreement at these points is useful for
an importance-sampling proposal, but does not establish adequate overlap
or effective sample size for an actual posterior chain.

The default example uses the observed DES Y3 cosmic-shear rows from the
shared DES Y3 and Planck data release; it does not activate Planck lensing.
The likelihood-relevance table gives each CAMB fit penalty relative to the
best of the same prior draws, with every nuisance parameter fixed. This
can show that large emulator differences occur away from the better fits
on this slice. It is not a profile-likelihood or marginalized-posterior
exclusion test, and the prior draws are not posterior samples.

**Running the comparison with MPI.** <a name="emulator_mpi"></a>

For MPI, run from the main `Cocoa/` directory with the environment activated.

**Step :one:**: Set four OpenMP threads and one BLAS thread per rank.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Run the comparison with two MPI ranks.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py \
        projects/desy1xplanck/tests/compare_emulator_camb.py --mpi --advisory

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/desy1xplanck/tests/compare_emulator_camb.py --mpi --advisory

The shared plot uses saved 68% and 95% bounded Fisher contours with
nuisance parameters marginalized. The reference records the matrix, priors,
fiducial and data selection. Use `--fisher-reference` to select a saved
reference directory or `--no-fisher` to show only the comparison points.
Use `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR` to select the candidate
network installation.

### Plot a saved comparison <a name="emulator_plot"></a>

**Step :one:**: Redraw a completed comparison from its saved predictions,
distances and contours.

```bash
python projects/desy1xplanck/tests/compare_emulator_camb.py --plot-only /path/to/run
```

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` rebuilds the saved
reference of one benchmark. It runs the [quick FoM screen](#fom-convergence)
and then draws both point tables with their recorded seeds:

**Table 20.** The two point tables of a saved reference and how the run draws each.

| Table | How the run draws it |
| --- | --- |
| `prior_25_joint.txt` | 25 joint prior draws, generator seed 137 + index, inside the test box (support caps included), with $`\Omega_b h^2 < 0.035`$, inside the EMUL2 support cuts and with CAMB $`\sigma_8`$ in $`[0.6, 1.0]`$ |
| `focused_25_joint.txt` | 25 joint draws from the bounded Fisher samples, seed 10137 |

`reference.json` records the physics of the run and how both tables were
drawn. The run refuses `--ladder` and does not use a `--points` or
`--local-points` table. E5 comparisons read the saved tables; only this
run replaces them.

The saved [shear reference](../fisher_reference/reference.json) reports
a 0.0138% estimated shift for the $`(w_0,w_a)`$ FoM under selected-column
refinement; the [6×2pt reference](../fisher_reference/6x2pt/reference.json)
reports 0.0823% for that pair. The other two FoM pairs are reported in
the [ladder table](#fom_ladder_results). Both Fisher references remain
approximate because these checks do not bound errors in unrefined columns.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
calibration measures no times; set the count per MPI rank.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Compute a candidate reference for one benchmark. The
commands show cosmic shear; for 6×2pt, write `--probe 6x2pt` and end
the output folder with `6x2pt` instead of `shear`.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/desy1xplanck/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/desy1xplanck/chains/fisher_reference_candidate/shear

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/desy1xplanck/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/desy1xplanck/chains/fisher_reference_candidate/shear

The run writes the candidate to `reference/` inside the output folder;
`tests/fisher_reference/` is not changed.

**Step :three:**: Review the candidate's tables and contours, then replace
the files of the benchmark's folder under `tests/fisher_reference/` with
them.

## FoM convergence <a name="fom-convergence"></a>

**Fisher setting.** Both measured ladders select the first joint rung
for forecasts. The higher rungs change each estimated FoM by less than
1%. The six-family focused accuracy check determines the separate MCMC
setting; the ladder checks derivative accuracy for forecasts.
The E5 bounded Fisher references use the ordinary numerical controls
with early exit off, as recorded in the [shear](../fisher_reference/numerical_settings.txt)
and [6×2pt](../fisher_reference/6x2pt/numerical_settings.txt) settings; they
are separate from the forecast setting selected here.

**Table 21.** The MCMC settings of the examples and the settings of the Fisher forecasts.

| Control | Examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 0 | 1 |
| CosmoLike `nonlimber_accuracyboost` (galaxy clustering) | 1 | 16 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `nonlimber_tolerance_gs`) | 0.002, 0.01 | off (0, 0) |

**How the ladder differs from the examples.** The first joint rung raises
the CosmoLike controls and CAMB together (CAMB `AccuracyBoost` 1.05 → 2
and `k_per_logint` 10 → 50). Every derivative turns the non-Limber early
exit off, because a switch multipole that moves with the parameters
puts steps into the finite-difference derivatives
([non-Limber early-exit checks](#nonlimber_tolerance)).

### FoM changes along the ladder <a name="fom_ladder_results"></a>

The `--ladder` runs fill Table 22. Each run gives three FoM
targets from one Fisher matrix: $`(w_0,w_a)`$; $`(10^9 A_s,\Omega_m)`$
with $`w_0,w_a`$ marginalized; and $`(10^9 A_s,\Omega_m)`$ in ΛCDM, with
$`w_0=-1`$, $`w_a=0`$ fixed. Every ladder rung, Default included, runs with the early
exit off, so the column "Examples (early exit off) → Fisher setting"
measures only the accuracy controls. The ladder raises CAMB and
CosmoLike together, so the table does not separate CAMB's own share. A
negative entry means the coarser setting overestimates the FoM. The last
step, between the two highest rungs, decides the pass (below 1%).

**Table 22.** Estimated FoM change between consecutive rungs of each ladder; a negative entry means the coarser setting overestimates the FoM.

| Probe | FoM pair | Examples (early exit off) → Fisher setting | Fisher setting → next rung | Last step |
| --- | --- | ---: | ---: | ---: |
| shear | $`(w_0,w_a)`$ | −0.0138% | −0.0727% | −0.0237% |
| shear | $`(10^9 A_s,\Omega_m)`$, $`w_0,w_a`$ free | −0.118% | −0.0937% | −0.0228% |
| shear | $`(10^9 A_s,\Omega_m)`$, ΛCDM | −0.0853% | −0.00938% | +0.00127% |
| 6×2pt | $`(w_0,w_a)`$ | −0.0829% | −0.00844% | −0.00182% |
| 6×2pt | $`(10^9 A_s,\Omega_m)`$, $`w_0,w_a`$ free | −0.0799% | −0.00584% | −0.00165% |
| 6×2pt | $`(10^9 A_s,\Omega_m)`$, ΛCDM | −0.0418% | −0.000347% | −0.000444% |

The [shear ladder](figures/fom_ladder_shear/fom_accuracy.tsv) and
[6×2pt ladder](figures/fom_ladder_6x2pt/fom_accuracy.tsv) include all
rungs, effective settings, selected derivative columns and verdicts.
Shear selects rung 1; 6×2pt selects joint rung 3 after two radial-only
rungs. Both selected rungs use the Fisher settings of Table 21.
The last two higher rungs pass for all three targets in both probes.
These are selected-column estimates; noise in unrefined columns and
smooth derivative shifts remain unmeasured.

### What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
$`w_0`$ and $`w_a`$ after the nuisance parameters are allowed to vary.
This CAMB test uses the ordinary accuracy and physical prescription of each
benchmark to build one full local Fisher matrix $`F`$. The figure of merit
is $`1/\sqrt{\det S_{w_0 w_a}}`$, where $`S = F^{-1}`$ and $`S_{w_0 w_a}`$ is
its $`2\times2`$ block for $`w_0`$ and $`w_a`$, with nuisance parameters
marginalized in the Gaussian approximation. The other two targets of
Table 22 use the block of their own pair. The sampled pair $`w_0,w_0+w_a`$ has the same ellipse
area. Gaussian prior curvature enters the Fisher matrix, and prior bounds
limit the stencil positions.

**Mechanism.** The test disables non-Limber early exit throughout the
baseline and every refinement. It computes the full derivative matrix at
the default accuracy. The fourth difference of the five predictions
used for each derivative estimates the numerical noise $`\sigma`$ of one
prediction, as the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
writes out. By default, the step is 2.5%
of a nonzero fiducial magnitude or one tenth of the proposal width at
zero. The [saved reference](../fisher_reference/reference.json) records
absolute photo-z steps of 0.0036, 0.0030, 0.0022 and 0.0034 for source
bins 1–4. All steps fit inside the priors.

### Why one full Fisher calculation is enough <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and artificially tighten a forecast. Let $`D`$ contain the derivatives of the
predicted data vector with respect to all cosmological and nuisance
parameters. With data covariance $`C`$ and Gaussian-prior precision $`P`$,
the default calculation gives $`F_0=D^{\mathsf T}C^{-1}D+P`$,
$`S=F_0^{-1}`$ and $`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$
labels the two parameters of the target pair (for the CPL target,
$`w_0`$ and $`w_a`$); taking its 2×2 block from the **full inverse**
$`S`$ includes the marginalization over the other parameters.

The noise model assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathsf T}C^{-1}e_j\rangle`$ to derivative $`j`$. Here
$`j`$ runs over all sampled parameters, $`e_j`$ is the numerical error of
the derivative with respect to parameter $`j`$, and $`\langle\cdot\rangle`$
is the average over noise realizations. To first order the FoM then changes by
$`\delta\ln\mathrm{FoM}\simeq\frac12\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$ and
$`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that variance
shared with the target pair. The factor $`\frac12`$ comes from the
square root in the FoM. Noise therefore matters most in the
derivatives with large weights $`R_j^2\sigma_j^2`$; the test refines only
those selected derivatives at each higher setting.

The estimate treats the derivative errors as centered and uncorrelated.

```math
F_q \simeq F_0 + \mathrm{diag}(a_q), \qquad S_q = F_q^{-1}.
```

Here $`F_0`$ is the full default Fisher matrix, and each entry in
$`a_q`$ is a fourth-difference estimate of the noise for one selected
derivative at setting $`q`$, weighted by the inverse data covariance;
$`\mathrm{diag}(a_q)`$ holds them on the diagonal and zero for the other
columns. The FoM uses the target-pair block of $`S_q`$. All refinements reevaluate the
same selected derivatives. Their noise estimates use the same selection
at the default and higher settings. The reported estimate evaluates these
small matrices directly, not the first-order formula above: the FoM ratio
of setting $`q`$ to the default is
$`\mathrm{FoM}[F_0+\mathrm{diag}(a_q)]/\mathrm{FoM}[F_0+\mathrm{diag}(a_0)]`$.

Only the default setting needs every derivative; the higher settings
reuse $`F_0`$ and measure the selected $`a_j`$. Both sides of the ratio
use the same selected derivatives, so $`F_0`$ itself need not be
noise-free. This estimates convergence under the diagonal-noise model;
it does not establish the absolute FoM accuracy. Noise in the other
derivatives and smooth shifts of any derivative remain unmeasured.

### Quick screen <a name="fom_quick_screen"></a>

Without `--ladder`, the check runs the four settings below and passes
when the estimated FoM change between the last two
(Highest → Highest+1) is below 1%. It keeps the non-Limber radial boost
at its example value, so it cannot find the Fisher setting for probes
with galaxy clustering; it is a quick check only. The Fisher setting
comes from the `--ladder` runs above.

All Fisher derivatives run with both non-Limber early-exit tolerances
set to zero when the interface supports them. This keeps a small
parameter shift from changing where a projection stops. Ordinary
emulator and CAMB comparison vectors use the benchmark tolerances.
The screen reports the three targets of Table 22 and passes only when
every target passes. Table 23 lists its four settings.

**Table 23.** The four settings of the quick screen.

| Control | Default | Higher | Highest | Highest+1 |
| --- | ---: | ---: | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 | 3 | 4 |
| CosmoLike `integration_accuracy` | 0 | 1 | 2 | 3 |
| CAMB `AccuracyBoost` | 1.05 | 2 | 3 | 4 |
| CAMB `k_per_logint` | 10 | 50 | 75 | 100 |

The HMCode2020 screens for shear and 6×2pt pass all three FoM targets.
Table 24 gives their estimated changes from Highest to Highest+1.

**Table 24.** Estimated FoM change from Highest to Highest+1 in the quick screen.

| FoM target | Shear change [%] | 6×2pt change [%] |
| --- | ---: | ---: |
| $`(w_0,w_a)`$ | −0.0237 | −0.00187 |
| $`(10^9 A_s,\Omega_m)`$, $`w_0,w_a`$ free | −0.0228 | −0.00170 |
| $`(10^9 A_s,\Omega_m)`$, ΛCDM | +0.00127 | −0.000444 |

[Shear screen record](../fisher_reference/fom_accuracy.tsv) and
[6×2pt screen record](../fisher_reference/6x2pt/fom_accuracy.tsv)
give the settings, selected derivative columns and each target's
verdict. These are selected-column estimates; the separate joint
ladders above measure the remaining accuracy choice.

Choose `--probe shear` (default) or `--probe 6x2pt`.

### Running the FoM checks <a name="fom_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread per rank. The
FoM checks measure no times.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Run the check with two MPI ranks.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/desy1xplanck/tests/check_fom_convergence.py --mpi

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/desy1xplanck/tests/check_fom_convergence.py --mpi

The run directory contains `fisher/fom_accuracy.tsv`, the effective
settings, and the measured and omitted columns.

**Step :three:**: Run the ladders behind Table 22, one per probe, with
fresh `--output` folders. Each run writes its rung table to
`fisher/fom_accuracy.tsv`. The commands show cosmic shear; for 6×2pt,
write `--probe 6x2pt --ladder radial_then_joint` and end the output
folder with `6x2pt` instead of `shear`.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/desy1xplanck/tests/check_fom_convergence.py --mpi \
        --probe shear --ladder joint \
        --output projects/desy1xplanck/chains/fom_ladder/shear

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/desy1xplanck/tests/check_fom_convergence.py --mpi \
        --probe shear --ladder joint \
        --output projects/desy1xplanck/chains/fom_ladder/shear

## Appendix <a name="appendix"></a>

## :interrobang: FAQ: What do the terms of this guide mean? <a name="terms"></a>

- **Tomographic bins**: the galaxies split into redshift bins, four
  source bins (whose shapes are measured) and six lens bins (whose
  positions are counted).
- **Probes**: the blocks of the data vector. $`\xi_\pm(\theta)`$ (cosmic
  shear) correlate the shapes of source galaxies in two source bins;
  $`\gamma_t(\theta)`$ (galaxy–shear, or galaxy–galaxy lensing) is the
  tangential shear of source galaxies around lens galaxies; $`w(\theta)`$
  (galaxy clustering) correlates the positions of lens galaxies. The
  Planck PR4 map of CMB lensing adds its cross-correlations with the
  lens galaxy density (galaxy × CMB lensing, gk) and with the source
  shear (shear × CMB lensing, ks), and its auto-spectrum bandpowers
  (CMB-lensing auto, kk).
- **Cosmic shear, 2×2pt, 3×2pt, 6×2pt**: the likelihoods. Cosmic shear
  uses $`\xi_\pm`$; 2×2pt uses $`\gamma_t`$ and $`w(\theta)`$; 3×2pt uses all
  three; 6×2pt adds the three CMB-lensing blocks.
- **IA, NLA, TATT**: intrinsic alignments (IA) are the alignments of
  galaxy shapes by the tidal field, which add to the lensing signal. NLA
  (nonlinear alignment) models them with an amplitude (`DES_A1_1`) and a
  redshift power-law index (`DES_A1_2`). TATT (tidal alignment and tidal
  torquing) adds a tidal-torquing amplitude (`DES_A2_1`), its index
  (`DES_A2_2`) and a density weighting (`DES_BTA_1`).
- **Limber, non-Limber, FKEM**: the Limber approximation projects the
  three-dimensional power spectrum with one wavenumber per distance; a
  non-Limber projection keeps the integral over wavenumber, with
  spherical Bessel functions. FKEM is the non-Limber method of Fang,
  Krause, Eifler and MacCrann ([arXiv:1911.11947](https://arxiv.org/abs/1911.11947)).
  The low-rank SVD engine is a second non-Limber method for galaxy
  clustering. The section [The non-Limber checks](#nonlimber_checks)
  compares them.
- **Early exit**: below `lmax_nonlimber`, the non-Limber calculation of a
  lens bin or a lens–source pair stops once it agrees with Limber within
  a tolerance (`nonlimber_tolerance_gg`, `nonlimber_tolerance_gs`); the
  section [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
  explains it.
- **HMCode2020, EE2**: HMCode2020 is CAMB's model of the nonlinear matter
  power spectrum (`halofit_version: mead2020`); EE2, EuclidEmulator2, is
  an emulator of the gravity-only nonlinear matter power spectrum.
- **FAST-PT, CFASTPT**: the perturbation-theory calculation of the TATT
  and one-loop galaxy-bias terms; FAST-PT is the Python implementation
  and CFASTPT the C one (`IA_code: 0`).
- **Focused and broad points**: focused points are joint draws of the
  cosmological and nuisance parameters near the Fisher center; broad
  points are draws across the prior (the section
  [What the numerical selections measure](#numerical_selections)).
- **MCMC and postprocessing settings**: the MCMC settings are the
  numerical settings a chain (Markov chain Monte Carlo) runs with. The
  postprocessing settings are stricter settings applied after the
  chain, when its samples are evaluated again and reweighted (importance
  sampling).
- **w0waCDM, CPL**: ΛCDM with a dark-energy equation of state that
  changes with the scale factor $`a`$, $`w(a) = w_0 + w_a(1 - a)`$, the
  Chevallier–Polarski–Linder (CPL) form. ΛCDM is $`w_0 = -1`$, $`w_a = 0`$.
  The w0wa examples sample $`w_0`$ and $`w_0 + w_a`$.
- **FoM**: the figure of merit of a Fisher forecast, the inverse area of
  the forecast ellipse of a parameter pair (the section
  [What the FoM measures](#fom_definition)).

## :interrobang: FAQ: How do I run the tests on a cluster? <a name="hpc_mpi_accuracy"></a>

[run_uofa.sbatch](run_uofa.sbatch) is an example SLURM script for the
University of Arizona (UofA) cluster. One 96-core node supplies 90 cores.
The job requests 24 hours and all allocatable memory on the exclusive
node (`--mem=0`). It uses 18 ranks × 5 threads for most steps and
6 ranks × 15 threads for the memory-intensive comparisons described in
[How the run works](#how-the-run-works).
Its `#SBATCH` lines pin the maintainers' partition, qos and
account; pass other values as `sbatch` options when the cluster
needs them.

<a name="memory_estimate"></a>**Before you submit: check the memory.** The finest settings of the
tests allocate large tables in every MPI rank (the warning in
[Broad-prior stress points](#native_integration_broad)).
`estimate_memory.py` (in CosmoLike's `shared_test_units/`) reads the project's test settings, without building a model or starting
MPI, and prints the largest table estimate per rank and the total for
each rank count you give, against the memory of the machine.

**Step :one:**: Print the memory estimate of each rank count.

```bash
python external_modules/code/cosmolike_core/shared_test_units/estimate_memory.py projects/desy1xplanck --ranks 1 4 10 18 --memory-gib 450
```

`--memory-gib 450` is the memory of one node of the UofA example. Inside
a Slurm job the script reads the job's memory itself; on a laptop, omit
the option and it reads the memory available at start. A rank count
marked `OVER BUDGET` does not fit: use fewer MPI ranks, more OpenMP
threads per rank and a longer time limit. The estimate covers the
largest projection tables only, so leave room for CAMB, Python and the
other stages. On a laptop, even one rank may not fit the finest
settings: run those steps on a cluster.

**With a batch job:**

**Step :one:**: Check the scripts and saved inputs. From the main
`Cocoa/` directory with Cocoa activated (`source start_cocoa.sh`):

```bash
source projects/desy1xplanck/tests/data_vector/check_end_to_end.sh
```

**Step :two:**: Submit one job. Run one of these alternatives.

With the saved Fisher inputs:

```bash
sbatch projects/desy1xplanck/tests/data_vector/run_uofa.sbatch
```

With the Fisher summaries recomputed and the FoM screens
(`--with-fisher`):

```bash
sbatch projects/desy1xplanck/tests/data_vector/run_uofa.sbatch --with-fisher
```

**On an interactive node:**

**Step :one:**: Allocate one node with the same layout.

```bash
salloc --nodes=1 --ntasks=18 --ntasks-per-node=18 --ntasks-per-socket=9 \
  --cpus-per-task=5 --exclusive --mem=0 --time=24:00:00
```

**Step :two:**: Set 18 MPI ranks, five OpenMP threads per rank and one
BLAS thread.

```bash
export COCOA_RANKS=18 OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

**Step :three:**: Start the run from `Cocoa/`.

```bash
source projects/desy1xplanck/tests/data_vector/run_end_to_end.sh --with-fisher
```

**What you get.** Results go to
`chains/data_vector_tests/<job id>/`; the section
[How the run works](#how-the-run-works) explains the run folder,
`summary.txt` and resuming.

### Moving a run to a laptop

The run folder holds every record and figure, so a laptop can read the
results without the cluster.

**Step :one:**: On the cluster, from the activated `Cocoa/` folder,
pack the run folder (replace `JOB_ID` with the ID that `sbatch` prints).

```bash
tar -C projects/desy1xplanck/chains/data_vector_tests -cJf desy1xplanck_run_JOB_ID.tar.xz JOB_ID
```

**Step :two:**: Print the checksum of the archive.

```bash
sha256sum desy1xplanck_run_JOB_ID.tar.xz
```

**Step :three:**: On the laptop, from the activated `Cocoa/` folder, copy
the archive (`HOST` is the cluster login and `PATH_TO_COCOA` its
`Cocoa/` folder).

```bash
rsync -avP HOST:PATH_TO_COCOA/desy1xplanck_run_JOB_ID.tar.xz .
```

**Step :four:**: Check that the checksum matches the one printed in
Step :two:.

```bash
shasum -a 256 desy1xplanck_run_JOB_ID.tar.xz
```

**Step :five:**: Unpack it.

```bash
mkdir -p projects/desy1xplanck/chains/data_vector_tests
```

```bash
tar -C projects/desy1xplanck/chains/data_vector_tests -xJf desy1xplanck_run_JOB_ID.tar.xz
```

The run is then at `chains/data_vector_tests/JOB_ID/`.
Git does not track `chains/`.


## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

The snapshot-protection mechanism is described in
the shared checks (the CosmoLike core README, section "Frozen references and the race check").
This project's `frozen/` holds:

**Table 25.** What this project's `frozen/` holds.

| `frozen/` entry | holds |
|---|---|
| `frozen_config_example{1,2,2_2x2pt}.py` | the fully resolved Cobaya configuration as a yaml string, plus the exact evaluation point |
| `data/` | the tests' own copy of the data vectors, covariance, n(z), and masks, plus the generated synthetic and TATT vectors (below) and the seven baryonic-feedback drift vectors |
| `reference_chi2.json` | the six reference χ² values (three configurations, each with NLA and TATT) |
| `nmodels_example2.npz` | the stored points and high-accuracy vectors of the [N-random-models check](#nmodels_check), written by `--nmodels` |
| `EXAMPLE_EVALUATE{1,2}.yaml` | the exact Evaluate inputs used to build the frozen regression state |

This project's measured data vector is real data, and the example
cosmology is not its best fit, so its $`\chi^2`$ is above the
minimum. Every variant therefore evaluates against a data vector
generated at the fiducial point when the snapshot was created
(why a $`\chi^2`$ away from its minimum cannot be compared: the CosmoLike core README, section "Frozen references and the race check"):
`frozen/data/synthetic_desy1xplanck.dataset` (default NLA model) for
the NLA tests and `frozen/data/tatt_desy1xplanck.dataset` (TATT
model) for the TATT tests. Both come from the 6x2pt model, whose
full-length vector serves every probe.

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

A deliberate change to the data vectors, n(z), covariance, examples,
or likelihood defaults requires a re-freeze.

The steps below assume the Conda cocoa environment is active
(`conda activate cocoa`), the shell is bash, and the current folder is
the cocoa main folder `cocoa/Cocoa`.

**Step :one:**: activate the private Python environment by sourcing
the script `start_cocoa.sh`

    source start_cocoa.sh

**Step :two:**: rebuild the snapshot

    python ./projects/desy1xplanck/tests/generate_frozen_reference.py --overwrite

It deletes `frozen/`, rebuilds it from the current project, prints the
six new reference $`\chi^2`$ values, and rewrites the manifest. The
deletion removes the baryonic-feedback drift vectors too, so the drift
tests have no inputs until the next step. It keeps the stored vectors of the
[N-random-models check](#nmodels_check) (`frozen/nmodels_example2.npz`);
regenerate those with `--nmodels` when that check asks for it.

**Step :three:**: add the baryonic-feedback drift vectors back

    python ./projects/desy1xplanck/tests/generate_frozen_reference.py --baryons

It stores one default-settings vector per feedback method and re-pins
the manifest. Review the printed $`\chi^2`$ values against the old
references before committing: they define what every later test run
compares against.

## :interrobang: FAQ: Why does the non-Limber galaxy clustering use separable growth? <a name="gg_growth_fix"></a>

Below `lmax_nonlimber` (150 in this project), CosmoLike computes the
non-Limber galaxy-clustering spectrum as

```math
C_\ell = C_\ell^{\mathrm{FFTLog}}(P_{\mathrm{lin}})
  + C_\ell^{\mathrm{Limber}}(P_\delta)
  - C_\ell^{\mathrm{Limber}}(P_{\mathrm{lin}}).
```

an exact FFTLog projection of the linear power spectrum plus, in the
Limber approximation, what linear theory misses. Where the Limber
approximation holds (high $`\ell`$) the first and third terms must
converge to the same number and cancel, leaving the Limber
$`C_\ell^{gg}`$. The FFTLog term needs separable growth: for each lens
bin it projects $`\left(D(a)/D(a_{\mathrm{piv}})\right)^2 P_{\mathrm{lin}}(k, a_{\mathrm{piv}})`$,
with $`a_{\mathrm{piv}} = 1/(1+\bar z)`$ at the bin's mean redshift, and the
subtracted Limber term uses the same separable spectrum. CAMB's
$`P_{\mathrm{lin}}(k, z)`$ has scale-dependent growth (massive neutrinos);
subtracting it instead would leave a residual that never cancels and
would offset every $`C_\ell^{gg}`$ below the switch to Limber. The
snapshot's reference vectors are computed with the matched terms.
