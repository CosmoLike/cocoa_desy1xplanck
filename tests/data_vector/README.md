# Data-vector and likelihood tests

[View all saved plots](FIGURES.md).

The tests check three things:

- the DES Y3 × Planck PR4 likelihood reads its inputs correctly;
- a change of a parameter or a setting updates the prediction;
- the numerical settings are accurate enough for the 6×2pt data vector.

The same test code runs in several CosmoLike projects. The shared test
units README of Cosmolike Core, section "Running a project's data-vector
tests", sorts the tests into four categories (numerical accuracy,
emulators, general checks and sensitivity to physics choices) and names
the pages that explain the shared checks once; its section "Reading a
prediction comparison" defines the prediction distance $`\Delta\chi^2`$
and its limit, 0.2. This guide records what DES Y3 × Planck PR4 runs
and what it measured, and the commands that differ.

The tests compare against a saved snapshot of the project, the folder
`tests/frozen/`; in this guide, "frozen" means "stored in that
snapshot".

The broad-prior accuracy diagnostics and the E5 hybrid-emulator
comparison are advisory: they report distances without requiring every
point to pass. The focused native check and the all-settings check
(every CAMB and CosmoLike setting at its MCMC value against every
setting refined) require every one of their 25 points to stay below the
stated limit.
E1–E4 pin frozen emulator scores and repeatability. The other checks
assert their stated conditions.

The appendix section [FAQ: What do the survey terms mean?](#terms)
defines the DES Y3 × Planck PR4 bins, probes and likelihoods.

# Table of contents

1. [Running the tests](#run_tests)
    1. [End-to-end run](#end_to_end)
    2. [Numerical selections](#numerical_selections)
    3. [How the run works](#how-the-run-works)
2. [The tests](#the_tests)
    1. [CAMB settings of the checks](#camb_baseline)
    2. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
        1. [Accuracy of the FAST-PT grids](#fastpt_minimum)
    3. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
    4. [The EE2 modification tests](#ee2_tests)
    5. [Frozen emulator checks](#advisory_checks)
    6. [Scale-cut diagnostics](#scale_cut_diagnostics)
        1. [Clustering windows](#clustering_windows)
    7. [Native integration accuracy](#native_integration_accuracy)
        1. [Cosmologies and nuisance parameters](#native_integration_points)
        2. [Broad-prior stress points](#native_integration_broad)
        3. [Running the native integration check](#native_integration_running)
    8. [Accuracy checks](#accuracy_checks)
        1. [All MCMC settings at focused points](#focused_full_accuracy)
        2. [All-settings cost diagnostic](#accuracy_cost)
    9. [The N-random-models check](#nmodels_check)
        1. [Running the N-random-models check](#nmodels_running)
        2. [How the points are drawn](#nmodels_draw)
        3. [The N-random-models figure](#nmodels_figure)
        4. [Measured N-random-models results](#nmodels_results)
    10. [Baryonic feedback checks](#baryon_checks)
    11. [The photo-z convention checks](#photoz_conventions)
        1. [Redshift-table state](#nz_cache_roundtrip)
    12. [The non-Limber checks](#nonlimber_checks)
    13. [The sector-ladder cache check](#cache_ladder)
    14. [Setting sequences](#setting_sequences)
    15. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
3. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
    1. [Analysis and emulator bounds](#emulator_training_range)
    2. [Saved comparison figures](#emulator_figures)
    3. [Benchmarks and the physics guard](#emulator_benchmarks)
    4. [Running the comparison](#emulator_running)
    5. [Regenerating the saved reference](#fisher_reference_regeneration)
4. [FoM convergence](#fom-convergence)
    1. [FoM changes along the ladder](#fom_ladder_results)
    2. [What the FoM measures](#fom_definition)
    3. [Quick screen](#fom_quick_screen)
    4. [Running the FoM checks](#fom_running)

### Common questions

5. [Appendices about the terms and the run](#appendix_run)
    1. [FAQ: What do the survey terms mean?](#terms)
    2. [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)
6. [Appendices about the stored inputs](#appendix_inputs)
    1. [FAQ: What does this project's snapshot hold?](#frozen_copy)
7. [Appendices about the non-Limber calculation](#appendix_nonlimber)
    1. [FAQ: Why does the non-Limber galaxy clustering use separable growth?](#gg_growth_fix)

## Running the tests <a name="run_tests"></a>

Every output of the tests goes below `chains/`, the untracked folder
`projects/desy1xplanck/chains/`; this guide writes output paths from
`chains/` on.

To run every pytest check of this folder, run the commands of the
shared test units README of Cosmolike Core, section "Running only the
pytest checks", with `COCOA_PROJECT=desy1xplanck`. Some checks run in a
child process: the parent test checks the exit status and the
assertions, so an error message from the C library alone proves
nothing.

**Threads.** Most scripts of this project read
`COCOA_TEST_OMP_THREADS` (default 4), which the shared section "Running
a project's data-vector tests" explains. A section of this guide that
needs another count sets both variables in its first step; the commands
of a section without its own thread step use the four threads of the
shared steps.

### Run the end-to-end tests <a name="end_to_end"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the end-to-end tests", with
`COCOA_PROJECT=desy1xplanck`. The driver sets `COCOA_TEST_OMP_THREADS`
of each step from `OMP_NUM_THREADS`. The
[covariance tests](../covariance/README.md) have a separate runner.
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

**Which intrinsic alignments does the 6×2pt TATT test cover?** The optical
shear and galaxy–shear spectra include the TATT terms. The CMB lensing
cross-correlation with shear uses the linear alignment amplitude $`A_1`$
only. Varying $`A_2`$ or $`b_{\rm TA}`$ alone therefore leaves this
cross-correlation unchanged. The test checks that convention and cannot
establish the size of the omitted contributions.

**Which points set the accuracy?** Each probe is scored at 25 focused
points, which set the MCMC setting ($`\Delta\chi^2 < 0.2`$ at every one),
and at 25 broad points, which guide the postprocessing setting; the
2×2pt diagnostic uses the 3×2pt controls with its own masked data
vector. The [numerical runner](run_numerical_accuracy.sh) evaluates every
candidate at the same points. The shared test units README of Cosmolike
Core, sections "Test points and the selection rule" and "Reading a
prediction comparison", explains how the points are drawn and how a scan
selects.

**Table 1.** What each comparison of the numerical selections changes, and the record that holds its result.

| Question | What changes | Where to read the result |
| --- | --- | --- |
| Which observable is sensitive to integration? | One local multiplier changes at a time. Other blocks must keep their original predictions in the block check. | `blocks.json` and `grid_selection.json` |
| Is Limber accurate enough? | Compare Limber with a low-multipole non-Limber calculation for galaxy clustering and galaxy–shear where present. Only galaxy clustering uses the SVD comparison. | `projection_checks.json` |
| Is the target accurate enough? | Compare the reference prediction with a second, more finely sampled prediction at the same physical point. This measures how much the target itself moved. | `distances.json`, `reference_to_finer` |
| Is the MCMC setting accurate enough? | Compare each candidate with the more finely sampled prediction. Report focused and broad errors separately. | `results.json` and `accuracy.png` |
| What does the improvement cost? | Pair the baseline and candidate on the same MPI rank for each timing point. Measure CosmoLike and CAMB separately. | `table1_paired.md` in the run's `tests/data_vector/survey_accuracy/` folder |
| Which postprocessing setting fixes the broad points? | Refine the native controls with the CAMB options fixed, recording the wavenumber range CosmoLike requests from CAMB; then refine both sets of controls against the same more finely sampled prediction. | `native_postprocessing.json` and `combined_postprocessing.json` |

The [N-random-models check](run_nmodels.sh) uses 25 focused and 50 broad
points. The [quadratic-bias comparison](run_bias_study.sh) checks the
clustering approximation separately. Use `--with-fisher` for the full free-bias calculation when its local Fisher inputs are absent.

### How the run works <a name="how-the-run-works"></a>

The shared test units README of Cosmolike Core, FAQ "What does the
end-to-end run do?", describes the stages of the run, and its FAQ "How
do I resume a run or repeat a step?" the resume.

Most steps use 18 MPI ranks with five OpenMP threads each. The finest
non-Limber tables occupy memory in every MPI process. The survey thread
checks, block checks, paired timings, accuracy scores, 75-model evaluation,
native postprocessing and cost comparisons use ten ranks with nine threads
each. Five ranks use 45 cores on each socket. The runner checks both
layouts at every start.

When resuming before the ordinary choices have been applied, a change of
survey thread count repeats the ordinary checks, timings and scores together.
It keeps the Fisher calculations, saved points and projection scans.
After the choices have been applied, keep the same survey thread count
or start a new run.

The numerical records of a run sit under its
`tests/data_vector/survey_accuracy/<probe>/`; the paired timing files
belong to the run and are never read from another run. The run changes
no yaml of the repository: its `recommended_settings.tsv` lists the
selected settings, and users copy them into their own yamls, or ask an
AI assistant to do the transfer.

## The tests <a name="the_tests"></a>

The standard configurations get four tests each: the frozen-reference
drift check and the race-condition check, in NLA and in TATT
(mechanism and pass limits: the CosmoLike core README, section "Frozen references and the race check").
The TATT variants set the values of Table 2.

**Table 2.** The settings of the TATT variants.

| Setting | Value |
| --- | ---: |
| `IA_model` | 1 |
| `DES_A2_1` | 0.05 |
| `DES_BTA_1` | 0.05 |
| `DES_A2_2` | -1.51541 |

The test modules group related calculations. Table 3 lists this
project's configurations and test numbers.

**Table 3.** The pytest numbers of the regression, FAST-PT and EE2 tests, per configuration.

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

The shared test units README of Cosmolike Core, FAQ "What does each
file of a data-vector folder do?", lists the standard files of a
data-vector folder. This folder keeps them except:

- the w0wa scripts (`test_w0wa_accuracy.py`, `score_w0wa_*.py`,
  `plot_lcdm_w0wa_*.py`, `plot_cosmolike_postprocessing.py`);
- the grid checks (`accuracy_grid_scan.py`,
  `plot_accuracy_grid_scans.py`, `test_grid_refinements.py`);
- `nonlimber_boost_scan.py`, `nonlimber_limber_scan.py` and
  `cost_diagnostic_table.py`.

Table 4 lists the files that run differently or that this folder adds.

**Table 4.** The files of `tests/data_vector/` that differ from the
shared list or that it does not hold.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Compare the frozen cosmic-shear, 2×2pt and 6×2pt fit $`\chi^2`$ values; repeat the fiducial after other points. |
| [test_accuracy.py](test_accuracy.py) | Compare predictions with every setting at its MCMC value and with every setting refined, at 25 focused points. |
| [test_accuracy.py](test_accuracy.py) | Verify the joint dark-energy MCMC examples use the tested priors and numerical controls. |
| [test_accuracy.py](test_accuracy.py) | Measure six optical and CMB-lensing integration multipliers at focused and broad-prior points. |
| [test_accuracy_controls.py](test_accuracy_controls.py) | Accept valid native integration levels and reject invalid ones before computing cosmology. |
| [test_matter_power.py](test_matter_power.py) | Also compare the C and Python FAST-PT data-vector predictions over the alignment sweep. |
| [test_fastpt.py](test_fastpt.py) | Compare the unprojected C and Python FAST-PT kernels using identical linear-power inputs. |
| [test_nonlimber.py](test_nonlimber.py) | Also compare FKEM with the low-rank SVD clustering projection. |
| [test_run_layout.py](test_run_layout.py) | Check the MPI layout and resume of the run script with local command stand-ins, without evaluating a cosmology. |
| [save_fastpt_grid_comparison.py](save_fastpt_grid_comparison.py) | Save the six FAST-PT sweeps from the default and raised-accuracy pytest logs. |
| [plot_clustering_windows.py](plot_clustering_windows.py) | Measure and plot the clustering modes above a wavenumber cut, or redraw saved arrays. |
| [measure_integration_probe_knobs.py](measure_integration_probe_knobs.py) | Measure each 6×2pt integration multiplier at the frozen point (Table 10). |
| [prepare_accuracy_cost_inputs.py](prepare_accuracy_cost_inputs.py) | Save the broad point and timing points of the all-settings cost diagnostic. |
| [remeasure_cost_timing.py](remeasure_cost_timing.py) | Time six 6×2pt settings of the cost diagnostic again. |
| [plot_nmodels75.py](plot_nmodels75.py) | Redraw the N-random-models figures from the saved banks. |
| [measure_broad_postprocess.py](measure_broad_postprocess.py) | Score global integration level 10 on the saved 50-point broad bank. |
| [survey_fisher_planck.py](survey_fisher_planck.py) | Compute a run-local ΛCDM Fisher reference for one probe. |
| [accuracy_run.py](accuracy_run.py) | Bind the survey inputs of the shared MPI accuracy tests to this project. |
| [run_nmodels.sh](run_nmodels.sh) | Run the N-random-models check on the 6×2pt example; stage 4 sources it. |
| [run_bias_study.sh](run_bias_study.sh) | Run the quadratic-bias study; stage 2 sources it. |
| [run_fisher_summaries.sh](run_fisher_summaries.sh) | Compute the run's ΛCDM Fisher references; stage 1 sources it with `--with-fisher`. |

**Running the frozen regression and likelihood checks.** Run the
commands of the shared test units README of Cosmolike Core, section
"Frozen regression and likelihood checks", with
`COCOA_PROJECT=desy1xplanck`. They run the twelve regression tests of
Table 3 and the likelihood check. In this project the likelihood check
reads the 6×2pt dataset. For the nine CMB-lensing auto bandpowers, it
scales the inverse covariance by the dataset's Hartlap factor
$`(480-9-2)/(480-1)=469/479`$, correcting for covariance estimation from
480 simulations.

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

**Table 5.** The CAMB settings of the examples (the MCMC settings).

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

The shared test units README of Cosmolike Core, section "The CFASTPT vs
FASTPT comparison", describes the sweep and the saved comparison of the
FAST-PT grids. Test 15 runs the sweep on cosmic shear, test 16 on the 6×2pt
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

Each entry of Table 6 is the largest prediction distance from CFASTPT
over the 30 TATT points of the saved comparison, with the frozen mask.

**Table 6.** Largest distance from CFASTPT over the 30 TATT points, at the MCMC and at the raised CAMB and CosmoLike settings, with the default and the refined FAST-PT grids.

| Probe | MCMC settings, default grid max Δχ² | MCMC settings, refined grid max Δχ² | Raised settings, default grid max Δχ² | Raised settings, refined grid max Δχ² |
| --- | ---: | ---: | ---: | ---: |
| Cosmic shear | 2.46×10⁻⁴ | 1.77×10⁻⁴ | 1.18×10⁻⁴ | 6.9×10⁻⁵ |
| 6×2pt | 2.51×10⁻⁴ | 1.81×10⁻⁴ | 1.21×10⁻⁴ | 7.1×10⁻⁵ |
| 2×2pt | 8×10⁻⁶ | 6×10⁻⁶ | 4×10⁻⁶ | 2×10⁻⁶ |

[Saved 30-point distances under both CAMB and CosmoLike settings](figures/fastpt_grid_comparison.json)

![CFASTPT versus default and refined FAST-PT grids at 30 TATT points under MCMC and raised settings](figures/fastpt_grid_comparison.png)

**Figure 1.** CFASTPT against the default and the refined Python
FAST-PT grids: the prediction distance at each of the 30 TATT points, at
the MCMC and at the raised settings.

Values printed as zero are shown at
$`5\times10^{-7}`$ in Figure 1. CFASTPT (`IA_code: 0`) supplies the
comparison vector at each point.

> [!Warning]
> The 6x2pt sweep cannot run under `--mask=ones`. With every point
> unmasked, the measured 6x2pt covariance is not positive definite: the
> full 1,809-point matrix has 67 non-positive eigenvalues, while under
> the frozen 738-point mask it is positive definite. CosmoLike then
> stops the model build (`IP::set_inv_cov`). Test 16 therefore fails
> under this mask; tests 15 and 17 run.

> [!NOTE]
> Steps :one: to :three: save the run's own record, so they take the
> place of Steps :two: and :three: of the shared section. Run both sweeps from the activated `Cocoa/` directory.

**Step :one:**: Compare the implementations at the MCMC CAMB and
CosmoLike settings, saving the printed point distances.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_matter_power.py -k TestCfastptVsFastptSweep > projects/desy1xplanck/chains/fastpt_default.log
```

**Step :two:**: Repeat with the raised CAMB and CosmoLike settings.

```bash
python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_matter_power.py -k TestCfastptVsFastptSweep --high=1 > projects/desy1xplanck/chains/fastpt_raised.log
```

**Step :three:**: Save the checked six-sweep record.

```bash
python projects/desy1xplanck/tests/data_vector/save_fastpt_grid_comparison.py \
  projects/desy1xplanck/chains/fastpt_default.log projects/desy1xplanck/chains/fastpt_raised.log \
  projects/desy1xplanck/chains/plot_fastpt_sweep/fastpt_grid_comparison.json
```

**Step :four:**: Redraw Figure 1 from that record.

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_accuracy_and_points.py \
  projects/desy1xplanck/chains/plot_fastpt_sweep/fastpt_grid_comparison.json \
  projects/desy1xplanck/chains/plot_fastpt_sweep/fastpt_grid_comparison.png
```


### HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

The shared test units README of Cosmolike Core, section "HMCode2020 and
EuclidEmulator2", describes tests NL1 and NL2. Here NL2 is the 6×2pt
data vector (`desy1xplanck.combo_6x2pt`), at ten shared cosmologies;
`non_linear_emul: 2` selects HMCode2020, the setting of the frozen
configurations, and `non_linear_emul: 1` selects EuclidEmulator2.

With the frozen scale cuts, the largest distances over ten cosmologies
are 6.77 (shear) and 29.41 (6×2pt) for gravity-only HMCode2020, and
29.29 and 48.85 with feedback. The saved tables give every score.

![DES Y3 × Planck PR4 shear and 6×2pt distances between HMCode2020 and EE2](figures/hmcode2020_vs_ee2/hmcode2020_vs_ee2.png)

**Figure 2.** Distance of gravity-only HMCode2020 and of HMCode2020 with
feedback from EE2, for shear and 6×2pt, at the ten shared cosmologies.

[Shear scores](figures/hmcode2020_vs_ee2/nonlinear_example1.txt) ·
[6×2pt scores](figures/hmcode2020_vs_ee2/nonlinear_example2.txt)

**Running the comparison.** Run the commands of the shared test units
README of Cosmolike Core, section "HMCode2020 and EuclidEmulator2", with
`COCOA_PROJECT=desy1xplanck`; its Step :three: redraws Figure 2. The
all-rows option `--mask=ones` works for shear alone: the fully unmasked
6×2pt covariance is not positive definite (the warning of the CFASTPT
section).

### The EE2 modification tests <a name="ee2_tests"></a>

Cocoa runs a modified EuclidEmulator2 build. The shared test units
README of Cosmolike Core, section "The EE2 modification tests", says
what the build changes and when the tests pass; run its commands with
`COCOA_PROJECT=desy1xplanck`. Its Step :two: runs test 18, the
repeatability check, and its Step :four: redraws Figure 3.

On the likelihood's grid of 111 redshifts by 1,500 wavenumbers, the
boost differs only slightly from the unmodified boost; the
[record](figures/ee2_modifications/ee2_timing.json) holds the largest
difference, and Figure 3 the shear prediction distance at every
cosmology.

![Ten DES Y3 × Planck PR4 shear comparisons with the original EE2](figures/ee2_modifications/ee2_modifications.png)

**Figure 3.** The shear prediction distance of the Cocoa EE2 build from
the original EE2 at ten cosmologies.

[Matched timing table](figures/ee2_modifications/ee2_speed.tsv) ·
[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

### Frozen emulator checks (`test_emul2.py`, E1–E4) <a name="advisory_checks"></a>

At the frozen NLA fiducials, E1 (cosmic shear) and E3 (6×2pt) compare
the EMUL2 fit χ² with its own frozen score. E2 and E4 evaluate the
same point alone and again after nine other evaluations, with the
configured OpenMP threads. The frozen-score drift must be below 0.2;
the two repeatability scores must agree within $`10^{-4}`$.

Run the commands of the shared test units README of Cosmolike Core,
section "Frozen emulator checks", with `COCOA_PROJECT=desy1xplanck`; the
same section says how to read a failed check. E5 below compares EMUL2
and CAMB **prediction vectors** at matched points; E1–E4 protect the
emulator route's saved score and repeatability.

### Scale-cut diagnostics (`test_scale_cut_diagnostics.py`) <a name="scale_cut_diagnostics"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Scale-cut diagnostics", with `COCOA_PROJECT=desy1xplanck`. Its
Steps :three: and :four: draw Figure 4, and its Step :five:
runs the clustering cut of the section
[The non-Limber checks](#nonlimber_checks).

![DES Y3 × Planck PR4 TATT shear responses to matter-power scales](figures/scale_cut_responses.png)

**Figure 4.** Response of the TATT shear $`\xi_\pm`$ to the matter
power at each wavenumber: signed responses (top) and cumulative
fractions (bottom).

The top panels of Figure 4 show signed responses divided by their largest absolute
value over the plotted range. The lower panels show the cumulative
fraction of the absolute response from low to high wavenumber. At
$`k=0.2\,h\,\mathrm{Mpc}^{-1}`$, modes below the cut provide 19.0% of
the absolute $`\xi_+`$ response at 5.7 arcmin and less than 0.001% of
$`\xi_-`$ at the same angle. The small-angle shear correlations
remain sensitive to higher matter-power wavenumbers. The plotted
points use source bins 1 and 2 of the frozen TATT shear model.
[Saved response arrays](figures/scale_cut_responses.npz)

#### Clustering windows <a name="clustering_windows"></a>

The window study, the UV-fraction cut of the shared section
"Scale-cut diagnostics" in place of its Steps :six: and :seven:,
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

**Figure 5.** UV fractions of the clustering windows and the FKEM–SVD
differences, at matched non-Limber cap 150.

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
  --output projects/desy1xplanck/chains/clustering_windows
```

**Step :two:**: Redraw from the saved arrays without evaluating a model.

```bash
python projects/desy1xplanck/tests/data_vector/plot_clustering_windows.py \
  --redraw projects/desy1xplanck/chains/clustering_windows
```

### Native integration accuracy (`test_accuracy.py`) <a name="native_integration_accuracy"></a>

The shared test units README of Cosmolike Core, section "Native
integration accuracy", explains the check. The scan resolves the live
Evaluate YAMLs; the 6×2pt vectors include shear, galaxy–shear,
clustering, galaxy–CMB lensing, shear–CMB lensing and CMB-lensing auto
terms. Table 7 gives the six per-observable multipliers. The comparison
reference uses global level 10 and local ×2; an independent level-10
local ×4 calculation checks that reference.

**Table 7.** The integration keys of the native check, with their MCMC, postprocessing and reference values.

| Observable | Integration control | MCMC setting | Postprocessing | Reference |
| --- | --- | ---: | ---: | ---: |
| All terms | `integration_accuracy` | 0 | 10 | 10 |
| Cosmic shear | `integration_accuracy_ss` | 1 | 1 | 2 |
| Galaxy–shear | `integration_accuracy_gs` | 1 | 1 | 2 |
| Galaxy clustering | `integration_accuracy_gg` | 1 | 1 | 2 |
| Galaxy–CMB lensing | `integration_accuracy_gk` | 1 | 1 | 2 |
| Shear–CMB lensing | `integration_accuracy_ks` | 1 | 1 | 2 |
| CMB-lensing auto | `integration_accuracy_kk` | 1 | 1 | 2 |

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
`test_accuracy.py` (Table 4) confirms that the corresponding MCMC
examples and proposal blocks use the tested priors and numerical
controls.

**Regenerate the point banks** after rebuilding the Fisher references.
Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The bank
generator reads `COCOA_TEST_OMP_THREADS` and measures no times.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Regenerate the ΛCDM banks.

```bash
python projects/desy1xplanck/tests/fisher_reference/prepare_native_integration_points.py --model lcdm
```

**Step :three:**: Regenerate the separate w0wa banks.

```bash
python projects/desy1xplanck/tests/fisher_reference/prepare_native_integration_points.py --model w0wa
```

The standalone checks read the generated banks from
`chains/prepare_native_integration_points/` and verify their source files
against the Fisher references. For each of the six likelihood families, the focused check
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
reference-to-finer distance is $`1.09\times10^{-8}`$. Table 8 gives
the largest $`\Delta\chi^2`$ over each 25-point bank; the MCMC
setting is global level 0 with all six local multipliers at 1.

**Table 8.** The focused native check: the largest Δχ² of the MCMC setting over each 25-point bank, against the reference (level 10, local ×2) and the finer reference (local ×4).

| Probe and IA model | MCMC versus reference, max $`\Delta\chi^2`$ | MCMC versus finer, max $`\Delta\chi^2`$ | Saved rows |
| --- | ---: | ---: | --- |
| Cosmic shear, NLA | 0.013 | 0.013 | [25 points](figures/focused_shear_nla.txt) |
| Cosmic shear, TATT | 0.013 | 0.013 | [25 points](figures/focused_shear_tatt.txt) |
| 2×2pt, NLA | 0.047 | 0.047 | [25 points](figures/focused_2x2pt_nla.txt) |
| 2×2pt, TATT | 0.047 | 0.047 | [25 points](figures/focused_2x2pt_tatt.txt) |
| 6×2pt, NLA | 0.053 | 0.053 | [25 points](figures/focused_6x2pt_nla.txt) |
| 6×2pt, TATT | 0.053 | 0.053 | [25 points](figures/focused_6x2pt_tatt.txt) |

The separate w0wa bank also passes all 25 points in each family; its
largest native distance is 0.046 in the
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
if one passes, the gray band of Figure 6 marks the least costly
candidate passing all included broad points.

> [!Warning]
> The reference and finer-reference integration settings need far more
> memory than the MCMC settings. The shared test units README of
> Cosmolike Core, FAQ "How much RAM should I allow for a data-vector
> run?", explains the estimate, and the appendix section
> [FAQ: How do I run the tests on a cluster?](#memory_estimate) says how
> to run it for this project's six lens bins.

#### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set eight OpenMP threads and one BLAS thread. The scan
accepts any thread count and writes it next to its times, which compare
only with times at the same count; the committed records use eight.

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
  --native-output projects/desy1xplanck/chains/native_integration
```

**Step :three:**: Redraw its figure from the saved table.

```bash
python projects/desy1xplanck/tests/data_vector/test_accuracy.py \
  --redraw-native projects/desy1xplanck/chains/native_integration
```

All 22 candidates were scored at 25 broad points in each of the six
families. The level-10 local-×2 reference agrees with the independent
local-×4 calculation to at most $`\Delta\chi^2=2.9\times10^{-3}`$.
Global level 6 with unit local multipliers stays below 0.2 against
the first reference, but reaches $`\Delta\chi^2=0.22`$ against the
finer reference in 6×2pt TATT, so it fails the two-reference rule.

**Postprocessing choice.** Table 7 gives the postprocessing setting,
which the gray band of Figure 6 marks. Its largest distance across all
families and broad points is $`\Delta\chi^2=0.046`$ against the first
reference and 0.036 against the finer reference. The sum of the six
per-family mean native times is 5.3 seconds, 48% below the first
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

**Figure 6.** Native integration distances and times of the 22 settings
in the six families at the broad stress points; the gray band marks the
postprocessing setting.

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
with NLA and TATT, with every setting refined at once. Table 9 lists
this project's refined values.

**Table 9.** The refined values of the all-settings checks.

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
At the frozen 6×2pt NLA point, Table 10 gives the measured
covariance-weighted prediction distances from the unmodified vector.

**Table 10.** Distance of the 6×2pt prediction from the unmodified vector when one integration multiplier is raised to 2 or to 4, at the frozen 6×2pt NLA point.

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
python projects/desy1xplanck/tests/data_vector/measure_integration_probe_knobs.py \
  --output projects/desy1xplanck/chains/integration_probe_knobs.tsv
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
also use the raised CAMB and CosmoLike values of Table 9.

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

All six families passed at every one of their 25 focused points.
Table 11 gives the largest distance among those points. Times are means
per evaluation after one warm-up, with four OpenMP threads and one
BLAS thread; the saved tables also report the local-×2 times.

**Table 11.** The all-settings focused check: the largest Δχ² over the 25 focused points of each family, and the mean time of one evaluation.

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

**Step :two:**: Repeat the all-settings check for the w0wa examples.

```bash
COCOA_FOCUSED_MODEL=w0wa python -m pytest -s -v projects/desy1xplanck/tests/data_vector/test_accuracy.py::TestFocusedFullAccuracy
```

#### All-settings cost diagnostic <a name="accuracy_cost"></a>

The one-setting scan above compares changes with the MCMC vector. This
diagnostic instead compares 6×2pt predictions, each with every CAMB and
CosmoLike setting of its configuration, with one fully refined
prediction at a broad-prior stress point. It varies
CosmoLike and CAMB controls individually, including all six radial
integration multipliers.

Current runs time each configuration after a warm-up
on one changing joint $`w_0`$–$`w_a`$ focused point, with one BLAS thread.
The [saved inputs](figures/accuracy_diagnostic_inputs/provenance.json)
and linked archived timings use the broad stress point with the largest
galaxy-amplitude ratio and ten joint Fisher rows.

<img src="figures/accuracy_diagnostic/accuracy_cost.png" alt="DES Y3 × Planck PR4 6×2pt all-settings accuracy and cost at the broad-prior point with the largest galaxy-amplitude ratio" width="900">

**Figure 7.** The all-settings cost diagnostic at the 6×2pt broad point
with the largest galaxy-amplitude ratio: the prediction distance of
each setting from both refined grids, and its time relative to the
fully refined reference.

In the left panel of Figure 7, blue circles meet the 0.2 distance bound against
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
distance of 0.22 against the finer native reference; that scan
selects level 10 with all six local multipliers at 1.

Raising the other controls with level 10 reduces the two distances at
this point to 0.0266 and 0.0279. The two reference grids differ by
$`\Delta\chi^2=0.00142`$ in native integration.

The [repeat timing record](figures/accuracy_diagnostic/timing_recheck.json)
contains two passes at each setting, with the per-point times, thread
counts and target-vector hashes. The
[six-family focused comparison](#focused_full_accuracy) checks the MCMC
settings near the Fisher region.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). Choose fresh output directories.

**Refresh the inputs** after an intentional Fisher-reference change,
before running the cost diagnostic. The generator checks the 25-point
bank and writes a new directory.

**Step :one:**: Generate candidate inputs.

```bash
python projects/desy1xplanck/tests/data_vector/prepare_accuracy_cost_inputs.py --output projects/desy1xplanck/chains/accuracy_diagnostic/inputs
```

**Step :two:**: Inspect the source hashes and selected rows.

```bash
cat projects/desy1xplanck/chains/accuracy_diagnostic/inputs/provenance.json
```

**Measure the candidates.**

**Step :one:**: Set five OpenMP threads and one BLAS thread for the
timing comparison. The measured runs (Steps :three: and :eight:) refuse
another count; on a machine with fewer than five cores, set the counts
to the number of cores. `OMP_THREAD_LIMIT` keeps every OpenMP team at
that count.

- Linux

      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_THREAD_LIMIT=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_THREAD_LIMIT=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Check the saved point, timing row and candidate
settings without building a model.

```bash
python projects/desy1xplanck/tests/data_vector/test_accuracy.py diagnose --config projects/desy1xplanck/EXAMPLE_EVALUATE4.yaml --point projects/desy1xplanck/chains/accuracy_diagnostic/inputs/point.yaml --timing-points projects/desy1xplanck/chains/accuracy_diagnostic/inputs/timing_points.txt --native-selection projects/desy1xplanck/tests/data_vector/figures/native_integration_selection.txt --dry-run
```

**Step :three:**: Measure the candidate vectors and their one-point costs.

```bash
python projects/desy1xplanck/tests/data_vector/test_accuracy.py diagnose --config projects/desy1xplanck/EXAMPLE_EVALUATE4.yaml --point projects/desy1xplanck/chains/accuracy_diagnostic/inputs/point.yaml --timing-points projects/desy1xplanck/chains/accuracy_diagnostic/inputs/timing_points.txt --native-selection projects/desy1xplanck/tests/data_vector/figures/native_integration_selection.txt --output projects/desy1xplanck/chains/accuracy_diagnostic/base
```

**Step :four:**: Set two OpenMP threads for the accuracy-only references.

```bash
export COCOA_TEST_OMP_THREADS=2 OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2
```

**Step :five:**: Measure the high-controls local-×4 reference at the same
target point. This accuracy-only run limits the large 6×2pt working
arrays; it does not contribute to the timing comparison.

```bash
python projects/desy1xplanck/tests/data_vector/test_accuracy.py diagnose --config projects/desy1xplanck/EXAMPLE_EVALUATE4.yaml --point projects/desy1xplanck/chains/accuracy_diagnostic/inputs/point.yaml --timing-points projects/desy1xplanck/chains/accuracy_diagnostic/inputs/timing_points.txt --reference-only-local 4 --output projects/desy1xplanck/chains/accuracy_diagnostic/local4
```

**Step :six:**: Measure an independent high-controls local-×5 vector.

```bash
python projects/desy1xplanck/tests/data_vector/test_accuracy.py diagnose --config projects/desy1xplanck/EXAMPLE_EVALUATE4.yaml --point projects/desy1xplanck/chains/accuracy_diagnostic/inputs/point.yaml --timing-points projects/desy1xplanck/chains/accuracy_diagnostic/inputs/timing_points.txt --reference-only-local 5 --output projects/desy1xplanck/chains/accuracy_diagnostic/local5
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
  --point projects/desy1xplanck/chains/accuracy_diagnostic/inputs/point.yaml \
  --timing-points projects/desy1xplanck/chains/accuracy_diagnostic/inputs/timing_points.txt \
  --refine-from projects/desy1xplanck/chains/accuracy_diagnostic/base \
  --native-selection projects/desy1xplanck/tests/data_vector/figures/native_integration_selection.txt \
  --accuracy-only-anchor projects/desy1xplanck/chains/accuracy_diagnostic/local4 \
  --accuracy-only-finer projects/desy1xplanck/chains/accuracy_diagnostic/local5 \
  --output projects/desy1xplanck/chains/accuracy_diagnostic/refined
```

**Step :nine:**: Redraw the panels from the saved record without evaluating
a model.

```bash
python projects/desy1xplanck/tests/data_vector/test_accuracy.py diagnose --replot projects/desy1xplanck/chains/accuracy_diagnostic/refined
```

**Replay the archived timings.**

**Step :one:**: Set four OpenMP threads and one BLAS thread. This script
replays the linked archived record with its original ten timing points and
six candidate cases, separately from the current one-point diagnostic.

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
python projects/desy1xplanck/tests/data_vector/remeasure_cost_timing.py --output projects/desy1xplanck/chains/accuracy_diagnostic/archived_retime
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

**Table 12.** The CAMB settings of the ordinary prediction of the N-random-models check.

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

Run Steps :one: and :two: of the shared test units README of Cosmolike
Core, section "Running the N-random-models check", with
`COCOA_PROJECT=desy1xplanck`. Its postprocessing search does not apply;
the section [All-settings cost diagnostic](#accuracy_cost) takes its
place.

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

**Figure 8.** The 6×2pt ΛCDM MCMC distance at the 50 broad-prior draws
(circles) and the 25 conditional Fisher draws (triangles), with the
conditional ΛCDM Fisher contours.

The ΛCDM focused bank spans $`0.271\leq\Omega_m\leq0.327`$ and
$`1.728\leq10^9 A_s\leq2.489`$. In the marginalized plane, 16 of its
25 points lie inside the 68% ellipse and all 25 inside the 95% ellipse.
The 25 points were selected in the full Fisher space, so a projection
outside the 95% ellipse is allowed.

[All 75 plotted values](figures/accuracy_nmodels75_example2_seed137.txt)

The separate w0wa stress check of Figure 9 uses the same broad circles, 25 w0wa
focused triangles, and [w0wa Fisher contours](figures/w0wa_accuracy_contours.json).
It does not define the MCMC bank of the ΛCDM 6×2pt example. All 25
w0wa points pass the $`\Delta\chi^2 < 0.2`$ target.

<img src="figures/w0wa_accuracy_nmodels75_example2_seed137.png" width="900" alt="DES Y3 × Planck PR4 6×2pt w0wa stress check: broad ΛCDM circles, w0wa focused triangles, and matching w0wa contours">

**Figure 9.** The 6×2pt w0wa stress check: the broad ΛCDM draws, the
25 w0wa focused draws and the w0wa Fisher contours.

[All 75 w0wa stress values](figures/w0wa_accuracy_nmodels75_example2_seed137.txt)

**Redraw Figures 8 and 9** without evaluating a model.

**Step :one:**: Redraw from the saved 50-point bank and six-family
focused record into a fresh directory.

```bash
python projects/desy1xplanck/tests/data_vector/plot_nmodels75.py \
  --output projects/desy1xplanck/chains/plot_nmodels75
```

**Step :two:**: Redraw Figure 9.

```bash
python projects/desy1xplanck/tests/data_vector/plot_nmodels75.py --model w0wa \
  --output projects/desy1xplanck/chains/plot_nmodels75_w0wa
```

#### Measured N-random-models results <a name="nmodels_results"></a>

The ordinary and refined 6×2pt predictions differ by a median
$`\Delta\chi^2=0.225`$ across the 50 broad draws. **27/50 exceed 0.2**;
the maximum is $`249.1`$. These broad-prior differences
are a majority of the broad sample. All 25 conditional ΛCDM focused draws
pass. The [focused all-settings check](#focused_full_accuracy) decides
the MCMC setting near the Fisher region. The broad failures require
greater precision when those points are used for postprocessing.
[All 50 MCMC distances](figures/accuracy_nmodels_example2_seed137.txt)

For postprocessing, raising only global native `integration_accuracy`
to 10 passes **all 50** broad points against both the saved refined
reference, with every setting raised, and an independent reference with all six local
integration multipliers at 4. The maximum distance is
$`\Delta\chi^2=0.14413`$ in both comparisons; the median against the
saved reference is 0.02606.

The two refined references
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
python projects/desy1xplanck/tests/data_vector/measure_broad_postprocess.py --finer-local 4 \
  --output projects/desy1xplanck/chains/postprocess_broad
```

### Baryonic feedback checks <a name="baryon_checks"></a>

**Accuracy checks (`test_matter_power.py`).** <a name="baryon_accuracy_checks"></a>

The shared test units README of Cosmolike Core, section "Baryonic
feedback checks", explains the accuracy checks (BF) and the drift tests
(BD). Here the check BF0 runs the one-setting-at-a-time scan with the
Akino SP(k) feedback on, so a large change names the setting that
causes it.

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

**Drift tests (`test_matter_power.py`).** <a name="baryon_drift_tests"></a>

Each feedback method has one drift test against the default-settings
vector stored in the snapshot.

**Running the baryonic feedback checks.** Run the commands of the
shared test units README of Cosmolike Core, section "Baryonic feedback
checks", with `COCOA_PROJECT=desy1xplanck`. This project has no
external suppression-table check, so Step :three: runs the drift tests
only.

### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

The shared test units README of Cosmolike Core, section "The photo-z
convention checks", explains the conventions and the check; Table 13
lists those of this project.

**Table 13.** The photo-z conventions of the check: the default and each alternative tested.

| Setting | DES Y3 × Planck PR4 default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

Table 14 gives the distance of each alternative from the default.

**Table 14.** Distance of each photo-z convention from the default at the frozen cosmic-shear fiducial.

| Convention | Measured result |
| --- | --- |
| default | fit $`\chi^2 = 0.000000`$, equal to the frozen reference |
| linear | $`\Delta\chi^2 = 1.199\times10^{-3}`$ |
| Steffen | $`\Delta\chi^2 = 5.442\times10^{-5}`$ |
| Z_MID | $`\Delta\chi^2 = 0.3950`$, above the 0.2 accuracy target |

The [saved vectors, mask and inverse covariance](photoz_conventions_dxi.npz)
reproduce these distances. The calculation uses the frozen HMCode2020
configuration and the 400 retained cosmic-shear rows.

Run the commands of the shared test units README of Cosmolike Core,
section "The photo-z convention checks", with
`COCOA_PROJECT=desy1xplanck`. Its Step :three: draws Figures 10 and 11
into `chains/generate_photoz_convention_figure/`, and its Step
:four: runs the redshift-table state check below.

![The Z_LOW vs Z_MID reading of the n(z) z column](photoz_zmid_dxi.png)

**Figure 10.** Change of the cosmic-shear $`\xi_\pm`$ when the n(z) z
column is read as sample points (Z_MID) instead of left bin edges
(Z_LOW).

![Linear and Steffen n(z) interpolation vs cubic spline](photoz_interp_dxi.png)

**Figure 11.** Change of the cosmic-shear $`\xi_\pm`$ with linear and
Steffen n(z) interpolation instead of cubic splines.

#### Redshift-table state (`test_nz_cache_roundtrip.py`) <a name="nz_cache_roundtrip"></a>

The shared section "The photo-z convention checks" describes this
check; its Step :four: runs it.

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

**Low-rank clustering.** The test switches the frozen 6×2pt NLA point from FKEM to rank-5 SVD
at cap 150, then back. At the fiducial their measured distance is
$`\Delta\chi^2=1.37903676785\times10^{-5}`$; the test checks it within
10%. Only clustering entries may change, and the
restored FKEM vector must be bitwise identical.

**Clustering UV-fraction cut.** The scale-cut test reconstructs the
angular clustering windows, checks that larger wavenumber thresholds
leave nested contributions, and requires the original prediction after
restoring the cut; Step :five: of the shared section "Scale-cut
diagnostics" runs it.

**Radial endpoint.** The project sets the non-Limber radial endpoint
to redshift 4.0. This check tests valid moves between 4.0, 5.0 and 4.5,
refuses invalid endpoints, and compares each result with a fresh
process for both alignment models and both clustering engines.

**Running the non-Limber checks.** Run Steps :one: to :four: and the
quadratic-bias study of the shared test units README of Cosmolike
Core, section "Running the non-Limber checks", with
`COCOA_PROJECT=desy1xplanck`. The study writes into
`chains/nonlimber_bias_study/`. The other parts of that section, the
radial grid density and transition scans, are not part of this
project's tests; its own non-Limber scans are in the section
[The non-Limber early-exit tolerance checks](#nonlimber_tolerance). The
end-to-end run adds the joint refinement of the shared section "The
non-Limber to Limber transition".

### The sector-ladder cache check (`test_cache_consistency.py`) <a name="cache_ladder"></a>

The deterministic mixed-update ladder and its bitwise assertions are
described in
the shared checks (the CosmoLike core README, section "The sector-ladder cache check");
this project walks it on the 6x2pt configuration (`example2`, where
every sector of the ladder is sampled), in both intrinsic-alignment
models.

Run the commands of the shared test units README of Cosmolike Core,
section "The sector-ladder cache check", with
`COCOA_PROJECT=desy1xplanck`.

### Setting sequences <a name="setting_sequences"></a>

The shared test units README of Cosmolike Core, section "Setting
sequences", explains the check.

The sequences use four source bins in the cosmic-shear example and
six lens bins in the joint example, with NLA and TATT. They change
redshift-bin counts, intrinsic alignment, galaxy bias, power-spectrum
choices and the `antilles-2` baryonic scenario. This project also
checks the CMB-lensing × shear response when the source-bin count
changes within one process.

Run the commands of the shared test units README of Cosmolike Core,
section "Setting sequences", with `COCOA_PROJECT=desy1xplanck`.

### The non-Limber early-exit tolerance checks (`test_nonlimber.py`) <a name="nonlimber_tolerance"></a>

The shared test units README of Cosmolike Core, section "The
non-Limber to Limber transition", explains the early exits, their
scaling with `accuracyboost` and why Fisher derivatives turn them off.
This project sets `nonlimber_tolerance_gg: 0.002` and
`nonlimber_tolerance_gs: 0.01`.

This project keeps the early exit at the core defaults in its MCMC setting:
at the fiducial it moves the vector by $`\delta^{\mathsf T} C^{-1}\delta`$ =
1.915e-4, below the 0.2 band.

Fisher derivatives and stencil-noise measurements run with both
tolerances at 0 (Table 15). The derivative helpers of
`cosmolike_notebook_utils/fisher.py` switch the exit off for each
evaluation and restore the yaml values afterwards.

The MCMC setting uses `lmax_nonlimber: 150`. On the 25 saved focused
joint draws, the MCMC cap and tolerances differ from a cap-600,
exit-off calculation by at most $`\Delta\chi^2=0.00755`$.
[The focused setting record](figures/nonlimber_settings_scan_focused.txt)
names every control, the point-bank hash, the timing setup and the
MCMC pass verdict.

On all 50 broad-prior draws, the same MCMC cap and
tolerances stay below $`\Delta\chi^2=0.158`$ against the cap-600,
exit-off reference. The passing choice of the broad scan with the
lowest measured time is the MCMC setting, so this non-Limber control does not require a
separate postprocessing change on those points.
[Broad-prior setting record](figures/nonlimber_settings_scan_broad.txt)

**Step :one:**: Rescore the focused Fisher bank.

```bash
python projects/desy1xplanck/tests/data_vector/nonlimber_settings_scan.py --bank focused
```

**Step :two:**: Rescore the broad-prior bank separately.

```bash
python projects/desy1xplanck/tests/data_vector/nonlimber_settings_scan.py --bank broad
```

The records go to `chains/nonlimber_settings_scan/`, one per bank.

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
a derivative column, from the fourth difference of the five predictions
of the stencil, in $`\sqrt{\chi^2}`$ units. The shared test units
README of Cosmolike Core, section "Checking a Fisher figure of merit",
writes it out.

Table 15 gives $`\sigma`$, measured with four OpenMP threads.

**Table 15.** Stencil noise σ of three derivative columns, with the MCMC early exit and with the exit off (tolerance 0), in √χ² units.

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

**Figure 12.** FKEM against rank-16 SVD with free quadratic galaxy bias:
the 6×2pt distance at the 25 broad and the 25 focused draws, with the
68% and 95% Fisher contours.

In Figure 12, circles mark broad draws and diamonds mark focused draws. Color gives the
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

The section [The non-Limber checks](#nonlimber_checks) says how to
reproduce this comparison.

## Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a><a name="matter_emulator_prior"></a>

The shared test units README of Cosmolike Core, section "Testing a
hybrid emulator", explains the comparison and its configuration
checks.

[compare_emulator_camb.py](../compare_emulator_camb.py) reads the saved
[benchmark](../fisher_reference/) and its 25 broad and 25 focused cosmologies,
with $`\sum m_\nu=0.06`$ eV.
Both broad and focused tables vary cosmological and nuisance parameters
together. The focused table holds the two TATT-only amplitudes at their
NLA benchmark values. Both routes use `mead2020`.

### Analysis and emulator bounds <a name="emulator_training_range"></a>

The shared section "Testing a hybrid emulator" gives the bounds that
every comparison applies; Table 16 lists the analysis limits of this
project.

**Table 16.** The analysis limits of the EMUL2 against CAMB comparison.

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
(Table 17), and the test folds them into the same box.

**Table 17.** The support caps of the EMUL2 examples.

| Cap | Condition |
| --- | --- |
| `emulator_ns_cap` | $`n_s \le 1.0625`$ |
| `emulator_w_cap` | $`w_0 \ge -1.35`$ |
| `emulator_w0pwa_cap` | $`w_0 + w_a \le -0.7`$ |

The Fisher matrix, its bounded samples, the contours and the focused
points therefore stay inside the emulator range; random and focused
draws outside the other support cuts are drawn again.

### Saved comparison figures <a name="emulator_figures"></a>

In Figures 13 and 14, open symbols show broad draws and filled symbols show
focused draws. Solid and dashed curves show the saved 68% and 95%
nuisance-marginalized Fisher regions. Both routes use HMCode2020 and
one massive neutrino species with $`\sum m_\nu=0.06`$ eV. The CAMB
reference route uses the MCMC CAMB controls 1.05/10/10; the EMUL2
candidate has no CAMB provider. All 100 matched comparisons were finite and
inside the support and $`\sigma_8`$ cuts. Each row contains 25 draws.

**Table 18.** EMUL2 against CAMB: the distance at the 25 broad and the 25 focused draws of each probe.

| Probe and draws | Median $`\Delta\chi^2`$ | Maximum $`\Delta\chi^2`$ | Draws with $`\Delta\chi^2<0.2`$ | Draws with $`\Delta\chi^2<1`$ |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.0125 | 0.373 | 22 | 25 |
| Shear, focused | 0.00350 | 0.0469 | 25 | 25 |
| 6×2pt, broad | 0.205 | 4.30 | 12 | 22 |
| 6×2pt, focused | 0.0383 | 0.268 | 24 | 25 |

These are emulator-route differences at matched MCMC settings.
The [focused native test](#native_integration_focused) instead changes
only integration settings. [Shear scores and inputs](figures/emulator_shear/summary.txt) ·
[6×2pt scores and inputs](figures/emulator_6x2pt/summary.txt)

**Cosmic shear**

![DES Y3 × Planck PR4 cosmic-shear EMUL2 versus CAMB distances](figures/emulator_shear/emulator_fisher.png)

**Figure 13.** EMUL2 against CAMB: the cosmic-shear prediction distance
at the 25 broad and the 25 focused draws.

**Full 6×2pt** <a name="emulator_6x2pt"></a>

![DES Y3 × Planck PR4 6×2pt EMUL2 versus CAMB distances](figures/emulator_6x2pt/emulator_fisher.png)

**Figure 14.** EMUL2 against CAMB: the 6×2pt prediction distance at the
25 broad and the 25 focused draws.

The [6×2pt benchmark](../fisher_reference/6x2pt/) retains 635 optical
and 103 CMB-lensing rows. The candidate's CMB-lensing calculation uses
emulated distances and matter power. Add `--probe 6x2pt` to the
comparison of [Running the comparison](#emulator_running) to repeat
this comparison.


### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

E5, the pytest wrapper of this comparison in `test_emul2.py`, reads the
saved `benchmark.yaml` in [fisher_reference/](../fisher_reference/).
The benchmark fixes the likelihood, data selection, sampled parameters,
fiducial and normal numerical controls. It follows `EXAMPLE_EVALUATE1.yaml`
with the baryon PCA on: it samples `DES_BARYON_Q2` and fixes
`DES_BARYON_Q1` at 0, as every Fisher calculation does.

The shared section "Testing a hybrid emulator" describes the saved
benchmarks and the physics guard that checks their CAMB blocks.

### Running the comparison <a name="emulator_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the hybrid-emulator comparison", with
`COCOA_PROJECT=desy1xplanck` and `COCOA_PROBE=6x2pt`. The same section
gives the MPI commands and redraws a saved comparison.

A custom draw uses seed $`137+i`$ for row $`i`$. Use `--seed` and `--models`
to request a new draw. The selected examples disable HOD galaxy spectra
and halo-model intrinsic alignments, so the observables use total matter.
The prediction difference includes the emulated distances and power, as
well as any differences in wavenumber coverage and extrapolation.

Without `--output`, the driver writes `points.txt`, the two prediction
arrays, `precision.npy`, `status.txt`, `distances.txt`,
`likelihood_relevance.txt` and `summary.txt` under a new
`chains/matter_emulator_points/` run directory; failed evaluations keep
their original point indices. The source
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

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` rebuilds the saved
reference of one benchmark. It runs the [quick FoM screen](#fom-convergence)
and then draws both point tables with their recorded seeds:

**Table 19.** The two point tables of a saved reference and how the run draws each.

| Table | How the run draws it |
| --- | --- |
| `prior_25_joint.txt` | 25 joint prior draws, generator seed 137 + index, inside the test box (support caps included), with $`\Omega_b h^2 < 0.035`$, inside the EMUL2 support cuts and with CAMB $`\sigma_8`$ in $`[0.6, 1.0]`$ |
| `focused_25_joint.txt` | 25 joint draws from the bounded Fisher samples, seed 10137 |

`reference.json` records the physics of the run and how both tables were
drawn. The run refuses `--ladder` and does not use a `--points` or
`--local-points` table. E5 comparisons read the saved tables.

The saved [shear reference](../fisher_reference/reference.json) reports
a 0.0138% estimated shift for the $`(w_0,w_a)`$ FoM under selected-column
refinement; the [6×2pt reference](../fisher_reference/6x2pt/reference.json)
reports 0.0823% for that pair. The other two FoM pairs are reported in
the [ladder table](#fom_ladder_results). Both Fisher references remain
approximate because these checks do not bound errors in unrefined columns.

The shared test units README of Cosmolike Core, section "Running the
hybrid-emulator comparison", part "Regenerate a saved Fisher
calibration", gives the commands, with `COCOA_PROJECT=desy1xplanck` and
`COCOA_PROBE=6x2pt`. The run leaves `tests/fisher_reference/`
unchanged.

## FoM convergence <a name="fom-convergence"></a>

**Fisher setting.** Both measured ladders select the first joint rung
for forecasts. The higher rungs change each estimated FoM by less than
1%. The six-family focused accuracy check determines the separate MCMC
setting; the ladder checks derivative accuracy for forecasts.
The E5 bounded Fisher references use the ordinary numerical controls
with early exit off, as recorded in the [shear](../fisher_reference/numerical_settings.txt)
and [6×2pt](../fisher_reference/6x2pt/numerical_settings.txt) settings; they
are separate from the forecast setting selected here.

**Table 20.** The MCMC settings of the examples and the settings of the Fisher forecasts.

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
and `k_per_logint` 10 → 50) and turns the non-Limber early exits off
for every derivative ([non-Limber early-exit checks](#nonlimber_tolerance));
the shared test units README of Cosmolike Core, section "Checking a
Fisher figure of merit", explains the targets, the noise model and the
selection rule.

### FoM changes along the ladder <a name="fom_ladder_results"></a>

The `--ladder` runs fill Table 21, with the three FoM targets of the
shared section. Every ladder rung, Default included, runs with the early
exit off, so the column "Examples (early exit off) → Fisher setting"
measures only the accuracy controls. The ladder raises CAMB and
CosmoLike together, so the table does not separate CAMB's own share. A
negative entry means the coarser setting overestimates the FoM. The last
step, between the two highest rungs, decides the pass (below 1%).

**Table 21.** Estimated FoM change between consecutive rungs of each ladder; a negative entry means the coarser setting overestimates the FoM.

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
rungs. Both selected rungs use the Fisher settings of Table 20.
The last two higher rungs pass for all three targets in both probes.
These are selected-column estimates; noise in unrefined columns and
smooth derivative shifts remain unmeasured.

### What the FoM measures <a name="fom_definition"></a>

The shared section "Checking a Fisher figure of merit" defines the FoM
and the default derivative steps. The
[saved reference](../fisher_reference/reference.json) records absolute
photo-z steps of 0.0036, 0.0030, 0.0022 and 0.0034 for source bins 1–4.

### Quick screen <a name="fom_quick_screen"></a>

Without `--ladder`, the check runs the four settings below and passes
when the estimated FoM change between the last two
(Highest → Highest+1) is below 1%. It keeps the non-Limber radial boost
at its example value, so it cannot find the Fisher setting for probes
with galaxy clustering; it is a quick check only. The Fisher setting
comes from the `--ladder` runs above.

The screen reports the three targets of Table 21 and passes only when
every target passes. Table 22 lists its four settings.

**Table 22.** The four settings of the quick screen.

| Control | Default | Higher | Highest | Highest+1 |
| --- | ---: | ---: | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 | 3 | 4 |
| CosmoLike `integration_accuracy` | 0 | 1 | 2 | 3 |
| CAMB `AccuracyBoost` | 1.05 | 2 | 3 | 4 |
| CAMB `k_per_logint` | 10 | 50 | 75 | 100 |

The HMCode2020 screens for shear and 6×2pt pass all three FoM targets.
Table 23 gives their estimated changes from Highest to Highest+1.

**Table 23.** Estimated FoM change from Highest to Highest+1 in the quick screen.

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

The commands of the shared test units README of Cosmolike Core, section
"Running the FoM checks", with `COCOA_PROJECT=desy1xplanck` and
`COCOA_PROBE=6x2pt`, run the quick screen. The steps below run the
ladders of Table 21.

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

**Step :two:**: Run the ladders behind Table 21, one per probe, with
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

## Appendices about the terms and the run <a name="appendix_run"></a><a name="appendix"></a>

### :interrobang: FAQ: What do the survey terms mean? <a name="terms"></a>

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
- **IA parameters**: the NLA amplitude and redshift index are
  `DES_A1_1` and `DES_A1_2`; TATT adds the tidal-torquing amplitude
  `DES_A2_1`, its index `DES_A2_2` and the density weighting
  `DES_BTA_1`.

The shared test units README of Cosmolike Core, FAQ "What do the terms
of the data-vector guides mean?", defines the other terms of this
guide: IA, NLA and TATT; Limber, non-Limber and FKEM; `lmax_nonlimber`
and the early exits; EE2, HMCode2020, FAST-PT, CFASTPT and EMUL2;
$`\Delta\chi^2`$; the MCMC and
postprocessing settings; the fiducial, focused, broad and held points;
w0waCDM and CPL; and the FoM.

### :interrobang: FAQ: How do I run the tests on a cluster? <a name="hpc_mpi_accuracy"></a><a name="memory_estimate"></a>

[run_uofa.sbatch](run_uofa.sbatch) is an example SLURM script for the
University of Arizona (UofA) cluster. One 96-core node supplies 90 cores.
The job requests 18 hours and all allocatable memory on the exclusive
node (`--mem=0`). It uses 18 ranks × 5 threads for most steps and
10 ranks × 9 threads for the memory-intensive comparisons described in
[How the run works](#how-the-run-works).
Its `#SBATCH` lines pin the example UofA partition, qos and
account; pass other values as `sbatch` options when the cluster
needs them.

Follow the shared test units README of Cosmolike Core, FAQ "How do I
run the data-vector tests on a cluster?", with
`COCOA_PROJECT=desy1xplanck`: it covers the memory estimate, the
results and resuming a run. On an interactive node, add `--mem=0` to
its `salloc` command, as the batch script requests the whole memory of
the node.

To use a 6-rank, 15-thread fallback on one node, override all four Slurm
flags together. From `Cocoa/`:

```bash
sbatch --ntasks=6 --ntasks-per-node=6 --ntasks-per-socket=3 --cpus-per-task=15 \
  projects/desy1xplanck/tests/data_vector/run_uofa.sbatch --with-fisher
```

On resume, the saved survey cache and thread checks must match the active
survey thread count. Before applying the selected settings, a changed
count repeats the checks, paired timings and scores. Once applying the
settings has started, resume with the original layout or start a new run.

## Appendices about the stored inputs <a name="appendix_inputs"></a>

### :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

The shared test units README of Cosmolike Core, FAQ "What does a
frozen reference contain?", lists the files of a snapshot. The DES Y3 ×
Planck PR4 snapshot holds those files except `nmodels_focused_example2.npz`;
its `nmodels_example2.npz` holds the 50 broad points of the
[N-random-models check](#nmodels_check). The Cosmolike Core README,
section "Frozen references and the race check", describes how the
snapshot is protected.

<a name="synthetic_vectors"></a>This project's measured data vector is real data, and the example
cosmology is not its best fit, so its $`\chi^2`$ is above the
minimum.

Every variant therefore evaluates against a data vector
generated at the fiducial point when the snapshot was created
(why a $`\chi^2`$ away from its minimum cannot be compared: the CosmoLike core README, section "Frozen references and the race check"):
`frozen/data/synthetic_desy1xplanck.dataset` (default NLA model) for
the NLA tests and `frozen/data/tatt_desy1xplanck.dataset` (TATT
model) for the TATT tests. Both come from the 6x2pt model, whose
full-length vector serves every probe.

## Appendices about the non-Limber calculation <a name="appendix_nonlimber"></a>

### :interrobang: FAQ: Why does the non-Limber galaxy clustering use separable growth? <a name="gg_growth_fix"></a>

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
$`C_\ell^{gg}`$.

The FFTLog term needs separable growth: for each lens
bin it projects $`\left(D(a)/D(a_{\mathrm{piv}})\right)^2 P_{\mathrm{lin}}(k, a_{\mathrm{piv}})`$,
with $`a_{\mathrm{piv}} = 1/(1+\bar z)`$ at the bin's mean redshift, and the
subtracted Limber term uses the same separable spectrum. CAMB's
$`P_{\mathrm{lin}}(k, z)`$ has scale-dependent growth (massive neutrinos);
subtracting it instead would leave a residual that never cancels and
would offset every $`C_\ell^{gg}`$ below the switch to Limber. The
snapshot's reference vectors are computed with the matched terms.
