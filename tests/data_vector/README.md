# Unit tests for the likelihoods

The frozen snapshot `frozen/`, its manifest `manifest_sha256.json` and
`generate_frozen_reference.py` live in the parent `tests/` directory;
the paths below are relative to it.

These tests catch two kinds of silent breakage: a $\chi^2$ that drifted
because code or data changed by accident, and a race condition (a bug
where evaluating several points in a row corrupts a later result
through leftover internal state or colliding OpenMP threads).

The mechanism of every shared check family - the frozen-reference and
race contract, the zero-baseline construction, the sweeps and their
`--high`/`--mask` options, the accuracy settings and their meanings -
is documented once in
[the shared data-vector checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_checks)
of the CosmoLike core. This file records what desy1xplanck runs and
what it measured.

The reference, race, fiducial accuracy, baryonic-feedback and comparison checks
build each model in a worker subprocess of its own; the photo-z,
non-Limber and cache-ladder tests build their models in the pytest
process. Both examples of this project share one data set, so the
worker isolation is preventive: it keeps the tests immune to the
process abort that different data-set dimensions trigger inside
cosmolike, and every project keeps one architecture.

# Table of contents

1. [Running the tests](#run_tests)
2. [The tests](#the_tests)
    1. [Unnumbered checks](#unnumbered_checks)
    2. [CAMB settings of the checks](#camb_baseline)
    3. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
    4. [The Halofit vs EE2 checks](#halofit_ee2)
    5. [The EE2 race test](#ee2_race)
    6. [Accuracy checks](#accuracy_checks)
    7. [N-random-models accuracy check](#nmodels_check)
    8. [Baryonic feedback accuracy checks](#baryon_accuracy_checks)
    9. [Baryonic feedback drift tests](#baryon_drift_tests)
    10. [The photo-z convention checks](#photoz_conventions)
    11. [The non-Limber galaxy-galaxy lensing check](#nonlimber_ggl)
    12. [The non-Limber galaxy clustering check](#nonlimber_gg)
    13. [The sector-ladder cache check](#cache_ladder)
    14. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
3. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
    1. [Running the comparison](#emulator_running)
    2. [Analysis and emulator bounds](#emulator_training_range)
    3. [Saved comparison figures](#emulator_figures)
    4. [Optical 3×2pt and full 6×2pt](#emulator_6x2pt)
    5. [Benchmarks and the physics guard](#emulator_benchmarks)
    6. [Running the comparison with MPI](#emulator_mpi)
    7. [Regenerating the saved reference](#fisher_reference_regeneration)
4. [FoM convergence](#fom-convergence)
    1. [Measured FoM changes along the ladder](#fom_ladder_results)
    2. [What the FoM measures](#fom_definition)
    3. [Why one full Fisher calculation is enough for this estimate](#fom_noise_model)
    4. [Quick screen](#fom_quick_screen)
    5. [Running the FoM checks](#fom_running)
5. [Appendix](#appendix)
    1. [FAQ: What does this project's snapshot hold?](#frozen_copy)
    2. [FAQ: Why does the non-Limber galaxy clustering use separable growth?](#gg_growth_fix)
    3. [FAQ: How can maintainers refresh the snapshot?](#refreeze)

## Running the tests <a name="run_tests"></a>

Use Bash in the main `cocoa/Cocoa/` directory with the Cocoa Conda
environment activated.

**Step :one:** Load Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:** Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :three:** Run the data-vector tests.

```bash
python -m pytest -s projects/desy1xplanck/tests/data_vector
```

For unittest discovery, use this alternative.

```bash
python -m unittest discover -s projects/desy1xplanck/tests/data_vector -v
```


## The tests <a name="the_tests"></a>

The standard configurations get four tests each - the frozen-reference
drift check and the race check, in NLA and in TATT
([mechanism and pass limits](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).
The TATT variants set

    IA_model: 1
    DES_A2_1: 0.05
    DES_BTA_1: 0.05
    DES_A2_2: -1.51541

The test modules group related calculations. This project's
configurations and test numbers:

| file | configuration | tests |
|---|---|---|
| `test_examples.py` | cosmic shear | 1-4 |
| `test_examples.py` | 6x2pt | 5-8 |
| `test_examples.py` | 2x2pt (`desy1xplanck.combo_2x2pt`, the 6x2pt reduction) | 11-14 |
| `test_matter_power.py` | the sweep: shear; 6x2pt (`desy1xplanck.combo_6x2pt`); 2x2pt (`desy1xplanck.combo_2x2pt`) | 15, 16, 17 |
| `test_matter_power.py` | race | 18 |

Tests 9 and 10 are not used: the numbering follows the shared
convention, where they are the frozen FAST-PT reference checks
this project does not ship.

### Unnumbered checks <a name="unnumbered_checks"></a>

`test_accuracy_controls.py` is a quick unnumbered check of the setup: it
runs the native initializer with valid and invalid `integration_accuracy`
levels, in a separate process each, and checks the exit status and the
error text. It computes no cosmology.

Further unnumbered checks run with the same command:

- `test_cache_consistency.py`
  ([mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_sequences))
  changes one kind of setting at a time in one process, as a notebook
  does between evaluations, and compares each result bit for bit with a
  fresh process that saw only the final settings. A change the loaded
  data layout cannot follow must stop with an error that names the
  required reinitialization.
- `test_nz_cache_roundtrip.py` switches, on synthetic histograms and
  without evaluating cosmology, how the n(z) tables are read (left bin
  edges or sample points), how they are reconstructed (midpoint curve or
  histogram plus Akima interpolation) and their preparation settings.
  Each switch must take effect at the next query, moving the curves and
  the mean redshifts of the bins together, and restoring the original
  choice must restore every value bit for bit. These checks are shared
  core code, identical in every project.
- `test_nonlimber_endpoint.py` checks the end of the non-Limber radial
  grid, the redshift `nonlimber_zmax`, which does not set the number of
  nodes. The core default is 4.0 and values below 4 or non-finite values
  are refused; this project's likelihood yamls set 4.0. The test checks
  that preset, resets and the refusals, and moves the endpoint from 4 to
  5, 4.5 and back to 4 in one process, comparing each vector bit for bit
  with a fresh process.
- `test_nonlimber.py` evaluates the frozen 6x2pt fiducial
  (NLA; the galaxy 3x2pt plus the three CMB-lensing combinations) with
  the FKEM non-Limber clustering engine (`nonlimber_lowrank_gg: 0`), the
  low-rank SVD engine (`1`) and FKEM again. Only the clustering entries
  may change (the CMB-lensing blocks stay bitwise equal), the return to
  FKEM must reproduce the first vector bit for bit, and the Δχ² between
  the engines must match the value measured for this project to 10%.
- `test_nonlimber.py` checks the UV-fraction scale cut of w(θ)
  (arXiv:2603.13031) on the frozen 6x2pt fiducial. The cut splits each
  clustering spectrum into the part sourced by modes below
  $k_{\rm max}/D(z)$ and the rest, and keeps an angular bin while the
  second part stays below 5% of the total. On the Limber, FKEM and
  low-rank projections the test checks that the scale-cut code with the
  cut off reproduces w(θ) (bit for bit with Limber, within a stated
  tolerance otherwise), that the two parts add up to w(θ), that the kept
  angular bins shrink in a nested way as $k_{\rm max}$ decreases, and
  that the next ordinary evaluation gives the earlier data vector bit for
  bit.

### CAMB settings of the checks <a name="camb_baseline"></a>

The frozen configurations, the accuracy checks A0-A6, the hybrid-emulator
benchmarks and the default tier of the FoM convergence check use the
CAMB settings of the examples, which are the same in both. The
[N-random-models check](#nmodels_check) reads `EXAMPLE_EVALUATE2.yaml`
with its CAMB settings unchanged.
The high-accuracy side of the accuracy and N-random-models checks
raises both to `AccuracyBoost` 2, `k_per_logint` 50 and `kmax`
50 Mpc⁻¹.

| Setting | Examples and benchmarks |
| --- | ---: |
| `AccuracyBoost` | 1.0 |
| `k_per_logint` | 12 |
| `kmax` (Mpc⁻¹) | 10 |

### The CFASTPT vs FASTPT comparison (`test_matter_power.py`, tests 15-17) <a name="cfastpt_fastpt"></a>

The sweep mechanism, the zero-baseline construction and the
`--high`/`--mask` options are in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_fastpt).
Here, test 15 runs the sweep on cosmic shear, test 16 on the 6x2pt
likelihood and test 17 on the 2x2pt likelihood. In test 16 the TATT
terms also enter galaxy-galaxy lensing, and the frozen configuration
fixes the one-loop bias amplitudes (`DES_B2_*`) at zero, so the
one-loop galaxy-bias tables both implementations compute multiply by
zero, and the CMB-lensing cross-correlations carry only the linear
(A1) alignment term: the sweep scores the intrinsic-alignment tables
alone, on the wider data vector. In test 17 clustering carries no
intrinsic alignment, so there the TATT tables are scored through
galaxy-galaxy lensing alone, under the 2x2pt masked inverse
covariance.

The desy1xplanck scale-cut masks `--mask` accepts: `frozen` (the
default) keeps the shipped 6x2pt mask of the frozen contract (738 of
the 1,809 data points); `ones` keeps every point (no scale cuts), the
strictest comparison. The 6x2pt sweep aborts under `ones` (see the
warning below).

> [!NOTE]
> With one 1,100-point grid serving both (no upsampling), the
> difference reaches $\Delta\chi^2 = 29.6$ across the prior (first row
> of the table below).

| output table (points) | internal grid (points) | max Δχ² | Runtime / first row |
|---|---|---|---|
| 1,100 | 1,100 (shared) | 29.6 | 1.00 |
| 1,024,900 (`accuracyboost: 1`, the default) | 1,100 (the default) | 0.000239 | 1.27 |
| 2,048,900 (`accuracyboost: 2`) | 1,300 (`internal_accuracyboost: 2`) | 0.000170 | 1.55 |

Runtime ratios use the first row of this table as the baseline, with the
same timed scope and machine. They compare sampling costs within this
project; absolute runtimes depend on the machine.

![The 30 comparison points, colored by the per-point difference](cfastpt_vs_fastpt_points.png)

Measured values:

- Test 16 (6x2pt): max $\Delta\chi^2 = 0.000245$ at the defaults,
  $0.000134$ at the pushed camb/cosmolike settings,
  indistinguishable from cosmic shear's max $\Delta\chi^2 = 0.000239$
  at the same points under the 6x2pt masked covariance.
- Test 17 (2x2pt): max $\Delta\chi^2 = 0.000008$ and $0.000003$, the
  mildest of the three, with the TATT tables entering through
  galaxy-galaxy lensing alone.
- `--mask=ones` (no scale cuts: every entry of the probe's own blocks
  weighted): cosmic shear measures max $\Delta\chi^2 = 0.004813$ at the
  default camb/cosmolike settings and $0.000224$ at the pushed
  settings; 2x2pt measures max $\Delta\chi^2 = 0.003061$ and
  $0.000249$. Every run stays well inside the $\Delta\chi^2 = 0.2$ band.

> [!Warning]
> The 6x2pt sweep cannot run under `--mask=ones`: with
> every point unmasked the shipped 6x2pt covariance is not positive
> definite (67 non-positive eigenvalues on the full 1,809-point
> matrix; under the frozen 738-point mask it is positive definite)
> and cosmolike aborts the model build (`IP::set_inv_cov`). Test 16
> therefore fails under this mask; tests 15 and 17 run.

> [!NOTE]
> The fastpt defaults hold this accuracy on their own; raising the
> boosts is a convergence test, not a need. cfastpt (`IA_code: 0`)
> remains the reference implementation.

Run the comparison at the default and at the pushed camb/cosmolike
settings (the full comparison is both invocations):

```bash
python -m pytest projects/desy1xplanck/tests/data_vector/test_matter_power.py \
  -k TestCfastptVsFastptSweep
```

```bash
python -m pytest projects/desy1xplanck/tests/data_vector/test_matter_power.py \
  -k TestCfastptVsFastptSweep --high=1
```


### The Halofit vs EE2 checks (`test_matter_power.py`, NL1-NL2) <a name="halofit_ee2"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_halofit_ee2):
NL1 evaluates the cosmic-shear data vector and NL2 the 6x2pt one
(`desy1xplanck.combo_6x2pt`), each with both nonlinear-power sources
at the ten shared cosmologies. `non_linear_emul: 2` selects CAMB's
nonlinear model, HMCode2020 (`halofit_version: mead2020`), the frozen
contracts' setting; `non_linear_emul: 1` selects EuclidEmulator2. At
each cosmology the run prints
$\Delta\chi^2 = \delta^{\rm T} C^{-1} \delta$, where $\delta$ is the
difference between the two data vectors after the mask and $C$ the
covariance. The `--mask` option applies, with the masks of the
CFASTPT section; NL2 cannot run under `ones`: the fully unmasked
6x2pt covariance is not positive definite and cosmolike aborts the
model build (`IP::set_inv_cov: masked cov not positive definite`), as
the warning in the CFASTPT section describes for test 16.

![The ten cosmologies, colored by the Halofit-vs-EE2 difference](halofit_vs_ee2_points.png)

Run the checks under the frozen scale cuts, then with every data
point kept:

```bash
python -m pytest projects/desy1xplanck/tests/data_vector/test_matter_power.py \
  -k TestHalofitVsEE2
```

```bash
python -m pytest projects/desy1xplanck/tests/data_vector/test_matter_power.py \
  -k TestHalofitVsEE2 --mask=ones
```


### The EE2 race test (`test_matter_power.py`, test 18) <a name="ee2_race"></a>

[Mechanism and the pinned EE2 modifications](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_ee2):
test 18 is the race check with the nonlinear $P(k)$ from EE2, whose
compute is OpenMP-threaded. The modification gate - the
pre-modification build (the `EE2_GIT_COMMIT` that
`set_installation_options.sh` keeps commented) compiled side by side
and compared against the installed one, data vector by data vector -
runs as lsst_y1's test 18; the modifications do not depend on the
project, so one gate serves every project.

Measured values:

- Test 18: the fresh and 10th-in-a-row fiducial agree to all eight
  printed decimals.
- The gate's side-by-side comparison, run against this project's
  cosmic shear under its frozen mask (ten cosmologies): max
  $\Delta\chi^2 = 7.2\times10^{-7}$, with a max fractional
  data-vector difference of $1.7\times10^{-5}$.

### Accuracy checks (`test_accuracy.py`, A1-A6) <a name="accuracy_checks"></a>

[Mechanism, setting meanings and cost order](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy):
the checks first change one accuracy setting at a time on the 6x2pt
NLA configuration, keeping an `accuracyboost: 5` entry as a stress
value (it would expose a cosmolike table whose size does not follow
the boost); checks A1-A6 then re-evaluate cosmic shear, 6x2pt, and
2x2pt, with NLA and TATT, with every setting pushed at once. This
project's pushed values:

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
At the frozen example2 NLA point, the measured covariance-weighted
prediction distances from the unmodified vector are:

| Integration multiplier | At ×2: $`\Delta\chi^2`$ | At ×4: $`\Delta\chi^2`$ |
| --- | ---: | ---: |
| `integration_accuracy_ss` | 0.000440 | 0.000373 |
| `integration_accuracy_gs` | 0.00593 | 0.00531 |
| `integration_accuracy_gg` | 0.00194 | 0.00192 |
| `integration_accuracy_gk` | 0.0000732 | 0.0000963 |
| `integration_accuracy_ks` | 0.000523 | 0.000821 |
| `integration_accuracy_kk` | 0.000104 | 0.0000837 |

These are changes from the MCMC baseline at one point, not errors
against a converged reference. They establish that the three CMB
lensing controls affect the 6×2pt vector and must be included in the
focused-point and broad-prior integration scans before choosing an
accuracy setting. [Saved diagnostic values](figures/integration_probe_knobs.tsv)

The nested z-grid construction that `accuracyboost` refines is
commented in `likelihood/_cosmolike_prototype_base.py`. The default
`internal_accuracyboost: 1.0` runs the C-FAST-PT convolutions on the
output grid itself, the exact reference path; an lsst_y1 scan
measured $\Delta^T C^{-1} \Delta \le 10^{-9}$ against that path for
internal grids down to 0.27.

#### Why these accuracy defaults? <a name="accuracy_defaults"></a>

The comments next to the `accuracyboost` lines of this project's yaml
files record the convergence of the boost against a synthetic 6x2pt
data vector computed at boost 16. Values above 3 do not break the
integration tables: the cosmolike core compiled here scales the FFTLog
zero-padding with the chi grid
(`external_modules/code/cosmolike/cosmo2D.c`).

Use the activated `Cocoa/` directory and setup in
[Running the tests](#run_tests).

**Step :one:** Choose which tests to run.

**Accuracy checks only**

```bash
python -m pytest -s projects/desy1xplanck/tests/data_vector/test_accuracy.py
```

**Other data-vector tests**

```bash
python -m pytest -s projects/desy1xplanck/tests/data_vector \
  --ignore projects/desy1xplanck/tests/data_vector/test_accuracy.py
```

### N-random-models accuracy check <a name="nmodels_check"></a>

[**Mechanism**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nmodels).
Use DES Y3 × Planck 6×2pt as `EXAMPLE_EVALUATE2.yaml` runs it in
its samplers (IA modeling: NLA), with its priors.
Draw 50 points over the 36 sampled cosmological and nuisance parameters.
Model $`m`$ uses seed $`137+m`$, with $`m=0`$ for the first model.
A draw that fails a joint prior cut is replaced
using the same seed's random stream. The priors enforce
$`w_0+w_a<-0.4`$ and $`\Omega_b h^2<0.035`$.
The joint `amplitude_cut` also requires
$`\max_i[A_s b_i^2/(A_s b_i^2)_{\rm fid}]\leq 8`$, with each lens bin
normalized by its fiducial amplitude in the evaluation YAML.

Compare each ordinary prediction with the saved prediction at the same
point using the [combined refinements](#accuracy_checks). The predictions
use the same 738 retained rows and survey covariance. The advisory
accuracy target is Δχ² < 0.2.

The ordinary prediction keeps the CAMB settings of the evaluation YAML,
as its samplers run them:

| Ordinary CAMB control | Value |
| --- | ---: |
| `AccuracyBoost` | 1.0 |
| `k_per_logint` | 12 |
| Requested `kmax` (Mpc⁻¹) | 10 |

The effective ordinary cutoff is 10 Mpc⁻¹.
The pushed model takes each numerical CAMB control as the larger of the
example's value and the pushed one, so it never lowers a control. It
requests `kmax: 50` Mpc⁻¹ in CAMB and reaches 120 Mpc⁻¹ because
CosmoLike requests power to `kmax_boltzmann × accuracyboost`.

`tests/frozen/nmodels_example2.npz` stores the accepted points, the
pushed predictions and the masked precision. Each test run evaluates
the ordinary predictions and reads that saved file.

> [!NOTE]
> Pending (regeneration): the counts and the figure below were measured
> with the earlier ordinary side (NLA with CAMB `AccuracyBoost: 1.05`,
> `k_per_logint: 10` and `kmax: 10`), not with the example as its samplers
> run it.

Of the 50 predictions, 18 met the target. The median Δχ² was 0.32 and
the largest was 4.0×10² at seed 148.

![DES Y3 × Planck NLA 6×2pt prediction distance at 50 prior draws](figures/accuracy_nmodels_example2_seed137.png)

The plot relates Δχ² to the matter density and the clustering-amplitude
ratio above. The dashed line marks Δχ² = 0.2, and the color scale
saturates at Δχ² = 1.
[Plotted values](figures/accuracy_nmodels_example2_seed137.txt)

The upper-right panel shows the same points in Ωm–10⁹Aₛ. The solid and
dashed lines show the saved approximate 68% and 95% Fisher contours,
respectively. [Saved 6×2pt NLA contours](../fisher_reference/6x2pt/contours.json)

Run from the activated `Cocoa/` directory with the thread settings in
[Running the tests](#run_tests).

**Compare with the saved vectors**

**Step :one:** Compare the ordinary predictions with the saved vectors.

```bash
python -m pytest -s projects/desy1xplanck/tests/data_vector/test_accuracy.py -k nmodels
```

The run prints where it wrote the figure and its plotted values.
`COCOA_ACCURACY_NMODELS_FIGURES` can set that directory.

To refresh the pushed reference, use the same environment.

**Refresh the saved vectors**

**Step :one:** Recompute and save the 50 pushed predictions.

```bash
python projects/desy1xplanck/tests/generate_frozen_reference.py --nmodels
```

### Baryonic feedback accuracy checks (`test_matter_power.py`, BF0-BF7) <a name="baryon_accuracy_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_baryons):
one advisory check per feedback method (the three SP(k) fb relations,
BCEmu, Flamingo, BACCOemu, and BCemu2025) repeats the
default-versus-high accuracy comparison with the `bfmt` theory block
switched on; the check BF0 additionally runs the
one-setting-at-a-time scan with the Akino SP(k) feedback on, so a
large delta names the setting causing it.

These checks, and the drift tests below, need the `bfmt` theory block
and the emulators of its methods, which Cocoa's setup installs unless
`IGNORE_BFMT_CODE`, `IGNORE_PYSPK_CODE`, `IGNORE_BCEMU_CODE`,
`IGNORE_FBRE_CODE` or `IGNORE_BACCOEMU_CODE` is set in
`set_installation_options.sh` (see the
[baryonic feedback section](../../README.md#desy1xplanck_baryonic_feedback)
of the project README). The section *Baryonic feedback from the `bfmt`
theory block* of [EXAMPLE_EVALUATE1.ipynb](../../EXAMPLE_EVALUATE1.ipynb)
runs six of these methods outside the tests and tabulates their
$\chi^2$ against the measured data.

Every checked configuration is measurable by construction. The
BACCOemu check evaluates with `omegab: 0.049`, inside that
emulator's baryon-density training box, whose floor sits exactly
above the fiducial `omegab: 0.04`; and the double-power-law point is
chosen to keep the baryon fraction inside SP(k)'s calibrated band
over the full redshift grid.

Run them with

```bash
python -m pytest projects/desy1xplanck/tests/data_vector/test_matter_power.py \
  -k TestBaryonAccuracyAdvisory
```


### Baryonic feedback drift tests (`test_matter_power.py`, BD1-BD7) <a name="baryon_drift_tests"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_baryons):
one drift test per feedback method, against the default-settings
vector stored at freeze time (`generate_frozen_reference.py
--baryons`); a $\chi^2$ above the tolerance means cosmolike or the
`bfmt` theory block changed its prediction since the freeze. Run
them with

```bash
python -m pytest projects/desy1xplanck/tests/data_vector/test_matter_power.py \
  -k TestBaryonDrift
```


### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_photoz):
the frozen cosmic-shear fiducial under the default, each alternative
convention, and the default again. In this project the round trip
back to the default must reproduce the first printed data vector
(9 significant digits) entry for entry. Measured values:

- default: $\chi^2 = 0.000000$ (the frozen reference exactly).
- linear: $\Delta\chi^2 = 1.3\times10^{-3}$; Steffen:
  $\Delta\chi^2 = 5.7\times10^{-5}$. Either interpolant change is far below
  the survey's statistical precision.
- Z_MID: $\Delta\chi^2 = 0.42$ - the half-bin z-column reading
  is the one photo-z convention that matters at this precision.

The figures below are regenerated by
`generate_photoz_convention_figure.py`:

![The Z_LOW vs Z_MID reading of the n(z) z column](photoz_zmid_dxi.png)

![Linear and Steffen n(z) interpolation vs cubic spline](photoz_interp_dxi.png)

### The non-Limber galaxy-galaxy lensing check (`test_nonlimber.py`) <a name="nonlimber_ggl"></a>

[Mechanism and assertions](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber):
in this project galaxy-galaxy lensing defaults to Limber
(`adopt_limber_gs: 1`), because its lensing kernel is broad; the test
evaluates the frozen 6x2pt fiducial with Limber, non-Limber, and
Limber again, and prints the contribution of each lens-source pair.

Measured values (the test pins $\Delta\chi^2 = 0.003865$ to
5%):

- $\Delta\chi^2 = 0.0039$ for the 6x2pt data vector, far below the
  survey's statistical precision; the largest pair, (3,2), contributes
  $\Delta\chi^2 = 0.0019$.

Across the prior box used for this scan ($\Omega_m$ in $[0.2, 0.5]$,
$w_0 + w_a$ in $[-3, -0.01]$; 25 drawn and 5 held models, seed base
137) with the examples' amplitude cut, which keeps the ratio
$(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2 \le 8$ over the sampled
lens bins, the Limber choice holds at every held model (maximum
$\Delta\chi^2 = 0.0788$ at the production cap 150) but not at every
drawn one: 4 of 25 drawn models are at or above 0.2, with a maximum of
$\Delta\chi^2 = 6.75$ at $10^9 A_s = 3.81$ with the NLA amplitude
`DES_A1_1` at 4.97 and the redshift power `DES_A1_2` at $-4.98$. These
models sit at the edges of the $[-5, 5]$ IA priors and are accepted:
the galaxy-shear intrinsic-alignment (GI) term carries a Limber error
2 to 3 times the clustering one, because the intrinsic shear follows
the tidal field, and it grows with the IA amplitudes while the
covariance stays fiducial.

### The non-Limber galaxy clustering check (`test_nonlimber.py`) <a name="nonlimber_gg"></a>

[Mechanism and assertions](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber):
galaxy clustering defaults to non-Limber (`adopt_limber_gg: 0`) in
this project; the test evaluates the frozen 6x2pt fiducial with the
default, the other setting, and the default again, and prints the
contribution of each lens bin.

Measured values:

- $\Delta\chi^2 = 6.58$ for the 6x2pt data vector (the test pins
  6.578 to 5%), against $\Delta\chi^2 = 0.0039$ for the same
  comparison in galaxy-galaxy lensing.
- Lens bins 3, 2, 1, 0 contribute $\Delta\chi^2$ = 4.43, 2.02, 0.18,
  0.07 (each bin's block alone).

### The sector-ladder cache check (`test_cache_consistency.py`) <a name="cache_ladder"></a>

The deterministic mixed-update ladder and its bitwise assertions are
described in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_cache_ladder);
this project walks it on the 6x2pt configuration (`example2`, where
every sector of the ladder is sampled), in both intrinsic-alignment
models.

### The non-Limber early-exit tolerance checks (`test_nonlimber.py`) <a name="nonlimber_tolerance"></a>

The non-Limber $C_\ell$ of $w(\theta)$ (and of $\gamma_t$ where
`adopt_limber_gs: 0`) are computed in blocks of 16 multipoles, and a
lens bin (clustering) or lens-source pair (lensing) whose $C_\ell$
agrees with the Limber $C_\ell$ within a tolerance at the end of a
block takes the Limber values from there: the early exit. The switch
multipole is an integer that moves with the parameters, so a
finite-difference derivative whose stencil straddles a switch sees a
step in the model, which a Fisher matrix reads as information. The
likelihood keys `nonlimber_tolerance_gg: 0.002` and
`nonlimber_tolerance_gs: 0.01` set the tolerances; `0` removes the
exit, the setting Fisher derivatives use, and `accuracyboost` $> 1$
divides the tolerances in use by $1 + 2\,(\mathrm{boost} - 1)$. The
Fourier data vectors (`C_gg_tomo_ells`, `C_gs_tomo_ells`) never take
the exit.

This project keeps the early exit at the core defaults in production:
at the fiducial it moves the vector by $\delta^T C^{-1} \delta$ =
1.91e-4, far below the 0.2 band. Fisher derivatives and stencil-noise
measurements run with both tolerances at 0, because the switch
multipole puts steps into finite-difference derivatives (the $w_0$
column below drops from 1.58e-3 to 2.77e-4); the derivative helpers of
`cosmolike_notebook_utils/fisher.py` switch the exit off for each
evaluation and restore the yaml values afterwards.

Production also keeps the core default cap `lmax_nonlimber: 150`:
across the examples' prior box with the amplitude cut, cap 150 agrees
with cap 200 at every drawn and held model (drawn maximum
$\Delta\chi^2 = 0.132$, in $w(\theta)$; held maximum 0.0043).

`test_nonlimber.py` builds the `example2` (6x2pt, NLA) model
once and runs the shared checks of `nonlimber_tolerance_suite`
(`cosmolike_core/shared_test_units/suites.py`): the frozen $\chi^2$, the
documented defaults and a bit-for-bit tolerance round trip (tests 1-2);
tolerance 0 moves only $\gamma_t$ and $w(\theta)$, and by a bounded
$\delta^T C^{-1} \delta$ (test 3); the stencil noise of the $w_0$, $w_a$
and `DES_B1_6` derivative columns with and without the early exit (test
4); the FKEM hand-off at the caps `lmax_nonlimber` = 150 and 200
(test 5: a step at the hand-off would raise the noise at the lower cap,
where the FKEM-Limber difference is largest); the low-rank (SVD) engine
next to FKEM at caps 150 and 200, with the galaxy-shear cap matched
between the engines in each pair (test 6); that a negative or nonfinite
tolerance is refused (test 7); the accuracy-boost scaling of the
tolerances in use (test 8); and that the production state returns bit
for bit (test 9). The noise is $\sigma$ of `get_stencil_noise`
(`cosmolike_notebook_utils/fisher.py`): the whitened fourth difference
of five evaluations spaced $h = 0.025$ apart, in $\sqrt{\chi^2}$ units,
the jitter one evaluation adds to a derivative column.

Measured with 4 OpenMP threads, $\sigma$ in $\sqrt{\chi^2}$ units:

| stencil noise σ | w₀ | wₐ | `DES_B1_6` |
|---|---|---|---|
| default tolerances, cap 150 (production) | 1.58e-3 | 8.5e-5 | 6e-14 |
| tolerance 0, cap 150 | 2.77e-4 | 8.55e-5 | 5e-14 |
| tolerance 0, cap 200 | 2.81e-4 | 8.55e-5 | - |

$\gamma_t$ is Limber here (`adopt_limber_gs: 1`), so only the
clustering tolerance acts; test 3 also asserts that the CMB-cross
blocks of the 6x2pt vector stay bitwise. Turning the exit off moves
the fiducial vector by $\delta^T C^{-1} \delta$ = 1.91e-4
($w(\theta)$ only; test 3 bound 5e-4). The largest
$|C_\ell^{\rm FKEM}/C_\ell^{\rm Limber} - 1|$ over the lens bins
is 2.7e-3 / 1.1e-3 at $\ell$ = 149 / 199. Test 4 bounds every
tolerance-0 column by 2e-3; test 5 allows cap 150 at most 1.1 times
cap 200; test 6 allows the SVD noise at most 1.2 times FKEM with the
galaxy-shear cap matched (measured in $w_0$: at most 1.03 times FKEM
at cap 150 and 1.09 times at cap 200).

Run it alone with

```bash
python -m pytest projects/desy1xplanck/tests/data_vector/test_nonlimber.py \
  -k TestNonLimberTolerance -s
```


## Hybrid-emulator accuracy test <a name="matter_emulator_prior"></a>

**Mechanism.** Compare the candidate emulator's predictions with CAMB at
the same saved cosmologies and nuisance values. Score the prediction
differences using the benchmark mask and covariance.

CAMB supplies the reference distances and matter power. EMUL2 supplies
its own distances, matter power, sound horizon and σ₈. Both routes use
the H₀ values in the saved point tables.

[compare_emulator_camb.py](../compare_emulator_camb.py) reads the saved
[benchmark](../fisher_reference/) and its 50 broad and 25 focused cosmologies,
applies $`0.2 < \Omega_m < 0.475`$ and $`0.89 \le n_s \le 1.04`$,
with $`\sum m_\nu=0.06`$ eV.
For the broad-prior sample, nuisance parameters stay at the example's
declared evaluation point. Both routes use plain `mead2020`.

### Running the comparison <a name="emulator_running"></a>

The installed emulator code and trained models are used by default. For
separate candidate checkouts, use the following commands from activated
Cocoa. The nonlinear files must exist under `emulmps/w0wa_mead2020/`
in the selected data checkout.

**Step :one:**: select the candidate code checkout.

```bash
export EMULATOR_CODE_DIR=/path/to/emulators_code
```

**Step :two:**: select the candidate model-data checkout.

```bash
export EMULATOR_DATA_DIR=/path/to/emulators_data_lcdm
```

**Step :three:**: choose the OpenMP thread count. The driver keeps BLAS
at one thread and sets TensorFlow before importing the numerical libraries.

```bash
export OMP_NUM_THREADS=4
```

**Step :four:**: run the comparison.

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
$`\delta m^T C^{-1}\delta m`$. Omit `--advisory` to enforce the standalone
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

<!-- hybrid-emulator figure -->
### Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison intersects the sampled priors with the analysis limits
below and the emulator support cuts. Archived points and plots retain the
ranges recorded when they were generated.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

Both benchmarks also carry the support caps of the EMUL2 examples, and
the test folds them into the same box:

    emulator_ns_cap:     ns <= 1.0625
    emulator_w_cap:      w0 >= -1.35
    emulator_w0pwa_cap:  w0 + wa <= -0.7

The Fisher matrix, its bounded samples, the contours and the focused
points therefore stay inside the emulator range. Other sampled
coordinates retain the project priors. A supplied point table with a row
outside the box, caps included, is refused. Rows outside the other EMUL2
support cuts, or with CAMB $`\sigma_8`$ outside $`[0.6, 1.0]`$, are
listed as not scored; random and focused draws outside them are drawn
again.

### Saved comparison figures <a name="emulator_figures"></a>

The saved tables intersect this range with the benchmark priors. The run
reuses saved predictions where the point, inputs and settings match
exactly. CAMB uses
one massive species with $\sum m_\nu=0.06$ eV. Both model routes evaluate
the same 50 broad points (open symbols) and 25 focused points (filled symbols).
The solid and dashed curves show the saved 68% and 95%
nuisance-marginalized Fisher regions.

CAMB uses `AccuracyBoost: 1.0`, `k_per_logint: 12` and `kmax: 10`.

All three probes gave finite comparisons at every saved point. That
result and the figures here and in
[Optical 3×2pt and full 6×2pt](#emulator_6x2pt) come from the saved tables,
which E5 refuses until they are regenerated (see the physics guard
below); their rerun is pending (regeneration).

![DES Y3 × Planck PR4 - Cosmic Shear](figures/emulator_precision.png)

<!-- end hybrid-emulator figure -->

### Optical 3×2pt and full 6×2pt <a name="emulator_6x2pt"></a>

The optical 3×2pt benchmark retains 635
optical rows. The [full 6×2pt benchmark](../fisher_reference/6x2pt/)
retains the same optical rows and adds 103 CMB-lensing rows. Each
selection uses its corresponding mask, covariance, and nuisance-marginalized
Fisher forecast for the 25 focused cosmologies. Both selections use the
same 50 broad cosmologies as the shear benchmark.

The candidate's CMB-lensing calculation uses the emulated distances
and matter power.

![DES Y3 × Planck PR4 - 6×2pt](figures/emulator_precision_6x2pt.png)

Add `--probe 6x2pt` to the standalone command in
[Running the comparison](#emulator_running) to run the saved
6×2pt comparison.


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

> [!NOTE]
> The saved references in `tests/fisher_reference/` record
> Halofit `takahashi` (cosmic shear) or no `standard_neutrino_neff`
> (6×2pt), and their broad tables hold points with $`n_s > 1.0625`$. E5
> refuses them, with or without `--no-fisher`, until they are
> regenerated; see [Regenerating the saved
> reference](#fisher_reference_regeneration).

The accuracy test evaluates CAMB and the candidate at the saved
[50 broad and 25 focused points](../fisher_reference/) and stores both
vectors, the covariance-weighted error, and point status. Nuisance inputs are
held at the evaluate fiducial. Missing CAMB predictions or a comparison
with no valid vectors fails E5. The E5 adapter treats large prediction errors
as advisory. The strict standalone command also checks the error threshold.

```bash
python -m pytest projects/desy1xplanck/tests/data_vector/test_emul2.py -k e5
```

### Running the comparison with MPI <a name="emulator_mpi"></a>

For MPI, run from the main `Cocoa/` directory with the environment activated.

**Step :one:** Set four OpenMP threads and one BLAS thread per rank.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:** Run the comparison with two MPI ranks.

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

```bash
python projects/desy1xplanck/tests/compare_emulator_camb.py --plot-only /path/to/run
```

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` rebuilds the saved
reference of one benchmark. It runs the [quick FoM screen](#fom-convergence)
and then draws both point tables anew:

| Table | How the run draws it |
| --- | --- |
| `prior_50.txt` | 50 uniform draws, seed 137, inside the test box (support caps included), with $`\Omega_b h^2 < 0.035`$, inside the EMUL2 support cuts and with CAMB $`\sigma_8`$ in $`[0.6, 1.0]`$ |
| `focused_25.txt` | 25 draws from the bounded samples of the new Fisher matrix, seed 10137 |

`reference.json` records the physics of the run and how both tables were
drawn. The run refuses `--ladder` and does not use a `--points` or
`--local-points` table. E5 comparisons read the saved tables; only this
run replaces them.

Use the activated `Cocoa/` directory and the thread settings of
[FoM convergence](#fom-convergence). The commands below use the macOS
launcher; on Linux, use the `mpirun` options of that section.

**Step :one:** Compute a candidate reference for one benchmark.

- shear

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/desy1xplanck/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/desy1xplanck/chains/fisher_reference_candidate/shear

- 6×2pt

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/desy1xplanck/tests/check_fom_convergence.py --mpi \
        --probe 6x2pt --save-fisher-contours \
        --output projects/desy1xplanck/chains/fisher_reference_candidate/6x2pt

The run writes the candidate to `reference/` inside the output folder;
`tests/fisher_reference/` is not changed.

**Step :two:** Review the candidate's tables and contours, then replace
the files of the benchmark's folder under `tests/fisher_reference/` with
them.

## FoM convergence <a name="fom-convergence"></a>

**Result: which setting Fisher forecasts use.** Fisher matrices of this
project (figures of merit, MCMC proposal covariances) use the first
joint rung of the `--ladder` runs:

| Control | Examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 0 | 1 |
| CosmoLike `nonlimber_accuracyboost` (galaxy clustering) | 1 | 16 |
| CAMB `AccuracyBoost` | 1 | 2 |
| CAMB `k_per_logint` | 12 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | 0.002, 0.01 | off (0, 0) |

**How it differs from the examples.** The Fisher setting raises the
CosmoLike controls and CAMB together (CAMB `AccuracyBoost` 1 → 2 and
`k_per_logint` 12 → 50), and it turns the non-Limber early exit off for
every derivative, because a switch multipole that moves with the
parameters puts steps into the finite-difference derivatives
([non-Limber early-exit checks](#nonlimber_tolerance)).

### Measured FoM changes along the ladder <a name="fom_ladder_results"></a>

The `--ladder` runs fill the table below. Each run gives three FoM
targets from one Fisher matrix: $`(w_0,w_a)`$; $`(10^9 A_s,\Omega_m)`$
with $`w_0,w_a`$ marginalized; and $`(10^9 A_s,\Omega_m)`$ in ΛCDM, with
$`w_0=-1`$, $`w_a=0`$ fixed. Every ladder rung, Default included, runs with the early
exit off, so the column "Examples (early exit off) → Fisher setting"
measures only the accuracy controls. The ladder raises CAMB and
CosmoLike together, so the table does not separate CAMB's own share. A
negative entry means the coarser setting overestimates the FoM. The last
step, between the two highest rungs, decides the pass (below 1%).

| Probe | FoM pair | Examples (early exit off) → Fisher setting | Fisher setting → next rung | Last step |
| --- | --- | ---: | ---: | ---: |
| shear | $`(w_0,w_a)`$ | | | |
| shear | $`(10^9 A_s,\Omega_m)`$, $`w_0,w_a`$ free | | | |
| shear | $`(10^9 A_s,\Omega_m)`$, ΛCDM | | | |
| 6×2pt | $`(w_0,w_a)`$ | | | |
| 6×2pt | $`(10^9 A_s,\Omega_m)`$, $`w_0,w_a`$ free | | | |
| 6×2pt | $`(10^9 A_s,\Omega_m)`$, ΛCDM | | | |

> [!NOTE]
> Every value cell of this table awaits the rerun of the ladders on the
> HMCode2020 benchmark.

Fisher matrices never use the MCMC example settings as they are: the
early exit is off for every derivative and the accuracy controls, CAMB
included, are raised to the Fisher setting. How much the raised controls
change the FoM of this project, and how much it moves above the Fisher
setting, are pending: the ladders ran on a benchmark with Halofit
(`takahashi`) and are rerun on the HMCode2020 benchmark.

### What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
$`w_0`$ and $`w_a`$ after the nuisance parameters are allowed to vary.
This CAMB test uses the ordinary accuracy and physical prescription of each
benchmark to build one full local Fisher matrix. The figure of merit is
$`1/\sqrt{\det C_{w_0,w_a}}`$, with nuisance parameters marginalized in the
Gaussian approximation. The sampled pair $`w_0,w_0+w_a`$ has the same ellipse
area. Gaussian prior curvature enters the Fisher matrix, and prior bounds
limit the stencil positions.

**Mechanism.** The test disables non-Limber early exit throughout the
baseline and every refinement. It computes the full derivative matrix at
the default accuracy. Fourth differences of the five predictions used
for each derivative estimate numerical noise. By default, the step is 2.5%
of a nonzero fiducial magnitude or one tenth of the proposal width at
zero. The shear benchmark supplies absolute photo-z steps of 0.0036,
0.0030, 0.0022 and 0.0034 for source bins 1–4. All steps fit inside the priors.

### Why one full Fisher calculation is enough for this estimate <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and artificially tighten a forecast. Let $`D`$ contain the derivatives of the
predicted data vector with respect to all cosmological and nuisance
parameters. With data covariance $`C`$ and Gaussian-prior precision $`P`$,
the default calculation gives $`F_0=D^{\mathsf T}C^{-1}D+P`$,
$`S=F_0^{-1}`$ and $`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$
denotes the dark-energy pair; taking its 2×2 block from the **full
inverse** $`S`$ includes the marginalization over the other parameters.

The noise model assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathsf T}C^{-1}e_j\rangle`$ to derivative $`j`$, where
$`e_j`$ is the derivative error. To first order the FoM then changes by
$`\delta\ln\mathrm{FoM}\simeq\frac12\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$ and
$`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that variance
shared with the dark-energy pair. Noise therefore matters most in the
derivatives with large weights $`R_j^2\sigma_j^2`$; the test refines only
those selected derivatives at each higher setting.

The estimate treats the derivative errors as centered and uncorrelated.

```math
F_q \simeq F_0 + \mathrm{diag}(a_q), \qquad S_q = F_q^{-1}.
```

Here $`F_0`$ is the full default Fisher matrix, and each entry in
$`a_q`$ is a fourth-difference estimate of the noise for one selected
derivative at setting $`q`$, weighted by the inverse data covariance. The FoM
uses the dark-energy block of $`S_q`$. All refinements reevaluate the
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
The screen reports the three targets of the Result
block and passes only when every target passes.

| Control | Default | Higher | Highest | Highest+1 |
| --- | ---: | ---: | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 | 3 | 4 |
| CosmoLike `integration_accuracy` | 0 | 1 | 2 | 3 |
| CAMB `AccuracyBoost` | 1 | 2 | 3 | 4 |
| CAMB `k_per_logint` | 12 | 50 | 75 | 100 |

Choose `--probe shear` (default) or `--probe 6x2pt`.

### Running the FoM checks <a name="fom_running"></a>

Run from the main `Cocoa/` directory with the Cocoa environment activated.

**Step :one:** Set four OpenMP threads and one BLAS thread per rank.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores \
        OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores \
        OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:** Run the check with two MPI ranks.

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

**Step :three:** Run the ladders behind the Result block, one per probe,
with fresh `--output` folders. Each run writes its rung table to
`fisher/fom_accuracy.tsv`. The commands below use the macOS launcher; on
Linux, use the `mpirun` options of Step :two:.

- shear

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/desy1xplanck/tests/check_fom_convergence.py --mpi \
        --probe shear --ladder joint \
        --output projects/desy1xplanck/chains/fom_ladder/shear

- 6×2pt

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/desy1xplanck/tests/check_fom_convergence.py --mpi \
        --probe 6x2pt --ladder radial_then_joint \
        --output projects/desy1xplanck/chains/fom_ladder/6x2pt

## Appendix <a name="appendix"></a>

## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

The snapshot-protection mechanism is described in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen).
This project's `frozen/` holds:

| `frozen/` entry | holds |
|---|---|
| `frozen_config_example{1,2,2_2x2pt}.py` | the complete cobaya configuration as a yaml string, plus the exact evaluation point |
| `data/` | the tests' own copy of the data vectors, covariance, n(z), and masks, plus the generated synthetic and TATT vectors (below) and the seven baryonic-feedback drift vectors |
| `reference_chi2.json` | the six reference χ² values (three configurations, each with NLA and TATT) |
| `nmodels_example2.npz` | the stored points and high-accuracy vectors of the [N-random-models check](#nmodels_check), written by `--nmodels` |
| `emulator_precision/` | broad (`prior_50.txt`) and focused (`focused_25.txt`) cosmology tables; no test reads them (the hybrid-emulator test reads its tables from `fisher_reference/`) |
| `EXAMPLE_EVALUATE{1,2}.yaml` | snapshots kept only so a human can diff how the live examples drifted since the freeze |

This project's shipped data vector is real data, and the example
cosmology is not its best fit, so the $\chi^2$ there sits far from the
minimum. Every variant therefore evaluates against a data vector
generated at the fiducial point when the snapshot was created
([why a $\chi^2$ away from its minimum cannot be compared](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)):
`frozen/data/synthetic_desy1xplanck.dataset` (default NLA model) for
the NLA tests and `frozen/data/tatt_desy1xplanck.dataset` (TATT
model) for the TATT tests. Both come from the 6x2pt model, whose
full-length vector serves every probe.

## :interrobang: FAQ: Why does the non-Limber galaxy clustering use separable growth? <a name="gg_growth_fix"></a>

Below $\ell = 150$ cosmolike's `C_cl_tomo` computes

$$C_\ell = C_\ell^{\rm FFTLog}(P_{\rm lin}) + C_\ell^{\rm Limber}(P_\delta) - C_\ell^{\rm Limber}(P_{\rm lin}),$$

an exact FFTLog projection of the linear power spectrum plus, in the
Limber approximation, what linear theory misses. Where the Limber
approximation holds (high $\ell$) the first and third terms must
converge to the same number and cancel, leaving the Limber
$C_\ell^{gg}$. The FFTLog term needs separable growth: for each lens
bin it projects $\left(D(a)/D(a_{\rm piv})\right)^2 P_{\rm lin}(k, a_{\rm piv})$,
with $a_{\rm piv} = 1/(1+\bar z)$ at the bin's mean redshift, and the
subtracted Limber term uses the same separable spectrum. CAMB's
$P_{\rm lin}(k, z)$ has scale-dependent growth (massive neutrinos);
subtracting it instead would leave a residual that never cancels and
would offset every $C_\ell^{gg}$ below the switch to Limber. The
snapshot's reference vectors are computed with the matched terms.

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
six new reference $\chi^2$ values, and rewrites the manifest. The
deletion removes the baryonic-feedback drift vectors too, so the drift
tests have no inputs until the next step. It keeps the stored vectors of the
[N-random-models check](#nmodels_check) (`frozen/nmodels_example2.npz`);
regenerate those with `--nmodels` when that check asks for it. No step
writes `frozen/emulator_precision/`, so `--overwrite` removes it.

**Step :three:**: add the baryonic-feedback drift vectors back

    python ./projects/desy1xplanck/tests/generate_frozen_reference.py --baryons

It stores one default-settings vector per feedback method and re-pins
the manifest. Review the printed $\chi^2$ values against the old
references before committing: they define what every later test run
compares against.
