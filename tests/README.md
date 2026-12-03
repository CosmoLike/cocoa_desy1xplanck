# Tests

The DES × Planck tests and optional studies are organized as follows.

- [Data-vector and likelihood checks](data_vector/README.md) cover the project
  predictions, frozen inputs and numerical diagnostics.
- [Covariance checks](covariance/README.md) cover forecast assembly and its
  documented component checks. Covariance generation must be compiled.
- <a name="optional_studies"></a>[Optional studies](studies/README.md#optional_studies)
  compare n(z) reconstructions and numerical accuracy, with plots and
  $\Delta\chi^2$ results. Run them separately from the routine tests.

```mermaid
flowchart TD
  A["tests/README.md: run the two sectors"] --> B["data_vector/README.md"]
  A --> C["covariance/README.md"]
  B --> D["data_vector/test_*.py"]
  C --> E["covariance/test_forecast.py"]
  F["generate_frozen_reference.py"] --> G["frozen/ snapshot + manifest_sha256.json"]
  G --> D
  H["cocoa_test_utils.py: binds shared_test_units/"] --> D
  I["Covariance build + live survey adapter"] --> E
```

Read this page first, then the guide of the sector to run. The data-vector
tests read only the frozen snapshot, which `generate_frozen_reference.py`
writes and `manifest_sha256.json` protects, through the shared machinery
that `cocoa_test_utils.py` binds. The covariance tests need the covariance
build and read the live survey adapter in `covariance/`.

The data-vector sector includes the setting-sequence tests
(`data_vector/test_cache_consistency.py`): they change cosmolike
settings in one process, as a notebook does between evaluations, and
compare every result bit for bit with a separate process that saw only
the final settings. A change the loaded data layout cannot follow must
stop with a clear message instead of returning numbers computed from
the earlier settings. The sequences here include the source-bin count
changed under the CMB lensing cross-correlation.

# Table of contents

1. [Running the tests](#running_tests)
2. [Checking the hybrid examples](#hybrid_example_checks)
3. [Slower numerical checks](#slower_checks)

## Running the tests <a name="running_tests"></a>

These steps assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

Run the sectors in separate Python invocations: they initialize different
compiled-library state. Running one project at a time also avoids importing
another project's same-named test helpers.

**Step :one:**: activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: run the data-vector sector.

```bash
python -m pytest ./projects/desy1xplanck/tests/data_vector
```

**Step :three:**: enable covariance generation.

```bash
unset IGNORE_COSMOLIKE_DESXPLANCK_COVARIANCE
```

**Step :four:**: compile the project.

```bash
source ./projects/desy1xplanck/scripts/compile_desy1xplanck.sh
```

**Step :five:**: run the covariance sector.

```bash
python -m pytest ./projects/desy1xplanck/tests/covariance
```

The project must be enabled in `set_installation_options.sh` before
activation. A covariance skip in a deliberately disabled build is expected;
it is not a successful covariance check. Read the sector guide to distinguish
asserted regressions from advisory accuracy reports.

Frozen configurations and inputs are protected by `manifest_sha256.json`.
Do not regenerate references to silence an unexplained failure. The
[data-vector guide](data_vector/README.md#refreeze) documents the deliberate
reference-update procedure and its limits; the covariance sector stores no
reference values.

## Checking the hybrid examples <a name="hybrid_example_checks"></a>

Use the activated `Cocoa/` directory, as in [Running the tests](#running_tests).

Hybrid examples can be checked without sampling:

**Step :one:**: check configuration 1.

```bash
python ./projects/desy1xplanck/min/EXAMPLE_EMUL2_MINIMIZE1.py --check
```

**Step :two:**: check configuration 2.

```bash
python ./projects/desy1xplanck/min/EXAMPLE_EMUL2_MINIMIZE2.py --check
```

## Slower numerical checks <a name="slower_checks"></a>

Two slower numerical checks have their own sections in the data-vector guide:

- [Hybrid-emulator accuracy test](data_vector/README.md#hybrid-emulator-accuracy-test)
  compares the emulated predictions with CAMB at 50 broad and 25 focused
  saved cosmologies, with its plots. It refuses the saved references
  until they are
  [regenerated](data_vector/README.md#fisher_reference_regeneration)
  at the examples' physics.
- [FoM convergence](data_vector/README.md#fom-convergence)
  gives the numerical setting every Fisher forecast uses, measured with
  `--ladder` runs, and a quick screen: the example settings as an MCMC
  runs them, then four settings, passing when each of the three
  estimated Fisher figures of merit changes by less than 1% between the
  last two.
