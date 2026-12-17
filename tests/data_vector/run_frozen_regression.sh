#!/bin/bash
# ------------------------------------------------------------------------------
# run_frozen_regression.sh: the frozen-regression and likelihood checks
# of the desy1xplanck end-to-end test run. It asks whether the data
# vectors still match the frozen snapshot, runs the FAST-PT sweeps, and
# draws the photo-z, scale-cut and HMCode2020 against EE2 figures. It
# reads the working copies, so in a full run it comes after the
# numerical accuracy part has written its selections. Its stage:
#   3  fiducial checks: pytest, FAST-PT, photo-z, HMCode2020 against EE2
#
# Sourced by run_end_to_end.sh, which first sets up everything the steps
# need: the options, the run folder, the working copies and the helpers
# (run_step, begin_stage, ...). Its header explains the options and the
# words step, stage, setup step and test, progress.txt and run folder.
# ------------------------------------------------------------------------------
# This file holds only the steps of one part; run_end_to_end.sh sets
# RUN_DIR before it sources this part.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

if begin_stage 3 "fiducial checks"; then
  STEP_THREADS="${THREADS:?}"
  # -k FILTER: pytest keeps only the checks whose names match none of
  # these words: the long accuracy, hybrid-emulator, N-models and E5
  # checks, and the FAST-PT sweep, which the two steps below run
  FILTER="not TestNativeIntegrationAccuracy"
  FILTER="${FILTER:?} and not TestFocusedNativeAccuracy"
  FILTER="${FILTER:?} and not TestFocusedFullAccuracy"
  FILTER="${FILTER:?} and not focused_native_accuracy"
  FILTER="${FILTER:?} and not TestCfastptVsFastptSweep"
  FILTER="${FILTER:?} and not TestHybridEmulator"
  FILTER="${FILTER:?} and not nmodels"
  FILTER="${FILTER:?} and not e5"
  # The pytest options of this part. tests/conftest.py defines
  # --mpi-classes and --mpi-fastpt; shared_test_units/harness.py of
  # cosmolike_core defines --install-records and --high.
  #   - --mpi-classes: each MPI rank runs only its share of the selected
  #     checks; checks that share one setup go to the same rank. Rank 0
  #     prints the share of each rank ("Fiducial tests per rank: [...]").
  #   - -o addopts=: replace the addopts line of tests/pytest.ini
  #     (-v -s -p no:cacheprovider) by nothing, so only the options
  #     written here apply. For each passing check, pytest prints:
  #     without it -> the check's name, its report and PASSED (-v -s)
  #     with it    -> one dot (-q)
  #   - --install-records: the checks that save their printed values
  #     (photo-z conventions, non-Limber stencil noise, FAST-PT sweeps,
  #     HMCode2020 against EE2 tables) write the published copy; in a
  #     run, that is the run's copy of tests/. For the record of the
  #     FAST-PT sweeps:
  #     with it    -> RUN/tests/data_vector/figures/fastpt_grid_comparison.json
  #     without it -> RUN/test_records/fastpt_grid_comparison.json
  run_step fiducial_pytest "${RANKS:?}" -m pytest \
    --mpi-classes \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}" -k "${FILTER:?}" --install-records \
    || warning "TEST FAILED: fiducial_pytest"

  # --mpi-fastpt: the ranks split the FAST-PT probes and points among
  # them; rank 0 reports the sweep and writes its record. Only one of
  # --mpi-classes and --mpi-fastpt may be given.
  run_step fastpt_default "${RANKS:?}" -m pytest \
    --mpi-fastpt \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}/test_matter_power.py::TestCfastptVsFastptSweep" --install-records \
    || warning "TEST FAILED: fastpt_default"

  # --high=1: the FAST-PT comparison again at the HIGH_ACCURACY settings
  run_step fastpt_high "${RANKS:?}" -m pytest \
    --mpi-fastpt \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}/test_matter_power.py::TestCfastptVsFastptSweep" --high=1 --install-records \
    || warning "TEST FAILED: fastpt_high"

  # the photo-z figures and the shear responses at the frozen fiducial
  run_step photoz_figures 1 \
    "${DATA_VECTOR_DIR:?}/generate_photoz_convention_figure.py" \
    --output-dir "${RUN_FIGURES_DIR:?}" \
    || warning "TEST FAILED: photoz_figures"

  run_step scale_cut_figure 1 \
    "${DATA_VECTOR_DIR:?}/test_scale_cut_diagnostics.py" \
    --plot "${RUN_FIGURES_DIR:?}/scale_cut_responses.png" \
    || warning "TEST FAILED: scale_cut_figure"

  # the HMCode2020 against EE2 figure, from the tables of fiducial_pytest
  run_step nonlinear_figure 1 "${DATA_VECTOR_DIR:?}/test_matter_power.py" \
    --redraw "${RUN_FIGURES_DIR:?}" \
    || warning "TEST FAILED: nonlinear_figure"

  # the EE2 modification benchmark against the unmodified EE2 code (boost
  # timing within this rank's CPU allocation)
  run_step ee2_benchmark 1 "${DATA_VECTOR_DIR:?}/test_matter_power.py" \
    --ee2-benchmark "${RUN_DIR:?}/ee2_modifications" \
    --install \
    || warning "TEST FAILED: ee2_benchmark"
fi
unset -v FILTER
