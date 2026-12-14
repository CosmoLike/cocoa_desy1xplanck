#!/bin/bash
# Frozen fiducial checks; sourced after run_end_to_end.sh prepares the run.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

if begin_stage 3 "fiducial checks"; then
  STEP_THREADS="${THREADS:?}"
  FILTER="not TestNativeIntegrationAccuracy"
  FILTER="${FILTER:?} and not TestFocusedNativeAccuracy"
  FILTER="${FILTER:?} and not TestFocusedFullAccuracy"
  FILTER="${FILTER:?} and not focused_native_accuracy"
  FILTER="${FILTER:?} and not TestCfastptVsFastptSweep"
  FILTER="${FILTER:?} and not TestHybridEmulator"
  FILTER="${FILTER:?} and not nmodels"
  FILTER="${FILTER:?} and not e5"
  run_step fiducial_pytest "${RANKS:?}" -m pytest \
    --mpi-classes \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}" -k "${FILTER:?}" --install-records \
    || warning "TEST FAILED: fiducial_pytest"

  run_step fastpt_default "${RANKS:?}" -m pytest \
    --mpi-fastpt \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}/test_matter_power.py::TestCfastptVsFastptSweep" --install-records \
    || warning "TEST FAILED: fastpt_default"

  run_step fastpt_high "${RANKS:?}" -m pytest \
    --mpi-fastpt \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}/test_matter_power.py::TestCfastptVsFastptSweep" --high=1 --install-records \
    || warning "TEST FAILED: fastpt_high"

  run_step photoz_figures 1 \
    "${DATA_VECTOR_DIR:?}/generate_photoz_convention_figure.py" \
    --output-dir "${RUN_FIGURES_DIR:?}" \
    || warning "TEST FAILED: photoz_figures"

  run_step scale_cut_figure 1 \
    "${DATA_VECTOR_DIR:?}/test_scale_cut_diagnostics.py" \
    --plot "${RUN_FIGURES_DIR:?}/scale_cut_responses.png" \
    || warning "TEST FAILED: scale_cut_figure"

  run_step nonlinear_figure 1 "${DATA_VECTOR_DIR:?}/test_matter_power.py" \
    --redraw "${RUN_FIGURES_DIR:?}" \
    || warning "TEST FAILED: nonlinear_figure"

  run_step ee2_benchmark 1 "${DATA_VECTOR_DIR:?}/test_matter_power.py" \
    --ee2-benchmark "${RUN_DIR:?}/ee2_modifications" \
    --install \
    || warning "TEST FAILED: ee2_benchmark"
fi
unset -v FILTER
