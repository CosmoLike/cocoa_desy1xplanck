#!/bin/bash
# Sourced by run_end_to_end.sh after the run folder and helpers exist.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi
if begin_stage 7 "hybrid-emulator test: EMUL2 against CAMB"; then
  STEP_THREADS="${THREADS:?}"
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  run_step benchmark_prepare 1 "${CORE_DIR:?}/shared_test_units/survey_benchmarks.py" \
    prepare \
    --project "${PROJECT_DIR:?}" \
    --run "${RUN_ABS:?}" \
    || { error "STEP FAILED: benchmark_prepare"; return 1; }
  run_step emulator_shear "${RANKS:?}" "${TESTS_DIR:?}/compare_emulator_camb.py" \
    --benchmark-root "${RUN_ABS:?}/tests/fisher_reference" \
    --probe shear \
    --mpi \
    --advisory \
    --output "${RUN_ABS:?}/e5_shear" \
    || warning "TEST FAILED: emulator_shear"
  run_step emulator_6x2pt "${RANKS:?}" "${TESTS_DIR:?}/compare_emulator_camb.py" \
    --benchmark-root "${RUN_ABS:?}/tests/fisher_reference" \
    --probe 6x2pt \
    --mpi \
    --advisory \
    --output "${RUN_ABS:?}/e5_6x2pt" \
    || warning "TEST FAILED: emulator_6x2pt"
fi
unset -v RUN_ABS
