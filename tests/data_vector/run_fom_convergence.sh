#!/bin/bash
# Sourced by run_end_to_end.sh after the run folder and helpers exist.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi
if begin_stage 8 "FoM convergence"; then
  STEP_THREADS="${THREADS:?}"
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  run_step benchmark_prepare 1 "${CORE_DIR:?}/shared_test_units/survey_benchmarks.py" \
    prepare \
    --project "${PROJECT_DIR:?}" \
    --run "${RUN_ABS:?}" \
    || { error "STEP FAILED: benchmark_prepare"; return 1; }
  run_step fom_shear "${RANKS:?}" "${TESTS_DIR:?}/check_fom_convergence.py" \
    --benchmark-root "${RUN_ABS:?}/tests/fisher_reference" \
    --mpi \
    --probe shear \
    --output "${RUN_ABS:?}/fom_shear" \
    || warning "TEST FAILED: fom_shear"
  run_step fom_6x2pt "${RANKS:?}" "${TESTS_DIR:?}/check_fom_convergence.py" \
    --benchmark-root "${RUN_ABS:?}/tests/fisher_reference" \
    --mpi \
    --probe 6x2pt \
    --output "${RUN_ABS:?}/fom_6x2pt" \
    || warning "TEST FAILED: fom_6x2pt"
fi
unset -v RUN_ABS
