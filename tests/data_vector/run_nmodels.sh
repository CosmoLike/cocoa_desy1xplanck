#!/bin/bash
# The primary live 6x2pt example: 25 Fisher-region and 50 broad joint rows.
# Sourced inside stage 4 after the survey points and working YAMLs exist.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

run_step nmodels_prepare 1 "${CORE_DIR:?}/shared_test_units/survey_reporting.py" nmodels \
  prepare \
  --project "${PROJECT_DIR:?}" \
  --label 6x2pt \
  --run "${RUN_DIR:?}" \
  || { error "STEP FAILED: nmodels_prepare"; return 1; }

run_step nmodels "${RANKS:?}" "${CORE_DIR:?}/shared_test_units/survey_reporting.py" nmodels \
  measure \
  --project "${PROJECT_DIR:?}" \
  --label 6x2pt \
  --run "${RUN_DIR:?}" \
  --mpi || warning "TEST FAILED: nmodels"
