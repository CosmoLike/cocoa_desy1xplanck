#!/bin/bash
# Sourced in stage 2. The project's existing free-bias study owns the
# 6x2pt point draw and the matched-cap real-space comparison.

if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

BIAS_OUTPUT="${RUN_DIR:?}/tests/data_vector/survey_bias/6x2pt"
BIAS_SCRIPT="${DATA_VECTOR_DIR:?}/test_nonlimber.py"

run_step bias_preflight 1 "${BIAS_SCRIPT:?}" \
  --bias-study preflight \
  --output "${BIAS_OUTPUT:?}" \
  || { error 'STEP FAILED: bias_preflight'; return 1; }

if [ "${WITH_FISHER:?}" = 1 ]; then
  run_step bias_steps "${RANKS:?}" "${BIAS_SCRIPT:?}" \
    --bias-study steps \
    --output "${BIAS_OUTPUT:?}" \
    --mpi \
    || { error 'STEP FAILED: bias_steps'; return 1; }
  run_step bias_fisher "${RANKS:?}" "${BIAS_SCRIPT:?}" \
    --bias-study fisher \
    --output "${BIAS_OUTPUT:?}" \
    --mpi \
    || { error 'STEP FAILED: bias_fisher'; return 1; }
  run_step bias_points "${RANKS:?}" "${BIAS_SCRIPT:?}" \
    --bias-study points \
    --output "${BIAS_OUTPUT:?}" \
    --mpi \
    || { error 'STEP FAILED: bias_points'; return 1; }
fi

if [ -f "${BIAS_OUTPUT:?}/bias_points.npz" ] && \
    [ -f "${BIAS_OUTPUT:?}/fisher.npz" ]; then
  run_step bias_contours 1 "${BIAS_SCRIPT:?}" \
    --bias-study contours \
    --output "${BIAS_OUTPUT:?}" \
    || { error 'STEP FAILED: bias_contours'; return 1; }
  run_step bias_compare "${RANKS:?}" "${BIAS_SCRIPT:?}" \
    --bias-study compare \
    --output "${BIAS_OUTPUT:?}" \
    --mpi \
    || warning 'TEST FAILED: bias_compare'
  run_step bias_radial "${RANKS:?}" "${BIAS_SCRIPT:?}" \
    --bias-study radial \
    --output "${BIAS_OUTPUT:?}" \
    --mpi \
    || warning 'TEST FAILED: bias_radial'
else
  echo 'Bias comparison deferred: this run has no complete saved Fisher and point inputs.'
fi

unset -v BIAS_OUTPUT BIAS_SCRIPT
