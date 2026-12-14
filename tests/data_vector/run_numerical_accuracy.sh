#!/bin/bash
# Sourced by run_end_to_end.sh. One output folder holds each probe's points,
# numerical controls, prediction distances and figures across the stages.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

SURVEY="${DATA_VECTOR_DIR:?}/accuracy_run.py"
GENERATE="${TESTS_DIR:?}/generate_frozen_reference.py"
ACCURACY="${DATA_VECTOR_DIR:?}/test_accuracy.py"
STEP_THREADS="${THREADS:?}"

if begin_stage 1 "samples"; then
  if [ "${WITH_FISHER}" = 1 ]; then
    source "${DATA_VECTOR_DIR:?}/run_fisher_summaries.sh" || return 1
  fi

  run_step survey_draws 1 "${SURVEY:?}" draw \
    || { error "STEP FAILED: survey_draws"; return 1; }
fi

if begin_stage 2 "integration and projection accuracy"; then
  source "${DATA_VECTOR_DIR:?}/run_bias_study.sh" || return 1
  GROUP="ordinary"
  CASES="shear 3x2pt 2x2pt 6x2pt"
  CASES="${CASES:?} shear_tatt 3x2pt_tatt 2x2pt_tatt 6x2pt_tatt"

  for PROBE in ${CASES:?}; do
    run_step "projections_${PROBE:?}" "${RANKS:?}" "${SURVEY:?}" \
      projections \
      --probe "${PROBE:?}" \
      --mpi || { error "STEP FAILED: projections_${PROBE}"; return 1; }
  done

  run_step "thread_checks_${GROUP:?}" "${RANKS:?}" "${SURVEY:?}" \
    preflight \
    --group "${GROUP:?}" \
    --mpi || { error "STEP FAILED: thread checks"; return 1; }

  run_step "block_checks_${GROUP:?}" "${RANKS:?}" "${SURVEY:?}" \
    blocks \
    --group "${GROUP:?}" \
    --mpi || { error "STEP FAILED: probe blocks"; return 1; }

  run_step "paired_times_${GROUP:?}" "${RANKS:?}" "${SURVEY:?}" \
    timing \
    --group "${GROUP:?}" \
    --mpi || { error "STEP FAILED: paired timings"; return 1; }

  for PROBE in ${CASES:?}; do
    run_step "accuracy_${PROBE:?}" "${RANKS:?}" "${SURVEY:?}" \
      scores \
      --probe "${PROBE:?}" \
      --mpi \
      ${RECOMPUTE_OPTION} \
      || { error "STEP FAILED: accuracy_${PROBE}"; return 1; }
  done

  run_step "apply_${GROUP:?}" 1 "${SURVEY:?}" \
    apply \
    --group "${GROUP:?}" \
    || { error "STEP FAILED: apply_${GROUP}"; return 1; }
fi

if begin_stage 4 "N-random-models check"; then
  source "${DATA_VECTOR_DIR:?}/run_nmodels.sh" || return 1
fi

if begin_stage 6 "ΛCDM and w0wa"; then
  GROUP="w0wa"
  CASES="w0wa_shear w0wa_6x2pt"

  for PROBE in ${CASES:?}; do
    run_step "projections_${PROBE:?}" "${RANKS:?}" "${SURVEY:?}" \
      projections \
      --probe "${PROBE:?}" \
      --mpi || { error "STEP FAILED: projections_${PROBE}"; return 1; }
  done

  run_step "thread_checks_${GROUP:?}" "${RANKS:?}" "${SURVEY:?}" \
    preflight \
    --group "${GROUP:?}" \
    --mpi || { error "STEP FAILED: thread checks"; return 1; }

  run_step "block_checks_${GROUP:?}" "${RANKS:?}" "${SURVEY:?}" \
    blocks \
    --group "${GROUP:?}" \
    --mpi || { error "STEP FAILED: probe blocks"; return 1; }

  run_step "paired_times_${GROUP:?}" "${RANKS:?}" "${SURVEY:?}" \
    timing \
    --group "${GROUP:?}" \
    --mpi || { error "STEP FAILED: paired timings"; return 1; }

  for PROBE in ${CASES:?}; do
    run_step "accuracy_${PROBE:?}" "${RANKS:?}" "${SURVEY:?}" \
      scores \
      --probe "${PROBE:?}" \
      --mpi \
      ${RECOMPUTE_OPTION} \
      || { error "STEP FAILED: accuracy_${PROBE}"; return 1; }
  done

  run_step w0wa_native_post "${RANKS:?}" "${SURVEY:?}" \
    native-post \
    --group w0wa \
    --mpi \
    ${RECOMPUTE_OPTION} \
    || { error "STEP FAILED: native postprocessing"; return 1; }

  run_step "apply_${GROUP:?}" 1 "${SURVEY:?}" \
    apply \
    --group "${GROUP:?}" \
    || { error "STEP FAILED: apply_${GROUP}"; return 1; }
fi

if begin_stage 5 "complete-model costs"; then
  if [ "${STOP_STAGE:?}" -lt 6 ]; then
    run_step paired_summary_ordinary "${RANKS:?}" "${SURVEY:?}" \
      table \
      --group ordinary \
      --mpi || warning "TEST FAILED: paired_summary_ordinary"

    run_step survey_costs_ordinary "${RANKS:?}" "${SURVEY:?}" \
      cost \
      --group ordinary \
      --mpi || warning "TEST FAILED: survey_costs_ordinary"
  else
    run_step paired_summary "${RANKS:?}" "${SURVEY:?}" \
      table \
      --mpi || warning "TEST FAILED: paired_summary"

    run_step survey_costs "${RANKS:?}" "${SURVEY:?}" \
      cost \
      --mpi || warning "TEST FAILED: survey_costs"
  fi
fi

if begin_stage 9 "accuracy figures"; then
  run_step survey_figures 1 "${SURVEY:?}" plot \
    || warning "TEST FAILED: survey_figures"
fi

unset -v SURVEY GENERATE ACCURACY GROUP CASES PROBE
