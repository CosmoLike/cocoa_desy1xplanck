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
  source "${CORE_DIR:?}/shared_test_units/verify_survey_draws.sh" || return 1
  if [ "${WITH_FISHER}" = 1 ]; then
    source "${DATA_VECTOR_DIR:?}/run_fisher_summaries.sh" || return 1
  fi

  run_step survey_draws "${RANKS:?}" "${SURVEY:?}" draw --mpi \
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

  # All ordinary probes share a thread check and a timing step. The score
  # and reference fingerprints include the thread count. On a layout change,
  # repeat the whole group, preserving the draws, Fisher and projection steps.
  if step_done thread_checks_ordinary; then
    if ! "${PYTHON:?}" -c '
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
threads = int(sys.argv[2])
for label in sys.argv[3:]:
    receipt = folder / label / "thread_checks.json"
    contents = receipt.read_text()
    records = json.loads(contents)
    if not records:
        sys.exit(1)
    for row in records:
        if row["threads"] != threads:
            sys.exit(1)
' "${RUN_DATA_VECTOR_DIR:?}/survey_accuracy" "${SURVEY_THREADS:?}" ${CASES:?}; then
      if step_done apply_ordinary; then
        error "SURVEY THREADS CHANGED AFTER APPLY. USE THE ORIGINAL LAYOUT OR A NEW RUN"
        return 1
      fi
      echo "Repeating survey checks, paired times and scores at ${SURVEY_THREADS} threads."
      for PROBE in ${CASES:?}; do
        if step_done "accuracy_${PROBE}"; then
          echo "accuracy_${PROBE} 0" >> "${PROGRESS:?}" || return 1
        fi
      done
      # Write the thread marker last so an interrupted reset is safe to repeat.
      printf '%s 0\n' block_checks_ordinary paired_times_ordinary thread_checks_ordinary \
        >> "${PROGRESS:?}" || return 1
    fi
  fi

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

  # Compare the ordinary N-models setting after applying the selected controls.
  source "${CORE_DIR:?}/shared_test_units/run_joint_refinement.sh" || return 1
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
