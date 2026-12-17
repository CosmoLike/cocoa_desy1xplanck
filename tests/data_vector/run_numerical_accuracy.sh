#!/bin/bash
# ------------------------------------------------------------------------------
# run_numerical_accuracy.sh: the numerical accuracy part of the
# desy1xplanck end-to-end test run. It asks whether the numerical settings
# of the yamls (integration, projection and grid settings) are accurate
# enough, and writes the chosen settings into the working copies. Most
# steps run accuracy_run.py, the project's inputs to the shared survey
# accuracy test (shared_test_units/survey_accuracy.py of cosmolike_core):
# at 25 focused points (drawn from the saved Fisher region) and 25 broad
# points (drawn from the priors) it scores each candidate setting by
# delta chi2 = delta^T C^-1 delta against a refined reference, with C
# the survey covariance. One output folder per probe,
# RUN/tests/data_vector/survey_accuracy/<probe>/, holds its points,
# settings, prediction distances and figures across the stages. Its
# stages, in the order they run:
#   1  samples: the Fisher summaries (with --with-fisher) and the points
#   2  integration and projection accuracy: the bias study, then for the
#      ordinary probes the candidate settings, their checks, timings and
#      scores, the selection, and the joint refinement
#   4  the N-random-models check
#   6  ΛCDM and w0wa: the same steps for the w0wa probes, then the
#      native postprocessing
#   5  the complete-model cost table
#   9  the figures of these checks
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

# accuracy_run.py: its first argument names the step; this part runs
# draw, projections, preflight, blocks, timing, scores, apply,
# native-post, table, cost and plot
SURVEY="${DATA_VECTOR_DIR:?}/accuracy_run.py"
GENERATE="${TESTS_DIR:?}/generate_frozen_reference.py"
ACCURACY="${DATA_VECTOR_DIR:?}/test_accuracy.py"
STEP_THREADS="${THREADS:?}"

if begin_stage 1 "samples"; then
  # On resume, verify_survey_draws.sh (shared_test_units/) checks that
  # the saved points still match the current joint Fisher matrix; when
  # they do not, the run stops and a new run is needed.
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

  # ${CASES:?} is unquoted on purpose: bash splits it at the spaces, so
  # the loop runs once per probe, PROBE = shear, then 3x2pt, and so on
  for PROBE in ${CASES:?}; do
    run_step "projections_${PROBE:?}" "${RANKS:?}" "${SURVEY:?}" \
      projections \
      --probe "${PROBE:?}" \
      --mpi || { error "STEP FAILED: projections_${PROBE}"; return 1; }
  done

  # All ordinary probes share a thread check and a timing step. The score
  # and reference fingerprints include the thread count. On a layout change,
  # repeat the whole group, preserving the draws, Fisher and projection steps.
  #
  # python -c 'TEXT' runs TEXT as a Python program; the words after it
  # become sys.argv[1:]: the survey_accuracy folder, SURVEY_THREADS and
  # the probe labels. It exits with status 1 when the thread_checks.json
  # of a probe is missing or empty, or one of its rows has another
  # thread count. ! inverts that status, so the block below runs when
  # the saved checks do not match this run's layout:
  #   checks at 15 threads, SURVEY_THREADS=15 -> nothing is reset
  #   checks at 5 threads, SURVEY_THREADS=15  -> the checks, timings and
  #     scores of the group run again; the run stops instead when
  #     apply_ordinary has finished
  # printf '%s 0\n' WORDS repeats its format once per word, so it appends
  # "block_checks_ordinary 0", "paired_times_ordinary 0" and
  # "thread_checks_ordinary 0", one line each, to progress.txt.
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
    # the scores of each candidate setting against the reference
    #
    # ${RECOMPUTE_OPTION} is unquoted on purpose, here and in stage 6: it
    # holds no word or one word (read_options in run_end_to_end.sh).
    # Unquoted, an empty value adds no word to the command; quoted, it
    # would add an empty word '' that argparse rejects ("unrecognized
    # arguments"):
    #   RECOMPUTE_OPTION=""                       -> ... scores --probe shear --mpi
    #   RECOMPUTE_OPTION="--recompute-references" -> ... --mpi --recompute-references
    #   "${RECOMPUTE_OPTION}", quoted, with ""    -> ... --mpi ''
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
  #
  # run_joint_refinement.sh (in shared_test_units/ of cosmolike_core,
  # shared by the projects) adds one step, nonlimber_joint: the joint
  # refinement of the non-Limber cap and the integration level
  # (nonlimber_joint_refinement.py), on these final settings. source
  # runs it in this shell, so it uses run_step, PROGRESS and the other
  # names of run_end_to_end.sh. When the step finished in an earlier
  # attempt, it first checks the saved record against these settings:
  #   record matches -> "nonlimber_joint 1" stays; run_step skips the step
  #   record differs -> it appends "nonlimber_joint 0"; the step runs again
  source "${CORE_DIR:?}/shared_test_units/run_joint_refinement.sh" || return 1
fi

if begin_stage 4 "N-random-models check"; then
  source "${DATA_VECTOR_DIR:?}/run_nmodels.sh" || return 1
fi

if begin_stage 6 "ΛCDM and w0wa"; then
  GROUP="w0wa"
  CASES="w0wa_shear w0wa_6x2pt"

  # one step per probe of CASES, as in stage 2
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
    # the scores, as in stage 2 (${RECOMPUTE_OPTION}: see there)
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

# Stage 5 runs after stage 6, so its table and costs can include the w0wa
# probes. With LAST_STAGE=5, stage 6 does not run and only the ordinary
# probes have scores: the steps then take --group ordinary (and other
# step names, so a later run with stage 6 computes the full ones).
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
