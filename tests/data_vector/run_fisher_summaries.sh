#!/bin/bash
# Run-local LCDM Fisher references for the observed probe combinations.
# Sourced in stage 1 by run_numerical_accuracy.sh, with --with-fisher.
# For each probe label, fisher_prepare_<label> (survey_reporting.py fisher of
# shared_test_units/) writes the label's case of accuracy_run.py as a
# benchmark yaml, RUN/survey_fisher/<label>_benchmark.yaml; then
# fisher_summary_lcdm_<label> computes its Fisher matrix into
# RUN/survey_fisher/<label>/.

if [ "${WITH_FISHER:?}" = 1 ]; then
  # the run folder as an absolute path, with symbolic links resolved
  # (pwd -P); $(...) runs the cd in a subshell, so this shell stays in
  # Cocoa/
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  for LABEL in shear shear_tatt 3x2pt 3x2pt_tatt 6x2pt 6x2pt_tatt; do
    CONFIG="${RUN_ABS:?}/survey_fisher/${LABEL}_benchmark.yaml"
    OUTPUT="${RUN_ABS:?}/survey_fisher/${LABEL}"
    # ${LABEL%_tatt}: LABEL without a trailing _tatt (% removes the
    # shortest matching ending); a label without it stays as it is:
    #   shear_tatt -> shear     6x2pt_tatt -> 6x2pt     3x2pt -> 3x2pt
    PROBE="${LABEL%_tatt}"
    run_step "fisher_prepare_${LABEL}" 1 \
      "${CORE_DIR:?}/shared_test_units/survey_reporting.py" fisher \
      --project "${PROJECT_DIR:?}" \
      --case "${LABEL}" \
      --output "${CONFIG}" \
      || { error "STEP FAILED: fisher_prepare_${LABEL}"; return 1; }
    run_step "fisher_summary_lcdm_${LABEL}" "${RANKS:?}" \
      "${DATA_VECTOR_DIR:?}/survey_fisher_planck.py" \
      --mpi \
      --configuration "${CONFIG}" \
      --output "${OUTPUT}" \
      --probe "${PROBE}" \
      || { error "STEP FAILED: fisher_summary_lcdm_${LABEL}"; return 1; }
  done
fi
unset -v LABEL CONFIG OUTPUT PROBE
unset -v RUN_ABS
