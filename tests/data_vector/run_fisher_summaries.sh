#!/bin/bash
# Run-local LCDM Fisher references for the observed probe combinations.

if [ "${WITH_FISHER:?}" = 1 ]; then
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  for LABEL in shear shear_tatt 3x2pt 3x2pt_tatt 6x2pt 6x2pt_tatt; do
    CONFIG="${RUN_ABS:?}/survey_fisher/${LABEL}_benchmark.yaml"
    OUTPUT="${RUN_ABS:?}/survey_fisher/${LABEL}"
    PROBE="${LABEL%_tatt}"
    run_step "fisher_prepare_${LABEL}" 1 \
      "${CORE_DIR:?}/shared_test_units/survey_fisher.py" \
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
