#!/bin/bash
# ------------------------------------------------------------------------------
# check_end_to_end.sh: the cheap checks of the desy1xplanck end-to-end run,
# to run before a long run_end_to_end.sh job:
# the run scripts parse, every Python script of the run answers --help,
# the steps that have a no-model mode run it, and the plot scripts draw
# the committed records.
#
# Sourced, never executed, from the Cocoa/ folder after
# `source start_cocoa.sh`:
#
#   source projects/desy1xplanck/tests/data_vector/check_end_to_end.sh
#
# It writes only into projects/desy1xplanck/chains/data_vector_tests/check-<date>/;
# each check writes logs/check-<n>.log there.
# ------------------------------------------------------------------------------

# sourced only: executed, the return lines would not stop it (exit does)
if [ "${BASH_SOURCE[0]}" = "${0}" ]; then
  pfail 'SOURCE (run it with source, not bash)'
  exit 1
fi

# prologue of every installation script: load Cocoa, check its flags
if [ -z "${ROOTDIR:-}" ]; then
  source start_cocoa.sh || { pfail 'ROOTDIR'; return 1; }
fi

( source "${ROOTDIR:?}/installation_scripts/flags_check.sh" ) || return 1;

# the project this script tests; change this line to port the scripts
PROJECT_DIR="projects/desy1xplanck"

# every path below is relative to Cocoa/
if [ ! -d "${PROJECT_DIR:?}/tests" ]; then
  pfail 'PROJECT_DIR (source this script from the Cocoa/ folder)'
  unset -v PROJECT_DIR
  return 1
fi

# unset_env_vars: forget the variables this script defines
unset_env_vars () {
  unset -v PYTHON TESTS_DIR DATA_VECTOR_DIR FIGURES_DIR CORE_DIR
  unset -v CHECK_DIR YAMLS CHECK_COUNT FAILURES SCRIPT PROBE TESTS
  unset -v LONG_CLASSES UNITS STORE_UNITS END_STATUS
}

# unset_env_funcs: forget the functions this script defines
unset_env_funcs () {
  unset -f error check unset_env_vars unset_env_funcs
}

# unset_all [STATUS]: the full cleanup; returns STATUS (default 0)
unset_all () {
  unset_env_vars
  unset_env_funcs
  # PROJECT_DIR is set before unset_env_vars first runs, so it is
  # forgotten here, at the very end
  unset -v PROJECT_DIR
  unset -f unset_all
  return "${1:-0}"
}

# error MESSAGE: fail_script_msg, then the full cleanup
error () {
  fail_script_msg "$(basename "${BASH_SOURCE[0]}")" "${1}"
  unset_all || return 1
}

# check runs one quick check and counts the result. It adds one to
# CHECK_COUNT, runs the command with a few test settings, and writes all
# of the command's output to its own log file, logs/check-N.log. When the
# command fails, check prints the log's path and adds one to FAILURES;
# the script goes on with the next check, and its last line reports the
# totals. The command runs in a subshell (a copy of the shell), so the
# settings exported for it disappear when it ends.
# Arguments: the command and its arguments, for example
#   check "${PYTHON:?}" script.py --help
check () {
  local LOG

  CHECK_COUNT=$((CHECK_COUNT + 1))

  LOG="${CHECK_DIR:?}/logs/check-${CHECK_COUNT}.log"

  if ! (
      export OMP_NUM_THREADS=4
      # Give BLAS and NumExpr one thread each, as in the batch job.
      # The limits must be in place before Python imports NumPy.
      export OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1
      export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

      # Pytest can initialize MPI during collection, before any test runs.
      # These direct Python calls have no mpirun to supply the Linux
      # transport options used by run_end_to_end.sh.
      if [ "$(uname -s)" = "Linux" ]; then
        unset OMPI_MCA_btl_tcp_if_include
        export OMPI_MCA_pml=ob1 OMPI_MCA_btl=vader,tcp,self
      fi

      export COBAYA_NOMPI=1
      export COCOA_TEST_YAMLS="${YAMLS:?}"
      "$@"
    ) > "${LOG:?}" 2>&1; then
    echo "   CHECK ${CHECK_COUNT} FAILED: $*"
    echo "     log: \${ROOTDIR}/${LOG}"
    FAILURES=$((FAILURES + 1))
  fi
}

# ------------------------------------------------------------------------------
# PLACEMENT AND CHECK FOLDER ---------------------------------------------------
# ------------------------------------------------------------------------------

unset_env_vars || return 1

PYTHON="${ROOTDIR:?}/.local/bin/python"

TESTS_DIR="${PROJECT_DIR:?}/tests"

DATA_VECTOR_DIR="${TESTS_DIR:?}/data_vector"

FIGURES_DIR="${DATA_VECTOR_DIR:?}/figures"

CORE_DIR="external_modules/code/cosmolike_core"

# Each check run keeps its own logs, even within the same minute.
CHECK_DIR="${PROJECT_DIR:?}/chains/data_vector_tests/check-$(date +%m%d-%H%M)"
CHECK_COUNT=1
while [ -e "${CHECK_DIR:?}" ]; do
  CHECK_COUNT=$((CHECK_COUNT + 1))
  CHECK_DIR="${PROJECT_DIR:?}/chains/data_vector_tests/check-$(date +%m%d-%H%M)"
  CHECK_DIR="${CHECK_DIR}-${CHECK_COUNT}"
done

mkdir -p "${CHECK_DIR:?}/logs" || { error "MKDIR ${CHECK_DIR}"; return 1; }

# the checks read a copy of the baseline yamls (COCOA_TEST_YAMLS)
YAMLS="${CHECK_DIR:?}/yamls"

cp -R "${TESTS_DIR:?}/baseline_yamls" "${YAMLS:?}" \
  || { error "CP FOLDER baseline_yamls on ${YAMLS}"; return 1; }

CHECK_COUNT=0

FAILURES=0

echo "CHECK FOLDER: \${ROOTDIR}/${CHECK_DIR}"

# ------------------------------------------------------------------------------
# THE RUN SCRIPTS PARSE -------------------------------------------------------
# ------------------------------------------------------------------------------
# run_end_to_end.sh sources four part scripts (numerical accuracy,
# frozen regression, hybrid-emulator test, FoM convergence). bash -n
# reads a script and reports syntax errors without running any of it.

check /bin/bash -n "${CORE_DIR:?}/shared_test_units/run_joint_refinement.sh"

for SCRIPT in run_end_to_end.sh run_numerical_accuracy.sh \
    run_frozen_regression.sh run_hybrid_emulator.sh run_nmodels.sh \
    run_fom_convergence.sh run_fisher_summaries.sh run_bias_study.sh \
    publish_run.sh \
    run_uofa.sbatch; do
  check /bin/bash -n "${DATA_VECTOR_DIR:?}/${SCRIPT:?}"
done

for SCRIPT in compare_emulator_camb.py check_fom_convergence.py \
    data_vector/accuracy_run.py data_vector/apply_selected_settings.py \
    data_vector/nonlimber_joint_refinement.py; do
  check "${PYTHON:?}" "${TESTS_DIR:?}/${SCRIPT:?}" \
    --help
done

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/accuracy_run.py" baseline

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/accuracy_run.py" check

check env PYTHONPATH="${PWD}/${CORE_DIR:?}:${PYTHONPATH:-}" \
  "${PYTHON:?}" -m pytest \
  -o addopts= \
  -p no:cacheprovider \
  -q \
  "${CORE_DIR:?}/shared_test_units/tests/test_fisher_and_nonlimber.py" \
  "${CORE_DIR:?}"/shared_test_units/tests/test_survey_*.py

check "${PYTHON:?}" -m pytest \
  --collect-only \
  -o addopts= \
  -p no:cacheprovider \
  -q \
  "${DATA_VECTOR_DIR:?}"

printf 'Checks    %s checked, %s passed, %s failed\n' "${CHECK_COUNT}" \
  "$((CHECK_COUNT - FAILURES))" "${FAILURES}"

END_STATUS=0

if [ "${FAILURES}" != 0 ]; then
  END_STATUS=1
fi

# The status of the last command is the status of the sourced script:
# unset_all forgets everything defined here and returns END_STATUS.
unset_all "${END_STATUS}"
