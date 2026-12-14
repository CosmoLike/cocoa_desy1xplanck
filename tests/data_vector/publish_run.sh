#!/bin/bash
# ------------------------------------------------------------------------------
# publish_run.sh: copy the records of a finished desy1xplanck end-to-end run into
# tests/ (the developer's step after run_end_to_end.sh).
#
# Sourced, never executed, from the Cocoa/ folder after
# `source start_cocoa.sh`:
#
#   source projects/desy1xplanck/tests/data_vector/publish_run.sh RUN_FOLDER
#
# It publishes the run's records, figures and reference-store entries,
# copies the run's working yamls into tests/baseline_yamls/, and lists the
# changed files. Review them with git diff before committing.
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
  unset -v RUN_DIR TESTS_DIR PYTHON PROBE
}

# unset_env_funcs: forget the functions this script defines
unset_env_funcs () {
  unset -f error unset_env_vars unset_env_funcs
}

# unset_all: the full cleanup
unset_all () {
  unset_env_vars
  unset_env_funcs
  # PROJECT_DIR is set before unset_env_vars first runs, so it is
  # forgotten here, at the very end
  unset -v PROJECT_DIR
  unset -f unset_all
}

# error MESSAGE: fail_script_msg, then the full cleanup
error () {
  fail_script_msg "$(basename "${BASH_SOURCE[0]}")" "${1}"
  unset_all || return 1
}

# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------

unset_env_vars || return 1

# ${1:-} is the first argument of source (empty when none is given)
RUN_DIR="${1:-}"

if [ -z "${RUN_DIR}" ]; then
  error "NO RUN FOLDER GIVEN"
  return 1
fi

# a run folder of run_end_to_end.sh holds tests/ (the records) and yamls/
if [ ! -d "${RUN_DIR:?}/tests" ]; then
  error "NOT A RUN FOLDER: ${RUN_DIR}"
  return 1
fi

if [ ! -d "${RUN_DIR:?}/yamls" ]; then
  error "NO WORKING YAMLS: ${RUN_DIR}/yamls"
  return 1
fi

TESTS_DIR="${PROJECT_DIR:?}/tests"

PYTHON="${ROOTDIR:?}/.local/bin/python"

# Raw paired timing files stay in the run folder.
"${PYTHON:?}" "${TESTS_DIR:?}/data_vector/accuracy_run.py" publish \
  --run "${RUN_DIR:?}" || { error "PUBLISH ${RUN_DIR}"; return 1; }

# git status --short lists the changed files, one per line
git -C "${PROJECT_DIR:?}" status --short tests \
  || { error "GIT STATUS ${TESTS_DIR}"; return 1; }

echo "REVIEW WITH: git -C ${PROJECT_DIR} diff -- tests"

unset_all
