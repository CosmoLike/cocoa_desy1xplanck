#!/bin/bash
# ------------------------------------------------------------------------------
# run_end_to_end.sh: the desy1xplanck end-to-end test run. It runs every step of
# tests/data_vector/README.md in a fixed order and writes only into
# projects/desy1xplanck/chains/data_vector_tests/<run>/.
#
# Sourced, never executed, from the Cocoa/ folder, after
# `source start_cocoa.sh` and the thread exports of Step two of "Running
# the tests" in tests/data_vector/README.md:
#
#   source projects/desy1xplanck/tests/data_vector/run_end_to_end.sh [options]
#
# This file sets up everything the steps share (options, run folder,
# working copies, helpers), runs the checks of stage 0, then sources the
# four part scripts in this order; each holds only its own stages:
#   run_numerical_accuracy.sh  stages 1, 2, 4, 5, 6 and their figures
#   run_frozen_regression.sh   stage 3
#   run_hybrid_emulator.sh     stage 7
#   run_fom_convergence.sh     stage 8 (only with --with-fisher)
# At the end it lists the failed steps and the recommended settings.
#
# check_end_to_end.sh checks the scripts and saved inputs first;
# publish_run.sh copies the records of a finished run into tests/.
#
# Options:
#   --resume DIR            continue run folder DIR (unfinished steps only)
#   --with-fisher           compute the Fisher summaries and FoM screens again
#   --recompute-references  recompute the stored reference vectors
#
# Environment:
#   OMP_NUM_THREADS OpenMP threads per rank of the steps that scale
#                   (required: README, Running the tests, Step two)
#   COCOA_RANKS     MPI ranks for those steps. Defaults to SLURM_NTASKS
#                   in an allocation, or 2 outside Slurm.
#   COCOA_RUN_NAME  optional name for a new run (default: job ID or MMDD-HHMM)
#   LAST_STAGE      last stage to run (9)
#
# Stages:
#   0  checks: baseline yamls, unit tests, w0wa replays
#   1  samples: Fisher summaries, focused redraws and pins
#   2  selections: non-Limber, native, Limber, radial, bias study, grids
#   3  fiducial checks: pytest, FAST-PT, photo-z, HMCode2020 against EE2
#   4  the N-random-models check and its figure
#   5  the complete-model cost diagnostic and its table
#   6  joint w0wa checks for the applicable examples
#   7  hybrid-emulator test: EMUL2 against CAMB
#   8  FoM convergence screens (only with --with-fisher)
#   9  the plots, drawn at the end of the part they belong to
#
# Words used in this file:
#   - step: one command of the run, for example one test script. Each
#     step has a name, and run_step starts it.
#   - stage: a group of steps that belong together (the list above).
#     They run part by part: numerical accuracy (stages 1, 2, 4, 6, 5, 9),
#     frozen regression (3), hybrid emulator (7), FoM (8).
#     LAST_STAGE=N skips every stage numbered above N, wherever it sits.
#   - setup step and test: a setup step prepares something the later
#     steps need (for example a step that writes a choice into the
#     working copies), so its call ends the run when it fails
#     (`|| { error ...; return 1; }`). A test's call only warns
#     (`|| warning ...`): its failure is recorded in summary.txt and the
#     run goes on.
#   - run folder: the folder chains/data_vector_tests/<run>/ that holds
#     everything one run writes: logs/ (the output of each step),
#     progress.txt (the state of each step), yamls/ (the working
#     copies), tests/ (the run's copy of the published records) and
#     summary.txt (one line per step). The RUN FOLDER section explains
#     why each one exists.
#   - working copies: the run's own copies of the baseline yamls; the
#     selection steps write their chosen settings into them.
# When a step fails, error() names it and forgets everything the script
# defined, so nothing stays in the user's shell.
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

# flags_check.sh does not check the conda environment, which gives mpirun
if [ -z "${CONDA_PREFIX:-}" ]; then
  pfail 'CONDA_PREFIX'
  unset -v PROJECT_DIR
  return 1
fi

# every path below is relative to Cocoa/
if [ ! -d "${PROJECT_DIR:?}/tests" ]; then
  pfail 'PROJECT_DIR (source this script from the Cocoa/ folder)'
  unset -v PROJECT_DIR
  return 1
fi

# OMP_NUM_THREADS (threads per rank) is the user's setup step
if [ -z "${OMP_NUM_THREADS:-}" ]; then
  pfail 'OMP_NUM_THREADS'
  unset -v PROJECT_DIR
  return 1
fi

# unset_env_vars: forget the variables this script defines
unset_env_vars () {
  unset -v RESUME WITH_FISHER RECOMPUTE_OPTION
  unset -v PYTHON RANKS THREADS SURVEY_RANKS SURVEY_THREADS
  unset -v STOP_STAGE RUN_NAME TESTS_DIR DATA_VECTOR_DIR CORE_DIR
  unset -v OUTPUT_ROOT RUN_DIR YAMLS
  unset -v PROJECT_COMMIT CORE_COMMIT
  unset -v SUMMARY WORKING_LOG SETTINGS_LOG RUN_TESTS_DIR RUN_DATA_VECTOR_DIR
  unset -v RUN_FIGURES_DIR FISHER_DIR RUN_W0WA_DIR ITEM RECOMPUTED
  unset -v STAGE_REUSED
  unset -v STAGE_NUMBER STAGE_CHECKED STAGE_PASSED STAGE_FAILED STAGE_SECONDS
  unset -v STEP_THREADS PROGRESS MPIRUN PROBE STAGE STEP
  unset -v STATUS STEP_SECONDS FAILED END_STATUS PART_NAME

  # the variables of the part scripts
  unset -v SURVEY FILTER STUDY CASES GROUP ORDINARY_CASES W0WA_CASES
  unset -v GENERATE REGION ACCURACY NONLIMBER SCAN LIMBER BOOST GRID
  unset -v W0WA_SCRIPT TIMING_THREADS CORES COST_RANKS LAUNCHER_TEXT TATT
  unset -v JOINT_MISSING LIMBER_OUT BIAS GRID_OUT COST_POINT SELECTION
  unset -v DIAGNOSTIC EXAMPLE EFFECT POWER LONG_CLASSES
}

# unset_env_funcs: forget the functions this script defines
unset_env_funcs () {
  unset -f error warning read_options revision
  unset -f set_launcher step_environment step_done run_step
  unset -f begin_stage finish_stage display_run_path
  unset -f unset_env_vars unset_env_funcs
}

# unset_all [STATUS]: the full cleanup; returns STATUS (default 0)
unset_all () {
  if [ -n "${STAGE_CHECKED:-}" ]; then
    finish_stage
  fi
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

# warning MESSAGE: warning_script_msg; the run goes on
warning () {
  warning_script_msg "$(basename "${BASH_SOURCE[0]}")" "${1}"
}

# ------------------------------------------------------------------------------
# HELPERS ----------------------------------------------------------------------
# ------------------------------------------------------------------------------

# read_options: store the options in RESUME, WITH_FISHER and
# RECOMPUTE_OPTION. It is a function so that shift consumes its own copy
# of the arguments, never the caller's.
# Arguments: the options, passed as "$@". It returns 1 (failure) when it
# meets an unknown option.
read_options () {
  RESUME=""
  WITH_FISHER=0

  # empty or --recompute-references; unquoted, it is zero or one word
  RECOMPUTE_OPTION=""

  # ${#} is the number of words left
  while [ "${#}" -gt 0 ]; do

    case "${1}" in
      --resume)
        if [ -z "${2:-}" ]; then
          error "--resume NEEDS A FOLDER"
          return 1
        fi
        RESUME="${2:?}"
        shift 2
        ;;
      --with-fisher)
        WITH_FISHER=1
        shift
        ;;
      --recompute-references)
        RECOMPUTE_OPTION="--recompute-references"
        shift
        ;;
      *)
        error "UNKNOWN OPTION: ${1}"
        return 1
        ;;
    esac

  done
}

# display_run_path PATH prints PATH for the terminal, with the Cocoa
# folder written as ${ROOTDIR}. Keep the real file name for I/O. Only
# the terminal uses the short prefix.
#   - ${ROOTDIR%/}: ROOTDIR without its trailing /, when it has one.
#   - ${1#"PREFIX"/}: PATH without PREFIX/ at its start. The quotes make
#     PREFIX match as plain text, not as a glob pattern.
#   - printf '${ROOTDIR}/%s': the single quotes print ${ROOTDIR} as
#     text; %s takes the rest of the path.
# The paths of this script are relative to Cocoa/, so the second case
# adds the prefix too. Example, with ROOTDIR=/home/u/cocoa/Cocoa:
#   /home/u/cocoa/Cocoa/projects/desy1xplanck/chains/data_vector_tests/1211-2310
#      -> ${ROOTDIR}/projects/desy1xplanck/chains/data_vector_tests/1211-2310
#   projects/desy1xplanck/chains/data_vector_tests/1211-2310 (or ./projects/...)
#      -> ${ROOTDIR}/projects/desy1xplanck/chains/data_vector_tests/1211-2310
#   /tmp/1211-2310 -> /tmp/1211-2310 (outside Cocoa: unchanged)
display_run_path () {
  case "${1:?}" in
    "${ROOTDIR%/}"/projects/*)
      printf '${ROOTDIR}/%s' "${1#"${ROOTDIR%/}"/}" ;;
    projects/*|./projects/*)
      printf '${ROOTDIR}/%s' "${1#./}" ;;
    *)
      printf '%s' "${1}" ;;
  esac
}

# revision FOLDER: the git commit of FOLDER for summary.txt
# The caller runs it inside $(...), PROJECT_COMMIT="$(revision DIR)",
# and $(...) keeps all that the function prints on the output (stdout).
# error() prints on the output too, so the >&2 after the { error ...; }
# group sends that message to the error stream (stderr), which $(...)
# does not keep and the terminal shows:
#   git finds the commit -> 7337c5e... (all 40 characters) on stdout,
#                           which becomes PROJECT_COMMIT
#   git fails            -> the message on the screen, nothing on stdout,
#                           status 1; the caller's || runs unset_all
# $(...) runs the function in a subshell, so the cleanup of error()
# stays in that subshell; that is why the caller runs unset_all itself.
revision () {
  local COMMIT

  COMMIT="$(git -C "${1:?}" rev-parse HEAD)" \
    || { error "GIT REV-PARSE: ${1}"; return 1; } >&2

  echo "${COMMIT}"
}

# set_launcher builds the mpirun command that starts R copies of Python
# (the MPI ranks) and stores it in the variable MPIRUN. Each rank is a
# separate process, and the ranks share the work of one step. The command
# also says how the ranks are placed on the cores (this depends on the
# system), and on Linux it lists, with -x, the variables every rank
# must receive.
# Argument: R, the number of ranks. Every step calls it through run_step,
# even a step with one rank (mpirun -n 1), so all steps start the same way.
set_launcher () {
  local VAR

  # The mpirun lines of the main Cocoa README (its hybrid MPI + OpenMP
  # examples), one option per line.
  MPIRUN="${CONDA_PREFIX:?}/bin/mpirun"
  MPIRUN="${MPIRUN} -n ${1:?}"

  # --oversubscribe: allow more ranks than cores
  MPIRUN="${MPIRUN} --oversubscribe"

  # uname -s prints the system: Darwin on macOS, Linux on the cluster;
  # on macOS the README line stops here
  if [ "$(uname -s)" = "Darwin" ]; then
    return 0
  fi

  # the transports: shared memory (vader) inside a node, tcp between
  # nodes; tcp skips the network interfaces of the README's tested UofA
  # list
  MPIRUN="${MPIRUN} --mca pml ob1"
  MPIRUN="${MPIRUN} --mca btl vader,tcp,self"
  MPIRUN="${MPIRUN} --mca btl_tcp_if_exclude"
  MPIRUN="${MPIRUN} lo,docker0,virbr0,ib0,eno1,enp1s0f0np0"

  # -x VAR passes the variable VAR to every rank: first the README's list,
  # then the variables the test scripts read
  for VAR in PATH LD_LIBRARY_PATH PYTHONPATH CONDA_PREFIX ROOTDIR \
      OMP_NUM_THREADS OMP_PROC_BIND OMP_PLACES OMP_DYNAMIC \
      OPENBLAS_NUM_THREADS MKL_NUM_THREADS CLIK_PATH CLIK_DATA \
      CLIK_PLUGIN \
      COBAYA_NOMPI OMP_THREAD_LIMIT OPENBLAS_DEFAULT_NUM_THREADS \
      VECLIB_MAXIMUM_THREADS NUMEXPR_NUM_THREADS COCOA_TEST_YAMLS \
      COCOA_TEST_OMP_THREADS COCOA_TEST_RUN; do
    MPIRUN="${MPIRUN} -x ${VAR}"
  done

  # A step that sets BIND_NONE starts its own mpirun, so it is not bound
  # (see the step).
  if [ -n "${BIND_NONE:-}" ]; then
    MPIRUN="${MPIRUN} --map-by slot"
    MPIRUN="${MPIRUN} --bind-to none"
    return 0
  fi

  # Keep each survey rank on one socket, with equal numbers on both.
  # This also covers uniform 10x9 and 6x15 Slurm allocations.
  if [ -n "${SLURM_JOB_ID:-}" ] && [ "${SLURM_JOB_NUM_NODES:-1}" = 1 ] &&
     [ "${1}" = 10 ] && [ "${STEP_THREADS:?}" = 9 ]; then
    MPIRUN="${MPIRUN} --bind-to core --report-bindings --rank-by slot"
    MPIRUN="${MPIRUN} --map-by ppr:5:package:pe=9"
    return 0
  elif [ -n "${SLURM_JOB_ID:-}" ] && [ "${SLURM_JOB_NUM_NODES:-1}" = 1 ] &&
       [ "${1}" = 6 ] && [ "${STEP_THREADS:?}" = 15 ]; then
    MPIRUN="${MPIRUN} --bind-to core --report-bindings --rank-by slot"
    MPIRUN="${MPIRUN} --map-by ppr:3:package:pe=15"
    return 0
  fi

  # Every other rank gets STEP_THREADS cores of one NUMA domain, one per
  # OpenMP thread (the Cocoa README line). Choose ranks and threads that
  # fit each socket: on Puma, 18 x 5, 9 per socket.
  #   - --map-by numa:pe=N: place the ranks on the NUMA domains of the
  #     node (a NUMA domain is a group of cores with its own nearby
  #     memory; a socket has one or more) and give each rank N
  #     processing elements (pe), here N cores, all in one domain.
  #   - --bind-to core:overload-allowed: pin each rank to its cores. With
  #     more ranks than cores, mpirun still pins them (cores are shared)
  #     instead of stopping with an error.
  #   - --rank-by slot: number the ranks 0, 1, 2, ... slot by slot.
  #   - --report-bindings: print the cores of each rank into the step log.
  # Example: STEP_THREADS=5 and -n 18 on a 96-core Puma node give
  # 18 x 5 = 90 pinned cores, each rank's 5 threads in one domain. The
  # BIND_NONE case above and macOS add none of these options.
  MPIRUN="${MPIRUN} --bind-to core:overload-allowed"
  MPIRUN="${MPIRUN} --report-bindings"
  MPIRUN="${MPIRUN} --rank-by slot"
  MPIRUN="${MPIRUN} --map-by numa:pe=${STEP_THREADS:?}"
}

# step_environment sets the variables one step needs: its number of
# OpenMP threads, the folder of the working yamls, the run folder, and
# COBAYA_NOMPI. run_step calls it inside the step's subshell (a copy of
# the shell), so these settings disappear when the step ends and never
# change the user's shell. It takes no arguments.
step_environment () {
  export OMP_NUM_THREADS="${STEP_THREADS:?}"
  export OMP_THREAD_LIMIT="${STEP_THREADS:?}"
  export COCOA_TEST_OMP_THREADS="${STEP_THREADS:?}"

  # the scripts read the yamls from COCOA_TEST_YAMLS and the published
  # records from COCOA_TEST_RUN (the run folder)
  export COCOA_TEST_YAMLS="${YAMLS:?}"

  export COCOA_TEST_RUN="${RUN_DIR:?}"

  # Cobaya runs without its own MPI (mpi4py drives the MPI steps)
  export COBAYA_NOMPI=1

  # a site setting of the OpenMPI network interfaces would break the run
  unset OMPI_MCA_btl_tcp_if_include
}

# step_done tells whether a step finished: it succeeds (returns 0) when
# the last line of the step in progress.txt is "NAME 1". progress.txt
# holds lines such as "unit_tests 1" or "unit_tests 0"; run_step appends
# a new line each time a step starts or finishes, so the last line of a
# step is its state, and a step with no line has not finished. The RUN
# FOLDER section explains progress.txt. Argument: NAME, the step's name.
# The caller writes `if step_done NAME; then ...`.
step_done () {
  local WORD
  local STATE
  local LAST=0

  # read -r splits each line into the name (WORD) and the digit (STATE)
  while IFS=" " read -r WORD STATE; do
    if [ "${WORD}" = "${1:?}" ]; then
      LAST="${STATE}"
    fi
  done < "${PROGRESS:?}"

  [ "${LAST}" = 1 ]
}

# run_step runs one step of the test run. A step is one command: a Python
# script, or pytest, started with mpirun. Every step starts the same way,
# "mpirun -n RANKS python -m mpi4py ...", even a step with one process
# (mpirun -n 1). python -m mpi4py runs the script so that, if one rank
# fails, all ranks stop instead of waiting for it forever.
#
# Arguments, in order:
#   - NAME: the step's name. It names the log file and the step's lines
#     in progress.txt.
#   - RANKS: the number of MPI processes (1 for a step that does not
#     share its work between processes).
#   - the rest: the words after "python -m mpi4py": a script and its
#     options, or "-m pytest" and the options of pytest.
#
# What run_step does, in order:
#   1. It skips the step when step_done says the step finished.
#   2. It saves the full command in the step log.
#   3. It writes "NAME 0" into progress.txt: the step has not finished.
#   4. It runs the command in a subshell, with the settings of
#      step_environment. A subshell is a copy of the shell: settings made
#      inside it disappear when the step ends.
#   5. It saves the output in logs/NAME.log and shows a short progress report.
#   6. It adds one line to summary.txt: stage, name, status and seconds.
#   7. On success it writes "NAME 1", so --resume skips the step.
#
# It returns the step's status: 0 when the step succeeded or was skipped,
# not 0 when it failed. The caller decides what a failure means, as in
# installation_scripts:
#   run_step NAME ... || { error "STEP FAILED: NAME"; return 1; }
# for a step the later steps need (the run ends), and
#   run_step NAME ... || warning "TEST FAILED: NAME"
# for a test (the failure is recorded and the run goes on). run_step
# never deletes output: a script that refuses an existing output folder
# stops, and the user deletes that folder before running the step again.
run_step () {
  local NAME="${1:?}"
  local LOG="${RUN_DIR:?}/logs/${NAME}.log"
  local PROCESSES="${2:?}"
  local STEP_THREADS="${STEP_THREADS:?}"
  local -a RESULTS
  local START
  local STATUS

  # 1. leave the step out when it finished in an earlier attempt
  if [ "${NAME}" != worker_preflight ] && [ "${NAME}" != survey_preflight ] &&
     step_done "${NAME}"; then
    STAGE_REUSED=$((STAGE_REUSED + 1))
    return 0
  fi

  # MPIRUN for RANKS processes; then drop NAME and RANKS: "$@" is now the
  # script (or -m pytest) and its options
  # The accuracy fingerprint includes the OpenMP count. Use the same team
  # for the reference calculations, their checks, timings and consumers.
  case "${NAME}" in
    survey_preflight|thread_checks_*|block_checks_*|paired_times_*|accuracy_*|\
    nmodels|w0wa_native_post|paired_summary*|survey_costs*)
      PROCESSES="${SURVEY_RANKS:?}"
      STEP_THREADS="${SURVEY_THREADS:?}"
      ;;
  esac
  set_launcher "${PROCESSES:?}"
  shift 2

  # Capture the rank's CPUs before a script or pytest plug-in loads OpenMP.
  # set -- WORDS replaces the arguments "$@" by WORDS. Here WORDS ends
  # with the old "$@", so worker_process.py goes in front of them; each rank
  # starts worker_process.py, which then runs the original script or module:
  #   before: accuracy_run.py baseline
  #   after:  worker_process.py accuracy_run.py baseline
  #   before: -m pytest -o addopts= ...
  #   after:  worker_process.py -m pytest -o addopts= ...
  # (worker_process.py is ${CORE_DIR}/shared_test_units/worker_process.py, and
  # the script names carry their folders too.)
  set -- "${CORE_DIR:?}/shared_test_units/worker_process.py" "$@"

  # 2. %q quotes each argument, including a nested MPI launcher.
  {
    printf 'Command: %s %q -m mpi4py' "${MPIRUN}" "${PYTHON}"
    printf ' %q' "$@"
    printf '\n'
  } >> "${LOG}" || { warning "WRITE $(display_run_path "${LOG}")"; return 1; }

  # The one-process Fisher driver starts its own MPI job.
  if [ -n "${BIND_NONE:-}" ]; then
    PROCESSES="${RANKS:?}"
  fi

  # 3. "NAME 0": the step has not finished (yet)
  # a failed write only prints; the caller's error does the cleanup once
  echo "${NAME} 0" >> "${PROGRESS:?}" \
    || {
      fail_script_msg "$(basename "${BASH_SOURCE[0]}")" "WRITE ${PROGRESS}"
      return 1
    }

  # date +%s prints the time in seconds (counted from 1970); the
  # difference of two such times is the step's duration
  START="$(date +%s)"

  # 4 and 5. ( ) is the subshell. MPIRUN is unquoted on purpose, so its
  # words become separate arguments. 2>&1 adds the error stream to the
  # output. tee saves every line before run_output.py shortens the
  # console copy. Python -u prints each update without buffering.
  ( step_environment; ${MPIRUN} "${PYTHON:?}" -m mpi4py "$@" ) 2>&1 \
    | tee -a "${LOG}" \
    | "${PYTHON:?}" -u "${TESTS_DIR:?}/run_output.py" \
        "${STAGE_NUMBER}" "${NAME}" "${PROCESSES}"

  # Save all three statuses before another command replaces PIPESTATUS.
  # PIPESTATUS holds one exit status per command of the last pipeline,
  # in order: [0] the subshell (mpirun and the script), [1] tee, [2]
  # run_output.py; $? alone would hold only [2]. When tee or
  # run_output.py fails, the log or the screen copy is incomplete, so
  # the step fails even when the script passed:
  #   (0 0 0) -> STATUS 0
  #   (1 0 0) -> STATUS 1: the script failed
  #   (0 1 0) -> STATUS 1 and the warning "STEP OUTPUT": tee failed, for
  #              example on a full disk
  RESULTS=("${PIPESTATUS[@]}")
  STATUS="${RESULTS[0]}"
  if [ "${RESULTS[1]}" != 0 ] || [ "${RESULTS[2]}" != 0 ]; then
    warning "STEP OUTPUT: $(display_run_path "${LOG}")"
    if [ "${STATUS}" = 0 ]; then
      STATUS=1
    fi
  fi
  if [ "${STATUS}" != 0 ]; then
    warning "FAILED ${NAME}. Log $(display_run_path "${LOG}")"
  fi

  # 6. one summary line: stage, step, status, seconds (\t is a tab)
  STEP_SECONDS=$(($(date +%s) - START))
  printf '%s\t%s\t%s\t%s\n' "${STAGE_NUMBER}" "${NAME}" "${STATUS}" \
    "${STEP_SECONDS}" >> "${SUMMARY:?}" \
    || {
      fail_script_msg "$(basename "${BASH_SOURCE[0]}")" "WRITE ${SUMMARY}"
      return 1
    }

  STAGE_CHECKED=$((STAGE_CHECKED + 1))
  STAGE_SECONDS=$((STAGE_SECONDS + STEP_SECONDS))
  if [ "${STATUS}" = 0 ]; then
    STAGE_PASSED=$((STAGE_PASSED + 1))
  else
    STAGE_FAILED=$((STAGE_FAILED + 1))
  fi

  # 7. success: "NAME 1", the last line of the step, says it finished
  if [ "${STATUS}" = 0 ]; then
    echo "${NAME} 1" >> "${PROGRESS:?}" \
      || {
        fail_script_msg "$(basename "${BASH_SOURCE[0]}")" "WRITE ${PROGRESS}"
        return 1
      }
    # [ -t 1 ] is true when file descriptor 1 (the output) is a terminal.
    # The colored banner goes only to a terminal that can show it:
    #   source run_end_to_end.sh in a terminal       -> pbottom banner
    #   the Slurm job (output in desy1xplanckAcc-<id>.out),
    #   NO_COLOR set, or TERM=dumb                    -> "    DONE"
    if [ -t 1 ] && [ -z "${NO_COLOR:-}" ] && [ "${TERM:-}" != dumb ]; then
      pbottom ""
    else
      echo "    DONE"
    fi
  fi

  return "${STATUS}"
}

# The run has ten stages, 0 to 9. LAST_STAGE lets the user stop early:
# LAST_STAGE=2 runs only stages 0, 1 and 2. begin_stage prints the
# stage's title, so the log shows where the run is, and tells the caller
# whether the stage should run: it succeeds (returns 0) when N is not
# above LAST_STAGE, so `if begin_stage 3 "..."; then` runs stage 3.
# Arguments: N, the stage number; TITLE, the text to print.
begin_stage () {
  finish_stage
  STAGE_NUMBER="${1:?}"

  if [ "${1:?}" -gt "${STOP_STAGE:?}" ]; then
    return 1
  fi

  # [ -t 1 ]: a terminal, as in run_step: the banner there, text otherwise
  if [ -t 1 ] && [ -z "${NO_COLOR:-}" ] && [ "${TERM:-}" != dumb ]; then
    ptop2 "STAGE ${1}: ${2}"
  else
    echo "STAGE ${1}: ${2}"
  fi
}

# Only attempted steps add to the counts. Resumed skips take no time here.
finish_stage () {
  # A resume can skip dozens of steps. Keep their names in progress.txt.
  if [ "${STAGE_REUSED:-0}" -gt 0 ]; then
    printf '\tPreviously completed steps\t%s\n' "${STAGE_REUSED}"
  fi
  STAGE_REUSED=0
  if [ "${STAGE_CHECKED:-0}" -gt 0 ]; then
    printf 'Stage %s steps    %s checked, %s passed, %s failed in %s s\n' \
      "${STAGE_NUMBER}" "${STAGE_CHECKED}" "${STAGE_PASSED}" \
      "${STAGE_FAILED}" "${STAGE_SECONDS}"
  fi
  STAGE_CHECKED=0
  STAGE_PASSED=0
  STAGE_FAILED=0
  STAGE_SECONDS=0
}

# ------------------------------------------------------------------------------
# OPTIONS, PLACEMENT AND THREADS -----------------------------------------------
# ------------------------------------------------------------------------------

unset_env_vars || return 1

read_options "$@" || return 1;

# Python of the .local environment (it finds Cobaya); mpirun of Conda
PYTHON="${ROOTDIR:?}/.local/bin/python"

# An interactive Slurm allocation supplies the same count as run_uofa.sbatch.
# Keep an explicit choice, for example COCOA_RANKS=4 on part of a node.
# ${A-B}, without a colon, gives B only when A is unset; a set but empty
# A stays empty, and the case below rejects it (${A:-B} would silently
# replace it by B):
#   COCOA_RANKS unset, SLURM_NTASKS=18 -> 18
#   COCOA_RANKS unset, outside Slurm   -> 2
#   COCOA_RANKS=4, SLURM_NTASKS=18     -> 4
#   COCOA_RANKS=""                     -> "", stopped by the case below
# The case patterns: '' is the empty word, 0* a word that starts with 0,
# *[!0-9]* a word with a character that is not a digit. So 18 passes;
# "", 0, 08, -1 and 2.5 stop the run.
RANKS="${COCOA_RANKS-${SLURM_NTASKS-2}}"
case "${RANKS}" in
  ''|0*|*[!0-9]*)
    error "MPI RANKS: set COCOA_RANKS to a positive integer"
    return 1
    ;;
esac

# The steps that scale split their work over RANKS processes, and each
# process uses THREADS OpenMP threads (threads share one process's
# memory). THREADS is the user's OMP_NUM_THREADS; each step sets its own
# count inside its subshell, so the user's value is never changed.
THREADS="${OMP_NUM_THREADS:?}"

# Each process allocates its own non-Limber tables and Limber scratch space.
# Five survey ranks per socket use all 45 allocated cores on that socket.
SURVEY_RANKS="${RANKS}"
SURVEY_THREADS="${THREADS}"
if [ "${SLURM_NTASKS:-}" = 18 ] && [ "${SLURM_CPUS_PER_TASK:-}" = 5 ] &&
   [ "${SLURM_JOB_NUM_NODES:-1}" = 1 ] && [ "${RANKS}" = 18 ] && [ "${THREADS}" = 5 ]; then
  SURVEY_RANKS=10
  SURVEY_THREADS=9
fi

# Use the allocation ID in an interactive Slurm session too.
RUN_NAME="${COCOA_RUN_NAME:-${SLURM_JOB_ID:-$(date +%m%d-%H%M)}}"

# the last stage to run (LAST_STAGE, or 9: all of them)
STOP_STAGE="${LAST_STAGE:-9}"

# the folders of the tests and the scripts the steps run
TESTS_DIR="${PROJECT_DIR:?}/tests"

DATA_VECTOR_DIR="${TESTS_DIR:?}/data_vector"

CORE_DIR="external_modules/code/cosmolike_core"


# ------------------------------------------------------------------------------
# RUN FOLDER -------------------------------------------------------------------
# ------------------------------------------------------------------------------

# A new run gets a new folder; --resume FOLDER continues an existing one.
#
# Why progress.txt: a full run takes many hours and a cluster job can
# stop (time limit, node failure). progress.txt works like the cache of
# setup_cocoa.sh: one line per step with 1 (finished) or 0 (not
# finished). When a step starts, the script appends "NAME 0"; when it
# succeeds, "NAME 1". The last line of a step wins. With --resume, the
# script reads each step's state: 1 means the step already finished and
# is skipped; 0 (or no line) means the step runs. So a stopped run
# continues where it stopped instead of starting over. To rerun a
# finished step, set its 1 to 0 in progress.txt (or delete its lines),
# then --resume.
#
# Why logs: a step can print thousands of lines, and the screen keeps
# only the last ones. Each step also appends its output to its own file,
# logs/NAME.log, so after a failure the user opens that one file and
# reads what the failing step printed, even after the run has ended.
OUTPUT_ROOT="${PROJECT_DIR:?}/chains/data_vector_tests"

mkdir -p "${OUTPUT_ROOT:?}" || { error "MKDIR ${OUTPUT_ROOT}"; return 1; }

if [ -n "${RESUME}" ]; then

  RUN_DIR="${RESUME}"

else

  RUN_DIR="${OUTPUT_ROOT:?}/${RUN_NAME:?}"

  # A second start in the same minute or allocation gets a new folder.
  if [ -z "${COCOA_RUN_NAME:-}" ]; then
    ITEM=1
    while [ -e "${RUN_DIR:?}" ]; do
      ITEM=$((ITEM + 1))
      RUN_DIR="${OUTPUT_ROOT:?}/${RUN_NAME:?}-${ITEM}"
    done
  fi

  mkdir "${RUN_DIR:?}" "${RUN_DIR:?}/logs" \
    || { error "MKDIR ${RUN_DIR}"; return 1; }

  # touch creates the empty progress.txt: no step has run yet
  touch "${RUN_DIR:?}/progress.txt" \
    || { error "WRITE ${RUN_DIR}/progress.txt"; return 1; }

fi

PROGRESS="${RUN_DIR:?}/progress.txt"

if [ ! -f "${PROGRESS:?}" ]; then
  error "NOT A RUN FOLDER: ${RUN_DIR}"
  return 1
fi

source "${CORE_DIR:?}/shared_test_units/run_options.sh" --recompute-references || return 1

# Why working copies of the yamls: some steps choose a setting (for
# example an accuracy setting), and the later steps must use that choice.
# The script copies the baseline yamls into yamls/ once per run folder.
# The selection steps write their choices into these copies, and the
# later steps read them (step_environment points COCOA_TEST_YAMLS at
# this folder). The baseline yamls of the repository stay untouched;
# publish_run.sh copies the results back after the user reviews them.
YAMLS="${RUN_DIR:?}/yamls"

if [ ! -d "${YAMLS:?}" ]; then
  # cp -R copies the folder and everything in it
  cp -R "${TESTS_DIR:?}/baseline_yamls" "${YAMLS:?}" \
    || { error "CP FOLDER baseline_yamls on ${YAMLS}"; return 1; }
fi

# Why a copy of tests/: the steps rewrite the published records (frozen
# references, Fisher files, figures). Writing into the repository while
# the run is still going would mix old and new files, and a failed run
# would leave the repository half updated. So the script copies those
# files into tests/ of the run folder once, and the steps rewrite the
# copy. publish_run.sh copies the finished results into the repository.
RUN_TESTS_DIR="${RUN_DIR:?}/tests"

if [ ! -d "${RUN_TESTS_DIR:?}" ]; then

  mkdir -p "${RUN_TESTS_DIR:?}/data_vector" \
    || { error "MKDIR ${RUN_TESTS_DIR}"; return 1; }

  for ITEM in frozen manifest_sha256.json fisher_reference \
      nmodels_focused_example2.npz data_vector/figures \
      nmodels_points_example2.npz; do

    # -e: the file or folder exists
    if [ -e "${TESTS_DIR:?}/${ITEM:?}" ]; then
      cp -R "${TESTS_DIR:?}/${ITEM:?}" "${RUN_TESTS_DIR:?}/${ITEM:?}" \
        || { error "CP ${ITEM} on ${RUN_TESTS_DIR}"; return 1; }
    fi

  done

fi

if [ -z "${RESUME}" ]; then
  "${PYTHON:?}" "${CORE_DIR:?}/shared_test_units/publication_guard.py" \
    snapshot "${PROJECT_DIR:?}" "${RUN_DIR:?}" \
    || { error "WRITE publication snapshot"; return 1; }
fi

RUN_DATA_VECTOR_DIR="${RUN_TESTS_DIR:?}/data_vector"

RUN_FIGURES_DIR="${RUN_DATA_VECTOR_DIR:?}/figures"

mkdir -p "${RUN_FIGURES_DIR:?}" || { error "MKDIR figures"; return 1; }

FISHER_DIR="${RUN_TESTS_DIR:?}/fisher_reference"

# Why summary.txt: one short file that shows the whole run at a glance.
# Each start of the script (a new run or a --resume) first writes the
# date, the git commits of the project and of CosmoLike, and whether it
# recomputes the stored references. Then every step adds one line:
# stage, name, status (0 means success) and seconds. At the end the
# script reads it to list the failed steps.
SUMMARY="${RUN_DIR:?}/summary.txt"

WORKING_LOG="${RUN_DIR:?}/working_changes.tsv"

SETTINGS_LOG="${RUN_DIR:?}/recommended_settings.tsv"

# Check each lookup separately because printf reports only its own status.
PROJECT_COMMIT="$(revision "${PROJECT_DIR:?}")" || { unset_all; return 1; }
CORE_COMMIT="$(revision "${CORE_DIR:?}")" || { unset_all; return 1; }

if [ ! -f "${SUMMARY:?}" ]; then
  # \t is a tab, \n a new line
  printf 'stage\tstep\tstatus\tseconds\n' > "${SUMMARY:?}" \
    || { error "WRITE ${SUMMARY}"; return 1; }
fi

RECOMPUTED="no"

if [ -n "${RECOMPUTE_OPTION}" ]; then
  RECOMPUTED="yes"
fi

# date +%Y-%m-%dT%H:%M:%S prints the date and time, e.g. 2026-12-11T23:10:05
printf '# %s project %s core %s recompute-references %s\n' \
  "$(date +%Y-%m-%dT%H:%M:%S)" "${PROJECT_COMMIT:?}" "${CORE_COMMIT:?}" \
  "${RECOMPUTED}" >> "${SUMMARY:?}" \
  || { error "WRITE ${SUMMARY}"; return 1; }

echo "RUN FOLDER: $(display_run_path "${RUN_DIR}")"
echo "STEP LOGS: $(display_run_path "${RUN_DIR}")/logs/"

# The steps run with STEP_THREADS OpenMP threads; each stage sets it.
STAGE_NUMBER=0
STEP_THREADS="${THREADS:?}"

# ------------------------------------------------------------------------------
# STAGE 0: CHECKS --------------------------------------------------------------
# ------------------------------------------------------------------------------
# The checks every later stage relies on: the baseline yamls, the unit
# tests of the emulator draws and of the reference store, the full joint draws.

if begin_stage 0 "checks"; then

  STEP_THREADS="${THREADS:?}"

  # A resumed job may have a new allocation. Check it on every start.
  run_step worker_preflight "${RANKS:?}" \
    "${CORE_DIR:?}/shared_test_units/worker_process.py" --preflight "${PROJECT_DIR:?}" \
    --ranks "${RANKS:?}" --threads "${STEP_THREADS:?}" --directory "${RUN_DIR:?}" \
    || { error "STEP FAILED: worker_preflight"; return 1; }

  if [ "${SURVEY_THREADS}" != "${THREADS}" ]; then
    echo "Survey accuracy: ${SURVEY_RANKS} MPI ranks x ${SURVEY_THREADS} OpenMP threads"
    run_step survey_preflight "${SURVEY_RANKS}" \
      "${CORE_DIR:?}/shared_test_units/worker_process.py" --preflight "${PROJECT_DIR:?}" \
      --ranks "${SURVEY_RANKS}" --threads "${SURVEY_THREADS}" --directory "${RUN_DIR:?}" \
      || { error "STEP FAILED: survey_preflight"; return 1; }
  fi

  run_step baseline_yamls 1 "${DATA_VECTOR_DIR:?}/accuracy_run.py" \
    baseline || { error "STEP FAILED: baseline_yamls"; return 1; }

  # (installation_scripts write env VAR=x COMMAND, but env cannot start
  # a function such as run_step)
  # VAR=x run_step ...: bash sets VAR=x for this call only, so the unit
  # tests find shared_test_units of cosmolike_core; -p no:cacheprovider:
  # pytest writes no cache folder
  PYTHONPATH="${PWD}/${CORE_DIR:?}:${PYTHONPATH:-}" \
    run_step unit_tests 1 -m pytest \
    -o addopts= \
    -q \
    -p no:cacheprovider \
    "${CORE_DIR:?}/shared_test_units/tests/test_fisher_and_nonlimber.py" \
    "${CORE_DIR:?}/shared_test_units/tests/test_workers_and_distribution.py" \
    "${CORE_DIR:?}/shared_test_units/tests/test_emulator_and_native.py" \
    "${CORE_DIR:?}/shared_test_units/tests/test_survey_pipeline.py" \
    "${DATA_VECTOR_DIR:?}/test_accuracy_controls.py::test_joint_shear_references" \
    "${CORE_DIR:?}/shared_test_units/tests/test_reference_and_output.py" \
    || { error "STEP FAILED: unit_tests"; return 1; }

  run_step survey_inputs 1 "${DATA_VECTOR_DIR:?}/accuracy_run.py" \
    check || { error "STEP FAILED: survey_inputs"; return 1; }

fi

# ------------------------------------------------------------------------------
# THE PART SCRIPTS -------------------------------------------------------------
# ------------------------------------------------------------------------------
# Why part scripts: each part of the run is one short file that holds
# only its stages, so a person can read one part at a time. Everything
# the parts share (the options, the run folder, the working copies and
# the helpers) is defined once, above. source runs a part inside this
# shell, so it sees all of it. The numerical accuracy part comes first,
# because its selections write the settings that the later parts read
# from the working copies.
#
# A part that meets a failed setup step returns at once, after error
# has cleaned up; "|| return 1" then ends this script too.
for PART_NAME in numerical_accuracy frozen_regression hybrid_emulator; do
  source "${DATA_VECTOR_DIR:?}/run_${PART_NAME:?}.sh" || return 1;
done

# the FoM screens are long: they run only with --with-fisher
if [ "${WITH_FISHER}" = 1 ]; then
  source "${DATA_VECTOR_DIR:?}/run_fom_convergence.sh" || return 1;
elif [ "${STOP_STAGE:?}" -ge 8 ]; then
  echo "-- [8] the saved FoM records are used (--with-fisher recomputes)"
fi

# ------------------------------------------------------------------------------
# END OF A RUN -----------------------------------------------------------------
# ------------------------------------------------------------------------------
finish_stage

# The settings in which the working copies differ from the baseline yamls
# go to recommended_settings.tsv; the failed steps are those with a
# non-zero status in summary.txt and state 0 in progress.txt.

END_STATUS=0

# --compare-yamls writes the differences into recommended_settings.tsv;
# ( ) runs it in a subshell with the step settings
( step_environment; "${PYTHON:?}" \
  "${DATA_VECTOR_DIR:?}/apply_selected_settings.py" \
  --compare-yamls "${YAMLS:?}" \
  --output "${SETTINGS_LOG:?}" \
  --change-log "${WORKING_LOG:?}" ) \
  || { error "PYTHON apply_selected_settings.py --compare-yamls"; return 1; }

FAILED=""

# IFS=tab: read splits each summary line at the tabs (-r keeps a \ as it
# is); the header line and the lines that start with # are skipped
while IFS="	" read -r STAGE STEP STATUS STEP_SECONDS; do

  case "${STAGE}" in
    stage|"#"*)
      continue
      ;;
  esac

  if [ "${STATUS}" != 0 ]; then
    if ! step_done "${STEP}"; then
      FAILED="${FAILED} ${STEP}"
    fi
  fi

done < "${SUMMARY:?}"

if [ -n "${FAILED}" ]; then
  echo "FAILED STEPS:${FAILED}"
  echo "RUN FOLDER: $(display_run_path "${RUN_DIR}")"
  echo "SUMMARY: $(display_run_path "${SUMMARY}")"
  echo "SETTINGS: $(display_run_path "${SETTINGS_LOG}")"
  END_STATUS=1
fi

# The records of a run go into tests/ with publish_run.sh (README).

# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------

# The status of the last command is the status of the sourced script:
# unset_all forgets everything defined here and returns END_STATUS.
unset_all "${END_STATUS}"
