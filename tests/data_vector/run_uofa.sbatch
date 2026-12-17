#!/bin/bash
#SBATCH --job-name=desy1xplanckAcc
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=18
#SBATCH --ntasks-per-node=18
#SBATCH --ntasks-per-socket=9
#SBATCH --cpus-per-task=5
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --partition=high_priority
#SBATCH --exclude=r5u07n1,r5u08n1,r5u19n1,r5u20n1,r5u24n1
#SBATCH --qos=user_qos_timeifler
#SBATCH --account=timeifler
#SBATCH --export=ALL

# The desy1xplanck end-to-end test run on one 96-core node of the University of
# Arizona cluster. Ordinary work uses 18 ranks x 5 threads. The large survey
# comparisons use 6 ranks x 15 threads, three ranks per socket.
# Submit from the activated Cocoa/ folder (source start_cocoa.sh first):
#
#   sbatch projects/desy1xplanck/tests/data_vector/run_uofa.sbatch
#   sbatch projects/desy1xplanck/tests/data_vector/run_uofa.sbatch --with-fisher
#   sbatch projects/desy1xplanck/tests/data_vector/run_uofa.sbatch \
#     --resume RUN_FOLDER
#
# The options are those of run_end_to_end.sh. Before submitting, run the
# cheap checks on the login node:
#
#   source projects/desy1xplanck/tests/data_vector/check_end_to_end.sh
#
# The job writes only into its run folder,
# projects/desy1xplanck/chains/data_vector_tests/<job id>/. Site-specific module
# loads go here, never into run_end_to_end.sh.

# parenthesis = run in a subshell: the cd and the exports stay inside it
(
  cd "${SLURM_SUBMIT_DIR:?}" || { echo "CD FOLDER FAILED" >&2; exit 1; }

  # sbatch passes ROOTDIR but not the shell functions of start_cocoa.sh
  # (ptop, pfail, ...) that the scripts use
  if [ -z "${ROOTDIR:-}" ]; then
    sleep "$((5 + ${SLURM_ARRAY_TASK_ID:-0} * 25))" || exit 1
    if [ -z "${CONDA_PREFIX:-}" ]; then
      source ~/.bashrc || exit 1
      if [ -z "${ROOTDIR:-}" ]; then
        conda activate cocoa || exit 1
      fi
    fi
  fi
  if [ -n "${ROOTDIR:-}" ]; then
    source "${ROOTDIR:?}/installation_scripts/flags_derived.sh" --functions-only || exit 1
  else
    source start_cocoa.sh || exit 1
  fi

  # Step two of "Running the tests" in tests/data_vector/README.md (Linux):
  # OpenMP settings and one thread per BLAS library. The steps that scale
  # use COCOA_RANKS MPI ranks of OMP_NUM_THREADS threads each
  export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-5}" \
    COCOA_RANKS="${SLURM_NTASKS:?}" \
    OMP_DYNAMIC=FALSE \
    OMP_PROC_BIND=close \
    OMP_PLACES=cores \
    OPENBLAS_NUM_THREADS=1 \
    OPENBLAS_DEFAULT_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

  # the run folder is named after the job ID, unless COCOA_RUN_NAME is set
  export COCOA_RUN_NAME="${COCOA_RUN_NAME:-${SLURM_JOB_ID:?}}"

  # "$@" passes the options given to sbatch
  source projects/desy1xplanck/tests/data_vector/run_end_to_end.sh "$@"
)
