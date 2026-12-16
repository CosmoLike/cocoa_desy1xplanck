#!/bin/bash
#SBATCH --job-name=desy1xplanckCov
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=10
#SBATCH --ntasks-per-node=10
#SBATCH --ntasks-per-socket=5
#SBATCH --cpus-per-task=9
#SBATCH --exclusive
#SBATCH --time=05:00:00
#SBATCH --partition=high_priority
#SBATCH --qos=user_qos_timeifler
#SBATCH --account=timeifler
#SBATCH --export=ALL

(
  cd "${SLURM_SUBMIT_DIR:?}" || { printf 'CD FOLDER FAILED\n' >&2; exit 1; }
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

  export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-9}" \
    COCOA_RANKS="${SLURM_NTASKS:?}" \
    OMP_DYNAMIC=FALSE \
    OMP_PROC_BIND=close \
    OMP_PLACES=cores \
    OPENBLAS_NUM_THREADS=1 \
    OPENBLAS_DEFAULT_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

  export COCOA_RUN_NAME="${COCOA_RUN_NAME:-${SLURM_JOB_ID:?}}"
  COVARIANCE_DERIVATIVE_PACKAGES=2
  COVARIANCE_MATRIX_PACKAGES=2
  source projects/desy1xplanck/tests/covariance/run_end_to_end.sh "$@"
)
