#!/bin/bash
#SBATCH --job-name=DESxPlanckAcc
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=8
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --export=ALL

# Submit from an activated Cocoa/: sbatch projects/desy1xplanck/tests/data_vector/run_uofa.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Cocoa directory}"
: "${ROOTDIR:?Source start_cocoa.sh before submitting}"
: "${CONDA_PREFIX:?Activate the Cocoa Conda environment before submitting}"
: "${SLURM_JOB_ID:?This script must run under SLURM}"
: "${SLURM_NTASKS:?SLURM did not set task count}"
driver="projects/desy1xplanck/tests/data_vector/test_accuracy.py"
test -f "$driver"
test -x "$CONDA_PREFIX/bin/mpirun"

output_root="$PWD/projects/desy1xplanck/chains/mpi_accuracy"
mkdir -p "$output_root"
output_root="$(cd "$output_root" && pwd -P)"
command -v flock >/dev/null || { echo "flock is required for the project lock" >&2; exit 2; }
exec 9>"$PWD/projects/desy1xplanck/chains/.uofa_project_test.lock"
flock -n 9 || { echo "Another job for this project is running" >&2; exit 2; }
run_dir="$output_root/$SLURM_JOB_ID"
mkdir "$run_dir"
echo "Accuracy outputs: $run_dir"

export PYTHONPATH="${PYTHONPATH:-}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export COBAYA_NOMPI=1 OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
export OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
unset OMPI_MCA_btl_tcp_if_include

run_mpi() {
  local ranks="$1"
  shift
  "$CONDA_PREFIX/bin/mpirun" -n "$ranks" --oversubscribe \
    --mca pml ob1 --mca btl vader,tcp,self --mca mpi_yield_when_idle 1 \
    --bind-to core --map-by "numa:pe=${OMP_NUM_THREADS}" \
    -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
    -x COBAYA_NOMPI -x COCOA_TEST_OMP_THREADS -x OMP_NUM_THREADS \
    -x OMP_THREAD_LIMIT -x OMP_DYNAMIC -x OMP_PROC_BIND -x OMP_PLACES \
    -x OPENBLAS_NUM_THREADS -x OPENBLAS_DEFAULT_NUM_THREADS \
    -x MKL_NUM_THREADS -x VECLIB_MAXIMUM_THREADS -x BLIS_NUM_THREADS \
    -x NUMEXPR_NUM_THREADS -x TF_NUM_INTRAOP_THREADS -x TF_NUM_INTEROP_THREADS \
    python -m mpi4py "$@"
}

# Run the shorter ordinary checks, then score the six full-model focused
# families across MPI ranks so the complete-model check scales on a node.
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 COCOA_TEST_OMP_THREADS=4
unset COBAYA_NOMPI
python -m pytest -s -v projects/desy1xplanck/tests/data_vector \
  -k 'not TestNativeIntegrationAccuracy and not TestFocusedNativeAccuracy and not TestFocusedFullAccuracy'
printf '0\n' > "$run_dir/core_suite.rc"
export COBAYA_NOMPI=1
run_mpi 6 "$driver" --focused-native-mpi \
  --focused-native-output "$run_dir/focused_native"
for family in shear_nla shear_tatt 2x2pt_nla 2x2pt_tatt 6x2pt_nla 6x2pt_tatt; do
  test -s "$run_dir/focused_native/focused_${family}.txt"
done
run_mpi 6 "$driver" --focused-mpi --focused-output "$run_dir/focused_full"
for family in shear_nla shear_tatt 2x2pt_nla 2x2pt_tatt 6x2pt_nla 6x2pt_tatt; do
  test -s "$run_dir/focused_full/focused_full_${family}.txt"
done

# Each rank handles independent family/setting trials; the ten timed
# changing points stay sequential within the trial.
export OMP_NUM_THREADS=8 OMP_THREAD_LIMIT=8 COCOA_TEST_OMP_THREADS=8
run_mpi "$SLURM_NTASKS" "$driver" --native-mpi --native-output "$run_dir/native"
test -s "$run_dir/native/native_integration_selection.txt"
python "$driver" --redraw-native "$run_dir/native"
test -s "$run_dir/native/native_integration_candidates.png"

# Keep the ten changing timing points sequential within each MPI trial.
# The two high-controls reference vectors use two threads to limit the
# six-probe working arrays; they do not enter the four-thread timing.
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 COCOA_TEST_OMP_THREADS=4
cost_inputs="projects/desy1xplanck/tests/data_vector/figures/accuracy_diagnostic_inputs"
cost_args=(
  --config projects/desy1xplanck/EXAMPLE_EVALUATE2.yaml
  --point "$cost_inputs/point.yaml"
  --timing-points "$cost_inputs/timing_points.txt"
)
python "$driver" diagnose "${cost_args[@]}" --dry-run
run_mpi "$SLURM_NTASKS" "$driver" diagnose --mpi "${cost_args[@]}" \
  --output "$run_dir/cost_base"
test -s "$run_dir/cost_base/complete.rc"

export OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 COCOA_TEST_OMP_THREADS=2
python "$driver" diagnose "${cost_args[@]}" --reference-only-local 4 \
  --output "$run_dir/cost_local4"
python "$driver" diagnose "${cost_args[@]}" --reference-only-local 5 \
  --output "$run_dir/cost_local5"

export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 COCOA_TEST_OMP_THREADS=4
python "$driver" diagnose "${cost_args[@]}" \
  --refine-from "$run_dir/cost_base" \
  --native-selection "$run_dir/native/native_integration_selection.txt" \
  --accuracy-only-anchor "$run_dir/cost_local4" \
  --accuracy-only-finer "$run_dir/cost_local5" \
  --dry-run --output "$run_dir/cost_refined"
run_mpi 2 "$driver" diagnose --mpi "${cost_args[@]}" \
  --refine-from "$run_dir/cost_base" \
  --native-selection "$run_dir/native/native_integration_selection.txt" \
  --accuracy-only-anchor "$run_dir/cost_local4" \
  --accuracy-only-finer "$run_dir/cost_local5" \
  --output "$run_dir/cost_refined"
test -s "$run_dir/cost_refined/complete.rc"
python "$driver" diagnose --replot "$run_dir/cost_refined"
test -s "$run_dir/cost_refined/accuracy_cost.png"

fom_driver="projects/desy1xplanck/tests/check_fom_convergence.py"
# A contour rebuild already runs the four-stage FoM screen. Run each
# benchmark once and retain the screen beside its reference.
run_mpi 7 "$fom_driver" --mpi --probe shear --save-fisher-contours \
  --output "$run_dir/contour_shear"
test -s "$run_dir/contour_shear/reference/reference.json"
test -s "$run_dir/contour_shear/fisher/fom_accuracy.tsv"
run_mpi 5 "$fom_driver" --mpi --probe 6x2pt --save-fisher-contours \
  --output "$run_dir/contour_joint"
test -s "$run_dir/contour_joint/reference/reference.json"
test -s "$run_dir/contour_joint/fisher/fom_accuracy.tsv"
echo "Complete: $run_dir"
