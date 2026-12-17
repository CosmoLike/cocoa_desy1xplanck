#!/bin/bash
# ------------------------------------------------------------------------------
# run_hybrid_emulator.sh: the hybrid-emulator test of the desy1xplanck
# end-to-end test run. It compares the EMUL2 emulator against CAMB at the
# hybrid-emulator-test points of cosmic shear and 6x2pt, and writes the
# records of each probe into the run folder, RUN/e5_<probe>/. It copies
# nothing into tests/: publish_run.sh does that after the run. Its stage:
#   7  hybrid-emulator test: EMUL2 against CAMB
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
if begin_stage 7 "hybrid-emulator test: EMUL2 against CAMB"; then
  STEP_THREADS="${THREADS:?}"
  # the run folder as an absolute path, with symbolic links resolved
  # (pwd -P); $(...) runs the cd in a subshell, so this shell stays in
  # Cocoa/
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  # benchmark_prepare writes the w0wa settings this run selected into the
  # run's copies of the two benchmark yamls, RUN/tests/fisher_reference/
  # benchmark.yaml (shear) and 6x2pt/benchmark.yaml; points, masks, data
  # and prior cuts keep their bytes. The comparisons below read them.
  run_step benchmark_prepare 1 "${CORE_DIR:?}/shared_test_units/survey_reporting.py" benchmarks \
    prepare \
    --project "${PROJECT_DIR:?}" \
    --run "${RUN_ABS:?}" \
    || { error "STEP FAILED: benchmark_prepare"; return 1; }
  # EMUL2 against CAMB at the hybrid-emulator-test points of each probe.
  #
  # --benchmark-root DIR: the run's copy of tests/fisher_reference, which
  # benchmark_prepare wrote. --probe picks the benchmark folder inside it
  # and its saved points, prior_25_joint.txt (25 broad points) and
  # focused_25_joint.txt (25 focused points):
  #   --probe shear -> DIR/benchmark.yaml
  #   --probe 6x2pt -> DIR/6x2pt/benchmark.yaml
  #
  # --output DIR: compare_emulator_camb.py writes its records into DIR
  # (summary.txt, status.txt, points.txt, distances.txt, local/ and
  # fisher/). DIR must be below the project's chains/ folder, and the
  # run folder is:
  #   --probe shear -> projects/desy1xplanck/chains/data_vector_tests/<run>/e5_shear/
  #   --probe 6x2pt -> projects/desy1xplanck/chains/data_vector_tests/<run>/e5_6x2pt/
  # No later step of the run reads these folders. publish_run.sh copies
  # them into tests/data_vector/figures/e5_<probe>/ when the user
  # publishes the run.
  #
  # --advisory: report the error of every point, but do not fail on it.
  # Without it, the script exits with status 1 when a point has
  # delta_chi2 >= --limit (1 by default). With it, the status is 1 only
  # when the calculation is incomplete, for example a setup error or a
  # point where CAMB gives no finite result. So the warning of a step
  # means "the test did not finish", not "the emulator is not accurate
  # enough"; the errors are in the step log and in RUN/e5_<probe>/:
  #   one point at delta_chi2 = 1.7, every point computed
  #     with --advisory -> status 0; without it -> status 1
  #   CAMB gives no finite result at one point
  #     with --advisory -> status 1 and "TEST FAILED: emulator_<probe>"
  run_step emulator_shear "${RANKS:?}" "${TESTS_DIR:?}/compare_emulator_camb.py" \
    --benchmark-root "${RUN_ABS:?}/tests/fisher_reference" \
    --probe shear \
    --mpi \
    --advisory \
    --output "${RUN_ABS:?}/e5_shear" \
    || warning "TEST FAILED: emulator_shear"
  run_step emulator_6x2pt "${RANKS:?}" "${TESTS_DIR:?}/compare_emulator_camb.py" \
    --benchmark-root "${RUN_ABS:?}/tests/fisher_reference" \
    --probe 6x2pt \
    --mpi \
    --advisory \
    --output "${RUN_ABS:?}/e5_6x2pt" \
    || warning "TEST FAILED: emulator_6x2pt"
fi
unset -v RUN_ABS
