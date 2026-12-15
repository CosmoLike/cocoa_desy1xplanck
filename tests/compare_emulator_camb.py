"""Compare the candidate matter emulator with CAMB on DES Y3 × Planck PR4.

Run from activated Cocoa (one project at a time):
    python projects/desy1xplanck/tests/compare_emulator_camb.py
    mpirun -n 2 --bind-to none python -m mpi4py \
      projects/desy1xplanck/tests/compare_emulator_camb.py --mpi --probe 6x2pt

MPI assigns independent parameter points or Fisher columns to each rank;
OpenMP accelerates each rank's model evaluations. Keep BLAS at one thread.

The shared Cocoa test uses the numbered example's cosmological priors,
restricted to 0.2 < Omega_m < 0.475 and 0.89 <= ns <= 1.04. The physical
baryon density satisfies Omega_b*(H0/100)^2 < 0.035, with mnu fixed at
0.06 eV. The saved broad and focused tables vary sampled cosmological
and nuisance parameters together. Both calculations use plain mead2020 (the HMCode2020
nonlinear model) as the nonlinear matter power. The EMUL2 candidate
uses emulated distances and spectra. --probe selects cosmic shear
or the full 6x2pt (the optical 3x2pt plus the three CMB-lensing
cross-correlations), each with its own benchmark folder.

At each cosmology both routes predict the masked data vector m. The
score is the prediction distance

    delta_chi2 = (m_EMUL2 - m_CAMB)^T C^-1 (m_EMUL2 - m_CAMB),

with C the benchmark covariance (only the rows kept by the mask
count): the error of the emulated prediction in units of the
measurement noise. It is not the difference between two
fits to the measured data. A point passes when delta_chi2 < --limit
(default 1). Failed and nonfinite points are kept and counted, never
redrawn. With the default arguments the points are the saved tables in
the probe's folder of tests/fisher_reference/: prior_25_joint.txt (25 broad
points drawn from the prior) and focused_25_joint.txt (25 points drawn near
the fiducial from the saved Fisher forecast).

Use EMULATOR_CODE_DIR and EMULATOR_DATA_DIR to select candidate checkouts.
COCOA_TEST_INTERFACE_DIR optionally selects an independently built native
interface. Results, including failed points, go under chains/.

The normal command compares fixed broad and focused cosmologies and uses a
saved Fisher reference for the contour when available. The vector test is
independent of the Fisher diagnostic. Run check_fom_convergence.py
separately to assess CAMB Fisher numerical settings.

The process exits with status 1 when any comparison failed, else 0.
With --advisory, large delta_chi2 values are only reported, and the run
fails only on an incomplete calculation (a missing CAMB prediction, no
valid vector, or an incomplete Fisher calculation). Look
first at status.txt and summary.txt in the run folder below chains/.
The procedure itself is shared_test_units.run_matter_emulator_prior_check
(cosmolike_core); this file only selects the project's benchmark.
"""

import argparse
import os
from pathlib import Path
import sys

# Set thread ownership before NumPy, TensorFlow or the native library loads.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

project = Path(__file__).resolve().parents[1]
root = project.parents[1]
core = root / "external_modules/code/cosmolike_core"
interface = Path(os.environ.get("COCOA_TEST_INTERFACE_DIR", project / "interface"))
sys.path.insert(0, str(core))
sys.path.insert(0, str(interface))
sys.path.insert(0, str(root / "cobaya"))
from shared_test_units.worker_process import RANK_CPUS

import cosmolike_desy1xplanck_interface as ci
from shared_test_units import (
    run_matter_emulator_prior_check,
    plot_matter_emulator_fisher,
)

# The 6x2pt benchmark YAML bounds the clustering amplitude
# of every lens bin i with (A_s/2.1)(b_i/b_i,fid)^2 <= 8 (10^9 A_s =
# As_1e9, b_i = DES_B1_i). The shared Fisher refuses an external prior
# it is not told about, so each cut is declared as (amplitude, bias,
# reference 10^9 A_s, fiducial b_i, limit) and kept as a hard boundary
# of the bounded Fisher contours.
AMPLITUDE_BIAS_CUTS = {
    "amplitude_cut_DES_B1_1": (
        "As_1e9",
        "DES_B1_1",
        2.1,
        1.5,
        8.,
    ),
    "amplitude_cut_DES_B1_2": (
        "As_1e9",
        "DES_B1_2",
        2.1,
        1.8,
        8.,
    ),
    "amplitude_cut_DES_B1_3": (
        "As_1e9",
        "DES_B1_3",
        2.1,
        1.8,
        8.,
    ),
    "amplitude_cut_DES_B1_4": (
        "As_1e9",
        "DES_B1_4",
        2.1,
        1.9,
        8.,
    ),
}


# E5 compares only points whose CAMB sigma8 lies in this window, the
# fiducial region the samplers reach: random and focused points outside
# it are drawn again; rows of a --points table outside it are not scored.
SIGMA8_WINDOW = (0.6, 1.0)


def main(
    *,
    fisher=False,  # True runs the CAMB Fisher convergence check
    ladders=None,  # named accuracy ladders available to the Fisher check
):
    """Parse the command line and run the shared comparison for this project.

    Arguments:
      fisher = False for the emulator comparison (this file's command); True for the
               CAMB-only FoM convergence check that check_fom_convergence.py runs. The
               two modes share the benchmark and the MPI split. The Fisher mode adds
               --validate-fisher-steps and --save-fisher-contours; the comparison adds
               --no-fisher, --fisher-reference and --plot-only.

    Exits the process with status 1 when any comparison failed, else 0.
    """
    description = (
        "Test CAMB Fisher FoM convergence with one fixed stencil spacing."
        if fisher else __doc__
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--probe",
        choices=("shear", "6x2pt"),
        default="shear",
        help="Select the matching fixed DES Y3 × Planck PR4 benchmark",
    )
    parser.add_argument("--configuration", default=None)
    parser.add_argument("--benchmark-root", type=Path,
                        help="Run-local copy of tests/fisher_reference")
    parser.add_argument(
        "--models",
        type=int,
        default=25,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=137,
    )
    parser.add_argument(
        "--limit",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--points",
        type=Path,
        help="Named-column parameter table instead of random draws",
    )
    parser.set_defaults(
        no_fisher=False,
        fisher_reference=None,
        plot_only=None,
        validate_fisher_steps=False,
        save_fisher_contours=False,
    )
    if fisher:
        parser.add_argument(
            "--validate-fisher-steps",
            action="store_true",
            help="Explicitly audit full h/h2 and higher-accuracy grids",
        )
        parser.add_argument(
            "--save-fisher-contours",
            action="store_true",
            help="Also integrate bounded contours for future plots",
        )
    else:
        parser.add_argument(
            "--no-fisher",
            action="store_true",
            help="Omit the saved Fisher contour",
        )
        parser.add_argument(
            "--fisher-reference",
            type=Path,
            help="Use a different saved Fisher reference directory",
        )
    parser.add_argument(
        "--output",
        type=Path,
        help="New result directory below project chains/",
    )
    if not fisher:
        parser.add_argument(
            "--plot-only",
            type=Path,
            help="Redraw a completed comparison directory",
        )
    parser.add_argument(
        "--fisher-sample-power",
        type=int,
        default=18,
        help="log2 bounded-Fisher proposals per repetition",
    )
    parser.add_argument(
        "--advisory",
        action="store_true",
        help="Report error sizes; fail only incomplete calculations",
    )
    parser.add_argument(
        "--local-points",
        type=Path,
        default=None,
        help="Override the automatically selected focused Fisher points",
    )
    parser.add_argument(
        "--mpi",
        action="store_true",
        help="Distribute points and Fisher columns across MPI ranks",
    )
    parser.set_defaults(ladder=None, lcdm=False)
    if fisher and ladders:
        parser.add_argument(
            "--ladder",
            choices=ladders,
            help="Run this accuracy ladder of check_fom_convergence.py",
        )
    args = parser.parse_args()
    figure_title = (
        "DES Y3 × Planck PR4 cosmic shear: EMUL2 versus CAMB"
        if args.probe == "shear" else
        "DES Y3 × Planck PR4 6×2pt: EMUL2 versus CAMB"
    )
    if args.ladder and args.validate_fisher_steps:
        parser.error("--ladder belongs to the cheap screen, not --validate-fisher-steps.")
    benchmark = (args.benchmark_root.resolve() if args.benchmark_root is not None
                 else project / "tests/fisher_reference")
    if "shear" != args.probe:
        benchmark = benchmark / args.probe
    benchmark_yaml = benchmark / "benchmark.yaml"
    if args.configuration is None:
        args.configuration = str(benchmark_yaml)
    standard_configuration = (project / args.configuration).resolve() == benchmark_yaml
    # Each rank owns its Cobaya model and native state. The shared test
    # distributes different jobs and lets rank zero write combined results.
    # Cobaya's own MPI remains disabled; this driver owns the work split.
    mpi_comm = None
    if args.mpi:
        from mpi4py import MPI
        mpi_comm = MPI.COMM_WORLD
    elif 1 < int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")):
        parser.error("Use --mpi with mpirun to distribute work without duplicate writes.")
    if 1 > args.models or 0 >= args.limit:
        parser.error("models and limit must be positive")
    points_file = args.points.resolve() if args.points is not None else None
    if args.plot_only is not None:
        if mpi_comm is not None and 0 != mpi_comm.Get_rank():
            sys.exit(0)
        output = args.plot_only.resolve()
        local = output / "local"
        plot_matter_emulator_fisher(
            output=output / "fisher",
            points_file=output / "points.txt",
            distances_file=output / "distances.txt",
            project_name=figure_title,
            local_points_file=local / "points.txt" if local.is_dir() else None,
            local_distances_file=local / "distances.txt" if local.is_dir() else None,
        )
        sys.exit(0)
    output_dir = args.output.resolve() if args.output is not None else None
    local_points = args.local_points.resolve() if args.local_points is not None else None
    # Use the saved cosmologies for the standard benchmark run.
    # The standard run (benchmark YAML, 25 models, seed 137, no
    # --points table) reads the saved point tables instead of drawing.
    fixed_points = (standard_configuration and 25 == args.models
                    and 137 == args.seed and points_file is None)
    fisher_reference = args.fisher_reference
    if fisher_reference is not None:
        fisher_reference = fisher_reference.resolve()
    # Reference regeneration must draw fresh tables from the new Fisher
    # matrix. Only the emulator comparison consumes the saved tables.
    if fixed_points and not fisher:
        points_file = benchmark / "prior_25_joint.txt"
        if local_points is None:
            local_points = benchmark / "focused_25_joint.txt"
        for required_table in (points_file, local_points):
            if not required_table.is_file():
                parser.error(f"Required benchmark table is missing: {required_table}")
    if standard_configuration and fisher_reference is None:
        fisher_reference = benchmark
    os.chdir(root)
    first_example = ((standard_configuration and "shear" == args.probe) or
                     (project / args.configuration).resolve() == project / "EXAMPLE_EVALUATE1.yaml")
    cuts = AMPLITUDE_BIAS_CUTS if fisher and standard_configuration and "shear" != args.probe else None
    failed = run_matter_emulator_prior_check(
        sigma8_window=SIGMA8_WINDOW,
        amplitude_bias_cuts=cuts,
        project=project,
        mpi_comm=mpi_comm,
        configuration=args.configuration,
        get_precision=ci.get_inv_cov_masked,
        n_models=args.models,
        # These four absolute steps shift the source n(z) of each shear
        # bin in redshift. All accuracy stages use the same steps.
        fisher_steps={
            "DES_DZ_S1": 0.0036,
            "DES_DZ_S2": 0.0030,
            "DES_DZ_S3": 0.0022,
            "DES_DZ_S4": 0.0034,
        } if fisher and first_example else None,
        # Keep the shear benchmark's highest CosmoLike and CAMB settings.
        fisher_confirmation_settings=(
            {"accuracyboost": 3.0, "integration_accuracy": 2},
            {"AccuracyBoost": 3.0, "k_per_logint": 75},
        ) if first_example and not args.ladder else None,
        seed=args.seed,
        limit=args.limit,
        fisher=fisher,
        fisher_accuracy_ladder=ladders[args.ladder] if args.ladder else None,
        validate_fisher_steps=args.validate_fisher_steps,
        save_fisher_contours=args.save_fisher_contours,
        fisher_reference=None if args.no_fisher else fisher_reference,
        focused_models=25 if fixed_points or local_points is not None else 0,
        output_dir=output_dir,
        fisher_sample_power=args.fisher_sample_power,
        points_file=points_file,
        local_points_file=local_points,
        advisory=args.advisory,
        project_name=figure_title,
    )
    sys.exit(1 if failed else 0)

if "__main__" == __name__:
    main()
