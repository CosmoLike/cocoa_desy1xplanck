"""Compute a run-local LCDM Fisher reference for a DES Y3 x Planck probe.

From Cocoa/, run:
  python projects/desy1xplanck/tests/data_vector/survey_fisher_planck.py --configuration benchmark.yaml --output run_dir --probe shear
Use ``--help`` for the CLI; ``--probe`` also accepts ``3x2pt`` and ``6x2pt``.
Use ``--mpi`` for multiple ranks. Results go to the output directory.
"""

import argparse
from functools import partial
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT.parents[1]
CORE = ROOT / "external_modules/code/cosmolike_core"
INTERFACE = Path(os.environ.get("COCOA_TEST_INTERFACE_DIR", PROJECT / "interface"))
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(INTERFACE))
sys.path.insert(0, str(PROJECT / "tests"))
sys.path.insert(0, str(ROOT / "cobaya"))

import shared_test_units.worker_process
import cosmolike_desy1xplanck_interface as ci
from compare_emulator_camb import AMPLITUDE_BIAS_CUTS, SIGMA8_WINDOW
from shared_test_units import run_matter_emulator_prior_check


def main():
    """Parse the probe configuration and run its Fisher reference calculation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe", choices=("shear", "3x2pt", "6x2pt"), required=True)
    parser.add_argument("--mpi", action="store_true")
    args = parser.parse_args()
    configuration = args.configuration.resolve()
    output = args.output.resolve()
    comm = None
    if args.mpi:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
    elif int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
        parser.error("Use --mpi with several ranks")
    os.chdir(ROOT)
    shear = args.probe == "shear"
    get_model = None
    if "6x2pt" == args.probe:
        from fisher_replay import make_replay_model

        rank = comm.Get_rank() if comm is not None else 0
        # Bind the run folder and rank once. Fisher calls get_model(info)
        # with each stage's own numerical settings.
        get_model = partial(
            make_replay_model,
            output=output,
            rank=rank,
        )
    failed = run_matter_emulator_prior_check(
        project=PROJECT,
        configuration=configuration,
        get_precision=ci.get_inv_cov_masked,
        get_model=get_model,
        fisher=True,
        save_fisher_contours=True,
        output_dir=output,
        n_models=25,
        sigma8_window=SIGMA8_WINDOW,
        mpi_comm=comm,
        amplitude_bias_cuts=None if shear else AMPLITUDE_BIAS_CUTS,
        fisher_steps={
            "DES_DZ_S1": 0.0036,
            "DES_DZ_S2": 0.0030,
            "DES_DZ_S3": 0.0022,
            "DES_DZ_S4": 0.0034,
        } if shear else None,
        fisher_confirmation_settings=(
            {"accuracyboost": 3.0, "integration_accuracy": 2},
            {"AccuracyBoost": 3.0, "k_per_logint": 75},
        ) if shear else None,
        project_name=f"DES Y3 x Planck PR4 {args.probe}",
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
