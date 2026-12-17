"""The joint refinement of the non-Limber cap and the integration level (desy1xplanck).

When the MCMC non-Limber setting of the 6x2pt example is refined, does the
error come from the cap (with its early exits) or from the integration
level? The study lives in the shared module
external_modules/code/cosmolike_core/shared_test_units/nonlimber_checks.py:
its docstring explains the settings, the rows and the records. This driver
gives the project's inputs: the real-space 6x2pt blocks (the N-models
example is the 6x2pt likelihood) and the projection the example runs (FKEM
clustering, Limber galaxy-galaxy lensing); the boundary points follow the
shared rule (edge_points).

Outputs in --output-dir (default
projects/desy1xplanck/chains/nonlimber_joint_refinement/):
nonlimber_cap_reference.json, .npz (detail vectors) and .txt (the
tables). The level-7 vectors go to the reference store.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    OMP_NUM_THREADS=5 python \\
        projects/desy1xplanck/tests/data_vector/nonlimber_joint_refinement.py --dry-run
    OMP_NUM_THREADS=5 mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/desy1xplanck/tests/data_vector/nonlimber_joint_refinement.py --mpi

--dry-run runs the configuration, initialization and A/B/A checks, times
one evaluation of every setting, prints the plan and writes nothing.
"""

import os

# OpenMP and BLAS read these when the compiled libraries load, so they are
# set before numpy, Cobaya or cosmolike is imported. Cobaya's own MPI stays
# off: with --mpi the study splits the points.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

import sys

# The tests folder is not a package; put it on the import path so the
# project's harness (tests/cocoa_test_utils.py) imports from any folder.
TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TESTS_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(TESTS_DIR), "interface"))
import cocoa_test_utils as u

from shared_test_units.nonlimber_checks import JointRefinement, main
from shared_test_units.survey_points_and_blocks import CMB_BLOCKS


# The N-models example is the 6x2pt likelihood; its interface's
# compute_data_vector_3x2pt_real_sizes returns the six blocks. The example
# computes galaxy clustering with FKEM below the cap and galaxy-galaxy
# lensing with Limber at every multipole (adopt_limber_gs 1). Every
# setting keeps that projection.
study = JointRefinement(
    project="desy1xplanck",
    probe="6x2pt",
    space="real",
    sizes_getter="compute_data_vector_3x2pt_real_sizes",
    blocks=CMB_BLOCKS,
    split=("gs", "gg"),
    projection={
        "nonlimber_lowrank_gg": 0,
        "adopt_limber_gg": 0,
        "adopt_limber_gs": 1,
    },
    notes=(
        "galaxy-galaxy lensing is Limber at every multipole (adopt_limber_gs 1): "
        "the cap and the gs early exit do not apply to gamma_t",
    ),
)


if "__main__" == __name__:
    sys.exit(main(u=u, study=study, script=__file__))
