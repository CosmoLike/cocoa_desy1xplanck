"""Load the compiled library before pytest collects the data-vector checks.

pytest reads this file (a conftest.py) before it imports any test module
of this folder, so the thread setup below applies to every test here.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as u


def pytest_configure():
    """Limit BLAS to one thread and set the requested native OpenMP team.

    The OpenMP build of OpenBLAS fixes its thread limit when it first
    loads. configure_nmodels_threads (cosmolike_core,
    shared_test_units/freeze.py) therefore imports the compiled interface
    with OMP_NUM_THREADS = 1 and the BLAS variables at 1, then restores
    the OpenMP team that the tests require for CosmoLike's own loops.
    allow_missing=True returns without loading anything when the
    interface is not compiled, so tests that do not need it still run.
    """
    u._cct_freeze.configure_nmodels_threads(u=u, allow_missing=True)
