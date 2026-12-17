"""Locate the project interface for the optional covariance test sector.

pytest reads a file named conftest.py before it collects the tests of
the same folder, so the code here runs first for every test of
tests/covariance. It puts interface/ (the folder of the compiled
module) first on the import path and defines one fixture that skips
the whole folder when the library was compiled without its covariance
code.
"""

from pathlib import Path
import sys

# parents[2] of this file is the project folder; its interface/ folder
# holds the compiled module. Resolving from this file keeps the
# documented commands working from Cocoa/ and from tests/.
project = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project/"interface"))

# Match the CAMB source path requested by the project's Cobaya likelihood.
# Otherwise a covariance test importing the installed package first makes
# a later data-vector test reject its location, even with identical physics.
sys.path.insert(0, str(project.parents[1]/"external_modules/code/CAMB"))

import pytest

# Retain pytest's assertion details in the shared test implementations.
pytest.register_assert_rewrite("shared_test_units.covariance_suites")
sys.path.insert(0, str(project.parents[1] / "external_modules/code/cosmolike_core"))
from shared_test_units.worker_process import RANK_CPUS
import cosmolike_desy1xplanck_interface as ci


# autouse=True applies the fixture to every test of this folder without
# the tests naming it; scope="session" runs it once per pytest run
@pytest.fixture(scope="session", autouse=True)
def covariance_build():
    """Skip this sector when covariance generation was intentionally omitted.

    The compiled module exposes has_covariance = True only when it was
    built with the covariance code; otherwise every covariance test is
    skipped with the rebuild instruction.
    """
    if not getattr(
        ci,
        "has_covariance",
        False,
    ):
        pytest.skip(
            "Covariance generation is disabled. Unset "
            "IGNORE_COSMOLIKE_DESXPLANCK_COVARIANCE after start_cocoa.sh, "
            "then recompile this project.",
        )
