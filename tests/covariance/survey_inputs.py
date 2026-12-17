"""Bind the two-bin integration checks to the desy1xplanck covariance library.

The synthetic survey has overlapping lenses and opposite magnification
signs. Its area and lens photo-z convention are the project inputs. The
shared module generates the tables and installs the same physical model.
"""

from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
CODE = PROJECT.parents[1] / "external_modules/code"
sys.path.insert(0, str(CODE / "cosmolike_core"))
sys.path.insert(0, str(CODE / "CAMB"))
sys.path.insert(0, str(PROJECT / "interface"))

# Record the rank CPU mask before loading the native OpenMP runtime.
from shared_test_units.worker_process import RANK_CPUS
from shared_test_units.covariance_suites import survey_and_cli as survey_inputs
from shared_test_units.covariance_suites.survey_and_cli import panel_edges
import cosmolike_desy1xplanck_interface as ci

AREA_DEG2 = 4143.0
CAP_AREA_DEG2 = AREA_DEG2
LENS_STRETCH = (1.0, 1.0)


def create_inputs(directory):
    """Write the synthetic n(z), configuration and CAMB tables in directory."""
    survey_inputs.create_inputs(directory=directory, area_deg2=AREA_DEG2)


def initialize(ci, directory):
    """Install the tables in ci and return the resolved configuration."""
    return survey_inputs.initialize(ci=ci, directory=directory, lens_stretch=LENS_STRETCH)
