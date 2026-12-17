"""Check low-mass extrapolation away from the fiducial cosmology.

The shared checks run against this project's compiled interface.
"""

from survey_inputs import ci
from survey_inputs import PROJECT
import sys

sys.path.insert(0, str(PROJECT / "covariance"))
import desy1xplanck_covariance as survey
from shared_test_units.covariance_suites.wynn_cosmologies import build_wynn_cosmologies

test_wynn_against_deep_finite_integral = build_wynn_cosmologies(ci=ci, survey=survey)
