"""Check low-mass extrapolation away from the fiducial cosmology.

The shared checks run against this project's compiled interface.

Run from Cocoa/:

  python -m pytest projects/desy1xplanck/tests/covariance/test_wynn_cosmologies.py
"""

from survey_inputs import ci
from survey_inputs import PROJECT
import sys

sys.path.insert(0, str(PROJECT / "covariance"))
import desy1xplanck_covariance as survey
from shared_test_units.covariance_suites.inputs_and_svd import build_wynn_cosmologies

test_wynn_against_deep_finite_integral = build_wynn_cosmologies(ci=ci, survey=survey)
