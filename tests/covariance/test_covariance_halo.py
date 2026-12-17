"""Check halo integrals and their contributions to the non-Gaussian covariance.

The shared checks run against this project's compiled interface.

Run from Cocoa/:

  python -m pytest projects/desy1xplanck/tests/covariance/test_covariance_halo.py
"""

import unittest

import survey_inputs
from survey_inputs import ci
from shared_test_units.covariance_suites.kernels import build_halo

# Pytest collects these bound test classes from the module globals.
(
    HaloCovariance,
    NonGaussianCovariance,
) = build_halo(ci=ci, setup=survey_inputs)


if "__main__" == __name__:
    unittest.main()
