"""Check halo integrals and their contributions to the non-Gaussian covariance.

The shared checks run against this project's compiled interface.
"""

import unittest

import survey_inputs
from survey_inputs import ci
from shared_test_units.covariance_suites.halo import build_halo

(
    HaloCovariance,
    NonGaussianCovariance,
) = build_halo(ci=ci, setup=survey_inputs)


if "__main__" == __name__:
    unittest.main()
