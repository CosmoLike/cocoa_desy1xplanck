"""Validate cNG tree-level angular averages before adding halo moments.

The shared checks run against this project's compiled interface.
"""

import unittest

from survey_inputs import ci
from shared_test_units.covariance_suites.perturbation import build_perturbation

PerturbationCovariance = build_perturbation(ci=ci)


if "__main__" == __name__:
    unittest.main()
