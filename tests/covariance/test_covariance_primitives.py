"""Check Gaussian covariance primitives and connected covariance projection.

The shared checks run against this project's compiled interface.

Run from Cocoa/:

  python -m pytest projects/desy1xplanck/tests/covariance/test_covariance_primitives.py
"""

import unittest

from survey_inputs import ci
from shared_test_units.covariance_suites.kernels import build_primitives

# Pytest discovers the returned tests at module scope.
(
    CovariancePrimitives,
    test_connected_blocks_and_threads,
    test_connected_rejects_invalid_inputs,
) = build_primitives(ci=ci)


if "__main__" == __name__:
    unittest.main()
