"""Check Gaussian covariance primitives and connected covariance projection.

The shared checks run against this project's compiled interface.
"""

import unittest

from survey_inputs import ci
from shared_test_units.covariance_suites.primitives import build_primitives

(
    CovariancePrimitives,
    test_connected_blocks_and_threads,
    test_connected_rejects_invalid_inputs,
) = build_primitives(ci=ci)


if "__main__" == __name__:
    unittest.main()
