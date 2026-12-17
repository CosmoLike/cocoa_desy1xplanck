"""Independent checks of full-sky spin-bin and discrete Fourier operators.

The shared checks run against this project's compiled interface.
"""

import unittest

from survey_inputs import ci
from shared_test_units.covariance_suites.operators import build_operators

CovarianceOperators = build_operators(ci=ci, angular_bins=(900.0, 27))


if "__main__" == __name__:
    unittest.main()
