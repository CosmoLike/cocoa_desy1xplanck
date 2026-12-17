"""Check mask-derived pair counts against direct spherical geometry.

The shared checks run against this project's compiled interface.
"""

import unittest

from survey_inputs import CAP_AREA_DEG2, ci
from shared_test_units.covariance_suites.mask import build_mask

CovarianceMask = build_mask(ci=ci, area_deg2=CAP_AREA_DEG2)


if "__main__" == __name__:
    unittest.main()
