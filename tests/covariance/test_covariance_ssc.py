"""Check the mask normalization and supplied-response SSC calculation.

The shared checks run against this project's compiled interface.

Run from Cocoa/:

  python -m pytest projects/desy1xplanck/tests/covariance/test_covariance_ssc.py
"""

import unittest

from survey_inputs import CAP_AREA_DEG2, ci
from shared_test_units.covariance_suites.kernels import build_ssc

SuperSampleCovariance = build_ssc(ci=ci, area_deg2=CAP_AREA_DEG2)


if "__main__" == __name__:
    unittest.main()
