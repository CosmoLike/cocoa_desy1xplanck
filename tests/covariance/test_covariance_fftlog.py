"""Check covariance spectra and the radial transforms used in their projection.

The shared checks run against this project's compiled interface.
"""

import unittest

import survey_inputs
from survey_inputs import ci
from shared_test_units.covariance_suites.fftlog import row_addresses
from shared_test_units.covariance_suites.fftlog import build_fftlog

(
    transform_library,
    test_gaussian_bessel_integrals,
    test_lensing_observer_endpoint,
    CovarianceSpectra,
) = build_fftlog(ci=ci, setup=survey_inputs)


if "__main__" == __name__:
    unittest.main()
