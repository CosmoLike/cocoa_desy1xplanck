"""Validate all-pairs Gaussian non-Limber spectra with direct Bessel sums.

The shared checks run against this project's compiled interface.

Run from Cocoa/:

  python -m pytest projects/desy1xplanck/tests/covariance/test_covariance_nonlimber.py
"""

import survey_inputs
from survey_inputs import ci
from shared_test_units.covariance_suites.inputs_and_svd import build_spectrum_inputs
from shared_test_units.covariance_suites.inputs_and_svd import build_nonlimber

# Pytest discovers the returned tests at module scope.
survey, spectra = build_spectrum_inputs(ci=ci, survey_inputs=survey_inputs)
# Pytest discovers the returned tests at module scope.
(
    test_direct_bessel_reference,
    test_backends_threads_and_high_ell,
) = build_nonlimber(ci=ci, spectra=spectra)
