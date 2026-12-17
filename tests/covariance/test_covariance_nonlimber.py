"""Validate all-pairs Gaussian non-Limber spectra with direct Bessel sums.

The shared checks run against this project's compiled interface.
"""

import survey_inputs
from survey_inputs import ci
from shared_test_units.covariance_suites.nonlimber import build_spectrum_inputs
from shared_test_units.covariance_suites.nonlimber import build_nonlimber

survey, spectra = build_spectrum_inputs(ci=ci, survey_inputs=survey_inputs)
(
    test_direct_bessel_reference,
    test_backends_threads_and_high_ell,
) = build_nonlimber(ci=ci, spectra=spectra)
