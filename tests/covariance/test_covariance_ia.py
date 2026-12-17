"""Gaussian NLA/TATT spectra and parity-aware real-space covariance checks.

The shared checks run against this project's compiled interface.
"""

import survey_inputs
from survey_inputs import ci
from shared_test_units.covariance_suites.nonlimber import build_spectrum_inputs
from shared_test_units.covariance_suites.ia import build_ia

survey, spectra = build_spectrum_inputs(ci=ci, survey_inputs=survey_inputs)
(
    test_tatt_nla_limit_and_nonlimber,
    test_tatt_against_data_vector_projection,
    test_b_covariance_signs_and_noise_once,
    test_gaussian_options_leave_ssc_cng_unchanged,
) = build_ia(ci=ci, spectra=spectra)
