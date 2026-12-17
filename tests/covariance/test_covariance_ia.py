"""Gaussian NLA/TATT spectra and parity-aware real-space covariance checks.

The shared checks run against this project's compiled interface.

Run from Cocoa/:

  python -m pytest projects/desy1xplanck/tests/covariance/test_covariance_ia.py
"""

import survey_inputs
from survey_inputs import ci
from shared_test_units.covariance_suites.inputs_and_svd import build_spectrum_inputs
from shared_test_units.covariance_suites.inputs_and_svd import build_ia

# Pytest discovers the returned tests at module scope.
survey, spectra = build_spectrum_inputs(ci=ci, survey_inputs=survey_inputs)
# Pytest discovers the returned tests at module scope.
(
    test_tatt_nla_limit_and_nonlimber,
    test_tatt_against_data_vector_projection,
    test_b_covariance_signs_and_noise_once,
    test_gaussian_options_leave_ssc_cng_unchanged,
) = build_ia(ci=ci, spectra=spectra)
