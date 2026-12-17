"""Check the independent Gaussian and halo quadrature controls on a small survey.

The shared checks run against this project's compiled interface.

Run from Cocoa/:

  python -m pytest projects/desy1xplanck/tests/covariance/test_gaussian_limber.py
"""

import survey_inputs
from survey_inputs import ci
from shared_test_units.covariance_suites.survey_and_cli import build_gaussian_limber

# Pytest discovers the returned tests at module scope.
(
    test_resolved_levels_are_independent,
    test_cluster_rejects_explicit_levels_before_using_interface,
    native_threads,
    test_gaussian_and_halo_changes_stay_in_their_components,
    test_limber_spectra_against_data_vector,
) = build_gaussian_limber(ci=ci, setup=survey_inputs)
