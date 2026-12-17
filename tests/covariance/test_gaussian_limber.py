"""Check the independent Gaussian and halo quadrature controls on a small survey.

The shared checks run against this project's compiled interface.
"""

import survey_inputs
from survey_inputs import ci
from shared_test_units.covariance_suites.gaussian_limber import build_gaussian_limber

(
    test_resolved_levels_are_independent,
    test_cluster_rejects_explicit_levels_before_using_interface,
    native_threads,
    test_gaussian_and_halo_changes_stay_in_their_components,
    test_limber_spectra_against_data_vector,
) = build_gaussian_limber(ci=ci, setup=survey_inputs)
