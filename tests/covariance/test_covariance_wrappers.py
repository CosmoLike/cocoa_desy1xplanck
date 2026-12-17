"""Check Gaussian covariance wrappers and refinement of their input power tables.

The shared checks run against this project's compiled interface.
"""

from survey_inputs import ci
from shared_test_units.covariance_suites.wrappers import build_wrappers

(
    test_realspace_wrapper_matches_blocks,
    test_fourier_wrapper_matches_numpy,
    test_wrapper_rejects_invalid_shapes_and_fields,
    test_armadillo_axes_and_input_ownership,
    tables,
    test_refinement_one_preserves_every_input,
    test_nested_natural_cubic_all_fields,
    test_refinement_keeps_inputs_and_boost_eight_nodes,
) = build_wrappers(ci=ci)
