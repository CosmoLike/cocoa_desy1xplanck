"""Check Gaussian covariance wrappers and refinement of their input power tables.

The shared checks run against this project's compiled interface.

Run from Cocoa/:

  python -m pytest projects/desy1xplanck/tests/covariance/test_covariance_wrappers.py
"""

from survey_inputs import ci
from shared_test_units.covariance_suites.survey_and_cli import build_wrappers

# The factory returns pytest tests and a fixture named tables. Keeping
# them at module scope lets pytest inject tables into those tests.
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
