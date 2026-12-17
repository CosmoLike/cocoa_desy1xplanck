"""Check real-space and Fourier covariance assembly and comparison to likelihood data.

The shared checks run against this project's compiled interface.

Run from Cocoa/:

  python -m pytest projects/desy1xplanck/tests/covariance/test_covariance_survey.py
"""

import survey_inputs
from survey_inputs import ci
from shared_test_units.covariance_suites.survey_and_cli import build_survey

import numpy as np
from cosmolike_notebook_utils.covariance.survey import observable_rows


def test_observable_layout():
    """Retain the actual survey dimensions and only measured pair exclusions."""
    # DES Y3 × Planck (6 lens, 4 source bins): 10 xi+ + 10 xi- + 24 gamma_t + 6 w
    # = 50 rows; an 8 + 8 bin layout with three gamma_t pairs excluded:
    # 36 + 36 + (64 - 3) + 8 = 141 rows, 61 of them gamma_t (probe 2)
    des = observable_rows(nlens=6, nsource=4)
    roman = observable_rows(
        nlens=8,
        nsource=8,
        excluded_gammat=(
            (6, 0),
            (7, 0),
            (7, 1),
        ),
    )
    assert des.shape == (50, 3)
    assert roman.shape == (141, 3)
    assert 61 == np.sum(2 == roman[:, 0])


# Pytest collects the bound test functions assigned at module scope.
(
    test_compressed_transform,
    test_complete_connected_projection,
    test_band_rebinning_and_thread_determinism,
    test_supplied_formats_and_cuts,
    test_defined_null_rows_require_a_physical_mask,
    test_bad_file_indices_fail_before_selection,
) = build_survey(ci=ci, setup=survey_inputs)
