"""Numerical and matrix checks shared by the survey covariance runners."""

from pathlib import Path
import sys

CORE = Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(CORE))

from shared_test_units.covariance_checks import (
    test_combined_change_cannot_hide_behind_small_steps,
    test_corrupt_covariance,
    test_default_meets_full_screen,
    test_indefinite_even_with_positive_diagonal,
    test_mask_before_solve_and_marginalize,
    test_no_qualifying_setting,
    test_one_flat_direction_does_not_certify_the_other,
)
