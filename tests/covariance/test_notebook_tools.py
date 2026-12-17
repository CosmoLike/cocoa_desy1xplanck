"""Test the portable notebook boundary and shared plotting conventions.

The shared checks run against this project's compiled interface.
"""

import unittest

from survey_inputs import ci
from shared_test_units.covariance_suites.notebook_tools import build_notebook_tools

(
    NotebookCovariance,
    test_forecast_archive_preserves_arrays_and_resolved_settings,
) = build_notebook_tools(ci=ci)


if "__main__" == __name__:
    unittest.main()
