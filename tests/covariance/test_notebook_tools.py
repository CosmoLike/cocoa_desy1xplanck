"""Test the portable notebook boundary and shared plotting conventions.

The shared checks run against this project's compiled interface.

Run from Cocoa/:

  python -m pytest projects/desy1xplanck/tests/covariance/test_notebook_tools.py
"""

import unittest

from survey_inputs import ci
from shared_test_units.covariance_suites.survey_and_cli import build_notebook_tools

# Pytest discovers the returned tests at module scope.
(
    NotebookCovariance,
    test_forecast_archive_preserves_arrays_and_resolved_settings,
) = build_notebook_tools(ci=ci)


if "__main__" == __name__:
    unittest.main()
