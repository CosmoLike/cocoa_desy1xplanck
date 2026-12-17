"""Expose shared halo integral inputs to this project's diagnostics.

CosmologyPrefix describes the C-facing cosmology fields; HaloInputs
holds the test arrays, and row_pointers exposes their NumPy rows to
the compiled interface. Run the bound halo checks from Cocoa/:

  python -m pytest projects/desy1xplanck/tests/covariance/test_covariance_halo.py
"""

from pathlib import Path
import sys

CORE = Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(CORE))
from shared_test_units.covariance_suites.inputs_and_svd import (
    CosmologyPrefix, HaloInputs, row_pointers,
)
