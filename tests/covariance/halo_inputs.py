"""Bind the shared halo integral inputs for standalone project diagnostics."""

from pathlib import Path
import sys

CORE = Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(CORE))
from shared_test_units.covariance_suites.halo_inputs import (
    CosmologyPrefix, HaloInputs, row_pointers,
)
