"""Run the project's covariance accuracy driver.

A fixed derivative matrix holds the mean-signal response constant while
numerical covariance settings change. Optional profiles name the ordinary,
midpoint, postprocessing, and finer halo calculations. From an activated
Cocoa/ directory, check inputs before any expensive step with:

  python projects/desy1xplanck/tests/covariance/check_accuracy.py \
      check --run projects/desy1xplanck/chains/covariance_accuracy
"""

from pathlib import Path
import sys

# This file is under tests/covariance: parents[2] is the project.
# PROJECT.parents[1] is Cocoa, which contains the shared core.
PROJECT = Path(__file__).resolve().parents[2]
CORE = PROJECT.parents[1] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(PROJECT / "interface"))
sys.path.insert(0, str(PROJECT / "covariance"))
sys.path.insert(0, str(PROJECT / "tests"))
sys.path.insert(0, str(CORE))

from shared_test_units.covariance_fom_and_checks import main
from accuracy_profiles import profiles


if "__main__" == __name__:
    raise SystemExit(main(project=PROJECT, profiles=profiles()))
