"""Run the fixed-derivative covariance accuracy check from Cocoa/."""

from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
CORE = PROJECT.parents[1] / "external_modules/code/cosmolike_core"
sys.path[:0] = [str(PROJECT / name) for name in ("tests", "covariance", "interface")]
sys.path.insert(0, str(CORE))

from shared_test_units.covariance_fom import main
from accuracy_profiles import profiles


if "__main__" == __name__:
    raise SystemExit(main(project=PROJECT, profiles=profiles()))
