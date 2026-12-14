"""Report the selected settings or apply a reviewed report."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "external_modules/code/cosmolike_core"))
from shared_test_units.survey_settings import main


if "__main__" == __name__:
    raise SystemExit(main(script=__file__))
