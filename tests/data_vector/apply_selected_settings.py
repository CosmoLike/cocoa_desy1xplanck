"""Report the selected settings of a test run, or apply a reviewed report.

A test run writes no yaml of the repository. Its selection steps write
their choices into the run's working copies of the baseline yamls. At the
end, run_end_to_end.sh calls this script with --compare-yamls: it writes
RUN_FOLDER/recommended_settings.tsv, the settings in which the working
copies differ from tests/baseline_yamls/. The user reviews that report and
applies it to the project yamls with --from-report.

This file holds no logic of its own: main() of
shared_test_units/survey_reporting.py (in cosmolike_core) does the work.
It receives this file's path, from which it finds the project folder and
its tests/baseline_yamls/.

Applying a report, from the Cocoa/ folder:

    python projects/desy1xplanck/tests/data_vector/apply_selected_settings.py \\
        --from-report RUN_FOLDER/recommended_settings.tsv \\
        [--change-log RUN_FOLDER/yaml_changes.tsv]

Exit status 1 means a file was refused: one of its current values changed
after the run. That file is left unchanged and its lines stay in the
report, to apply by hand.
"""

from pathlib import Path
import sys

# parents[4] of this file is Cocoa/: [0] data_vector, [1] tests,
# [2] the project, [3] projects, [4] Cocoa
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "external_modules/code/cosmolike_core"))
from shared_test_units.survey_reporting import main


if "__main__" == __name__:
    raise SystemExit(main(script=__file__))
