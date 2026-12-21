"""Print matched C and Python FAST-PT spectra at this survey's fiducial."""
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("COCOA_TEST_OMP_THREADS", "4"))
    project = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project.parents[1] / "external_modules/code/cosmolike_core"))
    from shared_test_units.fastpt_kernels import main
    raise SystemExit(main(project=project.name))
