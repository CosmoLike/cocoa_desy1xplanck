"""Measure each 6x2pt integration control at the frozen example2 point.

From Cocoa/, run:
  python projects/desy1xplanck/tests/data_vector/measure_integration_probe_knobs.py --output new.tsv
Use ``--help`` for the CLI. The TSV contains twelve prediction distances and
frozen controls.
"""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cocoa_test_utils as u
from test_accuracy import TestAccuracyAdvisory


def run(output: Path):
    """Measure all six controls at two multipliers and write a fresh TSV."""
    if output.exists():
        raise FileExistsError(output)
    TestAccuracyAdvisory.setUpClass()
    try:
        case = TestAccuracyAdvisory()
        reference = case._ordinary_vector(example="example2", tatt=False)
        info = u.load_frozen_info("example2", tatt=False)
        camb = info["theory"]["camb"]["extra_args"]
        config = Path(u.TESTS_DIR) / "frozen/frozen_config_example2.py"
        rows = []
        for label, _, _ in u.ACCURACY_KNOBS:
            for key in (
                "integration_accuracy_ss", "integration_accuracy_gs",
                "integration_accuracy_gg", "integration_accuracy_gk",
                "integration_accuracy_ks", "integration_accuracy_kk",
            ):
                prefix = f"{key} -> "
                if label.startswith(prefix):
                    factor = int(float(label.removeprefix(prefix)))
                    score = u._run_isolated(
                        function="prediction", example="example2", tatt=False,
                        knob=label, reference_path=reference,
                    )
                    rows.append((key, factor, score))
                    print(f"{key} ×{factor}: Δχ²={score:.9g}", flush=True)
        if len(rows) != 12:
            raise ValueError(f"Expected 12 local-knob rows, found {len(rows)}")
        header = (
            "DES Y3 × Planck PR4 6x2pt NLA, frozen example2 fiducial; "
            f"{datetime.now(timezone.utc).isoformat()}\n"
            "# TestAccuracyAdvisory.test_a0_one_knob_at_a_time; 4 OpenMP threads, 1 BLAS thread\n"
            f"# frozen_config_example2.py sha256={sha256(config.read_bytes()).hexdigest()}\n"
            f"# CAMB AccuracyBoost={camb['AccuracyBoost']} "
            f"k_per_logint={camb['k_per_logint']} kmax={camb['kmax']}\n"
            "# Distance: delta.T @ masked_precision @ delta versus the unmodified example2 prediction\n"
            "# Each row changes one CosmoLike multiplier; other numerical and physical settings stay fixed\n"
            "control\tmultiplier\tprediction_delta_chi2\n"
        )
        body = "".join(f"{key}\t{factor}\t{score:.17g}\n" for key, factor, score in rows)
        output.write_text("# " + header + body)
    finally:
        TestAccuracyAdvisory.doClassCleanups()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
