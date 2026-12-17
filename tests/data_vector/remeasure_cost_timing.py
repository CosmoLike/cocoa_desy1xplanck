"""Re-time six 6×2pt settings at the saved target and ten timing points.

What it measures. The complete-model cost diagnostic saves its inputs and
results in tests/data_vector/figures/accuracy_diagnostic/diagnostic.json:
the ordinary 6x2pt w0wa configuration, one target point, ten timing points
and the overrides of every case it measured. This script times six of
those cases again, in the fixed order of TIMING_SEQUENCE: the MCMC setting
("ordinary"), integration_accuracy 10, integration_accuracy 6, native
boost 3 with level 6, then integration_accuracy 10 and the MCMC setting a
second time. Each case is built afresh, warmed up once at the target
point (an untimed evaluation, so first-time allocations do not enter the
times), then timed on the ten timing points in their saved order.

The second level-10 pass and the second MCMC pass measure how much the
time varies from run to run on the same machine; each repeated pass must
also give the same target vector bit for bit (the same SHA-256 digest).

This is the separate re-timing step: the times are reported in the record
and never select a setting. The record also stores the machine, the
power state and the load average before and after the run, because these
change a timing.

Output: timing.json in the --output folder, which must not exist yet.

Run from the Cocoa/ folder with start_cocoa.sh sourced, on an otherwise
idle machine, with four OpenMP threads and one BLAS thread:

    python projects/desy1xplanck/tests/data_vector/remeasure_cost_timing.py \\
        --output projects/desy1xplanck/chains/accuracy_diagnostic/archived_retime
"""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys

# OpenMP reads the thread count when the compiled library loads, so it is
# set before cosmolike is imported; 4 is the thread count of the tests.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")
# The tests folder is not a package; put it on the import path so the
# project's harness (tests/cocoa_test_utils.py) imports from any folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker

import numpy as np

import cocoa_test_utils as u
from shared_test_units.accuracy_diagnostic import _measure

# The cases timed, in this order; each name is a key of the saved
# diagnostic's "case_overrides". Positions 1 and 4 (level 10) and 0 and 5
# (the MCMC setting) are repeated passes of the same case.
TIMING_SEQUENCE = (
    "ordinary",
    "likelihood.integration_accuracy=10",
    "likelihood.integration_accuracy=6",
    "native boost 3, level 6",
    "likelihood.integration_accuracy=10",
    "ordinary",
)

# The saved diagnostic was timed with four OpenMP threads and ten timing
# points; the re-timing must use the same, or the times are not comparable.
TIMING_THREADS = 4
TIMING_POINT_COUNT = 10

# The BLAS libraries must run one thread each, so they never compete with
# cosmolike's OpenMP threads.
BLAS_THREAD_VARIABLES = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _power_state():
    """Return the battery and power-adapter state reported by macOS.

    Returns:
      the text pmset prints, or its error text when pmset fails (on Linux
      the command does not exist and subprocess raises FileNotFoundError).
    """
    result = run_worker(
        ["pmset", "-g", "batt"],
        capture_output=True,
        text=True,
        check=False,
    )
    if 0 == result.returncode:
        return result.stdout.strip()
    return result.stderr.strip()


def _hardware_model():
    """Return the machine model, for the record.

    Tries sysctl first, then the "Model Identifier" and "Chip" lines of
    system_profiler (both macOS commands).

    Returns:
      the model text, or "unavailable" when neither command answers.
    """
    result = run_worker(
        ["sysctl", "-n", "hw.model"],
        capture_output=True,
        text=True,
        check=False,
    )
    if 0 == result.returncode:
        return result.stdout.strip()
    result = run_worker(
        ["system_profiler", "SPHardwareDataType"],
        capture_output=True,
        text=True,
        check=False,
    )
    if 0 == result.returncode:
        details = []
        for line in result.stdout.splitlines():
            text = line.strip()
            # str.startswith with a tuple is true when either prefix matches
            if text.startswith(("Model Identifier:", "Chip:")):
                details.append(text)
        if 0 < len(details):
            return "; ".join(details)
    return "unavailable"


def run(output):
    """Time the six cases of TIMING_SEQUENCE and write timing.json.

    Arguments:
      output = Path of the output folder; it must not exist yet.

    Returns:
      nothing. Side effects: creates output with timing.json and prints one
      line per case.

    Raises:
      FileExistsError when output exists;
      ValueError when the saved diagnostic does not hold ten timing points
      at four threads, when the thread settings differ, when a case gives
      an incomplete timing or a nonfinite vector, or when a repeated pass
      gives another target vector.
    """
    u.require_cocoa_environment()
    if output.exists():
        raise FileExistsError(f"Choose a fresh timing directory: {output}")
    source = Path(__file__).parent / "figures/accuracy_diagnostic/diagnostic.json"
    saved = json.loads(source.read_text())
    if (TIMING_POINT_COUNT != len(saved["timing_points"])
            or TIMING_THREADS != saved["omp_threads"]):
        raise ValueError("The saved diagnostic requires ten points and four threads")
    if TIMING_THREADS != int(u.REQUIRED_OMP_THREADS):
        raise ValueError("Set COCOA_TEST_OMP_THREADS=4 for this comparison")
    for key in BLAS_THREAD_VARIABLES:
        if os.environ.get(key) != "1":
            raise ValueError(f"Set {key}=1 for this comparison")
    like = saved["likelihood"]
    start_state = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "hardware_model": _hardware_model(),
        "logical_cpus": os.cpu_count(),
        "power": _power_state(),
        "load_1_5_15": os.getloadavg(),
    }
    results = []
    for label in TIMING_SEQUENCE:
        # deepcopy: each case starts from an untouched ordinary configuration
        info = deepcopy(saved["ordinary_configuration"])
        overrides = saved["case_overrides"][label]
        # .get(..., {}) returns an empty dictionary when the case changes
        # no likelihood key (or no CAMB key)
        likelihood_overrides = overrides.get("likelihood", {})
        for key in likelihood_overrides:
            info["likelihood"][like][key] = likelihood_overrides[key]
        camb_overrides = overrides.get("camb", {})
        for key in camb_overrides:
            info["theory"]["camb"]["extra_args"][key] = camb_overrides[key]
        # _measure returns the target vector, the masked inverse covariance
        # (not used here), the settings read back from the likelihood, and
        # the wall and CosmoLike seconds of the ten timing points
        (
            vector,
            unused_precision,
            readback,
            wall,
            component,
        ) = _measure(
            u=u,
            info=info,
            like_name=like,
            target=saved["target"],
            timing=saved["timing_points"],
            precision=None,
            threads=TIMING_THREADS,
        )
        if TIMING_POINT_COUNT != len(wall) or TIMING_POINT_COUNT != len(component):
            raise ValueError(f"Incomplete timing for {label}")
        if not np.isfinite(vector).all():
            raise ValueError(f"Nonfinite target prediction for {label}")
        results.append({
            "setting": label,
            "sequence_index": len(results),
            "wall_seconds": wall,
            "cosmolike_seconds": component,
            "mean_wall_seconds": float(np.mean(wall)),
            "mean_cosmolike_seconds": float(np.mean(component)),
            "target_vector_sha256": sha256(vector.tobytes()).hexdigest(),
            "readback": readback,
            "load_1_5_15_after": os.getloadavg(),
        })
        print(
            f"{label}: {np.mean(wall):.3f} s wall, "
            f"{np.mean(component):.3f} s CosmoLike",
            flush=True,
        )
    # the repeated passes of TIMING_SEQUENCE must give the same vectors
    if results[1]["target_vector_sha256"] != results[4]["target_vector_sha256"]:
        raise ValueError("Repeated level-10 passes produced different target predictions")
    if results[0]["target_vector_sha256"] != results[5]["target_vector_sha256"]:
        raise ValueError("Repeated MCMC passes produced different target predictions")
    record = {
        "source": str(source.relative_to(Path(u.TESTS_DIR).parent)),
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "omp_threads": TIMING_THREADS,
        "blas_threads": 1,
        "timing_points": TIMING_POINT_COUNT,
        "start_state": start_state,
        "end_state": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "power": _power_state(),
            "load_1_5_15": os.getloadavg(),
        },
        "results": results,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "timing.json").write_text(json.dumps(record, indent=2) + "\n")


if "__main__" == __name__:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="new output folder; the script refuses an existing one",
    )
    run(output=parser.parse_args().output)
