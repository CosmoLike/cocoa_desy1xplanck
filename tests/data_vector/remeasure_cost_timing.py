"""Retime selected 6×2pt settings with the saved target and ten point changes.

Each setting is built afresh, warmed at the same broad point, and then
evaluated on the ten saved focused points in their original order. The
second level-10 pass measures run-to-run variation on this machine.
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

os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker

import numpy as np

import cocoa_test_utils as u
from shared_test_units.accuracy_diagnostic import _measure


def _power_state():
    result = run_worker(["pmset", "-g", "batt"], capture_output=True,
                            text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else result.stderr.strip()


def _hardware_model():
    result = run_worker(["sysctl", "-n", "hw.model"], capture_output=True,
                            text=True, check=False)
    if result.returncode == 0:
        return result.stdout.strip()
    result = run_worker(["system_profiler", "SPHardwareDataType"],
                            capture_output=True, text=True, check=False)
    if result.returncode == 0:
        details = [line.strip() for line in result.stdout.splitlines()
                   if line.strip().startswith(("Model Identifier:", "Chip:"))]
        if details:
            return "; ".join(details)
    return "unavailable"


def run(output: Path):
    u.require_cocoa_environment()
    if output.exists():
        raise FileExistsError(f"Choose a fresh timing directory: {output}")
    source = Path(__file__).parent / "figures/accuracy_diagnostic/diagnostic.json"
    saved = json.loads(source.read_text())
    if len(saved["timing_points"]) != 10 or saved["omp_threads"] != 4:
        raise ValueError("The saved diagnostic requires ten points and four threads")
    if int(u.REQUIRED_OMP_THREADS) != 4:
        raise ValueError("Set COCOA_TEST_OMP_THREADS=4 for this comparison")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        if os.environ.get(key) != "1":
            raise ValueError(f"Set {key}=1 for this comparison")
    sequence = (
        "ordinary", "likelihood.integration_accuracy=10",
        "likelihood.integration_accuracy=6", "native boost 3, level 6",
        "likelihood.integration_accuracy=10", "ordinary",
    )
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
    for label in sequence:
        info = deepcopy(saved["ordinary_configuration"])
        overrides = saved["case_overrides"][label]
        for key, value in overrides.get("likelihood", {}).items():
            info["likelihood"][like][key] = value
        for key, value in overrides.get("camb", {}).items():
            info["theory"]["camb"]["extra_args"][key] = value
        vector, _, readback, wall, component = _measure(
            u, info, like, saved["target"], saved["timing_points"], None, 4,
        )
        if len(wall) != 10 or len(component) != 10:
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
        print(f"{label}: {np.mean(wall):.3f} s wall, {np.mean(component):.3f} s CosmoLike", flush=True)
    if results[1]["target_vector_sha256"] != results[4]["target_vector_sha256"]:
        raise ValueError("Repeated level-10 passes produced different target predictions")
    if results[0]["target_vector_sha256"] != results[5]["target_vector_sha256"]:
        raise ValueError("Repeated MCMC passes produced different target predictions")
    record = {
        "source": str(source.relative_to(Path(u.TESTS_DIR).parent)),
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "omp_threads": 4,
        "blas_threads": 1,
        "timing_points": 10,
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
