"""Save six FAST-PT sweeps from the default and raised-accuracy pytest logs.

From Cocoa/, run:
  python projects/desy1xplanck/tests/data_vector/save_fastpt_grid_comparison.py default_log raised_log output.json
Use ``--help`` for the CLI. The checked JSON records sweep distances and hashes.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


PROJECT = Path(__file__).resolve().parents[2]
HEADER = re.compile(r"^TEST (1[567]): (.+)$")
DISTANCE = re.compile(
    r"^\s+dchi2 vs the CFASTPT vector:\s+low = ([0-9.eE+-]+)"
    r"\s+high = ([0-9.eE+-]+)$"
)
MAXIMUM = re.compile(
    r"^\s+max dchi2\(FASTPT low vs CFASTPT\)\s+= ([0-9.eE+-]+)"
)


def digest(path: Path) -> str:
    """Return the SHA-256 hex digest of a source file for the JSON record."""
    return sha256(path.read_bytes()).hexdigest()


def read_run(path: Path, expected_setting: str) -> list[dict]:
    """Require three passing, complete 30-point blocks from one pytest log."""
    lines = path.read_text().splitlines()
    if "3 passed" not in lines[-1] or any("FAILED" in line for line in lines):
        raise ValueError(f"{path}: expected three passing sweep tests")
    blocks = []
    current = None
    for line in lines:
        header = HEADER.match(line)
        if header:
            if current is not None:
                blocks.append(current)
            number, description = header.groups()
            if expected_setting not in description or "mask frozen" not in description:
                raise ValueError(f"{path}: wrong controls or mask in {description}")
            current = {
                "test_number": int(number), "description": description,
                "point_delta_chi2_default_grid": [],
                "point_delta_chi2_refined_grid": [],
            }
            continue
        if current is None:
            continue
        match = DISTANCE.match(line)
        if match:
            current["point_delta_chi2_default_grid"].append(float(match[1]))
            current["point_delta_chi2_refined_grid"].append(float(match[2]))
        match = MAXIMUM.match(line)
        if match:
            current["reported_maximum"] = float(match[1])
    if current is not None:
        blocks.append(current)
    if [block["test_number"] for block in blocks] != [15, 16, 17]:
        raise ValueError(f"{path}: expected tests 15, 16 and 17 once each")
    for block in blocks:
        low = block["point_delta_chi2_default_grid"]
        high = block["point_delta_chi2_refined_grid"]
        if len(low) != 30 or len(high) != 30:
            raise ValueError(f"{path}: test {block['test_number']} has fewer than 30 points")
        if abs(max(low) - block.pop("reported_maximum")) > 1e-6:
            raise ValueError(f"{path}: test {block['test_number']} maximum disagrees")
        block["number_of_points"] = 30
        block["max_delta_chi2_default_grid"] = max(low)
        block["median_delta_chi2_default_grid"] = sorted(low)[14:16]
        block["median_delta_chi2_default_grid"] = sum(block["median_delta_chi2_default_grid"]) / 2
        block["max_delta_chi2_refined_grid"] = max(high)
    return blocks


def main() -> None:
    """Parse the two pytest logs and write their verified sweep record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("default_log", type=Path)
    parser.add_argument("raised_log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frozen_yaml = PROJECT / "tests/frozen/EXAMPLE_EVALUATE2.yaml"
    physics = frozen_yaml.read_text()
    if "halofit_version: mead2020" not in physics or "standard_neutrino_neff: 3.046" not in physics:
        raise ValueError("The frozen 6×2pt physics changed; check the FAST-PT run before saving it")
    record = {
        "project": "desy1xplanck",
        "number_of_points_per_probe": 30,
        "mask": "frozen",
        "nonlinear_model": "mead2020",
        "standard_neutrino_neff": 3.046,
        "source_sha256": {
            "default_log": digest(args.default_log),
            "raised_log": digest(args.raised_log),
            "frozen_manifest": digest(PROJECT / "tests/manifest_sha256.json"),
            "frozen_6x2pt_yaml": digest(frozen_yaml),
        },
        "default_camb_and_cosmolike": read_run(args.default_log, "default settings"),
        "raised_camb_and_cosmolike": read_run(args.raised_log, "high accuracy"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
