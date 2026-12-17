"""Save one 6x2pt broad point and the diagnostic's joint w0wa timing points.

The complete-model cost diagnostic reads these files with --config,
--point and --timing-points. It does not construct a likelihood here.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cocoa_test_utils as u
from shared_test_units.accuracy_diagnostic import TIMING_COUNT, _validate_points

import numpy as np
from cobaya.parameterization import Parameterization
from cobaya.yaml import yaml_dump

from test_accuracy import NATIVE_FAMILIES, _native_bank_folder, _native_inputs, _native_points


def prepare(output: Path) -> None:
    u.require_cocoa_environment()
    project = Path(u.TESTS_DIR).parent
    info, _ = _native_inputs(NATIVE_FAMILIES["6x2pt_nla"], joint_dark_energy=True)
    sampled = tuple(Parameterization(info_params=info["params"]).sampled_params())
    seed, broad = _native_points()[0]
    missing = set(sampled) - set(broad)
    if missing != {"w", "w0pwa"}:
        raise ValueError(f"Unexpected coordinates absent from the broad bank: {missing}")
    target = {name: float(broad[name]) if name in broad else -1.0 for name in sampled}
    reference = project / "tests/fisher_reference/6x2pt"
    bank = _native_bank_folder(project, reference, "w0wa_") / "w0wa_native_focused_25.npz"
    provenance = json.loads((bank.parent / "w0wa_native_focused_provenance.json").read_text())
    if sha256(bank.read_bytes()).hexdigest() != provenance["bank_sha256"]:
        raise ValueError("The focused Fisher bank changed after its provenance was saved.")
    for key, filename in (
        ("source_reference_sha256", "reference.json"),
        ("source_covariance_sha256", "bounded_covariance.txt"),
        ("source_benchmark_sha256", "benchmark.yaml"),
    ):
        actual = sha256((reference / filename).read_bytes()).hexdigest()
        if actual != provenance[key]:
            raise ValueError(f"The focused Fisher bank has a stale {filename}.")
    with np.load(bank, allow_pickle=False) as saved:
        bank_names = saved["names"].tolist()
        values = saved["values"]
    if values.shape != (25, len(bank_names)):
        raise ValueError("The focused bank must contain 25 complete rows.")
    columns = [bank_names.index(name) for name in sampled]
    table = values[:TIMING_COUNT, columns]
    timing = [dict(zip(sampled, map(float, row), strict=True)) for row in table]
    like = next(iter(info["likelihood"]))
    _validate_points(info=info, like=like, target=target, timing=timing)

    output.mkdir(parents=True, exist_ok=False)
    (output / "point.yaml").write_text(yaml_dump(target))
    np.savetxt(output / "timing_points.txt", table, fmt="%.17g",
               header=" ".join(sampled))
    source = project / "EXAMPLE_EVALUATE4.yaml"
    provenance = {
        "config": str(source.relative_to(project)),
        "config_sha256": sha256(source.read_bytes()).hexdigest(),
        "focused_bank": str(bank.relative_to(project)),
        "focused_bank_sha256": sha256(bank.read_bytes()).hexdigest(),
        "broad_seed": seed,
        "point_label": f"DES Y3 × Planck PR4, 6×2pt broad seed {seed}",
        "timing_focused_rows": list(range(TIMING_COUNT)),
        "sampled_fields": list(sampled),
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(
        f"Saved broad seed {seed} and {TIMING_COUNT} full-coordinate "
        f"timing point(s) in {output}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    prepare(parser.parse_args().output)
