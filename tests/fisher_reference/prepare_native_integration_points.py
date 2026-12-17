"""Draw 25 supported Fisher points per probe and tested dark-energy model.

Condition the saved bounded Fisher covariance on other coordinates fixed by
every live family, then reject candidates outside any tested prior.
No private sampler archive or preselected cosmology table is needed.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")
import numpy as np
from cobaya.parameterization import Parameterization
from cobaya.prior import Prior
from cobaya.yaml import yaml_load_file


PROJECT = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "tests/data_vector"))
import test_accuracy as accuracy_test


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def covariance_sqrt(covariance: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2)
    if eigenvalues.min() < -1e-8 * max(eigenvalues.max(), 1):
        raise ValueError("The saved Fisher covariance is not positive semidefinite.")
    return eigenvectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0)))


def reference_draw(rng: np.random.Generator, specification: dict) -> float:
    reference = specification.get("ref", {})
    if not isinstance(reference, dict):
        return float(reference)
    if reference.get("dist") == "norm":
        return float(rng.normal(reference["loc"], reference["scale"]))
    if reference.get("dist") == "uniform":
        return float(rng.uniform(reference["min"], reference["max"]))
    raise ValueError(f"No supported reference law for {specification}")


def build(probe: str, model: str = "lcdm", output_root: Path | None = None) -> None:
    if model not in ("lcdm", "w0wa"):
        raise ValueError(f"Unknown focused model: {model}")
    directory = REFERENCE / ("6x2pt" if probe == "6x2pt" else "")
    reference = directory / "reference.json"
    covariance_file = directory / "bounded_covariance.txt"
    benchmark_file = directory / "benchmark.yaml"
    metadata = json.loads(reference.read_text())
    benchmark = yaml_load_file(str(benchmark_file))
    camb = benchmark["theory"]["camb"]["extra_args"]
    physics = metadata.get("physics", {})
    if (physics.get("halofit_version") != "mead2020"
            or float(physics.get("standard_neutrino_neff", 0)) != 3.046):
        raise ValueError(f"{reference}: regenerate the HMCode2020 Fisher reference first")
    if camb.get("halofit_version") != "mead2020" or float(camb["standard_neutrino_neff"]) != 3.046:
        raise ValueError(f"{benchmark_file}: not the live HMCode2020 CAMB setting")

    names = list(metadata["names"])
    center = np.asarray(metadata["center"], dtype=float)
    covariance = np.atleast_2d(np.loadtxt(covariance_file))
    if len(names) != len(center) or covariance.shape != (len(names), len(names)):
        raise ValueError("The Fisher reference dimensions disagree")
    lower, upper = metadata["lower"], metadata["upper"]
    families = (("shear_nla", "shear_tatt") if probe == "shear" else
                ("2x2pt_nla", "2x2pt_tatt", "6x2pt_nla", "6x2pt_tatt"))
    live = []
    extra_specs = {}
    for family in families:
        info, _ = accuracy_test._native_inputs(
            accuracy_test.NATIVE_FAMILIES[family], joint_dark_energy=(model == "w0wa"))
        prior = Prior(Parameterization(info["params"]), info_prior=info.get("prior"))
        live.append((family, prior, info))
        for name in prior.params:
            if name not in names:
                extra_specs[name] = info["params"][name]
    fixed = {}
    for name in names:
        if not any(name in info["params"] for _, _, info in live):
            raise ValueError(f"Fisher coordinate {name} is absent from every live family")
        if any(name in prior.params for _, prior, _ in live):
            continue
        specifications = [info["params"].get(name) for _, _, info in live]
        if all(isinstance(specification, dict) and
               isinstance(specification.get("value"), (int, float))
               for specification in specifications):
            values = {float(specification["value"]) for specification in specifications}
            if len(values) != 1:
                raise ValueError(f"Live families disagree about fixed {name}")
            fixed[name] = values.pop()
    fixed_columns = [names.index(name) for name in fixed]
    drawn_columns = [i for i in range(len(names)) if i not in fixed_columns]
    Cff = covariance[np.ix_(fixed_columns, fixed_columns)]
    Cdf = covariance[np.ix_(drawn_columns, fixed_columns)]
    Cdd = covariance[np.ix_(drawn_columns, drawn_columns)]
    fixed_value = np.array([fixed[names[i]] for i in fixed_columns])
    if fixed_columns:
        conditioned_center = center[drawn_columns] + Cdf @ np.linalg.solve(
            Cff, fixed_value - center[fixed_columns])
        conditioned_cov = Cdd - Cdf @ np.linalg.solve(Cff, Cdf.T)
    else:
        conditioned_center, conditioned_cov = center, covariance
    square_root = covariance_sqrt(conditioned_cov)
    extra_names = sorted(extra_specs)
    full_names = names + extra_names
    live_columns = [(family, prior, [full_names.index(name) for name in prior.params])
                    for family, prior, _ in live]
    rng_seed = 20261205 if probe == "shear" else 20261206
    rng = np.random.default_rng(rng_seed)
    accepted, proposal_indices = [], []
    for proposal in range(1, 100001):
        base = center.copy()
        base[fixed_columns] = fixed_value
        base[drawn_columns] = conditioned_center + square_root @ rng.standard_normal(len(drawn_columns))
        if any((lo is not None and value < lo) or (hi is not None and value > hi)
               for value, lo, hi in zip(base, lower, upper, strict=True)):
            continue
        candidate = np.concatenate((base, [reference_draw(rng, extra_specs[name])
                                            for name in extra_names]))
        if not np.isfinite(candidate).all():
            continue
        if any(not np.isfinite(prior.logps(x=candidate[columns])).all()
               for _, prior, columns in live_columns):
            continue
        if any(np.array_equal(candidate, previous) for previous in accepted):
            continue
        accepted.append(candidate)
        proposal_indices.append(proposal)
        if len(accepted) == 25:
            break
    if len(accepted) != 25:
        raise RuntimeError(f"Only {len(accepted)} supported points in 100000 proposals")
    prefix = "w0wa_" if model == "w0wa" else ""
    if output_root is None:
        output_root = PROJECT / "chains" / "prepare_native_integration_points"
    destination = output_root / ("6x2pt" if probe == "6x2pt" else "")
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"{prefix}native_focused_25.npz"
    hashes = {
        "source_reference_sha256": digest(reference),
        "source_covariance_sha256": digest(covariance_file),
        "source_benchmark_sha256": digest(benchmark_file),
    }
    np.savez_compressed(output, names=np.asarray(full_names), values=np.asarray(accepted),
                        proposal_indices=np.asarray(proposal_indices, dtype=int),
                        seed=np.asarray(rng_seed), fixed_values_json=np.asarray(json.dumps(fixed)),
                        **{key: np.asarray(value) for key, value in hashes.items()})
    provenance = {
        "probe": probe, "rows": 25, "seed": rng_seed,
        "proposal_indices": proposal_indices, "fixed_values": fixed,
        "live_prior_families": list(families), "extra_reference_draws": extra_names,
        "physics": "HMCode2020; N_eff=3.046; live Evaluate priors",
        "bank_sha256": digest(output), **hashes,
    }
    (destination / f"{prefix}native_focused_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(f"{probe}, {model}: 25 supported draws in {proposal_indices[-1]} proposals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", choices=("shear", "6x2pt", "all"), default="all")
    parser.add_argument("--model", choices=("lcdm", "w0wa"), default="lcdm")
    parser.add_argument("--output-dir", type=Path,
                        help="folder for the generated banks and provenance")
    parser.add_argument("--install", action="store_true",
                        help="write the banks into tests/fisher_reference")
    args = parser.parse_args()
    if args.install and args.output_dir is not None:
        parser.error("--install and --output-dir select different destinations")
    output_root = REFERENCE if args.install else args.output_dir
    probe = args.probe
    for selected in (("shear", "6x2pt") if probe == "all" else (probe,)):
        build(selected, model=args.model, output_root=output_root)
