"""Score global integration level 10 on the saved 50-point broad bank.

This deliberately writes a fresh output directory. The stored comparison
vectors have the same physics, mask and CAMB baseline, with the full refined
controls of the N-random-models check; this run changes only the ordinary
model's global native integration level.
"""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import cocoa_test_utils as u
from shared_test_units.projection_suites import _masked_vector_fn
from shared_test_units.suites import nmodels_current_info
import cosmolike_desy1xplanck_interface as ci


def measure(
    output: Path,  # fresh folder for the point table and summary
    finer_local: int | None = None,  # optional local radial factor
) -> None:
    """Score level 10 against the saved broad reference at all 50 points.

    The optional finer pass tests whether raising each local radial node
    multiplier changes the distance to the saved refined prediction.

    Arguments:
      output      = fresh folder for the point table and summary record.
      finer_local = optional local multiplier, either 2 or 4.

    Side effects:
      Write level10_vs_refined.tsv and summary.json in output.
    """
    u.require_cocoa_environment()
    u.verify_frozen()
    source = Path(u.TESTS_DIR) / "frozen/nmodels_example2.npz"
    info, _ = nmodels_current_info(u=u, example="example2")
    with np.load(source, allow_pickle=False) as archive:
        ordinary = json.loads(archive["ordinary_configuration"].item())
        refined = json.loads(archive["pushed_configuration"].item())
        if ordinary != info:
            raise ValueError("The live ordinary configuration differs from the saved bank")
        names = archive["names"].tolist()
        values = archive["values"].copy()
        reference = archive["vectors"].copy()
        precision = archive["precision"].copy()
        seed = int(archive["seed"])
    if values.shape != (50, len(names)) or reference.shape[0] != 50:
        raise ValueError("The broad bank does not contain 50 complete rows")
    if precision.shape != (reference.shape[1],) * 2:
        raise ValueError("The saved precision differs from the saved vectors")

    like_name, = info["likelihood"]
    trial = deepcopy(info)
    trial["likelihood"][like_name]["integration_accuracy"] = 10
    read_vector = _masked_vector_fn(u, ci)
    scores = []
    seconds = []
    level10_vectors = []
    # Reuse one Cobaya model for all 50 cosmologies. Each vector is read
    # after logposterior has loaded that point into the native interface.
    with u.make_model(trial) as model:
        for index, row in enumerate(values):
            point = dict(zip(names, map(float, row), strict=True))
            start = perf_counter()
            result = model.logposterior(point, cached=False)
            elapsed = perf_counter() - start
            if not np.isfinite(result.logpost):
                raise ValueError(f"Broad row {index} has a nonfinite posterior")
            if index == 0:
                np.testing.assert_array_equal(ci.get_inv_cov_masked(), precision)
            vector = np.asarray(read_vector(), dtype=float)
            if vector.shape != reference[index].shape or not np.isfinite(vector).all():
                raise ValueError(f"Broad row {index} has an invalid prediction")
            difference = vector - reference[index]
            score = float(difference @ precision @ difference)
            if not np.isfinite(score) or score < -1e-9:
                raise ValueError(f"Broad row {index} has an invalid distance")
            scores.append(max(score, 0.0))
            seconds.append(elapsed)
            level10_vectors.append(vector.copy())
            print(f"broad seed {seed + index}: delta_chi2={score:.7g}", flush=True)

    finer_scores = None
    reference_drift = None
    if finer_local is not None:
        # The saved reference retains its own controls; this separate
        # model raises all six radial multipliers to measure local drift.
        finer = deepcopy(refined)
        for key in (
            "integration_accuracy_ss", "integration_accuracy_gs",
            "integration_accuracy_gg", "integration_accuracy_gk",
            "integration_accuracy_ks", "integration_accuracy_kk",
        ):
            finer["likelihood"][like_name][key] = float(finer_local)
        finer_scores = []
        reference_drift = []
        with u.make_model(finer) as model:
            for index, row in enumerate(values):
                point = dict(zip(names, map(float, row), strict=True))
                result = model.logposterior(point, cached=False)
                if not np.isfinite(result.logpost):
                    raise ValueError(f"Finer broad row {index} has a nonfinite posterior")
                if index == 0:
                    np.testing.assert_array_equal(ci.get_inv_cov_masked(), precision)
                vector = np.asarray(read_vector(), dtype=float)
                if vector.shape != reference[index].shape or not np.isfinite(vector).all():
                    raise ValueError(f"Finer broad row {index} has an invalid prediction")
                delta = level10_vectors[index] - vector
                drift = reference[index] - vector
                finer_scores.append(float(delta @ precision @ delta))
                reference_drift.append(float(drift @ precision @ drift))
                print(f"broad seed {seed + index}: finer delta_chi2={finer_scores[-1]:.7g}",
                      flush=True)

    output.mkdir(parents=True, exist_ok=False)
    columns = [seed + np.arange(50), scores, seconds]
    labels = "seed delta_chi2_level10_refined wall_seconds"
    if finer_scores is not None:
        columns.extend((finer_scores, reference_drift))
        labels += " delta_chi2_level10_finer delta_chi2_refined_finer"
    np.savetxt(output / "level10_vs_refined.tsv", np.column_stack(columns),
               fmt=("%d", *("%.17g",) * (len(columns) - 1)), header=labels)
    record = {
        "survey": "DES Y3 × Planck PR4",
        "probe": "6x2pt NLA",
        "source": str(source.relative_to(Path(u.TESTS_DIR).parent)),
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "ordinary_camb": info["theory"]["camb"]["extra_args"],
        "level10_likelihood": trial["likelihood"][like_name],
        "refined_likelihood": refined["likelihood"][like_name],
        "refined_camb": refined["theory"]["camb"]["extra_args"],
        "threads": int(u.REQUIRED_OMP_THREADS),
        "rows": 50,
        "count_above_0p2": int(np.count_nonzero(np.asarray(scores) >= 0.2)),
        "median_delta_chi2": float(np.median(scores)),
        "max_delta_chi2": float(max(scores)),
        "max_seed": int(seed + np.argmax(scores)),
        "mean_wall_seconds_after_first": float(np.mean(seconds[1:])),
        "reference_scope": "saved N-models refined vector; local multipliers remain at 1",
    }
    if finer_scores is not None:
        record["finer_local_factor"] = finer_local
        record["finer_reference_scope"] = "same refined controls, all six local multipliers raised"
        record["finer_count_above_0p2"] = int(np.count_nonzero(np.asarray(finer_scores) >= 0.2))
        record["finer_max_delta_chi2"] = float(max(finer_scores))
        record["reference_drift_max_delta_chi2"] = float(max(reference_drift))
    (output / "summary.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({key: record[key] for key in (
        "count_above_0p2", "median_delta_chi2", "max_delta_chi2", "max_seed")},
        indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--finer-local", type=int, choices=(2, 4))
    args = parser.parse_args()
    measure(args.output, finer_local=args.finer_local)
