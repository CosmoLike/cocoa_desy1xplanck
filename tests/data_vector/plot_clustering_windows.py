"""Measure and plot the DES × Planck clustering modes above a k cut.

Run with --output to evaluate 513 logarithmic cuts (checkpoints permit
resuming an interrupted run), or --redraw to plot saved arrays only.
Both FKEM and rank-16 SVD use the same TATT point and non-Limber cap.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import cocoa_test_utils as u
from shared_test_units.nonlimber_bias import plot_windows
from shared_test_units.projection_suites import (
    W_GG_SCALE_CUT_NONLIMBER_RTOL,
    W_GG_SCALE_CUT_PARTITION_RTOL,
)
from test_accuracy import _native_inputs, NATIVE_FAMILIES


CAP = 150
FAMILY = NATIVE_FAMILIES["6x2pt_tatt"]


def _window(ci, observable: str, ells: np.ndarray, cut: float, ir: int) -> np.ndarray:
    if observable == "w":
        return np.asarray(ci.w_gg_kwindow_tomo(kmax=cut, keep_ir=ir))
    autos, _ = ci.C_gg_kwindow_tomo_ells(kmax=cut, keep_ir=ir, ells=ells)
    return np.asarray(autos)


def save_summary(output: Path) -> None:
    """Record the plotted angular fractions at a reproducible cut."""
    with np.load(output / "clustering_windows.npz", allow_pickle=False) as saved:
        cuts = saved["kcut_h_Mpc"]
        theta = saved["theta_arcmin"]
        cut_index = int(np.argmin(np.abs(cuts - 0.2)))
        lens_index = int(saved["display_lens_bin_index"])
        angles = []
        for target in (4.5, 28.4, 89.7):
            angle_index = int(np.argmin(np.abs(theta - target)))
            row = {"theta_arcmin": float(theta[angle_index])}
            for mode in ("fkem", "svd16"):
                ir = float(saved[f"{mode}_w_ir"][cut_index, lens_index, angle_index])
                uv = float(saved[f"{mode}_w_uv"][cut_index, lens_index, angle_index])
                row[f"{mode}_uv_fraction"] = abs(uv)/(abs(ir)+abs(uv))
            angles.append(row)
        summary = {
            "kcut_h_Mpc": float(cuts[cut_index]),
            "display_lens_bin_index": lens_index,
            "nonlimber_cap": int(saved["nonlimber_cap"]),
            "source_evaluate_sha256": saved["source_evaluate_sha256"].item(),
            "configuration_sha256": {
                mode: saved[f"{mode}_configuration_sha256"].item()
                for mode in ("fkem", "svd16")
            },
            "angles": angles,
        }
    (output / "clustering_windows_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")


def measure(output: Path, samples: int) -> None:
    import cosmolike_desy1xplanck_interface as ci

    u.require_cocoa_environment()
    u.verify_frozen()
    if samples < 3:
        raise ValueError("At least three k-cut samples are required.")
    output.mkdir(parents=True, exist_ok=True)
    cuts = np.geomspace(0.015, 4.0, samples)
    ells = np.array([10.0, 100.0, CAP-1.0, float(CAP), 500.0])
    tables = {
        "kcut_h_Mpc": cuts,
        "ells": ells,
        "display_lens_bin_index": 2,
        "nonlimber_cap": CAP,
        "source_evaluate_sha256": u.sha256_of(
            Path(u.TESTS_DIR).parent / u.EXAMPLES[FAMILY["example"]]["provenance"]),
    }

    for mode in ("fkem", "svd16"):
        info, point = _native_inputs(FAMILY)
        like_name = u.EXAMPLES[FAMILY["example"]]["likelihood"]
        block = info["likelihood"][like_name]
        # The live Evaluate example fixes every quadratic bias to zero.
        # Use the same nonzero coevolution relation as the free-bias
        # comparisons, holding the measured linear-bias fiducial fixed.
        quadratic_bias = {}
        for lens in range(1, 5):
            b1 = point[f"DES_B1_{lens}"]
            b2 = .412 - 2.143*b1 + .929*b1**2 + .008*b1**3
            if not 0.0 < abs(b2) < 3.0:
                raise ValueError(f"Lens {lens}: invalid quadratic-bias center {b2}")
            info["params"][f"DES_B2_{lens}"] = {"value": float(b2)}
            quadratic_bias[f"DES_B2_{lens}"] = float(b2)
            tables[f"DES_B2_{lens}"] = float(b2)
        block.update(
            lmax_nonlimber=CAP,
            nonlimber_lowrank_lmax=CAP,
            nonlimber_lowrank_gg=int(mode == "svd16"),
            nonlimber_lowrank_rank=16 if mode == "svd16" else 5,
            nonlimber_tolerance_gg=0.0,
            nonlimber_tolerance_gs=0.0,
        )
        signature = json.dumps(
            {"mode": mode, "cut": cuts.tolist(), "ells": ells.tolist(),
             "likelihood": block, "theory": info["theory"],
             "point": point,
             "quadratic_bias": quadratic_bias},
            sort_keys=True, default=str,
        )
        digest = sha256(signature.encode()).hexdigest()
        tables[f"{mode}_configuration_sha256"] = digest
        tables[f"{mode}_camb_extra_args"] = json.dumps(
            info["theory"]["camb"]["extra_args"], sort_keys=True)
        print(f"{mode}: build matched-cap {CAP} TATT model", flush=True)
        with u.make_model(info) as model:
            result = model.logposterior(point, cached=False)
            if not np.isfinite(result.logpost):
                raise ValueError(f"{mode}: the fiducial has nonfinite posterior.")
            like = model.likelihood[like_name]
            if like.lmax_nonlimber != CAP or like.nonlimber_lowrank_lmax != CAP:
                raise ValueError(f"{mode}: native non-Limber caps differ.")
            theta = np.asarray(ci.get_binning_real_space()).ravel()
            if theta.shape != (like.ntheta,):
                raise ValueError(f"{mode}: angular-bin count differs.")
            tables["theta_arcmin"] = theta
            direct = np.asarray(ci.w_gg_tomo()).diagonal(axis1=1, axis2=2).T
            for observable in ("w", "Cl"):
                prefix = f"{mode}_{observable}"
                full = _window(ci, observable, ells, -1.0, 1)
                if full.shape[0] != direct.shape[0]:
                    raise ValueError(f"{prefix}: unexpected lens-bin count.")
                if observable == "w":
                    scale = np.maximum(np.max(np.abs(direct), axis=1), 1e-30)
                    relative = np.max(np.abs(direct-full), axis=1)/scale
                    if np.any(relative > W_GG_SCALE_CUT_NONLIMBER_RTOL):
                        raise ValueError(f"{prefix}: window-off w differs: {relative}")
                checkpoint = output / f"{prefix}_partial.npz"
                ir_values, uv_values = [], []
                if checkpoint.exists():
                    with np.load(checkpoint, allow_pickle=False) as saved:
                        if saved["config_sha256"].item() != digest:
                            raise ValueError(f"{checkpoint}: settings changed.")
                        np.testing.assert_array_equal(saved["cuts"], cuts)
                        np.testing.assert_array_equal(saved["full"], full)
                        ir_values = list(saved["ir"])
                        uv_values = list(saved["uv"])
                for index in range(len(ir_values), len(cuts)):
                    ir_values.append(_window(ci, observable, ells, cuts[index], 1))
                    uv_values.append(_window(ci, observable, ells, cuts[index], 0))
                    temporary = checkpoint.with_suffix(".tmp.npz")
                    np.savez(temporary, cuts=cuts, full=full,
                             ir=ir_values, uv=uv_values, config_sha256=digest)
                    temporary.replace(checkpoint)
                    if (index+1) % 32 == 0 or index+1 == len(cuts):
                        print(f"{prefix}: {index+1}/{len(cuts)} cuts", flush=True)
                ir = np.asarray(ir_values)
                uv = np.asarray(uv_values)
                scale = np.abs(ir)+np.abs(uv)
                if not np.all(np.abs(ir+uv-full) <=
                              W_GG_SCALE_CUT_PARTITION_RTOL*scale):
                    raise ValueError(f"{prefix}: IR+UV does not reconstruct full.")
                tables[prefix+"_full"] = full
                tables[prefix+"_ir"] = ir
                tables[prefix+"_uv"] = uv
            # Window diagnostics must leave the ordinary prediction intact.
            second = model.logposterior(point, cached=False)
            if not np.isfinite(second.logpost) or second.loglike != result.loglike:
                raise ValueError(f"{mode}: window evaluation changed the likelihood.")
    np.savez_compressed(output / "clustering_windows.npz", **tables)
    plot_windows(output)
    save_summary(output)
    print(f"Wrote {output / 'clustering_windows.png'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="evaluate the windows here")
    action.add_argument("--redraw", type=Path, help="redraw arrays in this directory")
    parser.add_argument("--samples", type=int, default=513)
    args = parser.parse_args()
    if args.redraw is not None:
        plot_windows(args.redraw)
        save_summary(args.redraw)
    else:
        measure(args.output, args.samples)
