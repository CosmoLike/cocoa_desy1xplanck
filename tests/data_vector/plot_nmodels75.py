"""Plot the saved broad bank with a focused bank of the selected model.

The ΛCDM mode matches Example 2. The optional w0wa mode shows the
separate dark-energy stress check. Both contours use the corresponding
Fisher covariance and are centered on the fiducial point.
No model is evaluated when this plot is redrawn.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[4]
                       / "external_modules/code/cosmolike_core"))
from shared_test_units.plot_style import set_figure_style

set_figure_style()

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as u
from shared_test_units.suites import _nmodels_figure, nmodels_current_info


def plot(
    output: Path,  # fresh folder for the figure and contour record
    model: str = "lcdm",  # Fisher model used for the focused bank
) -> None:
    """Check the saved point banks and draw their 75 prediction distances.

    Arguments:
      output = fresh folder for the PNG and Fisher contour JSON.
      model  = ``lcdm`` or ``w0wa``, matching the focused bank.

    Side effects:
      Write the figure and contour record under output.
    """
    if model not in ("lcdm", "w0wa"):
        raise ValueError(f"Unknown focused model: {model}")
    prefix = "w0wa_" if model == "w0wa" else ""
    project = Path(u.TESTS_DIR).parent
    tests = Path(u.TESTS_DIR)
    broad_file = tests / "frozen/nmodels_example2.npz"
    broad_score_file = tests / "data_vector/figures/accuracy_nmodels_example2_seed137.txt"
    focused_dir = tests / "fisher_reference/6x2pt"
    bank_file = focused_dir / f"{prefix}native_focused_25.npz"
    focused_file = tests / f"data_vector/figures/{prefix}focused_full_6x2pt_nla.txt"

    broad_scores = np.loadtxt(broad_score_file, ndmin=2)
    focused_scores = np.loadtxt(focused_file, ndmin=2)
    with np.load(broad_file, allow_pickle=False) as saved:
        broad_names = saved["names"].tolist()
        broad_values = saved["values"].copy()
        held = saved["held"].tolist()
    with np.load(bank_file, allow_pickle=False) as saved:
        focused_names = saved["names"].tolist()
        focused_values = saved["values"].copy()
        fixed = json.loads(saved["fixed_values_json"].item())
        proposal = saved["proposal_indices"].copy()
    provenance = json.loads((focused_dir / f"{prefix}native_focused_provenance.json").read_text())
    if sha256(bank_file.read_bytes()).hexdigest() != provenance["bank_sha256"]:
        raise ValueError("The focused bank changed after the saved accuracy comparison")
    if focused_file.read_text().splitlines()[0].find(provenance["bank_sha256"]) < 0:
        raise ValueError("The focused scores belong to a different bank")
    if broad_values.shape != (50, len(broad_names)) or focused_values.shape != (25, len(focused_names)):
        raise ValueError("Expected 50 broad and 25 focused points")
    if broad_scores.shape != (50, 3) or focused_scores.shape != (25, 5):
        raise ValueError("Saved score tables have unexpected shapes")
    np.testing.assert_array_equal(focused_scores[:, 1], proposal)
    np.testing.assert_allclose(broad_scores[:, 0], broad_values[:, broad_names.index("omegam")])
    points = [dict(zip(broad_names, map(float, row), strict=True)) for row in broad_values]
    points += [dict(zip(focused_names, map(float, row), strict=True)) for row in focused_values]
    scores = np.r_[broad_scores[:, 2], focused_scores[:, 3]]
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("All 75 prediction distances must be finite and nonnegative")

    metadata = json.loads((focused_dir / "reference.json").read_text())
    names = metadata["names"]
    mean = np.asarray(metadata["center"], dtype=float)
    covariance_file = focused_dir / "bounded_covariance.txt"
    covariance = np.atleast_2d(np.loadtxt(covariance_file))
    if covariance.shape != (len(names), len(names)):
        raise ValueError("Fisher covariance and parameter names disagree")
    dark_energy = ("w", "w0pwa")
    if model == "lcdm":
        if any(name not in fixed or fixed[name] != -1.0 for name in dark_energy):
            raise ValueError("The ΛCDM bank must fix w and w0pwa at -1")
        fixed_idx = [names.index(name) for name in dark_energy]
        drawn_idx = [i for i in range(len(names)) if i not in fixed_idx]
        conditioned = covariance[np.ix_(drawn_idx, drawn_idx)] - (
            covariance[np.ix_(drawn_idx, fixed_idx)]
            @ np.linalg.solve(covariance[np.ix_(fixed_idx, fixed_idx)],
                              covariance[np.ix_(fixed_idx, drawn_idx)])
        )
        plane_idx = [drawn_idx.index(names.index(name))
                     for name in ("omegam", "As_1e9")]
        plane_cov = conditioned[np.ix_(plane_idx, plane_idx)]
    else:
        if any(name in fixed for name in dark_energy):
            raise ValueError("The w0wa bank must sample both dark-energy coordinates")
        for name in dark_energy:
            column = focused_values[:, focused_names.index(name)]
            if np.ptp(column) <= 0:
                raise ValueError(f"The focused bank does not vary {name}")
        plane_idx = [names.index(name) for name in ("omegam", "As_1e9")]
        plane_cov = covariance[np.ix_(plane_idx, plane_idx)]
    center = mean[[names.index(name) for name in ("omegam", "As_1e9")]]
    eigenvalues, rotation = np.linalg.eigh(plane_cov)
    if eigenvalues.min() <= 0:
        raise ValueError("The marginalized Fisher plane is not positive definite")
    focused_plane = focused_values[:, [focused_names.index(name)
                                        for name in ("omegam", "As_1e9")]]
    offsets = focused_plane - center
    squared_radius = np.einsum(
        "ni,ij,nj->n", offsets, np.linalg.inv(plane_cov), offsets)
    inside_68 = int(np.count_nonzero(squared_radius <= chi2.ppf(0.68, df=2)))
    inside_95 = int(np.count_nonzero(squared_radius <= chi2.ppf(0.95, df=2)))
    angle = np.linspace(0, 2 * np.pi, 361)
    unit = np.vstack((np.cos(angle), np.sin(angle)))
    panel = []
    for level in (0.95, 0.68):
        ellipse = center[:, None] + np.sqrt(chi2.ppf(level, df=2)) * (
            rotation @ np.diag(np.sqrt(eigenvalues)) @ unit)
        panel.append([ellipse.T.tolist()])

    output.mkdir(parents=True, exist_ok=False)
    contour_file = output / f"{model}_accuracy_contours.json"
    contour_file.write_text(json.dumps({
        "names": ["omegam", "As_1e9"],
        "center": center.tolist(),
        "covariance": plane_cov.tolist(),
        "definition": f"{model} Fisher marginalized onto the plane; centered on the fiducial",
        "source_reference_sha256": sha256((focused_dir / "reference.json").read_bytes()).hexdigest(),
        "source_covariance_sha256": sha256(covariance_file.read_bytes()).hexdigest(),
        "focused_bank_sha256": provenance["bank_sha256"],
        "focused_scores_sha256": sha256(focused_file.read_bytes()).hexdigest(),
        "focused_bounds": {
            name: [float(focused_plane[:, column].min()),
                   float(focused_plane[:, column].max())]
            for column, name in enumerate(("omegam", "As_1e9"))
        },
        "focused_inside_68": inside_68,
        "focused_inside_95": inside_95,
        "panels": {"omegam": panel},
    }, indent=2) + "\n")
    _, fiducial = nmodels_current_info(u=u, example="example2")
    np.testing.assert_allclose(
        center, [fiducial["omegam"], fiducial["As_1e9"]], rtol=0, atol=1e-12,
        err_msg="The Fisher contours must be centered on the plotted fiducial",
    )
    # The shared plotter reads the contour path from EXAMPLES. Give this
    # invocation its own entry so later tests still see the imported survey
    # configuration exactly as it was defined.
    figure_inputs = SimpleNamespace(**vars(u))
    figure_inputs.EXAMPLES = dict(u.EXAMPLES)
    figure_inputs.EXAMPLES["example2"] = dict(u.EXAMPLES["example2"])
    figure_inputs.EXAMPLES["example2"]["nmodels_focused_fisher"] = str(contour_file)
    figure = _nmodels_figure(
        u=figure_inputs,
        example="example2",
        points=points,
        deltas=scores.tolist(),
        figure_dir=str(output),
        seed=137,
        limit=u.CHI2_TOLERANCE,
        held=held + [False] * 25,
        focused=[False] * 50 + [True] * 25,
        case=(
            f"DES Y3 × Planck PR4 6×2pt, NLA "
            f"({'ΛCDM' if model == 'lcdm' else 'w0wa'} focused)"
        ),
        fiducial=fiducial,
    )
    print(f"Saved {figure}; broad failures {(scores[:50] >= 0.2).sum()}/50; "
          f"focused failures {(scores[50:] >= 0.2).sum()}/25; "
          f"focused contour coverage {inside_68}/25 at 68%, {inside_95}/25 at 95%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", choices=("lcdm", "w0wa"), default="lcdm")
    args = parser.parse_args()
    plot(args.output, model=args.model)
