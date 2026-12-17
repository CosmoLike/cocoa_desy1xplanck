"""Map measured DES Y3 × Planck optical inputs to five covariance trials.

The ordinary and postprocessing endpoints define the covariance
accuracy ladder; separate halo trials refine mass integration.
The shared profile reader applies these project controls. From
Cocoa/, inspect them through the small profile test:

  python -m pytest projects/desy1xplanck/tests/covariance/test_fom_accuracy.py
"""

from hashlib import sha256
import json
from pathlib import Path
import sys


def profiles():
    """Return three common Gaussian rules and two halo refinements.

    MCMC4 supplies the ordinary 6×2pt numerical controls. The committed
    broad-point measurement changes its native integration level to ten;
    its refined model is a comparison reference, not a selected endpoint.
    The covariance computes optical 3×2pt rows only. Its common radial
    rules are separate experiments and do not reproduce the native level.
    """
    project = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project / "interface"))
    sys.path.insert(0, str(project.parents[1] / "external_modules/code/cosmolike_core"))
    from cobaya.input import update_info
    from cobaya.yaml import yaml_load_file
    from shared_test_units.baseline_yamls import yaml_path

    source = yaml_path(
        tests_dir=project / "tests",
        relative="mcmc/EXAMPLE_MCMC4.yaml",
    )
    info = update_info(yaml_load_file(source))
    name, = info["likelihood"]
    if name != "desy1xplanck.combo_6x2pt":
        raise ValueError(f"MCMC4 likelihood changed: {name}")
    native = info["likelihood"][name]
    if native["data_file"] != "Y3xPlanckPR4.dataset":
        raise ValueError("MCMC4 no longer reads the DES Y3 × Planck PR4 dataset")
    camb = info["theory"]["camb"]["extra_args"]

    record = project / "tests/data_vector/figures/postprocess_broad/summary.json"
    summary = json.loads(record.read_text(encoding="utf-8"))
    if summary["survey"] != "DES Y3 × Planck PR4" or summary["probe"] != "6x2pt NLA":
        raise ValueError("The committed optical measurement has changed survey or probe")
    if summary["source"] != "tests/frozen/nmodels_example2.npz":
        raise ValueError("The committed optical measurement changed its draw source")
    points = project / summary["source"]
    if sha256(points.read_bytes()).hexdigest() != summary["source_sha256"]:
        raise ValueError("The measured optical points differ from their saved SHA-256")
    level10 = summary["level10_likelihood"]
    if native["integration_accuracy"] != 0 or level10["integration_accuracy"] != 10:
        raise ValueError("MCMC4 and measured optical integration levels changed")
    for key in native:
        if key in level10 and key not in ("integration_accuracy", "params"):
            if native[key] != level10[key]:
                raise ValueError(f"Measured optical control {key} differs from MCMC4")
    for key, value in summary["ordinary_camb"].items():
        if camb.get(key) != value:
            raise ValueError(f"Measured ordinary CAMB control {key} differs from MCMC4")
    if (camb["halofit_version"] != "mead2020" or camb["nnu"] != 3.046
            or camb["standard_neutrino_neff"] != 3.046
            or camb["lens_potential_accuracy"] != 1):
        raise ValueError("Verify the MCMC4 nonlinear, neutrino and lensing settings")

    shared = {
        "accuracyboost": native["accuracyboost"],
        "lmax": native["lmax"],
        "lmax_nonlimber": native["lmax_nonlimber"],
        "nonlimber_accuracyboost": native["nonlimber_accuracyboost"],
        "kmax_boltzmann": native["kmax_boltzmann"],
        "AccuracyBoost": camb["AccuracyBoost"],
        "k_per_logint": camb["k_per_logint"],
        "kmax": camb["kmax"],
    }
    expected = (1, 75000, 150, 1, 7.5, 1.05, 10, 10)
    if tuple(shared.values()) != expected:
        raise ValueError(f"MCMC4 numerical controls changed: {shared}")

    result = {}
    for label, level in (("mcmc", 1), ("midpoint", 2), ("postprocessing", 3)):
        row = dict(shared)
        row["integration_accuracy_limber"] = level
        requested = row["kmax_boltzmann"] * row["accuracyboost"]
        row["effective_kmax"] = max(row["kmax"], requested)
        row["radial_boost"] = 1
        result[label] = row
    post = result["postprocessing"]
    result["halo_128"] = dict(post, integration_accuracy_halo=1)
    result["halo_256"] = dict(post, integration_accuracy_halo=2)
    return result
