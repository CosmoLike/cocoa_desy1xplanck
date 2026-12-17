"""Accuracy advisory checks A1-A6, the joint w0wa samplers, native quadrature.

How to read this file
---------------------
Start with TestJointDarkEnergySamplers to see which 6×2pt inputs must
agree. TestFocusedNativeAccuracy varies the CosmoLike integrals.
TestFocusedFullAccuracy also checks the full model prediction.
Both parallel modes use _run_focused_mpi to assign points and collect
the results in their original order.

Every reference of these tests is computed with the examples' default
numerical settings. These checks answer: how much numerical error do
those defaults carry? Each one re-evaluates a frozen configuration at
its frozen point with the numerical settings pushed far beyond the
defaults (cosmolike: accuracyboost 3, internal_accuracyboost 2,
integration_accuracy 10, lmax 200000, kmax_boltzmann 40; CAMB:
AccuracyBoost 2.0, k_per_logint 50, kmax 50; the exact values are
HIGH_ACCURACY_LIKELIHOOD and HIGH_ACCURACY_CAMB_EXTRA_ARGS of
cocoa_test_utils) and reports

    delta chi2 = chi2(high accuracy) - chi2(default, frozen)

The six A checks are advisory: how much numerical error an analysis
tolerates is a judgment call. The separate focused-point tests require
the MCMC prediction to stay within the 0.2 distance target. The A checks
cover the three probes with both IA models:

  A1. cosmic shear (example1), NLA      A2. cosmic shear, TATT
  A3. 2x2pt (example2_2x2pt), NLA       A4. 2x2pt, TATT
  A5. 6x2pt (example2), NLA             A6. 6x2pt, TATT

TestJointDarkEnergySamplers checks that the joint-w0wa MCMC examples
carry the same priors and numerical controls as the focused checks.

Three quadrature checks compare the native integration settings
(NATIVE_KEYS: the global integration_accuracy level, then one
node-count multiplier per probe, ss, gs, gg, gk, ks and kk) for the six
families of NATIVE_FAMILIES (cosmic shear, 2x2pt and 6x2pt, each with
NLA and TATT):

  - TestNativeIntegrationAccuracy, the native integration scan, scores
    each setting of NATIVE_CANDIDATES against NATIVE_REFERENCE and
    NATIVE_FINER at 25 broad prior points (_native_points) and chooses
    the postprocessing setting. It takes hours, so pytest skips it
    unless COCOA_TEST_NATIVE_SCAN=1;
  - TestFocusedNativeAccuracy scores the MCMC setting against the same
    two references at the 25 focused Fisher points of each probe
    (native_focused_25.npz of tests/fisher_reference/ and of its
    6x2pt/ folder);
  - TestFocusedFullAccuracy scores the complete MCMC prediction (CAMB
    and CosmoLike) against two refined complete predictions (the high
    controls with local factors 2 and 4, and the high CAMB settings) at
    the same focused points.

COCOA_FOCUSED_MODEL=w0wa makes the two focused checks read the w0wa_
point banks and the joint w0wa priors instead of the LCDM ones.

The A checks are advisory: they print delta chi2 and do not fail on its
size. TestFocusedNativeAccuracy fails when one of its three distances
(MCMC-reference, MCMC-finer, reference-finer) reaches 0.2 at a focused
point; TestFocusedFullAccuracy fails when the MCMC prediction is 0.2 or
more from a refined one, or the two refined ones differ by 0.02 or
more. Both also fail when a point bank or one of its sources no longer
matches its recorded SHA-256 digest. The message names the family.

The checks evaluate against data vectors generated at the frozen
point when the frozen state was built (the synthetic NLA vector, or the
TATT-generated one for the TATT checks), so the chi2 sits at a minimum
and the delta is a stable, quadratic response instead of a linear one.

A high-accuracy evaluation takes minutes, not seconds: the whole file
is far slower than the other tests. To run only this file (from the
Cocoa/ folder, cocoa environment active, start_cocoa.sh sourced):

    python -m pytest ./projects/desy1xplanck/tests/data_vector/test_accuracy.py

and to run the other tests without it:

    python -m pytest ./projects/desy1xplanck/tests --ignore \\
        ./projects/desy1xplanck/tests/data_vector/test_accuracy.py

Started as a script, the first argument selects one mode:

    python projects/desy1xplanck/tests/data_vector/test_accuracy.py MODE ...

    diagnose ...
        the cost diagnostic (shared_test_units/accuracy_and_grid.py);
    --native-mpi --native-output NEW_FOLDER
        the native integration scan on MPI ranks;
    --focused-mpi --focused-output NEW_FOLDER
        TestFocusedFullAccuracy, the six families split over MPI ranks;
    --focused-native-mpi --focused-native-output NEW_FOLDER
        TestFocusedNativeAccuracy, the six families split over MPI ranks;
    --redraw-native TABLE_FOLDER
        redraw the native figure from saved tables, without a model.

A mode on MPI ranks starts with mpirun:

    mpirun -n 2 python -m mpi4py \\
        projects/desy1xplanck/tests/data_vector/test_accuracy.py \\
        --focused-mpi --focused-output NEW_FOLDER
"""

import os
import sys

# The MPI modes split their work over MPI ranks with mpi4py.
# COBAYA_NOMPI=1 makes Cobaya behave as if it ran in one process: each
# rank builds and evaluates its own model, and Cobaya's own MPI handling
# (meant for its samplers) never runs. Cobaya reads the variable when it
# is imported, so it is set here, before any import that loads Cobaya.
# any(...) is True when at least one of the three flags is an argument.
# The COCOA_*_MPI variables tell the test code that it runs under its
# MPI driver: COCOA_NATIVE_MPI makes the shared native suite use
# MPI.COMM_WORLD; the two focused ones allow the family selection below.
# sys.argv[1:2] is a list holding the first argument, or an empty list
# when there is none (a slice never raises IndexError).
if any(flag in sys.argv for flag in ("--native-mpi", "--focused-mpi",
                                     "--focused-native-mpi")):
    os.environ["COBAYA_NOMPI"] = "1"
if "--native-mpi" in sys.argv:
    os.environ["COCOA_NATIVE_MPI"] = "1"
if "--focused-mpi" in sys.argv:
    os.environ["COCOA_FOCUSED_MPI"] = "1"
if "--focused-native-mpi" in sys.argv:
    os.environ["COCOA_FOCUSED_NATIVE_MPI"] = "1"
if sys.argv[1:2] == ["diagnose"]:
    os.environ["COBAYA_NOMPI"] = "1"

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
import shared_test_units as cct
from shared_test_units import projection_suites
from shared_test_units.suites import nmodels_draw

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the advisory class; assigning its return value to the usual
# module-level name is what makes pytest collect it here, with
# unchanged test ids. Each roster row is (method name, advisory
# label, example, TATT flag, report label); knob_scan binds the
# example the one-knob-at-a-time scan evaluates.
TestAccuracyAdvisory = u.accuracy_suite(
    u,
    name="TestAccuracyAdvisory",
    checks=(
        (
            "test_a1_cosmic_shear_nla",
            "A1",
            "example1",
            False,
            "example1 (cosmic shear, NLA)",
        ),
        (
            "test_a2_cosmic_shear_tatt",
            "A2",
            "example1",
            True,
            "example1 (cosmic shear, TATT)",
        ),
        (
            "test_a3_2x2pt_nla",
            "A3",
            "example2_2x2pt",
            False,
            "example2_2x2pt (2x2pt, NLA)",
        ),
        (
            "test_a4_2x2pt_tatt",
            "A4",
            "example2_2x2pt",
            True,
            "example2_2x2pt (2x2pt, TATT)",
        ),
        (
            "test_a5_6x2pt_nla",
            "A5",
            "example2",
            False,
            "example2 (6x2pt, NLA)",
        ),
        (
            "test_a6_6x2pt_tatt",
            "A6",
            "example2",
            True,
            "example2 (6x2pt, TATT)",
        ),
    ),
    knob_scan="example2",
)


# The full 6x2pt likelihood exercises all six integrations. The other
# two probes identify whether a change comes from the optical sector.
# Each family: the frozen example, the IA model (TATT or NLA) and the
# report label; the loop below adds the prefix of the baryon PCA
# amplitudes.
NATIVE_FAMILIES = {
    "shear_nla": {"example": "example1", "tatt": False, "label": "cosmic shear, NLA"},
    "shear_tatt": {"example": "example1", "tatt": True, "label": "cosmic shear, TATT"},
    "2x2pt_nla": {"example": "example2_2x2pt", "tatt": False, "label": "2x2pt, NLA"},
    "2x2pt_tatt": {"example": "example2_2x2pt", "tatt": True, "label": "2x2pt, TATT"},
    "6x2pt_nla": {"example": "example2", "tatt": False, "label": "6x2pt, NLA"},
    "6x2pt_tatt": {"example": "example2", "tatt": True, "label": "6x2pt, TATT"},
}
for _config in NATIVE_FAMILIES.values():
    _config["baryon_prefix"] = "DES_BARYON_Q"
NATIVE_KEYS = projection_suites.NATIVE_6X2PT_KEYS
# One setting per row, in the order of NATIVE_KEYS: (integration_accuracy,
# then the multipliers of ss, gs, gg, gk, ks, kk). The first row is the
# MCMC setting (TestFocusedNativeAccuracy requires it); the reference and
# the finer setting sit at level 10 with every multiplier at 2 and at 4.
NATIVE_CANDIDATES = (
    (0, 1, 1, 1, 1, 1, 1),
    (0, 1, 4, 2, 1, 1, 1),
    (0, 1, 1, 1, 2, 1, 1),
    (0, 1, 1, 1, 1, 2, 1),
    (0, 1, 1, 1, 1, 1, 2),
    (0, 1, 1, 1, 4, 4, 4),
    (0, 1, 4, 2, 2, 2, 2),
    (0, 2, 4, 2, 2, 2, 2),
    (1, 1, 1, 1, 1, 1, 1),
    (1, 1, 2, 2, 2, 2, 2),
    (2, 1, 1, 1, 1, 1, 1),
    (3, 1, 1, 1, 1, 1, 1),
    (4, 1, 1, 1, 1, 1, 1),
    (5, 1, 1, 1, 1, 1, 1),
    (6, 1, 1, 1, 1, 1, 1),
    (7, 1, 1, 1, 1, 1, 1),
    (7, 3, 3, 3, 3, 3, 3),
    (7, 4, 4, 4, 4, 4, 4),
    (8, 1, 1, 1, 1, 1, 1),
    (8, 2, 2, 2, 2, 2, 2),
    (10, 1, 1, 1, 1, 1, 1),
    (10, 3, 3, 3, 3, 3, 3),
)
NATIVE_REFERENCE = (10, 2, 2, 2, 2, 2, 2)
NATIVE_FINER = (10, 4, 4, 4, 4, 4, 4)


def _native_points():
    """Select 25 reproducible full-coordinate 6x2pt prior draws.

    Five maximize galaxy clustering amplitude, three then maximize the
    NLA redshift exponent, and two maximize primordial amplitude among
    the remaining draws. The latter stress CMB-lensing power as well.
    The other 15 retain the seeded bank order.
    Each point carries the union of the 6x2pt and shear sampled fields;
    the two shear-only baryon amplitudes come from the same numbered
    draw of the shear prior. Each family varies every field it samples.
    """
    # Step 1: the 50 N-random-models draws of 6x2pt and of shear; each
    # 6x2pt point also gets the shear-only fields of the shear draw with
    # the same number. point | {...} is a new dictionary: the 6x2pt
    # point plus those extra fields.
    points, held = nmodels_draw(u=u, example="example2")
    shear, shear_held = nmodels_draw(u=u, example="example1")
    if len(points) != 50 or len(shear) != 50 or any(held) or any(shear_held):
        raise ValueError("Both prior banks need 50 full-coordinate draws.")
    extra = set(shear[0]) - set(points[0])
    combined_points = []
    for point, source in zip(points, shear, strict=True):
        combined = dict(point)
        for key in extra:
            combined[key] = source[key]
        combined_points.append(combined)
    points = combined_points
    # Step 2: keep the five largest clustering amplitudes, then the three
    # largest NLA redshift exponents and two largest primordial amplitudes
    # among the rows not already selected.
    fiducial = u.load_frozen_point("example2")
    amplitudes = [
        cct.largest_amplitude_ratio(point=point, fiducial=fiducial)
        for point in points
    ]
    def clustering_amplitude(index):
        """Return the clustering amplitude of one numbered prior draw."""
        return amplitudes[index]

    def nla_exponent(index):
        """Return the NLA redshift exponent of one numbered prior draw."""
        return points[index]["DES_A1_2"]

    def primordial_amplitude(index):
        """Return the primordial amplitude of one numbered prior draw."""
        return points[index]["As_1e9"]

    rows = sorted(range(50), key=clustering_amplitude, reverse=True)[:5]
    remaining = [index for index in range(50) if index not in rows]
    remaining.sort(key=nla_exponent, reverse=True)
    rows.extend(remaining[:3])
    remaining = [index for index in range(50) if index not in rows]
    remaining.sort(key=primordial_amplitude, reverse=True)
    rows.extend(remaining[:2])
    for index in range(50):
        if len(rows) == 25:
            break
        if index not in rows:
            rows.append(index)
    if len(rows) != 25 or len(set(rows)) != 25:
        raise ValueError("The broad native bank must contain 25 distinct points.")
    # (seed, point): the seed RANDOM_MODEL_SEED + row names the draw
    return [(cct.RANDOM_MODEL_SEED + index, points[index]) for index in rows]


def _native_inputs(config, *, joint_dark_energy=False):
    """Build the Evaluate model and its full sampled fiducial point.

    The native scan uses the live prior and CAMB settings, matching
    the points drawn by the N-random-models check. Focused checks can
    also sample the Fisher forecast's joint dark-energy coordinates.

    Arguments:
      config            = one entry of NATIVE_FAMILIES (example, tatt,
                          label).
      joint_dark_energy = True takes the w and w0pwa priors and values of
                          the joint w0wa example (EXAMPLE_EVALUATE3 for
                          shear, 4 otherwise); it must equal the Fisher
                          benchmark's and change nothing else. Keyword
                          only (it follows the * of the signature).

    Returns:
      (info, warmup): the resolved Cobaya input dictionary and the
      {parameter: value} evaluate point of its sampled parameters.

    Raises:
      ValueError when the joint example differs from the benchmark or
      from the ordinary example in more than dark energy, or when the
      evaluate point lacks a sampled parameter.
    """
    from cobaya.input import update_info
    from cobaya.parameterization import Parameterization
    from cobaya.yaml import yaml_load_file
    from pathlib import Path

    example = config["example"]
    case = u.EXAMPLES[example]
    project = Path(u.TESTS_DIR).parent
    info = yaml_load_file(str(project / case["provenance"]))
    fiducial = info.pop("sampler")["evaluate"]["override"]
    info.pop("output", None)
    info["debug"] = 30
    info["stop_at_error"] = True
    info["timing"] = True
    source_like = case.get("source_likelihood", case["likelihood"])
    # the likelihood block under its source name, renamed to the
    # family's likelihood (example2_2x2pt reads the 6x2pt yaml)
    like = info["likelihood"].pop(source_like)
    like["print_datavector"] = False
    like["IA_model"] = int(config["tatt"])
    info["likelihood"][case["likelihood"]] = like
    if joint_dark_energy:
        reference = project / "tests/fisher_reference"
        if example != "example1":
            reference /= "6x2pt"
        benchmark = yaml_load_file(str(reference / "benchmark.yaml"))
        example_number = 3 if example == "example1" else 4
        joint = yaml_load_file(str(project / f"EXAMPLE_EVALUATE{example_number}.yaml"))
        joint_override = joint.pop("sampler")["evaluate"]["override"]
        joint.pop("output", None)
        ordinary = yaml_load_file(str(project / case["provenance"]))
        ordinary.pop("sampler")
        ordinary.pop("output", None)
        for name in ("w", "w0pwa"):
            if joint["params"][name] != benchmark["params"][name]:
                raise ValueError(f"Joint example {example_number} differs from Fisher {name} prior")
            ordinary["params"][name] = joint["params"][name]
            info["params"][name] = joint["params"][name].copy()
            fiducial[name] = joint_override[name]
        if joint != ordinary:
            raise ValueError(f"Joint example {example_number} changes more than dark energy")
    if config["tatt"]:
        for name, value in u.TATT_POINT.items():
            block = info["params"][name]
            if isinstance(block, dict) and "prior" not in block:
                block["value"] = value
            fiducial[name] = value
    info = update_info(info)
    sampled = Parameterization(info_params=info["params"]).sampled_params()
    missing = set(sampled) - set(fiducial)
    if missing:
        raise ValueError(f"{example}: Evaluate warm-up lacks sampled coordinates {missing}.")
    warmup = {name: fiducial[name] for name in sampled}
    return info, warmup


TestNativeIntegrationAccuracy = projection_suites.native_integration_suite(
    u=u,
    survey="DES Y3 × Planck PR4",
    families=NATIVE_FAMILIES,
    select_points=_native_points,
    candidates=NATIVE_CANDIDATES,
    reference_setting=NATIVE_REFERENCE,
    finer_setting=NATIVE_FINER,
    keys=NATIVE_KEYS,
    class_yamls=("cosmic_shear.yaml", "combo_2x2pt.yaml", "combo_6x2pt.yaml"),
    inputs_factory=_native_inputs,
)


class TestJointDarkEnergySamplers(unittest.TestCase):
    """Catch a w0wa sampler whose priors or controls differ from the accuracy test."""

    def test_joint_examples_match_accuracy_inputs(self):
        """EXAMPLE_MCMC3 and 4 equal MCMC1 and 2 except for the w0wa priors.

        For each joint example (3 for shear, 4 for 6x2pt): its w and
        w0pwa priors and its likelihood and CAMB blocks equal those of
        EXAMPLE_EVALUATE3 or 4; its theory, likelihood, prior blocks and
        every other parameter equal the ordinary EXAMPLE_MCMC1 or 2; and
        its MCMC blocking lists each sampled parameter exactly once.
        """
        from pathlib import Path

        from cobaya.parameterization import Parameterization
        from cobaya.yaml import yaml_load_file

        project = Path(u.TESTS_DIR).parent
        for number, baseline in ((3, 1), (4, 2)):
            with self.subTest(example=number):
                mcmc = yaml_load_file(str(project / "mcmc" /
                                          f"EXAMPLE_MCMC{number}.yaml"))
                ordinary = yaml_load_file(str(project / "mcmc" /
                                             f"EXAMPLE_MCMC{baseline}.yaml"))
                evaluate = yaml_load_file(str(project / f"EXAMPLE_EVALUATE{number}.yaml"))
                for name in ("w", "w0pwa"):
                    self.assertEqual(mcmc["params"][name], evaluate["params"][name])
                self.assertEqual(mcmc["likelihood"], evaluate["likelihood"])
                mcmc_camb = mcmc["theory"]["camb"].copy()
                evaluate_camb = evaluate["theory"]["camb"].copy()
                mcmc_camb.pop("stop_at_error", None)
                evaluate_camb.pop("stop_at_error", None)
                self.assertEqual(mcmc_camb, evaluate_camb)
                for section in ("theory", "likelihood", "prior"):
                    self.assertEqual(mcmc.get(section), ordinary.get(section))
                for name in set(ordinary["params"]) - {"w", "w0pwa"}:
                    self.assertEqual(mcmc["params"][name], ordinary["params"][name])
                sampled = set(Parameterization(info_params=mcmc["params"]).sampled_params())
                # blocking is a list of (oversampling factor, [names]); the
                # comprehension lists every name of every block
                blocks = [name for _, names in mcmc["sampler"]["mcmc"]["blocking"]
                          for name in names]
                self.assertEqual(len(blocks), len(set(blocks)))
                self.assertEqual(set(blocks), sampled)


def _native_bank_folder(project, folder, prefix):
    """Find a standalone draw without changing the certified Fisher source.

    Arguments:
      project = the survey directory.
      folder = the shear or 6x2pt Fisher reference directory.
      prefix = the model prefix on the bank and its provenance.
    """
    if os.environ.get("COCOA_TEST_RUN"):
        return folder
    relative = folder.relative_to(project / "tests/fisher_reference")
    local = project / "chains/prepare_native_integration_points" / relative
    if ((local / f"{prefix}native_focused_25.npz").exists()
            or (local / f"{prefix}native_focused_provenance.json").exists()):
        return local
    return folder


class TestFocusedNativeAccuracy(unittest.TestCase):
    """Catch quadrature drift away from the fiducial on 25 Fisher points.

    It also catches a reference whose local-node refinement has not converged.
    """

    def test_focused_native_accuracy(self):
        """Score the MCMC quadrature at the 25 focused points of each family.

        The output folder is focused_native_output when the MPI driver
        sets it, else chains/native_integration/ of the project; it
        receives one table per family, focused_<family>.txt (with the
        w0wa_ prefix for COCOA_FOCUSED_MODEL=w0wa).
        """
        import json
        from pathlib import Path
        import numpy as np
        from cobaya.yaml import yaml_load_file
        from shared_test_units.freeze import _read_freeze_source

        u.require_cocoa_environment()
        u.verify_frozen()
        project = Path(u.TESTS_DIR).parent
        model = os.environ.get("COCOA_FOCUSED_MODEL", "lcdm")
        if model not in ("lcdm", "w0wa"):
            raise ValueError(f"Unknown focused model: {model}")
        prefix = "w0wa_" if model == "w0wa" else ""
        output = Path(getattr(self, "focused_native_output",
                              project / "chains/native_integration"))
        output.mkdir(parents=True, exist_ok=True)
        selected_family = os.environ.get("COCOA_FOCUSED_NATIVE_FAMILY")
        if selected_family is not None and os.environ.get("COCOA_FOCUSED_NATIVE_MPI") != "1":
            raise ValueError("A native focused family can be selected only by the MPI runner")
        if selected_family is not None and selected_family not in NATIVE_FAMILIES:
            raise ValueError(f"Unknown native focused family {selected_family}")
        # Step 1: read the point bank of each probe and check it against its
        # provenance record: the bank's digest and the digests of the
        # three files it was drawn from, then 25 distinct finite rows.
        banks = {}
        for probe in ("shear", "6x2pt"):
            folder = project / "tests/fisher_reference"
            if probe == "6x2pt":
                folder /= "6x2pt"
            location = _native_bank_folder(project, folder, prefix)
            record = json.loads((location / f"{prefix}native_focused_provenance.json").read_text())
            bank = location / f"{prefix}native_focused_25.npz"
            if u.sha256_of(bank) != record["bank_sha256"]:
                raise ValueError(f"Focused native bank changed: {bank}")
            with np.load(bank, allow_pickle=False) as saved:
                for source, filename in (
                    ("source_reference_sha256", "reference.json"),
                    ("source_covariance_sha256", "bounded_covariance.txt"),
                    ("source_benchmark_sha256", "benchmark.yaml"),
                ):
                    actual = u.sha256_of(folder / filename)
                    if saved[source].item() != actual or record[source] != actual:
                        raise ValueError(f"Focused bank source changed: {folder / filename}")
                names = saved["names"].tolist()
                values = saved["values"]
                indices = saved["proposal_indices"]
                if values.shape != (25, len(names)) or not np.isfinite(values).all():
                    raise ValueError(f"Incomplete focused native bank: {bank}")
                if indices.shape != (25,) or not np.all(np.diff(indices) > 0):
                    raise ValueError(f"Invalid Fisher proposal sequence: {bank}")
                if len(set(names)) != len(names) or len(np.unique(values, axis=0)) != 25:
                    raise ValueError(f"Repeated focused coordinates: {bank}")
                banks[probe] = (names, values, indices)

        # Step 2: per family (one family when the MPI driver selected
        # it), the MCMC setting of the live yamls must be the first
        # candidate; then the reference, the finer setting and the MCMC
        # setting are evaluated at the 25 points. default | block is a
        # new dictionary: the class-yaml defaults, replaced by the keys
        # the example sets.
        baseline = NATIVE_CANDIDATES[0]
        families = (NATIVE_FAMILIES.items() if selected_family is None else
                    ((selected_family, NATIVE_FAMILIES[selected_family]),))
        for family, config in families:
            probe = "shear" if config["example"] == "example1" else "6x2pt"
            names, values, indices = banks[probe]
            points = [(int(index), dict(zip(names, row, strict=True)))
                      for index, row in enumerate(values)]
            info, warmup = _native_inputs(config, joint_dark_energy=(model == "w0wa"))
            like_name = u.EXAMPLES[config["example"]]["likelihood"]
            default = yaml_load_file(str(project / "likelihood" /
                                         (like_name.split(".")[-1] + ".yaml")))
            effective = default | info["likelihood"][like_name]
            mcmc = tuple(effective[key] for key in NATIVE_KEYS)
            if mcmc != baseline:
                raise AssertionError(f"{family}: live MCMC setting {mcmc} differs from tested {baseline}")
            source = _read_freeze_source(
                project_dir=str(project),
                source=u.EXAMPLES[config["example"]]["provenance"],
            )
            common = dict(
                u=u, config=config,
                expected_camb=source["theory"]["camb"]["extra_args"],
                family=family, points=points, stored_grids={},
                inputs=(info, warmup), keys=NATIVE_KEYS,
                projection_controls={}, timing_count=10,
                expected_threads=int(u.REQUIRED_OMP_THREADS),
            )
            reference, reference_time, precision = projection_suites._native_trial(
                setting=NATIVE_REFERENCE, expected_precision=None, **common)
            finer, _, _ = projection_suites._native_trial(
                setting=NATIVE_FINER, expected_precision=precision, **common)
            ordinary, ordinary_time, _ = projection_suites._native_trial(
                setting=mcmc, expected_precision=precision, **common)
            # Step 3: the three distances per point, one column each, saved
            # with the row and the Fisher proposal index
            distances = np.column_stack((
                projection_suites._native_distances(ordinary, reference, precision),
                projection_suites._native_distances(ordinary, finer, precision),
                projection_suites._native_distances(reference, finer, precision),
            ))
            np.savetxt(
                output / f"{prefix}focused_{family}.txt",
                np.column_stack((np.arange(25), indices, distances)),
                fmt=("%d", "%d", "%.17g", "%.17g", "%.17g"),
                header=(f"{family}; MCMC {mcmc}; reference {NATIVE_REFERENCE}; "
                        f"finer {NATIVE_FINER}; native_s MCMC {ordinary_time:.6g} "
                        f"reference {reference_time:.6g}\n"
                        "row fisher_proposal_index "
                        "delta_chi2_mcmc_ref delta_chi2_mcmc_finer "
                        "delta_chi2_ref_finer"),
            )
            worst = distances.max(axis=0)
            print(f"{family}: 25 focused rows, maximum MCMC/reference "
                  f"{worst[0]:.6g}, MCMC/finer {worst[1]:.6g}, "
                  f"reference/finer {worst[2]:.6g}", flush=True)
            self.assertTrue(np.all(worst < u.CHI2_TOLERANCE),
                            f"{family}: focused native comparison exceeds {u.CHI2_TOLERANCE}")


class TestFocusedFullAccuracy(unittest.TestCase):
    """Catch combined CAMB and CosmoLike errors hidden by native-only checks.

    All 25 Fisher points must pass both complete refined references.
    """

    def test_focused_full_accuracy(self):
        """Score the complete MCMC prediction at the 25 focused points.

        The output folder is focused_output when the MPI driver sets it,
        else chains/focused_full_accuracy/ of the project; it receives
        one table per family, focused_full_<family>.txt, with the three
        distances per point and the evaluation times in the header.
        """
        from copy import deepcopy
        from hashlib import sha256
        import json
        from pathlib import Path
        from time import perf_counter

        import numpy as np
        from cobaya.parameterization import Parameterization
        from shared_test_units.projection_suites import _masked_vector_fn
        import cosmolike_desy1xplanck_interface as ci

        u.require_cocoa_environment()
        u.verify_frozen()
        project = Path(u.TESTS_DIR).parent
        model = os.environ.get("COCOA_FOCUSED_MODEL", "lcdm")
        if model not in ("lcdm", "w0wa"):
            raise ValueError(f"Unknown focused model: {model}")
        prefix = "w0wa_" if model == "w0wa" else ""
        def digest(path):
            """Return the SHA-256 digest of a file, as hexadecimal text."""
            return sha256(path.read_bytes()).hexdigest()

        read_vector = _masked_vector_fn(u, ci)
        high_camb = dict(u.HIGH_ACCURACY_CAMB_EXTRA_ARGS)
        output = Path(getattr(self, "focused_output",
                              project / "chains/focused_full_accuracy"))
        output.mkdir(parents=True, exist_ok=True)
        selected_family = os.environ.get("COCOA_FOCUSED_FAMILY")
        if selected_family is not None and os.environ.get("COCOA_FOCUSED_MPI") != "1":
            raise ValueError("A focused family can be selected only by the MPI runner")
        if selected_family is not None and selected_family not in NATIVE_FAMILIES:
            raise ValueError(f"Unknown focused family {selected_family}")
        families = (NATIVE_FAMILIES.items() if selected_family is None else
                    ((selected_family, NATIVE_FAMILIES[selected_family]),))
        for family, config in families:
            # Step 1: the point bank of the family's probe, checked against
            # its provenance record as in test_focused_native_accuracy
            folder = project / "tests/fisher_reference"
            if config["example"] != "example1":
                folder = folder / "6x2pt"
            location = _native_bank_folder(project, folder, prefix)
            bank = location / f"{prefix}native_focused_25.npz"
            provenance = json.loads((location / f"{prefix}native_focused_provenance.json").read_text())
            if digest(bank) != provenance["bank_sha256"]:
                raise ValueError("The focused bank differs from its saved provenance.")
            with np.load(bank, allow_pickle=False) as saved:
                names = saved["names"].tolist()
                values = saved["values"]
                indices = saved["proposal_indices"]
                for key, filename in (
                    ("source_reference_sha256", "reference.json"),
                    ("source_covariance_sha256", "bounded_covariance.txt"),
                    ("source_benchmark_sha256", "benchmark.yaml"),
                ):
                    actual = digest(folder / filename)
                    if saved[key].item() != actual or provenance[key] != actual:
                        raise ValueError(f"{family}: focused bank source changed: {filename}")
            if values.shape != (25, len(names)) or indices.shape != (25,):
                raise ValueError(f"{family}: focused bank needs 25 complete rows")

            # Step 2: the configuration and the points in its sampled
            # order. like_name, = ... unpacks a container of exactly one
            # entry (it raises ValueError otherwise); map(float, row)
            # converts every value of the row.
            info, _ = _native_inputs(config, joint_dark_energy=(model == "w0wa"))
            like_name, = info["likelihood"]
            sampled = tuple(Parameterization(info_params=info["params"]).sampled_params())
            if not set(sampled).issubset(names):
                raise ValueError(f"{family}: focused bank lacks sampled coordinates")
            columns = [names.index(name) for name in sampled]
            points = [dict(zip(sampled, map(float, row), strict=True))
                      for row in values[:, columns]]
            ordinary_camb = info["theory"]["camb"]["extra_args"]
            if (ordinary_camb.get("halofit_version") != "mead2020"
                    or float(ordinary_camb.get("standard_neutrino_neff", 0)) != 3.046):
                raise ValueError(f"{family}: the input is not the HMCode2020 benchmark")

            # Step 3: the MCMC prediction and the two refined ones, each
            # at the 25 points in one model. The masked inverse covariance
            # read at the first point must be the same in every trial.
            # The time of points 1 to 10 gives the cost per evaluation
            # (point 0 fills the tables and is not timed).
            vectors = {}
            costs = {}
            precision = None
            settings = (
                ("mcmc", None, None),
                ("refined_local2", 2.0, None),
                ("refined_local4", 4.0, None),
            )
            for label, local_factor, camb_override in settings:
                trial = deepcopy(info)
                if camb_override is not None:
                    trial["theory"]["camb"]["extra_args"].update(camb_override)
                if local_factor is not None:
                    trial["likelihood"][like_name].update(u.HIGH_ACCURACY_LIKELIHOOD)
                    for key in NATIVE_KEYS[1:]:
                        trial["likelihood"][like_name][key] = local_factor
                    trial["theory"]["camb"]["extra_args"].update(high_camb)
                print(f"{family}: scoring 25 complete {label} predictions", flush=True)
                with u.make_model(trial) as model:
                    rows = []
                    for index, point in enumerate(points):
                        if index == 1:
                            started = perf_counter()
                        result = model.logposterior(point, cached=False)
                        if not np.isfinite(result.logpost):
                            raise ValueError(f"{family} {label}: nonfinite focused posterior")
                        if index == 0:
                            metric = np.asarray(ci.get_inv_cov_masked(), dtype=float)
                            if precision is None:
                                precision = metric.copy()
                            else:
                                np.testing.assert_array_equal(metric, precision)
                        vector = np.asarray(read_vector(), dtype=float)
                        if not np.isfinite(vector).all():
                            raise ValueError(f"{family} {label}: nonfinite focused vector")
                        rows.append(vector)
                        if index == 10:
                            costs[label] = (perf_counter() - started) / 10
                    vectors[label] = np.asarray(rows)

            def distances(left, right):
                """Return delta chi2 of two trials at each of the 25 points.

                Arguments:
                  left, right = labels of two trials in vectors.

                Returns:
                  1D array of 25 values, d_n^T P d_n with d_n the
                  difference of the two vectors at point n and P the
                  masked inverse covariance.
                """
                difference = vectors[left] - vectors[right]
                # einsum sums over the repeated indices i and j and keeps
                # n: for every row n, sum_ij d[n,i] P[i,j] d[n,j]
                return np.einsum("ni,ij,nj->n", difference, precision, difference)

            scores = np.column_stack((
                distances("mcmc", "refined_local2"),
                distances("mcmc", "refined_local4"),
                distances("refined_local2", "refined_local4"),
            ))
            if not np.isfinite(scores).all():
                raise ValueError(f"{family}: nonfinite prediction distance")
            np.savetxt(
                output / f"{prefix}focused_full_{family}.txt",
                np.column_stack((np.arange(25), indices, scores)),
                fmt=("%d", "%d", *("%.17g",) * 3),
                header=(f"{family}; bank_sha256 {digest(bank)}; 25 complete points; "
                        "refined likelihood: high controls and local factors 2 or 4; "
                        "refined CAMB: " + json.dumps(high_camb, sort_keys=True) + "\n"
                        "seconds_per_evaluation_after_warmup: "
                        + json.dumps(costs, sort_keys=True) + "\n"
                        "row fisher_proposal_index delta_chi2_mcmc_refined2 "
                        "delta_chi2_mcmc_refined4 delta_chi2_refined2_refined4"),
            )
            maxima = scores.max(axis=0)
            print(f"{family}: complete-model maxima {maxima.tolist()}; "
                  f"seconds per evaluation {costs}", flush=True)
            self.assertLess(maxima[0], u.CHI2_TOLERANCE)
            self.assertLess(maxima[1], u.CHI2_TOLERANCE)
            self.assertLess(maxima[2], 0.02,
                            f"{family}: the two refined references differ too much")

def _run_focused_mpi(
    mode,  # command-line flag that selected this focused check
    output_flag,  # command-line option for its fresh record directory
    family_variable,  # environment key read by the test method
    test_class,  # unittest class to run on each rank's families
    test_method,  # name of the one test method to invoke
    result_label,  # name printed with the final record path
):
    """Split the six survey families across MPI ranks and combine failures.

    Rank zero alone creates the output directory. Every rank then runs its
    assigned families and takes part in the failure reduction, so an ordinary
    test failure gives the same process status on every rank.

    Arguments:
      mode            = selected command-line mode, including its leading --.
      output_flag     = output-directory flag for that mode.
      family_variable = environment variable selecting one family in the test.
      test_class      = focused unittest class.
      test_method     = method name instantiated on each rank.
      result_label    = check named in the success message.
    """
    import argparse
    from pathlib import Path
    from mpi4py import MPI

    parser = argparse.ArgumentParser()
    parser.add_argument(mode, action="store_true", required=True)
    parser.add_argument(
        output_flag,
        dest="output",
        required=True,
        metavar="FRESH_DIRECTORY",
    )
    args = parser.parse_args()
    output = Path(args.output)
    comm = MPI.COMM_WORLD

    # bcast gives every rank the same existence check. The barrier waits
    # until rank zero has created the directory before any test writes there.
    fresh = not output.exists() if 0 == comm.rank else None
    if not comm.bcast(fresh, root=0):
        raise SystemExit(
            f"{result_label.capitalize()} output directory already exists: {output}"
        )
    if 0 == comm.rank:
        output.mkdir(parents=True)
    comm.Barrier()

    failed = False
    for index, family in enumerate(NATIVE_FAMILIES):
        if index % comm.size != comm.rank:
            continue
        os.environ[family_variable] = family
        test = test_class(test_method)
        if "COCOA_FOCUSED_FAMILY" == family_variable:
            test.focused_output = output
        else:
            test.focused_native_output = output
        suite = unittest.TestSuite((test,))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        failed |= not result.wasSuccessful() or bool(result.skipped)
    if comm.allreduce(int(failed), op=MPI.SUM):
        raise SystemExit(1)
    if 0 == comm.rank:
        print(f"All six {result_label} families passed; records: {output}", flush=True)


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    if sys.argv[1:2] == ["diagnose"]:
        from shared_test_units.accuracy_and_grid import main

        u.ACCURACY_DIAGNOSTIC_LOCAL_KEYS = NATIVE_KEYS[1:]
        u.ACCURACY_DIAGNOSTIC_FINER_LOCAL_FACTOR = 5
        main(u=u, argv=sys.argv[2:])
    elif sys.argv[1:2] in (["--native-mpi"], ["--native-output"]):
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--native-mpi", action="store_true")
        parser.add_argument("--native-output", required=True, metavar="FRESH_DIRECTORY")
        args = parser.parse_args()
        # One instance of the test class, for one method. The test method
        # reads native_output from its instance; a set native_output also
        # lifts the skip that pytest applies to the hours-long scan.
        test = TestNativeIntegrationAccuracy("test_native_integration_accuracy")
        test.native_output = args.native_output
        suite = unittest.TestSuite((test,))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
    elif sys.argv[1:2] == ["--focused-mpi"]:
        _run_focused_mpi(
            mode="--focused-mpi",
            output_flag="--focused-output",
            family_variable="COCOA_FOCUSED_FAMILY",
            test_class=TestFocusedFullAccuracy,
            test_method="test_focused_full_accuracy",
            result_label="focused",
        )
    elif sys.argv[1:2] == ["--focused-native-mpi"]:
        _run_focused_mpi(
            mode="--focused-native-mpi",
            output_flag="--focused-native-output",
            family_variable="COCOA_FOCUSED_NATIVE_FAMILY",
            test_class=TestFocusedNativeAccuracy,
            test_method="test_focused_native_accuracy",
            result_label="focused native",
        )
    elif sys.argv[1:2] == ["--redraw-native"]:
        import argparse

        parser = argparse.ArgumentParser(description="Redraw the 6x2pt native integration figure.")
        parser.add_argument("--redraw-native", required=True, metavar="TABLE_DIRECTORY")
        args = parser.parse_args()
        from shared_test_units.figures import plot_native_integration

        plot_native_integration(
            directory=args.redraw_native,
            families=NATIVE_FAMILIES,
            n_candidates=len(NATIVE_CANDIDATES),
            tolerance=u.CHI2_TOLERANCE,
            keys=NATIVE_KEYS,
        )
    else:
        unittest.main(verbosity=2)
