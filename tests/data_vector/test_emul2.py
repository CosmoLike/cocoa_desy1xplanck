"""EMUL2 frozen checks E1–E4 and hybrid comparison E5.

Run from activated Cocoa with python -m pytest and this file's path.
E1–E4 pin two frozen EMUL2 scores and their repeatability. E5 compares
twenty-five prior cosmologies and twenty-five focused Fisher
points with CAMB for cosmic shear and full 6x2pt (the optical 3x2pt
plus the CMB-lensing cross-correlations). Each probe uses its own fixed
benchmark, matching Fisher reference, neutrino mass and nonlinear
prescription. At each point it scores the emulated prediction against
a fresh CAMB prediction with
delta_chi2 = (m_EMUL2 - m_CAMB)^T C^-1 (m_EMUL2 - m_CAMB), where m is
the masked data vector and C the benchmark covariance. Each invocation
retains vectors, diagnostics and figures under
chains/hybrid_emulator_tests/. Missing emulator installations skip this
test; installed numerical-pipeline failures fail it. Accuracy
exceedances in the broad prior sample remain advisory.
"""

import os
import sys
import unittest

os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("COCOA_TEST_OMP_THREADS", "4"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cocoa_test_utils as u


class TestEmul2YamlsUseOnlyEmulators(unittest.TestCase):
    """Require every source EMUL2 configuration to use emulator providers."""

    def test_emul2_theory_uses_only_emulators(self):
        from pathlib import Path
        from cobaya.yaml import yaml_load_file

        project = Path(__file__).resolve().parents[2]
        inputs = [filename
                  for folder in (project, project / "mcmc", project / "poly")
                  for filename in sorted(folder.glob("EXAMPLE_EMUL2_*.yaml"))]
        self.assertTrue(inputs, "No source EMUL2 configurations were found")
        for filename in inputs:
            label = str(filename.relative_to(project))
            with self.subTest(yaml=label):
                theory = yaml_load_file(str(filename))["theory"]
                self.assertNotIn("camb", theory, f"{label}: unexpected CAMB provider")
                self.assertIn("comoving_radial_distance",
                              theory["emulbaosn"].get("provides", []),
                              f"{label}: emulator must provide distances")
                matter = theory["emulmps"]
                self.assertIn("sigma8", matter.get("provides", []),
                              f"{label}: emulator must provide sigma8")
                for key in ("lin_source", "boost_source"):
                    self.assertEqual(matter.get("extra_args", {}).get(key, "emul"),
                                     "emul", f"{label}: {key} must use the emulator")


class TestBenchmarkTables(unittest.TestCase):
    """Require the E5 tables to hold complete, supported joint draws."""

    def test_saved_points_match_the_benchmark_priors(self):
        from pathlib import Path

        import numpy as np
        from cobaya.parameterization import Parameterization
        from cobaya.prior import Prior
        from shared_test_units import (
            _emulator_baryon_density_allowed,
            _matter_emulator_configuration,
        )

        tests_dir = Path(__file__).resolve().parents[1]
        for probe in ("shear", "6x2pt"):
            folder = tests_dir / "fisher_reference"
            if probe != "shear":
                folder = folder / probe
            info, base_point, bounds, fixed_baryons, _ = (
                _matter_emulator_configuration(folder / "benchmark.yaml")
            )
            prior = Prior(
                parameterization=Parameterization(info_params=info["params"]),
                info_prior=info.get("prior"),
            )
            self.assertEqual(set(prior.params), set(base_point))
            for filename, count in (("prior_25_joint.txt", 25), ("focused_25_joint.txt", 25)):
                path = folder / filename
                with self.subTest(probe=probe, table=filename):
                    table = np.atleast_1d(np.genfromtxt(path, names=True))
                    self.assertEqual(len(table), count)
                    self.assertEqual(set(table.dtype.names), set(base_point))
                    for key in base_point:
                        if filename == "focused_25_joint.txt" and key in u.TATT_POINT:
                            self.assertTrue(np.all(table[key] == base_point[key]))
                        else:
                            self.assertGreater(np.ptp(table[key]), 0,
                                               f"{path}: fixed {key}")
                    for index, row in enumerate(table):
                        point = {key: float(row[key]) for key in table.dtype.names}
                        ordered = np.array([point[key] for key in prior.params])
                        self.assertTrue(np.isfinite(prior.logps(x=ordered)).all(),
                                        f"{path} row {index}: outside the joint prior")
                        for key, (lower, upper) in bounds.items():
                            if key in point:
                                self.assertTrue(lower <= point[key] <= upper,
                                                f"{path} row {index}: {key} outside emulator bounds")
                        baryons = fixed_baryons | point
                        self.assertTrue(_emulator_baryon_density_allowed(
                            baryons["omegab"], baryons["H0"]),
                            f"{path} row {index}: baryon density outside emulator support")


class TestEmul2Advisory(unittest.TestCase):
    """Pin the two frozen EMUL2 scores and their in-process repeatability."""

    @classmethod
    def setUpClass(cls):
        u.require_cocoa_environment()
        u.verify_frozen()
        cls.reference = u.load_reference()

    def _accuracy_check(self, number, example, label):
        score = u.single_model_chi2(example, tatt=False)
        drift = u.report_chi2_test(
            number=number,
            label=label,
            chi2=score,
            ref=self.reference[f"{example}_nla"],
            tol=u.CHI2_TOLERANCE,
        )
        self.assertLess(drift, u.CHI2_TOLERANCE,
                        f"{example}: frozen EMUL2 score changed")

    def _race_check(self, number, example, label):
        u.assert_omp_threads()
        fresh, tenth = u.ten_in_a_row_chi2(example, tatt=False)
        u.report_emul2_race(f"{number}: {label}", fresh, tenth)
        self.assertLess(abs(tenth - fresh), u.RACE_TOLERANCE,
                        f"{example}: returning to the same point changed its score")

    def test_e1_shear_frozen_score(self):
        self._accuracy_check("E1", "emul2_example1", "cosmic shear, EMUL2")

    def test_e2_shear_repeatability(self):
        self._race_check("E2", "emul2_example1", "cosmic shear, EMUL2")

    def test_e3_6x2pt_frozen_score(self):
        self._accuracy_check("E3", "emul2_example2", "6×2pt, EMUL2")

    def test_e4_6x2pt_repeatability(self):
        self._race_check("E4", "emul2_example2", "6×2pt, EMUL2")


class TestHybridEmulator(unittest.TestCase):
    """E5: current hybrid matter emulator, with an optional saved Fisher overlay.

    E5 reads no frozen reference chi2. Its inputs are the saved
    benchmark of each probe in tests/fisher_reference/ (the YAML, the
    point tables and the Fisher contours), and its reference is a fresh
    CAMB prediction at every point.

    It runs only when the candidate code and networks are installed;
    otherwise it is skipped. Large prediction distances and individual
    nonfinite candidate predictions are reported, not failed (the
    comparison runs with --advisory). A missing CAMB prediction or a
    comparison with no valid vector fails the test: look first at the
    status.txt and summary.txt of the run folder the failure names. The
    saved Fisher contours only draw the figure and never change the
    verdict.
    """

    def test_e5_hybrid_emulator_accuracy(self):
        """Compare prior and focused points and save their bounded Fisher overlay."""
        self._compare_probe("shear")

    def test_e5_hybrid_emulator_accuracy_6x2pt(self):
        """Compare the optical and CMB-lensing two-point functions."""
        self._compare_probe("6x2pt")

    def _compare_probe(self, probe):
        """Run the fixed 25 broad and 25 focused points for one probe.

        Arguments:
          probe = "shear" or "6x2pt": the benchmark folder of
                  tests/fisher_reference/ and the --probe of the CLI.

        The point tables are counted before the run: a missing row would
        change the fraction of passing points even when CAMB succeeds.
        """
        from datetime import datetime, timezone
        from pathlib import Path
        from shared_test_units.worker_process import run_worker

        project = Path(__file__).resolve().parents[2]
        root = project.parents[1]
        code = Path(
            os.environ.get(
                "EMULATOR_CODE_DIR",
                root / "external_modules/code/emulators/emultrf",
            ),
        )
        data = Path(
            os.environ.get(
                "EMULATOR_DATA_DIR",
                root / "external_modules/data/emultrf",
            ),
        )
        # The CLI uses the installed linear network and the selected hybrid
        # nonlinear network. Missing installations are a skip, while an
        # installed but broken numerical pipeline is a failed test.
        linear = root / "external_modules/data/emultrf/emulmps/npce_emul"
        nonlinear = data / "emulmps/w0wa_mead2020"
        required = [
            code / "emulmps/emulmps.py",
            code / "emulmps/emulmps_emul/emulmps_w0wa.py",
            linear / "emulator_npce.keras",
            linear / "metadata.joblib",
            nonlinear / "emulator_mead2020.keras",
            nonlinear / "metadata.joblib",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            self.skipTest(
                "Hybrid emulator inputs are not installed: " + ", ".join(missing),
            )

        # Each invocation gets its own output folder. Earlier scientific
        # results are retained, including failed draws and their provenance.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = project / "chains/hybrid_emulator_tests" / f"{probe}_{stamp}_{os.getpid()}"
        environment = os.environ.copy()
        environment["OPENBLAS_NUM_THREADS"] = "1"
        environment["MKL_NUM_THREADS"] = "1"
        environment["VECLIB_MAXIMUM_THREADS"] = "1"
        print(f"E5 {probe} hybrid emulator vector accuracy: {output}", flush=True)
        frozen = project / "tests/fisher_reference"
        if "shear" != probe:
            frozen = frozen / probe
        prior = frozen / "prior_25_joint.txt"
        focused = frozen / "focused_25_joint.txt"
        # A missing row changes the denominator even when CAMB itself succeeds.
        for path, count in ((prior, 25), (focused, 25)):
            rows = [
                s
                for s in path.read_text().splitlines()
                if s.strip() and not s.startswith("#")
            ]
            self.assertEqual(
                len(rows),
                count,
                str(path),
            )
        result = run_worker(
            [
                sys.executable,
                str(project / "tests/compare_emulator_camb.py"),
                "--probe",
                probe,
                "--points",
                str(prior),
                "--local-points",
                str(focused),
                "--advisory",
                "--output",
                str(output),
            ],
            cwd=root,
            env=environment,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            "Emulator vector comparison failed; inspect " + str(output),
        )


if "__main__" == __name__:
    unittest.main(verbosity=2)
