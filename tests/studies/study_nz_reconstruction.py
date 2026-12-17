"""Opt-in test of n(z) reconstruction choices and numerical accuracy.

Run this file explicitly with pytest. Its study_ prefix deliberately does
not match pytest's default test_*.py or *_test.py discovery patterns, so an
ordinary regression run does not repeat this expensive scientific study.

The child process checks finite predictions, unchanged inputs/covariance,
cache round trips and compiled-reader cell integrals. It reports model
separations without imposing a frozen vector or an expected Delta chi2.
"""
from pathlib import Path
import sys

if "__main__" == __name__:
    import os

    for key in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "8")

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker


def test_nz_reconstruction_study(tmp_path):
    """Compute fresh original/3/5/7 vectors, cell areas and the two-panel plot.

    Arguments:
      tmp_path = pytest-provided empty directory belonging to this test.

    Returns:
      None. The study writes JSON records, NPZ arrays and a PNG below the
      printed output path. A failed scientific check or subprocess fails
      this test; no reference measurements are overwritten.

    A separate Python process owns the mutable CosmoLike state. This keeps
    earlier tests' cosmology and reconstruction caches out of the study.
    """
    script = Path(__file__).resolve()
    output = tmp_path / "nz_reconstruction"
    command = [
        sys.executable,
        str(script),
        "--output",
        str(output),
    ]
    run_worker(args=command, check=True)
    print(f"Saved n(z) study measurements and figure: {output}", flush=True)


if "__main__" == __name__:
    root = Path(os.environ["ROOTDIR"])
    sys.path.insert(0, str(root / "cobaya"))
    sys.path.insert(0, str(root / "external_modules/code/cosmolike_core"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    import cocoa_test_utils as harness
    import cosmolike_desy1xplanck_interface as native
    from shared_test_units.redshift_checks import main

    main(
        harness=harness,
        native=native,
        project="desy1xplanck",
    )
