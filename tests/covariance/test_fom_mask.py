"""Check the project's scale-cut mask against covariance rows.

The full mask includes CMB-lensing entries; this optical check
uses only the corresponding galaxy and shear rows.

Run from Cocoa/:

  python -m pytest projects/desy1xplanck/tests/covariance/test_fom_mask.py
"""

from pathlib import Path
import sys

import numpy as np

# This file is under tests/covariance: parents[2] is the project.
# PROJECT.parents[1] is Cocoa, which contains the shared core.
PROJECT = Path(__file__).resolve().parents[2]
CORE = PROJECT.parents[1] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(PROJECT / "interface"))
sys.path.insert(0, str(PROJECT / "covariance"))
sys.path.insert(0, str(PROJECT / "tests"))
sys.path.insert(0, str(CORE))

from shared_test_units.common import make_model
from shared_test_units.covariance_fom_and_checks import _derivative_inputs, _layout, _resolve


def test_optical_mask_keeps_observable_identity():
    """Map every retained optical bin once, excluding CMB-lensing rows.

    The six-bin covariance contains all 24 lens-source pairs even though
    the supplied mask removes lens bins five and six. The raw 6×2pt mask
    also keeps CMB-lensing entries; only its first 1,500 positions can be
    used with this optical covariance.
    """
    mask_file = (
        PROJECT / "tests/frozen/data/"
        "DESY3xPlanckR4_6x2pt_Maglim_baseline_archive.mask"
    )
    # Column zero is the native row index; column one selects the bin.
    mask_table = np.loadtxt(mask_file)
    np.testing.assert_array_equal(mask_table[:, 0], np.arange(1809))
    mask = mask_table[:, 1].astype(bool)
    assert 103 == np.count_nonzero(mask[1500:])

    ci, _, settings, options = _resolve(project=PROJECT)
    inputs, center, _ = _derivative_inputs(project=PROJECT)
    name, = inputs["likelihood"]
    assert name == "desy1xplanck.combo_3x2pt"
    assert inputs["likelihood"][name]["data_file"] == "Y3xPlanckPR4.dataset"
    assert len(center) == 33

    with make_model(info=inputs) as model:
        layout = _layout(
            ci=ci,
            like=model.likelihood[name],
            space=options["space"],
            settings=settings,
        )

    assert layout["size"] == 1500
    retained = np.flatnonzero(mask[:1500])
    assert retained.size == 635
    np.testing.assert_array_equal(layout["native_rows"], retained)
    np.testing.assert_array_equal(layout["covariance_rows"], retained)

    for lens in (4, 5):
        first_pair = 20 + 4 * lens
        assert not mask[first_pair * 30:(first_pair + 4) * 30].any()
        clustering = 44 + lens
        assert not mask[clustering * 30:(clustering + 1) * 30].any()
