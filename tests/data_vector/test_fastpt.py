"""Compare C and Python FAST-PT on a common linear spectrum."""

from pathlib import Path
import sys

_CORE_DIR = str(Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core")
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

# Compare the unprojected spectra on identical linear-power inputs.
from shared_test_units.fastpt_kernels import fastpt_kernel_parity_suite

TestFastptKernelParity = fastpt_kernel_parity_suite(Path(__file__).resolve().parents[2].name)
