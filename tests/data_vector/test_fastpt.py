"""Compare C and Python FAST-PT on a common linear spectrum."""

from pathlib import Path

# Compare the unprojected spectra on identical linear-power inputs.
from shared_test_units.fastpt_kernels import fastpt_kernel_parity_suite

TestFastptKernelParity = fastpt_kernel_parity_suite(Path(__file__).resolve().parents[2].name)
