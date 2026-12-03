"""Cache invalidation and restoration after changing likelihood settings."""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys
import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u

# Unit test: sector-wise cache invalidation (the parameter ladder).
#
# cosmolike keeps the result of every expensive stage in a cache (a
# table kept in a C static variable, rebuilt only when its key changes),
# one key per sector of parameters: cosmology (distances, growth,
# power-spectrum tables), intrinsic alignment (FAST-PT tables under
# TATT), photo-z shifts (n(z) splines, lens efficiencies), and the shear
# calibrations (a pure data-vector rescale). A partial-invalidation bug,
# where the update path of one sector fails to rebuild a table another
# sector reads, produces silently wrong data vectors only in mixed
# update sequences, which the per-point tests never exercise.
#
# The test walks a deterministic ladder in one process, evaluating the
# model after every step (each sector's later steps keep the earlier
# sectors at their last values, so the ladder ends at one well-defined
# point):
#
#     3 x cosmology-only steps   (omegam, H0, As_1e9)
#     3 x IA-only steps          (the sampled A1, A2 and BTA parameters;
#                                 under NLA only A1 acts)
#     3 x source-photo-z steps   (every DZ_S shift)
#     3 x lens-photo-z steps     (every DZ_L shift)
#     3 x shear-calibration steps (every M)
#
# (a sector in which the configuration samples no parameter drops out of
# the ladder, for example the DZ_L shifts of a project whose lenses are
# the source sample, or the IA amplitudes where a configuration fixes
# them)
#
# It records the final data vector, then evaluates one scramble point
# (every sector moved at once, galaxy bias included; the chi2 is
# discarded) and returns to the ladder's final point: the pipeline must
# reproduce the recorded vector bit for bit. A second model instance
# walks the mirrored ladder (M -> DZ_L -> DZ_S -> IA -> cosmology) to
# the same final point: the answer must depend on the point, never on
# the order in which the caches were invalidated.
#
# Assertions, in each intrinsic-alignment model (NLA and TATT; the
# TATT ladder exercises the FAST-PT rebuild machinery NLA never
# touches):
#   1. every ladder step changes the data vector (a dead sector flag
#      would pass the later checks vacuously);
#   2. each M-only step rescales the masked vector by the analytic
#      (1+m_i)(1+m_j) block factors to 1e-12 relative: cosmic shear by
#      both bins' factors, gamma_t and the shear x CMB-lensing block by
#      the source factor, clustering, galaxy x CMB lensing and the CMB
#      lensing bandpowers by nothing;
#   3. a no-op update (re-sending the current M values) leaves the
#      vector bitwise unchanged;
#   4. after the scramble, returning to the ladder's final point
#      reproduces the recorded vector and chi2 bit for bit;
#   5. the mirrored-order instance lands on the same final vector bit
#      for bit.
#
# Every evaluation forces a full recomputation (cobaya's cache is
# bypassed), so each assertion tests cosmolike's own invalidation, not
# cobaya's memoization.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/desy1xplanck/tests/data_vector/test_cache_consistency.py::TestCacheConsistency

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestCacheConsistency = u.cache_ladder_suite(
    u, name="TestCacheConsistency")


# Setting sequences: settings changed in one process vs a fresh process.
#
# A notebook changes cosmolike settings between evaluations without
# restarting the kernel. Each sequence below changes one kind of setting
# in one process and compares the result, bit for bit, with a process
# that saw only the final settings, or expects the named error where the
# change is refused. The shared sequences come from common_sequences and
# the class from setting_sequence_suite (both in
# cosmolike_core/shared_test_units/suites.py, which documents every sequence
# and the two worker legs); the project adds the sequences of its own
# features below them.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/desy1xplanck/tests/data_vector/test_cache_consistency.py::TestSettingSequences

# The shared sequences on this project's examples: example 1 computes
# cosmic shear (4 source bins), example 2 has 6 lens bins.
SEQUENCES = u.common_sequences(
    "real",
    shear_example="example1",
    lens_example="example2",
    nsource=4,
    nlens=6,
    tatt=True,
    rebuild_example="example2_2x2pt",
    baryons=("antilles-2", "baryons_logPkR.h5"),
)

# CMB lensing x shear: the source-bin count changed in one process.
CMB_LENSING = [{
    "name": "S1k_source_bins_cmb_lensing",
    "base": "example1",
    "steps": [[("source_bins", {"nbin": 3})], [("source_bins", {"nbin": 5})]],
    "evaluate": ["C_ks_tomo_limber", "w_ks_tomo"],
    "fresh": "base_first",
    "compare": [1, 2],
    "expect": "bitwise",
}]
SEQUENCES = CMB_LENSING + SEQUENCES

TestSettingSequences = u.setting_sequence_suite(
    u,
    name="TestSettingSequences",
    sequences=SEQUENCES,
)


if "__main__" == __name__:
    unittest.main(verbosity=2)
