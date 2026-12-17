"""Check the frozen cosmic-shear, 6×2pt and 2×2pt likelihood examples.

Each class evaluates one frozen example (tests/frozen/), with NLA and
with TATT, and runs two checks per model:

  - chi2 test: the chi2 at the frozen fiducial must lie within
    CHI2_TOLERANCE (0.2) of the stored reference chi2;
  - race test: the fiducial evaluated fresh and as the 10th of 10
    cosmologies in one process must agree within RACE_TOLERANCE (1e-4).

Why: the chi2 test catches a change of the code or of the inputs that
moves the likelihood; the race test catches state that one evaluation
leaves for the next, such as a cache that is not rebuilt or a race
between OpenMP threads. A failure prints both chi2 values and the
tolerance.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest ./projects/desy1xplanck/tests/data_vector/test_examples.py
"""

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

# Unit tests 1-4: the cosmic-shear likelihood on the frozen test data.
#
# Cosmic shear is the correlation of galaxy shape distortions produced by
# weak gravitational lensing; here it is the desy1xplanck.cosmic_shear
# likelihood, evaluated on the frozen copy of example1's configuration
# (see cocoa_test_utils for what "frozen" means and why). The four tests:
#
#   1. chi2 at the frozen fiducial point, within CHI2_TOLERANCE (0.2) of
#      the frozen reference value.
#   2. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4). A disagreement means state leaked between
#      evaluations or OpenMP threads raced.
#   3. the same comparison as test 1 with the TATT intrinsic-alignment
#      model (IA_model: 1), the amplitudes DES_A2_1 and DES_BTA_1 set to
#      0.05 (zero at the NLA point) and DES_A2_2 = -1.51541 (the
#      redshift index of A2, as at the NLA point).
#   4. the same race check as test 2 with the TATT model.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/desy1xplanck/tests/data_vector

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the chi2 + race test class for one frozen example; assigning its
# return value to the usual module-level name is what makes pytest
# collect it here, under the original test class names. The numbers name the
# methods and the printed reports; the label opens every report line, up
# to the IA model: the factory appends ", NLA)" or ", TATT)", which closes
# the parenthesis.
TestExample1CosmicShear = u.example_suite(
    u,
    name="TestExample1CosmicShear",
    example="example1",
    label="example1 (cosmic shear",
    numbers=("1", "2"),
    tatt_numbers=("3", "4"),
)


# Unit tests 5-8: the 6x2pt likelihood on the frozen test data.
#
# 6x2pt combines six two-point correlations: the three of the galaxy
# survey (cosmic shear, galaxy-galaxy lensing and galaxy clustering) and
# the three that involve the Planck CMB lensing convergence (its
# cross-correlations with the lens galaxies and with the source shear,
# and its auto-spectrum bandpowers); here it is the
# desy1xplanck.combo_6x2pt likelihood, evaluated on the frozen copy of
# example2's configuration (see cocoa_test_utils for what "frozen"
# means and why). The four tests:
#
#   5. chi2 at the frozen fiducial point, within CHI2_TOLERANCE (0.2) of
#      the frozen reference value.
#   6. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4). A disagreement means state leaked between
#      evaluations or OpenMP threads raced.
#   7. the same comparison as test 5 with the TATT intrinsic-alignment
#      model (IA_model: 1), the amplitudes DES_A2_1 and DES_BTA_1 set to
#      0.05 (zero at the NLA point) and DES_A2_2 = -1.51541 (the
#      redshift index of A2, as at the NLA point).
#   8. the same race check as test 6 with the TATT model.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/desy1xplanck/tests/data_vector

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the chi2 + race test class for one frozen example; assigning its
# return value to the usual module-level name is what makes pytest
# collect it here, under the original test class names. The numbers name the
# methods and the printed reports; the label opens every report line, up
# to the IA model: the factory appends ", NLA)" or ", TATT)", which closes
# the parenthesis.
TestExample2ThreeXTwo = u.example_suite(
    u,
    name="TestExample2ThreeXTwo",
    example="example2",
    label="example2 (6x2pt",
    numbers=("5", "6"),
    tatt_numbers=("7", "8"),
)


# Unit tests 11-14: the 2x2pt likelihood on the frozen test data.
#
# 2x2pt combines two of example2's six two-point correlations: galaxy
# clustering and galaxy-galaxy lensing (cosmic shear and the three
# CMB-lensing correlations are dropped). The
# frozen configuration is example2's with the likelihood renamed to
# desy1xplanck.combo_2x2pt: same options, same data files, same evaluation
# point; only the probe selection inside cosmolike changes. The four
# tests mirror tests 5-8 (see cocoa_test_utils for what "frozen" means):
#
#  11. chi2 at the frozen fiducial point, within CHI2_TOLERANCE (0.2) of
#      the frozen reference value.
#  12. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4).
#  13. the same comparison as test 11 with the TATT intrinsic-alignment
#      model (IA_model: 1) and DES_A2_1 = 0.05, DES_BTA_1 = 0.05,
#      DES_A2_2 = -1.51541.
#  14. the same race check as test 12 with the TATT model.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/desy1xplanck/tests/data_vector

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the chi2 + race test class for one frozen example; assigning its
# return value to the usual module-level name is what makes pytest
# collect it here, under the original test class names. The numbers name the
# methods and the printed reports; the label opens every report line, up
# to the IA model: the factory appends ", NLA)" or ", TATT)", which closes
# the parenthesis.
TestExample2TwoXTwo = u.example_suite(
    u,
    name="TestExample2TwoXTwo",
    example="example2_2x2pt",
    label="example2 (2x2pt",
    numbers=("x11", "x12"),
    tatt_numbers=("x13", "x14"),
)


if "__main__" == __name__:
    unittest.main(verbosity=2)
