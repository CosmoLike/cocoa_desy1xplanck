"""Check the non-Limber clustering and galaxy-galaxy lensing predictions.

Below a multipole cap (lmax_nonlimber, 150 here), the clustering spectra
C_l^gg and the galaxy-galaxy lensing spectra C_l^gs can be computed
without the Limber approximation, which fails at low l for kernels that
overlap in redshift. The tests, each documented next to its class, run
on the frozen 6x2pt fiducial or on the CPL 6x2pt Fisher benchmark:

  - TestNonLimberGG, TestNonLimberGGL: each Limber flag reaches the C
    code and changes only its own block of the data vector;
  - TestNonLimberLowrankGG: the FKEM and low-rank SVD clustering engines
    agree at the frozen fiducial;
  - TestNonLimberTolerance: the early-exit tolerance, the FKEM hand-off
    and the noise they put into finite-difference derivatives;
  - TestWggScaleCut: the UV-fraction scale cut of w(theta).

A failure means that a non-Limber setting does not reach the C code,
changes the wrong block, leaves state behind, or moves the frozen chi2;
each message names the setting.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/desy1xplanck/tests/data_vector/test_nonlimber.py

Started as a script with --bias-study STAGE, the file runs one stage of
the quadratic-bias engine study instead (nonlimber_bias.py lists the
stages and the MPI command); without --bias-study, unittest runs the
test classes.
"""

import os
from pathlib import Path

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
import cosmolike_desy1xplanck_interface as ci

# Unit test: non-Limber galaxy clustering (adopt_limber_gg).
#
# The galaxy clustering (gg) spectrum C_l^gg enters the data vector
# through w(theta) in real space and directly in Fourier space. The
# likelihood yaml key adopt_limber_gg chooses how it is computed:
#
#   adopt_limber_gg: 0 - below l = 150 the exact projection, computed by
#       cosmolike's C_cl_tomo with the split of Fang, Krause, Eifler &
#       MacCrann (arXiv:1911.11947): an FFTLog integral of the linear
#       power spectrum plus, in Limber, what linear theory misses. In
#       Fourier space each band center takes the Limber value plus the
#       non-Limber correction interpolated between integer multipoles.
#   adopt_limber_gg: 1 - Limber approximation at every multipole.
#
# This project's default is adopt_limber_gg: 0 (non-Limber). The
# lens galaxy redshift distributions are narrow, so the Limber
# approximation fails at low l for the clustering auto spectra; this
# test measures by how much.
#
# It evaluates the frozen 6x2pt fiducial (NLA) three times in one
# process (so the caches of the compiled library must follow the flag):
# the default, the other setting, the default again, and computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(non-Limber) - dv(Limber),
#
# with C^-1 the masked inverse covariance: the chi2 a Limber model would
# score against a data set generated with non-Limber clustering. It
# prints the total and the contribution of each lens bin (the bin's own
# block of delta, cross-covariance with other bins ignored).
#
# Assertions:
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C code
#      and the clustering cache notices the change (a cache that is not
#      rebuilt gives zero);
#   2. only clustering entries change: cosmic shear, galaxy-galaxy
#      lensing, and every other block are bitwise equal between the two
#      evaluations;
#   3. switching back to the default reproduces the first data vector
#      bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 5%: a change in the non-Limber code, the
#      kernels, or the covariance shows up here;
#   5. the default evaluation reproduces the frozen reference chi2
#      (checked last, so an out-of-date snapshot cannot hide checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/desy1xplanck/tests/data_vector/test_nonlimber.py::TestNonLimberGG

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberGG = u.nonlimber_suite(
    u,
    name="TestNonLimberGG",
    kind="gg",
    measured=6.57917770386,
    default=0,
)


# Unit test: non-Limber galaxy-galaxy lensing (adopt_limber_gs).
#
# The galaxy-galaxy lensing (ggl) spectrum C_l^gs enters the data vector
# through gamma_t(theta) in real space and directly in Fourier space. The
# likelihood yaml key adopt_limber_gs chooses how it is computed:
#
#   adopt_limber_gs: 1 (the default) - Limber approximation at every
#       multipole.
#   adopt_limber_gs: 0 - below l = 150 the exact projection, computed by
#       cosmolike's C_gs_tomo with the split of Fang, Krause, Eifler &
#       MacCrann (arXiv:1911.11947): an FFTLog integral of the linear
#       power spectrum plus, in Limber, what linear theory misses. In
#       Fourier space each band center takes the Limber value plus the
#       non-Limber correction interpolated between integer multipoles.
#
# ggl defaults to Limber because its lensing kernel is broad (galaxy
# clustering has its own key, adopt_limber_gg; see
# test_nonlimber.py). The Limber approximation fails at low l for
# the lens-source pairs whose kernels overlap in redshift (lens bin =
# source bin, or the source bin in front of the lens bin, where the
# signal is the intrinsic alignment of the sources times the lens
# density). This test measures what the Limber default costs.
#
# It evaluates the frozen 6x2pt fiducial (NLA) three times in one
# process (so the caches of the compiled library must follow the flag):
# Limber, non-Limber, Limber again, and computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(non-Limber) - dv(Limber),
#
# with C^-1 the masked inverse covariance: the chi2 the Limber model
# would score against a data set generated with non-Limber ggl. It prints
# the total and the contribution of each lens-source pair (the pair's own
# block of delta, cross-covariance with other pairs ignored).
#
# Assertions:
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C code
#      and the ggl cache notices the change (a cache that is not
#      rebuilt gives zero);
#   2. only ggl entries change: cosmic shear, clustering, and every other
#      block are bitwise equal between the two evaluations;
#   3. switching back to Limber reproduces the first data vector bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 5%: a change in the non-Limber code, the
#      kernels, or the covariance shows up here;
#   5. the Limber evaluation reproduces the frozen reference chi2
#      (checked last, so an out-of-date snapshot cannot hide checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/desy1xplanck/tests/data_vector/test_nonlimber.py::TestNonLimberGGL

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberGGL = u.nonlimber_suite(
    u,
    name="TestNonLimberGGL",
    kind="ggl",
    measured=0.00386566677348,
    default=1,
)


# Unit test: FKEM vs low-rank SVD non-Limber clustering.
#
# The likelihood yaml key nonlimber_lowrank_gg picks the engine behind
# the non-Limber galaxy clustering C_l^gg (active when
# adopt_limber_gg: 0):
#
#   nonlimber_lowrank_gg: 0 - FKEM (Fang, Krause, Eifler & MacCrann,
#       arXiv:1911.11947): an FFTLog integral of the separable linear
#       spectrum plus, in Limber, what linear theory misses. The
#       default of every project.
#   nonlimber_lowrank_gg: 1 - the low-rank SVD engine
#       (C_cl_tomo_lowrank in cosmo2D_nonlimber_svd.c): the full nonlinear sqrt(P_g)
#       decomposed into a short sum of separable terms, each projected
#       by FFTLog, so the density-density term needs no Limber hand-off
#       at any multipole. Built for thin spectroscopic lens bins; on
#       this project's wide bins it is a consistency check.
#
# Both are exact low-l projections, so the engine difference is small -
# the SVD's rank truncation against FKEM's Limber hand-off of the
# nonlinear density term - and the runtimes are comparable (wide bins
# bring few rank rows). This test freezes both statements.
#
# It evaluates the frozen 6x2pt fiducial (NLA) - the galaxy 3x2pt
# plus the three CMB lensing combinations - three times in one
# process (FKEM, SVD, FKEM again) and computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(FKEM) - dv(SVD),
#
# with C^-1 the masked inverse covariance. It also reports each
# engine's steady-state evaluation time (informational).
#
# Assertions (the shared factory's five checks):
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C
#      code and the clustering cache notices the change;
#   2. only clustering entries change: cosmic shear, galaxy-galaxy
#      lensing, the CMB lensing blocks, and every other block are
#      bitwise equal;
#   3. switching back to FKEM reproduces the first data vector bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 10%: a change in either non-Limber
#      engine, the kernels, or the covariance shows up here;
#   5. the FKEM default reproduces the frozen reference chi2 (checked
#      last, so an out-of-date snapshot cannot hide checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/desy1xplanck/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG

# The engine delta chi2 of this project's frozen fiducial, measured
# at OMP 4 with rank 5 and the path's l cap of 150 (the likelihood
# defaults): see assertion 4 of the comment block above.
DCHI2_MEASURED = 1.37903676785e-05

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberLowrankGG = u.lowrank_gg_suite(
    u,
    name="TestNonLimberLowrankGG",
    measured=DCHI2_MEASURED,
)


# Unit test: the non-Limber early-exit tolerance, the FKEM hand-off
# and the noise of the low-rank (SVD) engine.
#
# The non-Limber real-space C_l switch a lens bin (gg) or a lens-source
# pair (gs) to Limber once they agree with Limber within a tolerance; the
# switch multipole moves with the parameters and puts steps into
# finite-difference derivatives. init_nonlimber_tolerance sets the
# tolerances (likelihood keys nonlimber_tolerance_gg = 0.002 and
# nonlimber_tolerance_gs = 0.01 by default; 0 = no early exit). The
# shared factory (cosmolike_core/shared_test_units/suites.py,
# nonlimber_tolerance_suite) documents the checks. Use the
# CPL 6x2pt Fisher benchmark: the frozen example2 is Lambda CDM and
# therefore has no sampled w0 or wa derivative columns.
#
#     This project's 6x2pt data vector is in real space: w(theta)
#     (and gamma_t where adopt_limber_gs = 0) runs the non-Limber
#     path with the early exit, so tests 3 and 4 measure what the
#     tolerance does here.
#
# The stencil noise is the whitened fourth difference of five evaluations
# (cosmolike_notebook_utils.fisher.get_stencil_noise, step h = 0.025) of
# the w0, wa and DES_B1_4 columns. The fifth and sixth lens biases are
# fixed in the CPL benchmark (the mask removes lens bins 5 and 6); bin 4
# is the highest sampled lens bias.
#
# Test 3 uses the common real-space Δχ² < 0.1 guard. At this CPL
# benchmark the measured shift is 1.915e-4. With four OpenMP threads:
#   - test 4: sigma (w0, wa, bias) = 1.880e-3, 1.017e-4, 4.038e-12 at
#     the default tolerances and 1.006e-3, 1.026e-4, 4.001e-12 at 0;
#     bound 2e-3;
#   - test 5: FKEM caps 150/200 give w0 1.006e-3/1.006e-3 and
#     wa 1.026e-4/1.023e-4; margin 0.1;
#   - test 6: the largest SVD/FKEM ratio is 1.033 (wa, cap 200);
#     margin 0.2.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/desy1xplanck/tests/data_vector/test_nonlimber.py::TestNonLimberTolerance -s

def _ordinary_nonlimber_inputs(example, tatt):
    """Load the CPL 6x2pt benchmark and its Evaluate point.

    The shared tolerance suite calls this function for the configuration
    and the point it evaluates.

    Arguments:
      example = path of the CPL benchmark yaml, relative to the project's
                tests folder.
      tatt    = True asks for TATT intrinsic alignment; this comparison
                runs with NLA only, so True fails the assertion below.

    Returns:
      (info, point): the Cobaya input dictionary without its sampler
      block, and the {parameter: value} point of its evaluate override.
    """
    from cobaya.yaml import yaml_load_file

    assert not tatt
    path = Path(__file__).resolve().parents[1] / example
    info = yaml_load_file(str(path))
    point = info.pop("sampler")["evaluate"]["override"]
    return info, point


# The bounds below come from this project's measurement (the values
# are in the comment block above).
TestNonLimberTolerance = u.nonlimber_tolerance_suite(
    u,
    name="TestNonLimberTolerance",
    example="fisher_reference/6x2pt/benchmark.yaml",
    bias_parameter="DES_B1_4",
    expected_defaults=(0.002, 0.01),
    expected_lmax_nonlimber=150,
    evaluate_inputs=_ordinary_nonlimber_inputs,
    interface=ci,
    change_bound=0.1,
    noise_bound=0.002,
    handoff_margin=0.1,
    svd_rule='not_larger',
    svd_margin=0.2,
)


# Unit test: the UV-fraction scale cut of w(theta) (cosmo2D_scuts).
#
# The scale cut of arXiv:2603.13031 splits each galaxy clustering
# spectrum C_l into the part sourced by modes below a cut k_max/D(z)
# (the IR part) and the rest (the UV part), projects both with the
# bin-averaged Legendre kernel of w(theta), and keeps an angular bin
# while the UV fraction |w_UV|/(|w_UV| + |w_IR|) stays below alpha =
# 0.05. k_max is quoted at z = 0 in h/Mpc, and D is the linear growth
# factor with D(0) = 1. Scanning from the largest angle down, the kept
# bins of a lens bin are a suffix in theta; its smallest angle is
# theta_min(k_max).
#
# The checks (the shared factory w_gg_scale_cut_suite of
# cosmolike_core/shared_test_units/suites.py), on the frozen 6x2pt
# fiducial, run on each clustering projection the cut can follow: Limber
# at every multipole, the FKEM non-Limber split and the low-rank (SVD)
# non-Limber engine:
#   1. window off, the scale-cut driver against w_gg_tomo: bit for bit
#      on the Limber path, within a stated tolerance on the non-Limber
#      engines (the driver has no early exit there);
#   2. w_IR + w_UV = w;
#   3. on the Limber path, w_IR agrees with a reference summed from the
#      exact Limber C_l at every integer multipole;
#   4. at k_max = 20 h/Mpc only the smallest angle of the second lens
#      bin exceeds 5%. The cut must remove it. At 1000 all bins pass;
#   5. theta_min does not increase with k_max, and the kept bins form
#      nested suffixes in theta;
# and the next ordinary evaluation after the cut gives the data vector
# of before bit for bit.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/desy1xplanck/tests/data_vector/test_nonlimber.py::TestWggScaleCut

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here.
TestWggScaleCut = u.w_gg_scale_cut_suite(
    u,
    name="TestWggScaleCut",
    example="example2",
    excluded_at_high_k=((1, 0),),
)


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    if "--bias-study" in sys.argv[1:]:
        from nonlimber_bias import main

        main(u=u, ci=ci, argv=sys.argv[1:])
    else:
        unittest.main(verbosity=2)
