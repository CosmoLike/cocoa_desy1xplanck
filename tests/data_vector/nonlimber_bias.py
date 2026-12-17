"""Bind the quadratic-bias engine study to DES Y3 × Planck (a module, not a test).

Below the multipole cap lmax_nonlimber, the galaxy clustering spectra
C_l^gg have two non-Limber engines: FKEM (the default) and the low-rank
SVD engine (nonlimber_lowrank_gg = 1). The study checks that the two
agree when the quadratic biases b_2 of the four analyzed lens bins vary
freely. It evaluates 25 broad points, drawn from the prior, and 25
focused points, drawn from a local Fisher matrix, and scores each engine
pair with delta chi2 = delta^T C^-1 delta on the combo_6x2pt data vector.

The machinery is shared by every project
(cosmolike_core/shared_test_units/nonlimber_bias.py, class BiasStudy);
this file supplies the inputs of this project. It binds no angular-window
stage and no published study folder, so the windows stages,
--seed-published and --install are not offered here.

pytest does not collect this file: its name does not start with test_.
test_nonlimber.py imports it when started with --bias-study and runs one
stage of the study. From the Cocoa/ folder (start_cocoa.sh sourced), each
stage writes into the same new folder:

    python projects/desy1xplanck/tests/data_vector/test_nonlimber.py \\
        --bias-study STAGE --output NEW_FOLDER

The stages of run_bias_study.sh, in order: preflight, steps, fisher,
points, contours, compare, radial. The stages that evaluate many points
take --mpi and split the points over MPI ranks:

    mpirun -n 2 python -m mpi4py \\
        projects/desy1xplanck/tests/data_vector/test_nonlimber.py \\
        --bias-study compare --output NEW_FOLDER --mpi

The compare stage fails when a compared pair (FKEM and an SVD rank, or
SVD ranks 5 and 16) has a focused delta chi2 of u.CHI2_TOLERANCE (0.2)
or more; the message names the pair. It means one of the two projections
is not accurate enough for this survey at the focused points.
Broad-point distances are reported, never failed.
"""

from shared_test_units.nonlimber_bias import BiasStudy


study = BiasStudy(
    likelihood="desy1xplanck.combo_6x2pt",
    survey_name="DES Y3 × Planck PR4",
    # the names DES_B1_1 ... DES_B1_4 (b_1) and DES_B2_1 ... DES_B2_4
    # (b_2) of the four analyzed lens bins (the mask removes bins 5 and
    # 6); tuple(...) collects the four f-strings of range(1, 5)
    linear_names=tuple(f"DES_B1_{i}" for i in range(1, 5)),
    bias_names=tuple(f"DES_B2_{i}" for i in range(1, 5)),
    # the number of jointly varied parameters: the 31 that example2
    # (EXAMPLE_EVALUATE2.yaml) samples (cosmology, IA, b_1, photo-z
    # shifts and stretches, shear calibrations, point masses) plus the
    # four b_2; the study stops when the count differs
    dimension=35,
    # A_s 10^9 normalization of the amplitude-bias prior of the 6x2pt
    # benchmark, (As_1e9/2.1) (b_1/b_1,fid)^2 <= 8 per lens bin; the
    # study stops when the benchmark's prior has another form
    amplitude=2.1,
    # the study cap: both engines compute C_l^gg non-Limber up to this
    # multipole (lmax_nonlimber = nonlimber_lowrank_lmax)
    cap=150,
    # nonlimber_accuracyboost (the radial-grid multiplier) when the
    # example yaml does not set it
    radial=1,
    # integration_accuracy of the Fisher stage (run with accuracyboost
    # 2), above the MCMC level so the finite-difference derivatives
    # carry little quadrature noise
    fisher_integration=4,
    # CAMB extra_args of the Fisher stage, raised for the same reason
    fisher_camb={"AccuracyBoost": 2.0, "k_per_logint": 50},
    # the interface function that returns the sizes of the data-vector
    # blocks; here it returns six, ss, gs, gg, gk, ks and kk
    sizes_getter="compute_data_vector_3x2pt_real_sizes",
    # the per-bin amplitude cuts are read from
    # tests/fisher_reference/6x2pt/benchmark.yaml
    benchmark_subdir="6x2pt",
    # redshift-evolution flags of [b1, b2, bs2, b3, bmag], as bias_model
    # of likelihood/combo_6x2pt.yaml; the study stops when they differ
    bias_model=(0, 0, 0, 1, 0),
)


def main(u, ci, argv):
    """Run one stage of the bias study, the one --bias-study names.

    test_nonlimber.py calls this function when it is started with
    --bias-study; BiasStudy.main parses the arguments and runs the stage.

    Arguments:
      u    = the project's cocoa_test_utils module (frozen inputs,
             model construction).
      ci   = the loaded compiled interface, cosmolike_desy1xplanck_interface.
      argv = the command-line arguments after the script name, e.g.
             ["--bias-study", "compare", "--output", "FOLDER", "--mpi"].

    Side effects:
      writes the records and figures of the stage into --output.
    """
    study.main(u=u, ci=ci, argv=argv)
