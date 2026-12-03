"""Screen CAMB Fisher FoM sensitivity at one fixed stencil spacing.

The figure of merit (FoM) is 1/sqrt(det C_ww), where C_ww is the 2x2
forecast covariance of the dark-energy pair (w0, wa) after the other
parameters are marginalized. The Fisher matrix F = D^T C^-1 D + P
approximates the inverse of that covariance: D holds the derivatives
of the data vector with respect to every parameter, C is the data
covariance and P the precision of the Gaussian priors. The check
builds one full F from CAMB at the benchmark's ordinary settings
(five-point stencil, step 2.5% of each nonzero fiducial value). It
then recomputes only the derivatives that matter most for the FoM at
three higher accuracy settings. The fourth difference of each stencil
estimates that derivative's numerical noise, and adding this noise to
the Fisher matrix gives the estimated FoM change between settings.

The reference is therefore the same calculation at higher numerical
accuracy, not a frozen file. The check requires an estimated change
below 1% (fisher_fom_tolerance of the shared
shared_test_units.run_matter_emulator_prior_check) from Highest to
Highest+1. A larger change means the default CAMB or CosmoLike
settings still move the forecast. Look first at the run's
fisher/fom_accuracy.tsv (the estimate per setting) and at
selected_noise_definition.txt in fisher/refined_accuracy/ and
fisher/confirmation_accuracy/ (the measured and omitted derivatives).

No emulator is evaluated. This file only calls
compare_emulator_camb.main with fisher=True, so both commands share
the benchmark, the arguments and the MPI split. How to run it:
tests/data_vector/README.md, section "FoM convergence".

Without --ladder the settings are Default, Higher, Highest and
Highest+1, and the check compares Highest with Highest+1. --ladder
joint (cosmic shear) or radial_then_joint (probes with galaxy
clustering) runs a joint accuracy ladder instead (LADDERS below).
Every run reports three FoM targets from the same Fisher matrix: (w0,
wa); (10^9 A_s, Omega_m) with w0 and wa marginalized; and (10^9 A_s,
Omega_m) with w0 = -1 and wa = 0 fixed, which needs a fiducial at
w0 = -1, wa = 0. The run passes only when every target passes.
"""

from compare_emulator_camb import main

# Joint accuracy ladders for --ladder, the same as those of DES Y6
# (projects/des_y6/tests/check_fom_convergence.py). Each rung is a pair
# of control dictionaries, CosmoLike then CAMB, applied to the ordinary
# settings of the YAML; the last two rungs decide the pass. "joint"
# raises every control together (cosmic shear); "radial_then_joint"
# first raises only the non-Limber radial grid (rungs 1-2), then climbs
# "joint" (rungs 3-5), for probes with galaxy clustering.
JOINT_LADDER = [
    (
        {
            "accuracyboost": 2.0,
            "integration_accuracy": 1,
            "nonlimber_accuracyboost": 16,
        },
        {"AccuracyBoost": 2.0, "k_per_logint": 50},
    ),
    (
        {
            "accuracyboost": 3.0,
            "integration_accuracy": 2,
            "nonlimber_accuracyboost": 32,
        },
        {"AccuracyBoost": 3.0, "k_per_logint": 75},
    ),
    (
        {
            "accuracyboost": 4.0,
            "integration_accuracy": 3,
            "nonlimber_accuracyboost": 64,
        },
        {"AccuracyBoost": 4.0, "k_per_logint": 100},
    ),
]
LADDERS = {
    "joint": JOINT_LADDER,
    "radial_then_joint": [
        ({"nonlimber_accuracyboost": 16}, {}),
        ({"nonlimber_accuracyboost": 32}, {}),
    ] + JOINT_LADDER,
}


if "__main__" == __name__:
    main(fisher=True, ladders=LADDERS)
