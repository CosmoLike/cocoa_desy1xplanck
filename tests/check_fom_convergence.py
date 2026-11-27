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
two higher accuracy settings. The fourth difference of each stencil
estimates that derivative's numerical noise, and adding this noise to
the Fisher matrix gives the estimated FoM change between settings.

The reference is therefore the same calculation at higher numerical
accuracy, not a frozen file. The check requires an estimated change
below 1% (fisher_fom_tolerance of the shared
cocoa_testing.run_matter_emulator_prior_check) from the higher to the
highest setting. A larger change means the default CAMB or CosmoLike
settings still move the forecast. Look first at the run's
fisher/fom_accuracy.tsv (the estimate per setting) and at
selected_noise_definition.txt in fisher/refined_accuracy/ and
fisher/confirmation_accuracy/ (the measured and omitted derivatives).

No emulator is evaluated. This file only calls
compare_emulator_camb.main with fisher=True, so both commands share
the benchmark, the arguments and the MPI split. How to run it:
tests/data_vector/README.md, section "FoM convergence".
"""

from compare_emulator_camb import main


if __name__ == "__main__":
    main(fisher=True)
