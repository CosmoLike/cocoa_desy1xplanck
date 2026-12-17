"""Unit test: the FoM-noise estimate of cosmolike_notebook_utils.fisher.

Three functions of the shared Fisher module estimate how the numerical
noise of the data vector moves a figure of merit (the method of the
Fisher note of the lssty1xdesi project,
projects/lssty1xdesi/notes/fisher_machinery, section "Derivative
accuracy"):

  get_stencil_noise      measures the noise sigma of one evaluation
                         from the five stencil points (the fourth
                         difference, whitened by the data covariance),
                         the average spurious addition
                         a = (130/144) (sigma/eps)^2 it makes to the
                         diagonal of F, and the five-point derivative;
  get_fom_noise_weights  R_j^2 (the squared multiple correlation of
                         p_j with the pair), sigma_j^2 = (F^-1)_jj and
                         the lever R_j^2 sigma_j^2/eps_j^2;
  predict_fom_noise      the first-order change
                         dlnFoM = 1/2 sum_j R_j^2 a_j sigma_j^2 and the
                         exact ratio FoM(F + diag(a))/FoM(F).

The checks are pure numpy: no cosmolike, no CAMB. They use
  - the 3x3 toy Fisher matrix of the note, whose numbers are worked
    out by hand there (R_o^2 = 1/3, the quadratic form 1/6, the three
    noise cases of its table);
  - a random positive-definite F, for the agreement of the first order
    with the exact ratio as a -> 0 (their difference is second order);
  - a synthetic data vector: a smooth function of three parameters
    plus independent Gaussian noise of known whitened size sigma0 per
    evaluation, with a known correlated covariance. Whitened size means
    sqrt(n^T C^-1 n) for one evaluation's noise n: the noise is drawn
    as n = (sigma0/sqrt(N)) L z, with C = L L^T (Cholesky) and z a
    vector of N independent unit normals, so <n^T C^-1 n> = sigma0^2.

The last five tests cover two helpers of the FoM convergence check
(tests/check_fom_convergence.py), also without cosmolike or CAMB:

  - shear_calibration_derivatives (cosmolike_notebook_utils.fisher),
    the exact derivative of cosmic shear with respect to the shear
    calibration m_i, checked against a five-point stencil on a toy
    vector and for its refusal of vectors that contain other probes;
  - sample_matter_emulator_fisher (cosmolike_core, shared_test_units/),
    the sampler of the bounded Fisher contours, checked against the
    variance of a truncated Gaussian, a flat prior direction and a
    coupled amplitude-bias cut.

To run (from the Cocoa/ folder, cocoa environment active):

    python -m pytest ./projects/desy1xplanck/tests/data_vector/test_fisher_noise.py
"""

from shared_test_units.fisher_noise_suite import (
    test_bounded_fisher_gaussian_keeps_coupled_amplitude_cut,
    test_bounded_fisher_gaussian_proposal_matches_truncated_normal,
    test_bounded_fisher_keeps_uniform_null_direction,
    test_derivative_equals_get_ddv,
    test_exact_shear_calibration_matches_five_point,
    test_exact_shear_calibration_refuses_other_active_probes,
    test_first_order_agrees_with_exact_ratio_at_small_a,
    test_input_validation,
    test_mean_spurious_prior,
    test_noise_estimate_recovers_sigma0,
    test_smooth_vector_gives_eps4_noise,
    test_toy_example_of_the_note,
)
