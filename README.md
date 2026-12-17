# Table of contents <a name="table_of_contents"></a>

1. [Running Cosmolike projects (Basic instructions)](#desy1xplanck_running_cosmolike_projects)
    1. [Jupyter notebooks](#running_notebooks)
    2. [Running the examples](#running_examples)
2. [Baryonic feedback on EXAMPLE_EVALUATE1](#desy1xplanck_baryonic_feedback)
3. [Running Hybrid Cosmolike-ML emulators](#desy1xplanck_examples_emul2)
    1. [Hybrid example files](#emul2_example_files)
    2. [Cobaya MCMC](#emul2_mcmc)
    3. [PolyChord](#emul2_polychord)
    4. [Minimization and profiles](#emul2_min_profiles)
    5. [Nautilus](#emul2_nautilus)
    6. [Emulator design and optional approximations](#emul2_design)
    7. [MPI across nodes](#mpi_across_nodes)
4. [Unit tests](#desy1xplanck_unit_tests)
5. [Exploring notebooks](#notebooks)
6. [The notebook wrappers](#desy1xplanck_wrappers)
7. [Computing covariances](#computing_covariances)
8. [Appendices about accuracy settings and priors](#appendix_accuracy)
    1. [FAQ: Which accuracy settings are available?](#accuracy)
    2. [FAQ: Which accuracy settings should I choose?](#accuracy_choice)
    3. [FAQ: Which prior cuts do the examples apply?](#accuracy_prior_cuts)
    4. [FAQ: Which priors does EuclidEmulator2 need?](#ee2_priors)

## Running Cosmolike projects (Basic instructions) <a name="desy1xplanck_running_cosmolike_projects"></a> 

From `Cocoa/Readme` instructions:

> [!Note]
> Cocoa provides several cosmolike projects that can be loaded and compiled using `setup_cocoa.sh` and `compile_cocoa.sh` scripts. Cocoa installs desy1xplanck by default: its line on `set_installation_options.sh` stays commented. To activate a skipped project, comment its line.
> 
>     [Adapted from Cocoa/set_installation_options.sh shell script]
>     #export IGNORE_COSMOLIKE_LSST_Y1_CODE=1
>     #export IGNORE_COSMOLIKE_DES_3PCF_CODE=1
>     export IGNORE_COSMOLIKE_DES_Y3_CODE=1
>     #export IGNORE_COSMOLIKE_DESXPLANCK_CODE=1
>     export IGNORE_COSMOLIKE_ROMAN_FOURIER_CODE=1
>     #export IGNORE_COSMOLIKE_ROMAN_REAL_CODE=1
>     # WARNING: des_y6 is not production ready.
>     #export IGNORE_COSMOLIKE_DES_Y6_CODE=1
>     (...)
>     # Private CosmoLike projects
>     #export IGNORE_COSMOLIKE_LSSTY1XDESI_CODE=1
>     export IGNORE_COSMOLIKE_ROMAN_KL_CODE=1
>     # Generic project for testing CosmoLike cluster code.
>     # DES cluster data are maintained in the DES Y6 project.
>     export IGNORE_COSMOLIKE_DES_CLUSTER_CODE=1
>     (...)
>     export DESXPLANCK_URL="https://git@github.com/SBU-COSMOLIKE/cocoa_desy1xplanck.git"
>     export DESXPLANCK_GIT_NAME="desy1xplanck"
>     export DESXPLANCK_GIT_BRANCH="lowrank_fftlog"
>
> To pin another version, set at most one of `DESXPLANCK_GIT_COMMIT`, `DESXPLANCK_GIT_BRANCH` and `DESXPLANCK_GIT_TAG`: `setup_cosmolike_projects.sh` uses the commit first, then the branch, then the tag, and clones the repository's default branch when none is set.

> [!NOTE]
> When rerunning `setup_cocoa.sh`, Cocoa does not download previously installed packages again. Its flags `--soft`, `--hard`, `--aggressive`, `--extreme` and `--purge` force new downloads of growing sets of script blocks; only `--purge` also replaces `cosmolike_core` and the cosmolike projects, with possible loss of uncommitted work. The main Cocoa README lists what each flag downloads.

> [!NOTE]
> If users want to recompile cosmolike, there is no need to rerun the Cocoa general scripts. Instead, run the following three commands:
>
>      source start_cocoa.sh
>
> and
> 
>      source ./installation_scripts/setup_cosmolike_projects.sh
>
> and
> 
>       source ./installation_scripts/compile_all_projects.sh
> 
> or (in case users just want to compile desy1xplanck project)
>
>       source ./projects/desy1xplanck/scripts/compile_desy1xplanck.sh

### Jupyter notebooks <a name="running_notebooks"></a>

> [!TIP]
> Assuming Cocoa is installed on a local (not remote!) machine, type the command below after Step :two: of [Running the examples](#running_examples) to run Jupyter Notebooks.
>
>     jupyter notebook --no-browser --port=8888
>
> The terminal will then show a message similar to the following template:
>
>     (...)
>     [... NotebookApp] Jupyter Notebook 6.1.1 is running at:
>     [... NotebookApp] http://f0a13949f6b5:8888/?token=XXX
>     [... NotebookApp] or http://127.0.0.1:8888/?token=XXX
>     [... NotebookApp] Use Control-C to stop this server and shut down all kernels (twice to skip confirmation).
>
> Now go to the local internet browser and type `http://127.0.0.1:8888/?token=XXX`, where XXX is the previously saved token displayed on the line
> 
>     [... NotebookApp] or http://127.0.0.1:8888/?token=XXX
>
> The project desy1xplanck contains jupyter notebook examples located at `projects/desy1xplanck`.

### Running the examples <a name="running_examples"></a>

To run the example

**Step :one:**: activate the Cocoa Conda environment,  and the private Python environment 

      conda activate cocoa

and

      source start_cocoa.sh
 
**Step :two:**: Select the number of OpenMP cores (the commands below set it to 8).

  - Linux
    
        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)
    
        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :three:**: The folder `projects/desy1xplanck` contains examples. So, run the `cobaya-run` on the first example following the commands below.

> [!Warning] 
> (Linux only) In some HPC nodes, `numa` can cause you problems. If that is the case,
> replace `numa` with `slot`

- **One model evaluation**:

  - Linux

        "${CONDA_PREFIX}"/bin/mpirun -n 1 --oversubscribe \
          --mca pml ob1 --mca btl vader,tcp,self \
          --bind-to core:overload-allowed --report-bindings \
          --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
          cobaya-run ./projects/desy1xplanck/EXAMPLE_EVALUATE1.yaml -f

  - macOS (arm)

        mpirun -n 1 --oversubscribe \
         cobaya-run ./projects/desy1xplanck/EXAMPLE_EVALUATE1.yaml -f

- **MCMC (Metropolis-Hastings Algorithm)**:

  - Linux

        "${CONDA_PREFIX}"/bin/mpirun -n 4 --oversubscribe \
          --mca pml ob1 --mca btl vader,tcp,self \
          --bind-to core:overload-allowed --report-bindings \
          --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
          cobaya-run ./projects/desy1xplanck/mcmc/EXAMPLE_MCMC1.yaml -f

  - macOS (arm)

        mpirun -n 4 --oversubscribe \
          cobaya-run ./projects/desy1xplanck/mcmc/EXAMPLE_MCMC1.yaml -f

The likelihoods of the examples, the parameter files they include, and the parameters each likelihood fixes or must not vary are described in [likelihood/README.md](likelihood/README.md).


# Baryonic feedback on EXAMPLE_EVALUATE1 <a name="desy1xplanck_baryonic_feedback"></a>

`EXAMPLE_EVALUATE1.yaml` can apply an external baryonic feedback suppression to the
matter power spectrum via the `bfmt` theory block (SP(k), BCEmu, Flamingo, BACCOemu,
or BCemu2025). By default, the example runs without feedback.

**Step :one:**: ensure the lines below are commented out in `set_installation_options.sh`
before running `setup_cocoa.sh` and `compile_cocoa.sh`. *By default, these lines should
be commented out, but it is worth checking*. The keys skip, in order, SP(k), BCEmu
(which also provides BCemu2025), the FLAMINGO baryon response emulator, BACCOemu, and
the `bfmt` theory block itself.

      [Adapted from Cocoa/set_installation_options.sh shell script]
      #export IGNORE_PYSPK_CODE=1
      #export IGNORE_BCEMU_CODE=1
      #export IGNORE_FBRE_CODE=1
      #export IGNORE_BACCOEMU_CODE=1
      (...)
      #export IGNORE_BFMT_CODE=1 # Baryon Feedback Theory Block from Nihar&JVicente

**Step :two:**: in `EXAMPLE_EVALUATE1.yaml`, uncomment the `bfmt` theory block and select
the model:

      theory:
        bfmt:
          baryon_model: 2 # 1 = SP(k), 2 = BCEmu, 3 = FlamingoEmulator, 4 = BACCOemu, 5 = BCemu2025

**Step :three:**: set `external_baryon_suppression: True` on the `desy1xplanck.cosmic_shear`
likelihood block.

**Step :four:**: uncomment the selected model's parameters in the `params` block and in
the `sampler: evaluate: override` block (the example carries a commented block for each
model).

> [!TIP]
> For the sampled parameters of each model, their validity ranges, and the `bfmt`
> options, see `Cocoa/external_modules/code/baryon_suppression/README.md`.

The notebook [EXAMPLE_EVALUATE1.ipynb](EXAMPLE_EVALUATE1.ipynb) runs the same
`bfmt` block from Python, in its section *Baryonic feedback from the `bfmt`
theory block*, through the wrappers `get_baryon_suppression` and
`compute_probes` ([The notebook wrappers](#desy1xplanck_wrappers)). It needs the
lines of Step :one: above commented out, except the BACCOemu line: BACCOemu's
baryon-density training box starts above this project's $\Omega_b = 0.04$, so
the notebook leaves that emulator out.

For six methods (the three SP(k)
relations, BCEmu, Flamingo and BCemu2025) the section computes the suppression
$S(k,z)$, plots the ratios of $C_\ell^{EE}$ and $\xi_\pm$ to the prediction
without feedback, and prints a $\chi^2$ table over the 400 $\xi_\pm$ entries the
mask keeps.

Against the measured DES Y3 × Planck PR4 data vector, the prediction
without feedback scores $\chi^2 = 748.7381$; the $\chi^2$ of the shift between the
predictions with and without feedback runs from 24.40 (SP(k) power law) down to
1.22 (BCemu2025).

# Running Hybrid Cosmolike-ML emulators <a name="desy1xplanck_examples_emul2"></a>

The examples that vary dark energy enforce $w_0+w_a < -0.4$, the
recommended upper limit of the training range of the linear matter-power
emulator. Fixed $\Lambda$CDM uses $w_0+w_a=-1$.

> [!NOTE]
> These hybrid examples remain experimental. The checks below verify the
> workflow; assess emulator accuracy and posterior convergence for your analysis.

The `EXAMPLE_EMUL2` examples emulate the background expansion and matter
power spectra. CosmoLike still computes the survey projections, bias and
intrinsic-alignment contributions. Changing n(z) or nuisance parameters does
not require retraining a survey data-vector network.

The shared theory networks live in `external_modules/data/emultrf`. Install
them through the main Cocoa emulator recipe (Cocoa's main README, section "Running Hybrid Cosmolike-ML emulators").
These networks assume **mnu = 0.06 eV**; do not sample neutrino mass. Their
cold-matter power approximation is not a calibrated massive-neutrino halo
model. Check their training range before widening cosmological priors.

These steps assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Select the number of OpenMP cores (below, we set it to 4).

  - Linux

        export OMP_NUM_THREADS=4; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=4; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :three:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :four:**: evaluate the first hybrid example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 1 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        cobaya-run ./projects/desy1xplanck/EXAMPLE_EMUL2_EVALUATE1.yaml --force

- macOS (arm)

      mpirun -n 1 --oversubscribe \
        cobaya-run ./projects/desy1xplanck/EXAMPLE_EMUL2_EVALUATE1.yaml --force


The YAML selects the CPU for the distance emulator. Keep BLAS at one thread
per MPI rank (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`); on macOS also
use `VECLIB_MAXIMUM_THREADS=1`. The Python sampler entry points set these
BLAS limits before importing numerical libraries.

### Hybrid example files <a name="emul2_example_files"></a>

**Table 1.** Hybrid example files of the two configurations.

| Example | Configuration 1 | Configuration 2 |
|---|---|---|
| Fixed evaluation | [EXAMPLE_EMUL2_EVALUATE1.yaml](EXAMPLE_EMUL2_EVALUATE1.yaml) | [EXAMPLE_EMUL2_EVALUATE2.yaml](EXAMPLE_EMUL2_EVALUATE2.yaml) |
| Cobaya MCMC | [EXAMPLE_EMUL2_MCMC1.yaml](mcmc/EXAMPLE_EMUL2_MCMC1.yaml) | [EXAMPLE_EMUL2_MCMC2.yaml](mcmc/EXAMPLE_EMUL2_MCMC2.yaml) |
| Annealed minimization | [EXAMPLE_EMUL2_MINIMIZE1.py](min/EXAMPLE_EMUL2_MINIMIZE1.py) | [EXAMPLE_EMUL2_MINIMIZE2.py](min/EXAMPLE_EMUL2_MINIMIZE2.py) |
| Parameter profile | [EXAMPLE_EMUL2_PROFILE1.py](prof/EXAMPLE_EMUL2_PROFILE1.py) | [EXAMPLE_EMUL2_PROFILE2.py](prof/EXAMPLE_EMUL2_PROFILE2.py) |
| Nautilus sampling | [EXAMPLE_EMUL2_NAUTILUS1.py](mcmc/EXAMPLE_EMUL2_NAUTILUS1.py) | [EXAMPLE_EMUL2_NAUTILUS2.py](mcmc/EXAMPLE_EMUL2_NAUTILUS2.py) |
| PolyChord | [EXAMPLE_EMUL2_POLY1.yaml](poly/EXAMPLE_EMUL2_POLY1.yaml) | |

Both configurations use `Y3xPlanckPR4.dataset`, a $\Lambda$CDM cosmology
and NLA intrinsic alignments (`IA_model: 0`, with the TATT-only amplitudes
fixed at zero). Configuration **1** uses `desy1xplanck.cosmic_shear` and
samples the baryon principal-component amplitudes (`use_baryon_pca: True`)
in every file, with flat priors `DES_BARYON_Q1` in [-6, 20] and
`DES_BARYON_Q2` in [-4, 4]; Fisher calculations fix `DES_BARYON_Q1` at 0.
PolyChord requires its optional Cocoa installation
component. Configuration **2** uses `desy1xplanck.combo_6x2pt` without the
baryon PCA.

The minimization (`min/`), profile (`prof/`) and Nautilus (`mcmc/`) scripts read
the corresponding root-level `EXAMPLE_EMUL2_EVALUATE1.yaml` or `2.yaml`;
`--input` selects another evaluate YAML. They require
`cocoa_hybrid_sampling.py` from the matching shared core revision. They do not maintain separate embedded cosmologies. `--check` evaluates
the specified fiducial and prints the sampled parameter order without sampling.
Use an unused `--outroot` for a new run. Nautilus can continue a matching
unfinished checkpoint at the same prefix with `--resume`.

### Cobaya MCMC <a name="emul2_mcmc"></a>

With Cocoa activated in Bash from `cocoa/Cocoa/`, run the first MCMC
example. Use configuration
2 for the second likelihood listed above. Check chain convergence before
interpreting posterior constraints.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: start Cobaya's hybrid MCMC.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 4 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        cobaya-run ./projects/desy1xplanck/mcmc/EXAMPLE_EMUL2_MCMC1.yaml

- macOS (arm)

      mpirun -n 4 --oversubscribe \
        cobaya-run ./projects/desy1xplanck/mcmc/EXAMPLE_EMUL2_MCMC1.yaml


### PolyChord <a name="emul2_polychord"></a>

PolyChord requires its optional Cocoa installation component. With Cocoa
activated in Bash from `cocoa/Cocoa/`, run the steps below.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: start the PolyChord example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 90 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        cobaya-run ./projects/desy1xplanck/poly/EXAMPLE_EMUL2_POLY1.yaml

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        cobaya-run ./projects/desy1xplanck/poly/EXAMPLE_EMUL2_POLY1.yaml


### Minimization and profiles <a name="emul2_min_profiles"></a>

These steps assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: check the hybrid setup before a long run.

```bash
python ./projects/desy1xplanck/min/EXAMPLE_EMUL2_MINIMIZE1.py --check
```

**Step :four:**: search for a minimum.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 21 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        python ./projects/desy1xplanck/min/EXAMPLE_EMUL2_MINIMIZE1.py --nstw 200 --outroot hybrid_min1

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/desy1xplanck/min/EXAMPLE_EMUL2_MINIMIZE1.py --nstw 200 --outroot hybrid_min1


**Step :five:**: profile `ns` using that saved minimum.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 21 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        python ./projects/desy1xplanck/prof/EXAMPLE_EMUL2_PROFILE1.py --profile ns --nstw 200 --numpts 11 --factor 1 --minfile ./projects/desy1xplanck/chains/hybrid_min1.json --outroot hybrid_profile1

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/desy1xplanck/prof/EXAMPLE_EMUL2_PROFILE1.py --profile ns --nstw 200 --numpts 11 --factor 1 --minfile ./projects/desy1xplanck/chains/hybrid_min1.json --outroot hybrid_profile1


The annealed Emcee search follows the DES × Planck template. Its objective
is **−2 log posterior**, including nuisance and cosmological priors; the
profile is therefore a penalized profile, not a pure likelihood profile.
`--nstw` sets steps per walker per temperature. More steps and independent
starts are needed to assess whether a minimum is reliable.

Pass a sampled parameter name with `--profile`, such as `--profile ns`.
`--factor` gives the half-width in proposal standard deviations, clipped to
the prior bounds. `--cov` accepts a covariance whose header lists the sampled
parameters in order; without it, the prior covariance sets the proposal.
The minimum JSON must come from the same evaluate YAML and parameter order.
Older plain-text minimum files are not accepted. Set any additional priors
in the input YAML; these scripts do not insert hidden cosmological priors.

### Nautilus <a name="emul2_nautilus"></a>

These steps assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: run Nautilus as an independent sampling example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 90 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        python ./projects/desy1xplanck/mcmc/EXAMPLE_EMUL2_NAUTILUS1.py --nlive 1000 --neff 15000 --outroot hybrid_nautilus1

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/desy1xplanck/mcmc/EXAMPLE_EMUL2_NAUTILUS1.py --nlive 1000 --neff 15000 --outroot hybrid_nautilus1

> [!Warning]
> A Nautilus proposal is a candidate parameter point. Nautilus can reject
> proposals before evaluating the likelihood. These rejections can dominate
> runtime when sampling many parameters and leave the evaluation count flat.
>
> For roughly 50 or more sampled parameters (`N_dim`), the original paper
> cautions that “we do not expect the current version of nautilus to work well”.
> The paper tested version 0.7 and describes a practical limit that depends
> on the likelihood. [Original Nautilus paper, §5.3](https://arxiv.org/html/2306.16923v1#S5.SS3)
>
> - `--split-threshold 20` is an example below the default of `100`.
>   Nautilus tries more subdivisions of its proposal region, which can reduce
>   wasted draws. Tighter regions can miss parts of the posterior. Check
>   convergence and compare posterior estimates across independent runs.
> - `--parallel-sampler` lets MPI workers train proposal networks and draw
>   proposals between batches of likelihood evaluations.
>
> `--resume` inherits these options unless explicitly overridden, and
> restores saved bounds. The split threshold applies to newly built bounds.
> Both options control proposal generation. Nautilus checks that the
> likelihood and priors match the saved input on resume.

Nautilus writes weighted GetDist-compatible rows and a YAML convergence
record. Reaching `--maxfeval` is not convergence. If the budget ends before
any posterior samples are retained, only the checkpoint and a YAML record
with `converged: false` are saved. Its prior transform uses
Cobaya's one-dimensional prior distributions; external prior factors enter
once as additional log weight. Evidence with unnormalized external priors
has that normalization limitation. These examples do not certify emulator
accuracy or posterior convergence.

### Emulator design and optional approximations <a name="emul2_design"></a>

Details on the matter power spectrum emulator designs will be presented in the
emulators_code repository.

The emulators apply standard neural network techniques to generalize
the *syren-new* Eq. 6 of [arXiv:2410.14623](https://arxiv.org/abs/2410.14623)
formula for the linear power spectrum (w0waCDM with a fixed neutrino mass of $0.06$ eV)
to new models, extended ranges, or higher precision.
Similarly, networks generalize the *syren-Halofit* LCDM nonlinear
boost fit (Eq. 11 of [arXiv:2402.17492](https://arxiv.org/abs/2402.17492)).


### MPI across nodes <a name="mpi_across_nodes"></a>

> [!NOTE]
> **Running on more than one node.**
>
> 1. **Network interface.** TCP must use an interface routable between compute
>    nodes. The exclusion list tested on the University of Arizona (UofA) cluster is
>    `--mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0`; adapt it to the cluster.
>    On the tested UofA nodes this leaves `enp1s0f1np1` available.
>
>    Before launching, run `unset OMPI_MCA_btl_tcp_if_include` so an
>    inherited inclusion list cannot conflict with the explicit exclusion.
>    Keep `ib0` if routable IP-over-InfiniBand is the intended network. These
>    examples exchange parameter vectors and scalar scores, so communication
>    volume is small; actual scaling still depends on the machine.
> 2. **Environment.** Remote ranks need the same Cocoa paths and libraries:
>    `ROOTDIR`, `PATH`, `LD_LIBRARY_PATH`, `PYTHONPATH`, `CONDA_PREFIX`, OpenMP
>    and BLAS settings, and `CLIK_PATH`/`CLIK_DATA`/`CLIK_PLUGIN` when used.
>    Slurm normally exports the submitting environment (`--export=ALL`).
>    Explicit `-x` options also forward these variables with SSH launchers.
>    Activate Cocoa before launching; build/download flags do not replace
>    runtime paths. All nodes must see the same files at the same paths.
> 3. **Slurm geometry.** Keep `ntasks-per-node × cpus-per-task` within the
>    allocated physical cores per node. Set `OMP_NUM_THREADS` to
>    `SLURM_CPUS_PER_TASK` and use `--map-by numa:pe=${OMP_NUM_THREADS}`.
>    The minimization, profile and Nautilus pool reserves one MPI rank as
>    coordinator; the remaining ranks evaluate the model.

Within a Slurm allocation, first activate Cocoa in Bash on the launch node.
The following steps assume Open MPI 4 and shared installation/data paths.
Omit optional CLIK exports if those variables are not set.

**Step :one:**: match OpenMP threads to the scheduler allocation.

    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"; export OMP_PROC_BIND=close; \
    export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
    export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: launch the hybrid minimizer across the allocated ranks.

```bash
"${CONDA_PREFIX}"/bin/mpirun -n "${SLURM_NTASKS}" \
  --mca pml ob1 --mca btl vader,tcp,self \
  --mca btl_tcp_if_exclude lo,docker0,virbr0 \
  --map-by numa:pe=${OMP_NUM_THREADS} --bind-to core --report-bindings \
  -x ROOTDIR -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX \
  -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
  -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CUDA_VISIBLE_DEVICES \
  python ./projects/desy1xplanck/min/EXAMPLE_EMUL2_MINIMIZE1.py --nstw 200 --outroot hybrid_multinode
```

For a Planck likelihood add `-x CLIK_PATH -x CLIK_DATA -x CLIK_PLUGIN` when
those variables are defined. Follow the cluster's MPI module and Slurm
launch policy; do not oversubscribe a production allocation. Outside Slurm,
supply the hosts and slots with the cluster's `--hostfile` or `--host` recipe.

# Unit tests <a name="desy1xplanck_unit_tests"></a>

The `tests/` folder compares likelihood predictions against stored reference
values, checks for race conditions from OpenMP threading, and measures the
numerical error of the default accuracy settings.
[tests/README.md](tests/README.md) describes the checks, how to run them,
and the stored input snapshots.

# Exploring notebooks <a name="notebooks"></a>

**Armadillo** was chosen to make a convenient Python API for notebook
exploration. This C++ library provides vectors, matrices and three-dimensional
arrays called cubes. A small interface layer connects them to NumPy through
**pybind11**, with **CARMA** handling array conversion. The notebooks expose
intermediate quantities; production calculations use the CLI interfaces.

These steps assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

Compile the project first; the covariance notebook also needs the optional
covariance build described [below](#computing_covariances).

**Step :one:**: activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :three:**: start Jupyter.

```bash
jupyter notebook --no-browser --port=8888
```

**Step :four:**: open the printed URL and choose a notebook of Table 2.

**Step :five:**: select **Kernel → Restart Kernel and Run All Cells**.

**Table 2.** Example notebooks and their contents.

| Notebook | Contents |
|---|---|
| [EXAMPLE_EVALUATE1.ipynb](EXAMPLE_EVALUATE1.ipynb) | Cosmic-shear $C_\ell^{EE}$ and $\xi_\pm(\theta)$ through the project wrappers: sweeps of the cosmological, intrinsic-alignment and angular-binning settings; baryonic feedback from tabulated simulations and from the `bfmt` theory block (six methods and their $\chi^2$ table, see [Baryonic feedback](#desy1xplanck_baryonic_feedback)); the accuracy settings; the cosmic-shear $\chi^2$; Halofit versus EuclidEmulator2; response functions; CMB lensing × shear. Inspect the setup cells before running. |
| [EXAMPLE_EVALUATE_COVARIANCE.ipynb](EXAMPLE_EVALUATE_COVARIANCE.ipynb) | G, SSC, cNG, total, separate 1h–4h matter trispectra and matrix diagnostics. |

```mermaid
flowchart TD
  A["Compile the project, start Jupyter"] --> B["EXAMPLE_EVALUATE1.ipynb"]
  A --> C["Covariance build"]
  C --> D["EXAMPLE_EVALUATE_COVARIANCE.ipynb"]
  W["Notebook wrappers: interface/"] --> B
  F["bfmt block and its emulators"] --> B
  U["Shared cosmolike_notebook_utils: CAMB run, plots"] --> B
  U --> D
  S["Survey adapter: covariance/desy1xplanck_covariance.py"] --> D
  D --> G["Covariance guide: covariance/README.md"]
```

Start with `EXAMPLE_EVALUATE1.ipynb`: it needs only the compiled project,
plus the `bfmt` block for its baryonic-feedback section. The covariance
notebook needs the optional covariance build and continues in the
covariance guide.

Choose the Python kernel from the activated Cocoa environment and restart it
after recompiling. The [covariance guide](covariance/README.md) explains the
forecast files, figures and refinement workflow.

## The notebook wrappers <a name="desy1xplanck_wrappers"></a>

The module `interface/cosmolike_desy1xplanck_notebook_wrappers.py` drives the
compiled interface through the same steps as the likelihood: it runs CAMB
once, pushes the power spectra and distances into the interface, sets the
nuisance parameters, and reads off an observable. Every wrapper that computes
a model takes the cosmology, the accuracy settings and the nuisance parameters
as keyword arguments, falls back to the project fiducial point, and sets the
complete state of the interface on every call. The docstrings of the module
document every argument and array layout.

    import cosmolike_desy1xplanck_notebook_wrappers as nw
    nw.configure(lmax=75000)                  # the notebook's yaml values
    nw.init_cosmolike(CLprobe="xi", with_data=True)
    nw.get_chi2(omegam=0.31)

**Table 3.** The functions of the notebook wrappers and what each returns.

| function | returns |
|---|---|
| `configure(**overrides)` | nothing; sets the values that mirror the notebook's yaml (the `lmax` of the $C_\ell$ tables, the angular binning, the nonlinear emulator). Call it before `init_cosmolike` |
| `init_cosmolike(CLprobe, with_data, lmax)` | the parsed dataset file; runs the init sequence of the likelihood, including the CMB-lensing map filter and bandpower binning. `with_data=True` also loads the data vector, the mask, and the covariance |
| `C_ss_tomo_limber(ell)` | `(EE, BB)`: cosmic-shear spectra, arrays ($\ell$, source bin, source bin) |
| `xi()` | `(theta, xi_plus, xi_minus)`: $\theta$ in arcmin, arrays ($\theta$, source bin, source bin) |
| `C_ks_tomo_limber(ell)`, `w_ks()` | CMB lensing × shear: spectra ($\ell$, source bin), and `(theta, w_ks)` with the lensing-map filter |
| `dlnC_dlss_tomo_limber`, `dlnxi_dlnk_pm_tomo_limber`, `dlnC_ks_dlnk_tomo_limber`, `dlnw_ks_dlnk_tomo` | log-responses $d\ln X/d\ln k$ at the wavenumbers `k`, in $h/{\rm Mpc}$ |
| `rf_C_ss_tomo_limber`, `rf_xi_tomo_limber`, `rf_C_ks_tomo_limber`, `rf_w_ks_tomo` | cumulative responses $R(k_{\rm max})$ |
| `get_chi2()` | the $\chi^2$ of the masked data vector against the loaded data |
| `get_baryon_suppression(theory_options, point, z_grid, log10k_grid)` | the suppression $S(k,z)$ of the `bfmt` theory block as `{z: S}`, one array over $k$ per redshift, with $k$ in 1/Mpc; it builds a minimal Cobaya model (CAMB, `bfmt`, and the `one` likelihood) at the fiducial cosmology |
| `compute_probes(sup=None, ell=None)` | a dictionary with `C_ss`, `xip`, `xim`, `C_ks`, `w_ks`, the masked data vector `dv`, its `chi2` and `ndata`, and the grids `z_grid` and `log10k_grid` ($k$ in 1/Mpc) of the CAMB tables; with `sup`, $\ln S$ is added to the nonlinear $\ln P$ table, as the likelihood does |


# Computing covariances <a name="computing_covariances"></a>

The covariance tools compute Gaussian (G), super-sample (SSC), connected
non-Gaussian (cNG) and total matrices before scale cuts.
[covariance/README.md](covariance/README.md) explains compilation, the production
CLI, exploratory notebooks, accuracy settings and output files.

# Appendices about accuracy settings and priors <a name="appendix_accuracy"></a><a name="appendix"></a>

## FAQ: Which accuracy settings are available? <a name="accuracy"></a>

The Cosmolike Core README explains every data-vector accuracy setting,
in its FAQ "Which accuracy settings are available?". In this project they are in
the likelihood YAMLs ([`likelihood/combo_3x2pt.yaml`](likelihood/combo_3x2pt.yaml)
and the others), each with a comment. The `likelihood` block of an
example YAML overrides them.

- **Covariance.** The `covariance` block of the evaluate YAML holds
  separate settings, listed in the [covariance accuracy table](covariance/README.md#accuracy-settings).
  A data-vector setting does not refine the covariance.
- **CAMB.** `AccuracyBoost`, `k_per_logint` and `kmax` in the theory
  block refine CAMB, not CosmoLike.
- **n(z) reconstruction.** `photoz_histogram_akima` and
  `photoz_histogram_akima_factor` choose the reconstruction; they are not
  accuracy settings. The [reconstruction comparisons](tests/README.md#optional_studies)
  show their effect.

## FAQ: Which accuracy settings should I choose? <a name="accuracy_choice"></a>

The examples already use the recommended settings. The tests select
them, and each use takes its values from one place:

- **Sampling** (MCMC, Nautilus, minimization, profiles and evaluate):
  the likelihood YAMLs and the examples' `likelihood`-block overrides,
  which the
  [native integration check](tests/data_vector/README.md#native_integration_accuracy) and the
  [N-random-models check](tests/data_vector/README.md#nmodels_check) test.
- **Importance sampling of a finished chain:** the postprocessing refinement of the
  [native integration check](tests/data_vector/README.md#native_integration_accuracy).
- **Fisher derivatives:** the Fisher setting of the
  [FoM convergence check](tests/data_vector/README.md#fom-convergence),
  with both non-Limber early exits off.
- **Covariance:** the [covariance test guide](tests/covariance/README.md#convergence)
  compares the forecast for covariances computed at more accurate
  settings.

The [data-vector test guide](tests/data_vector/README.md) defines the $`\Delta\chi^2`$ criterion behind these
choices. A larger setting is not a general claim of convergence:
the test guides state what each check verifies.

## FAQ: Which prior cuts do the examples apply? <a name="accuracy_prior_cuts"></a>

Every example keeps its priors inside the box of Table 4, which the unit tests
also use for their parameter points. The EMUL2 examples (the hybrid
emulator) add tighter limits on $`w_0`$ and $`w_0+w_a`$. The neutrino mass
is fixed at $`\Sigma m_\nu = 0.06`$ eV.

**Table 4.** Prior box of the CAMB and EMUL2 examples.

| Parameter | CAMB examples | EMUL2 examples |
| --- | --- | --- |
| $`\Omega_m`$ | $`0.2 < \Omega_m < 0.475`$ | same |
| $`A_s`$ | $`1 < 10^9 A_s \le 3.5`$ | same |
| $`H_0`$ | $`H_0 < 85`$ km/s/Mpc | same |
| $`n_s`$ | $`0.89 \le n_s \le 1.04`$ | same |
| $`\Omega_b h^2`$ | $`\Omega_b h^2 < 0.035`$ | same |
| $`w_0`$ | $`-2 < w_0 \le -0.01`$ | $`-1.35 \le w_0 \le -0.01`$ |
| $`w_0+w_a`$ | $`-3 \le w_0+w_a < -0.4`$ | $`-3 \le w_0+w_a \le -0.7`$ |

The YAML `prior` block holds the cuts that a single parameter range cannot
express:

- `emulator_omegabh2_cap`: $`\Omega_b h^2 < 0.035`$;
- `emulator_w_cap` and `emulator_w0pwa_cap`, in the EMUL2 examples: the
  $`w_0`$ and $`w_0+w_a`$ limits;
- `amplitude_cut`: $`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2 \le 8`$ in
  every sampled lens bin, where $`A_s^{\rm fid}`$ and $`b_i^{\rm fid}`$ are
  the fiducial values written in the cut.

A case with a narrower prior keeps that restriction. The analysis cuts and
the trained emulator's support are listed separately in the
[emulator comparison guide](tests/data_vector/README.md#emulator_training_range).

## FAQ: Which priors does EuclidEmulator2 need? <a name="ee2_priors"></a>

The likelihood option `non_linear_emul` selects the nonlinear matter power
spectrum. The examples use `non_linear_emul: 2`, CAMB's HMCode2020. Option 1
multiplies the linear spectrum by the EuclidEmulator2 boost
([Euclid Collaboration: Knabenhans et al. 2021](https://arxiv.org/abs/2010.11288)).

EuclidEmulator2 accepts only the parameter box of its training simulations
(Table 5), which is much narrower than the
[example priors](#accuracy_prior_cuts). Before you set
`non_linear_emul: 1`, put every sampled prior inside the box of Table 5.

**Table 5.** Parameter box of EuclidEmulator2.

| Parameter | EuclidEmulator2 range |
| --- | --- |
| $`\Omega_m`$ | $`0.24 \le \Omega_m \le 0.40`$ |
| $`\Omega_b`$ | $`0.04 \le \Omega_b \le 0.06`$ |
| $`A_s`$ | $`1.7 \le 10^9 A_s \le 2.5`$ |
| $`n_s`$ | $`0.92 \le n_s \le 1.00`$ |
| $`h = H_0/100`$ | $`0.61 \le h \le 0.73`$ |
| $`w_0`$ | $`-1.3 \le w_0 \le -0.7`$ |
| $`w_a`$ | $`-0.7 \le w_a \le 0.5`$ |
| $`\Sigma m_\nu`$ | $`0 \le \Sigma m_\nu \le 0.15`$ eV |

> [!Warning]
> Outside this box, EuclidEmulator2 raises an error. With Cobaya's default
> `stop_at_error: False`, the point gets zero likelihood and no message
> appears at the default log level. The box then acts as a hidden prior that
> cuts the posterior at its edges. Keep the fiducial model well inside the
> box, so that Fisher derivatives and test draws around it stay inside too.

The paper validates percent-level accuracy for $`z \le 3`$ and
$`0.01 \le k \le 10\,h/{\rm Mpc}`$. The likelihood asks EuclidEmulator2 only
for $`z < 10`$ and $`8.73\times10^{-3} \le k \le 9.41\,h/{\rm Mpc}`$.
