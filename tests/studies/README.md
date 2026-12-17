# DES × Planck: optional n(z) reconstruction study

# Table of contents

1. [FAQ: What are optional studies?](#optional_studies)
2. [The survey figure](#the_survey_figure)
3. [Measured model-vector distances](#measured_model_vector_distances)
4. [Measured area accounting](#measured_area_accounting)
5. [Run the study](#run_study)

## :interrobang: FAQ: What are optional studies? <a name="optional_studies"></a>

Optional studies explore how numerical settings and modeling choices
affect predictions; they can be expensive, so they run separately from
the routine tests. The shared guide to this n(z) reconstruction study -
the reconstruction definitions, the distance metric, the area
accounting, the figure construction and the run options - is
the section "The n(z) reconstruction study" of the shared test units README
in the CosmoLike core. This file records this survey's measurements.

## The survey figure <a name="the_survey_figure"></a>

![Four compiled reconstructions and their bin-area changes](results/reconstructions.png)

## Measured model-vector distances <a name="measured_model_vector_distances"></a>

All four arms use the stored NLA example point, this survey's histogram
files, mask and supplied covariance, at the shared study settings
(`accuracyboost: 5`, `integration_accuracy: 7`); the distance is the
guide's $`\Delta\chi^2`$, judged against practical stability at 0.2.

| Original → 3 | 3 → 5 | 3 → 7 | 5 → 7 |
|---:|---:|---:|---:|
| 0.1304652 | 0.002228624 | 0.002972851 | 0.0001359452 |

Original at its YAML defaults (`accuracyboost: 1`,
`integration_accuracy: 0`) versus the refined study settings:
**Δχ² = 0.022126581** - numerical accuracy alone, without changing the
histogram interpretation.

## Measured area accounting <a name="measured_area_accounting"></a>

| Reconstruction | Total-area range | Largest redistributed fraction |
|---|---:|---:|
| Original cubic | 0.998939123–0.999981221 | 0.256785% |
| 3-point Akima | 1–1 | 0.105388% |
| 5-point Akima | 1–1 | 0.063233% |
| 7-point Akima | 1–1 | 0.0451665% |

## Run the study <a name="run_study"></a>

The environment setup, stage selection and accuracy options are in the
shared guide (the shared test units README in the CosmoLike core, section "Running the n(z)
reconstruction study"). For this survey, from
`cocoa/Cocoa/` with the cocoa environment active:

```bash
python -m pytest projects/desy1xplanck/tests/studies/study_nz_reconstruction.py -v -s
```

or, keeping the results in a chosen folder:

```bash
python projects/desy1xplanck/tests/studies/study_nz_reconstruction.py \
  --output projects/desy1xplanck/chains/nz_reconstruction
```

To redraw the committed figure without a cosmology calculation, copy its
two saved records into `chains/` and redraw them there. The figure is
`reconstructions.png` in `chains/nz_reconstruction_redraw/`.

```bash
mkdir -p projects/desy1xplanck/chains/nz_reconstruction_redraw
cp projects/desy1xplanck/tests/studies/results/probability.json \
  projects/desy1xplanck/tests/studies/results/probability.npz \
  projects/desy1xplanck/chains/nz_reconstruction_redraw/
python \
  external_modules/code/cosmolike_core/cosmolike_notebook_utils/plot_nz_reconstruction.py \
  projects/desy1xplanck/chains/nz_reconstruction_redraw
```

[Comparison record](results/comparison.json), [default settings](results/defaults.json),
[refined settings and input fingerprints](results/refined.json),
[area audit](results/probability.json), and their adjacent NPZ arrays preserve
the measurements. The inverse covariance is stored once through Git LFS.

