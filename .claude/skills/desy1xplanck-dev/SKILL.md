---
name: desy1xplanck-dev
description: >-
  Use for any work in Cocoa/projects/desy1xplanck: likelihoods, yamls,
  notebooks, tests, scripts, READMEs, emulators and FoM checks. DES x Planck
  CMB-lensing joint 2pt analysis, up to 6x2pt.
---

# DES x Planck (desy1xplanck)

Joint two-point analysis of DES galaxy 3x2pt with Planck CMB lensing: blocks
`ss`, `gs`, `gg`, `gk` (galaxy density x CMB lensing), `ks` (galaxy shear x
CMB lensing) and `kk` (CMB lensing auto bandpowers), combined up to
`combo_6x2pt`. Despite the folder name, every likelihood reads
`Y3xPlanckPR4.dataset` — DES Y3 with Planck PR4 lensing
(likelihood/README.md). The [README](../../../README.md) covers running the
project, baryonic feedback, hybrid emulators, tests, notebooks, the notebook
wrappers and covariances.

## Files an agent needs

- [likelihood/README.md](../../../likelihood/README.md) is the likelihood
  guide: the eight likelihoods (`cosmic_shear`, `combo_2x2pt`,
  `combo_2x2pt_ss_sg`, `combo_2x2pt_ss_sk`, `combo_3x2pt`,
  `combo_3x2pt_ks_gk_kk`, `combo_3x2pt_ss_sk_sk`, `combo_6x2pt`), the
  per-sample parameter files (`params_source.yaml`,
  `params_lens_maglim.yaml`, `params_lens_redmagic.yaml`), the mask and lens
  bins 5-6, and the `fixed_params` blocks.
- EXAMPLE families: at the project root, `EXAMPLE_EVALUATE1-2` (1 with a
  notebook), `EXAMPLE_EVALUATE_COVARIANCE.*` and the hybrid
  `EXAMPLE_EMUL2_EVALUATE1-2`; in mcmc/, `EXAMPLE_MCMC1-2`,
  `EXAMPLE_EMUL2_MCMC1-2` and the `EXAMPLE_EMUL2_NAUTILUS1-2` drivers; in
  min/, `EXAMPLE_EMUL2_MINIMIZE1-2`; in prof/, `EXAMPLE_EMUL2_PROFILE1-2`;
  in poly/, `EXAMPLE_EMUL2_POLY1.yaml`.
- interface/: `interface.cpp` with `interface.hpp`, the compiled stub
  `cosmolike_desy1xplanck_interface.py` and one wrappers module
  `cosmolike_desy1xplanck_notebook_wrappers.py` — never a third wrapper file.
- [tests/README.md](../../../tests/README.md) routes the sectors: data_vector/
  (reads only the pinned `frozen/` snapshot plus `manifest_sha256.json`),
  covariance/ (needs the covariance build and the live survey adapter) and
  the optional studies/. Run sectors in separate Python invocations, one
  project at a time.
- [covariance/README.md](../../../covariance/README.md) and
  `covariance/compute_covariance.py` build the forecast covariance.

## Differences from lsst_y1, with their reasons

- CMB lensing cross-correlation machinery (`init_cmb_cross_correlation`, the
  `kk` bandpower block, the `DZ2_L` lens-stretch nuisances) — required by the
  CMB kappa probes.
- The setting-sequence tests include the source-bin count changed under the
  CMB lensing cross-correlation (tests/README.md), a sequence only this
  project can exercise.
- The `fixed_params` machinery (`get_modified_defaults`) exists here and not
  in lsst_y1: combinations fix sample parameters per combination
  (likelihood/README.md).

## Shared guidance

- Emulator accuracy and cheap FoM tests follow Cocoa's
  [emulator accuracy and cheap FoM guidance](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#emulator-accuracy-and-cheap-fom-tests-keep-their-purposes-separate);
  the benchmark and FoM recipes live only there.
- For ordinary MCMC, evaluate, Nautilus, minimization and profiles, save
  25 focused and 25 broad draws per configuration. Vary cosmology and nuisance
  parameters together, reuse fixed-seed points and keep known failures as
  separate checks. Prefer these samples to a sample of a check's own:
  points far from the fiducial usually belong to the N-models check.
  Use posterior or Fisher draws for the focus. Keep every
  point, focused or broad, inside the emulator-friendly region (Cocoa
  maintenance skill, section "The emulator-friendly region for tests").
  Require $\Delta\chi^2<0.2$ there with the full retained covariance. Broad
  misses guide postprocessing. Broad-prior failures, however many, do not by
  themselves justify higher ordinary defaults. Select by golden rule 1 of the
  Cocoa maintenance skill (fixed scripted order, local controls first, 10%
  rule on committed times); timings taken during a run never select.
  Timings are descriptive across machines; apply YAML changes explicitly.
  Start the Fisher screen at those ordinary controls with the same cap and
  both early exits disabled. Use a short global High/Higher/Highest ladder
  and the approximate FoM from selected refined derivatives only.
- Check every change against the
  [golden rules](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#golden-rules-check-every-change-against-these).
- Before any expensive test run (FoM ladder, Fisher reference, E5, N-models,
  refreeze), check every configuration it reads twice against the current
  standard (golden rule 13): HMCode2020, N_eff 3.046, each example's pinned
  CAMB set,
  MCMC accuracy for route comparisons, Fisher settings only for derivatives.
- C, interface and performance work follows the core
  [cosmolike-dev skill](../../../../../external_modules/code/cosmolike_core/.claude/skills/cosmolike-dev/SKILL.md).

## LaTeX notes: check every build

Before installing a note's PDF (`notes/<note>/`), check the build:
- The log has no errors and no undefined references or citations, and
  it reports `Output written on <note>.pdf (N pages ...)`.
- The PDF text has no `??`. This command prints nothing:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=txtwrite -o - <note>.pdf | grep -n '??'`
  (`pdftotext <note>.pdf -` works too where poppler is installed).
- Render every page and look at them:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r60 -o page-%03d.png <note>.pdf`.
  No page holds only a figure and white space, and each float sits near
  its first reference.
- The file starts with `%PDF` and ends with `%%EOF`; a build cut short
  leaves a truncated PDF.
