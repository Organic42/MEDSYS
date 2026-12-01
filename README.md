---
title: MEDSYS
emoji: 🧠
colorFrom: purple
colorTo: blue
sdk: docker
dockerfile: Dockerfile.web
app_port: 7860
pinned: false
license: mit
---

<div align="center">

# MEDSYS

**From a hospital CT or MRI scan to measured, interactive 3D anatomy, offline, in about 21 seconds**

MEDSYS segments every organ, bone and vessel, builds a 3D model of each, measures what a surgeon
needs and lets a clinician check and correct the result. It runs on one hospital PC, so scans never
leave the building. Behind it is a research project that measures how far those models can be trusted.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#requirements)
[![CI](https://github.com/Organic42/MEDSYS/actions/workflows/python-app.yml/badge.svg)](https://github.com/Organic42/MEDSYS/actions/workflows/python-app.yml)
[![Paper](https://img.shields.io/badge/paper-v1.0--paper-orange.svg)](https://github.com/Organic42/MEDSYS/releases/tag/v1.0-paper)
[![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-lightgrey.svg)](#status)

[Product](#the-product) · [Own AI model](#our-own-ai-models) · [Results](#research-results) · [Validation](#validation) · [Paper](#paper) · [Reproduce](#reproducing-the-results) · [Run it](#running-medsys) · [Roadmap](#roadmap) · [Cite](#citation)

<br>

<img src="docs/images/workbench-xray.png" alt="MEDSYS workbench showing a chest CT with 79 structures in X-ray mode, structure list on the left and mesh checks on the right" width="100%">

<sub>The workbench on a chest CT segmented by TotalSegmentator: 79 structures in X-ray mode, with live structural checks of every mesh on the right.</sub>

</div>

---

> **Not a medical device.** MEDSYS is for research and education. It is not cleared or certified
> for clinical use and must not inform diagnosis or treatment. See [Disclaimer](#disclaimer).

## At a glance

| | |
|---|---|
| **0.93–0.96** | Dice of our own cardiac model on the four heart chambers, on 49 CT scans it never saw (whole heart 0.970) |
| **2.1 s** | per scan for that model once the heart is located, against 24 s for TotalSegmentator's fast mode |
| **57,944** | meshes scored against exact or expert reference surfaces |
| **82** | expert-labelled CT scans (41 spleen, 41 pancreas held out), each resampled to 4 acquisition resolutions |
| **0.177 mm** | surface error added per mm of lost sampling (95% CI 0.171–0.184); predicts the held-out pancreas within 0.030 mm |
| **0.76–0.90 mm** | average distance of a finished spleen model from the expert's outline |
| **89.5% / 99.9%** | of an AI engine's surface-error variance that is patient-to-patient (spleen / pancreas) |
| **590** | of the app's own meshes used to check its per-mesh accuracy estimate |
| **54 / 710** | unseen AMOS scans and meshes used to check the estimate on data from other centres |
| **67.5 s → 21 s** | a whole chest CT job, scan to 79 meshes, with the persistent GPU worker and parallel meshing |
| **162** | automated tests |

## The product

Upload a zipped DICOM study in the browser. MEDSYS detects the modality, segments it, builds one
3D mesh per structure and opens the result in a three-column workbench.

<img src="docs/images/anatomy-renders.png" alt="Anterior, lateral, posterior and superior renders of 79 structures segmented from a chest CT" width="100%">

<sub>Pipeline output for the same chest CT: anterior, lateral, posterior and superior views of all 79 structures.</sub>

| | |
|---|---|
| **Modalities** | CT, MRI (brain) and PET, routed automatically from DICOM metadata |
| **Engines** | A fast classical engine (intensity thresholds, BET, Gaussian mixture), TotalSegmentator (nnU-Net) for 100+ labelled structures with MedSAM refinement for MRI, and the **MEDSYS** engine: TotalSegmentator for the body plus our own nnU-Net cardiac model for the four chambers and heart muscle ([below](#our-own-ai-models)) |
| **Workbench** | Dataset, structures and pipeline on the left; a 3D stage with surface, wireframe and X-ray modes in the centre; mesh checks, the accuracy estimate and reference metrics on the right |
| **Measured, not guessed** | Mesh checks show real structural data (on the CT above: 46 of 79 meshes closed, 43 of 79 in one piece, 58 of 79 manifold, 817,158 triangles). The accuracy estimate gives every mesh the error its voxel spacing alone imposes, measures how far smoothing and simplification moved it, and shows the engine's error against expert labels where the study measured it (TotalSegmentator on spleen and pancreas), saying "not validated" everywhere else. Each line says what it rests on: *measured on this model*, *estimated for this scan*, or *study benchmark* from other scans, so a benchmark is never read as this patient's error. Each line was checked against the true error of 590 of the app's own meshes ([validation report](docs/validation/validation-report.pdf)) and on 710 meshes from unseen AMOS scans |
| **Speed** | A persistent GPU worker keeps TotalSegmentator and MedSAM loaded between jobs (5.3 s instead of 28.7 s of segmentation per CT scan), and structures are meshed in parallel processes (10.7 s instead of 57.3 s for 79 meshes): about 21 s for a whole chest CT job |
| **Deployment** | Docker Compose (API, Redis and workers), a lightweight Hugging Face Spaces image with a public demo mode, and a standalone Windows build |

<img src="docs/images/workbench-accuracy.jpg" alt="MEDSYS workbench on a public chest CT with 79 structures, mesh checks and the accuracy estimate card on the right" width="100%">

<sub>The current workbench on a public chest CT (TCIA sample): the accuracy estimate card on the right shows the resolution limit, the smoothing shift, the engine's validated error and the watertight count.</sub>

### Mid-body reconstruction (November 2026)

<img src="docs/images/midbody-cardiac.jpg" alt="Chest CT reconstructed by MEDSYS: full anatomy with ribcage, organs without bones, and the heart with aorta and great vessels from the front and an oblique view" width="100%">

<sub>A public contrast-enhanced chest CT (CT-ORG case 90, 0.8 mm slices; TCIA, CC BY 4.0) in full-detail mode with the smooth finish: 88 structures. From left: full anatomy, organs without bones, heart and great vessels from the front and from an oblique view.</sub>

| | |
|---|---|
| **Smooth finish** | An optional presentation finish interpolates thick slices instead of stepping between them (a cropped, upsampled field before marching cubes), then caps each structure at 8,000 triangles. On the chest CT above the median shift from the segmentation surface was 0.25 mm, no worse than the standard finish (0.30–0.32 mm on the 5 mm sample), and the accuracy card still reports it for every model |
| **Full detail** | TotalSegmentator at 1.5 mm can be chosen at upload, next to the fast 3 mm mode |
| **CT slice view** | The original scan at any level inside the 3D view, with each model's outline drawn in its colour where it crosses the slice, so the fit can be checked against the image |
| **Cardiac measurements** | The aorta's largest width in its ascending part, arch and descending part, measured across a cut at right angles to its centreline, plus the heart's volume; on the case above 42.2, 37.8 and 34.2 mm and 740 ml. Chamber volumes come from a heart-chamber model: our own cardiac model with the MEDSYS engine, or TotalSegmentator's (licensed separately). Research figures, not for diagnosis |
| **Views** | One-click front, back, side, top and LAO/RAO 30° views, set from the scan's own orientation so the patient's left is always on the correct side; structure names on hover |
| **Review & correct** | A radiologist checks the AI's outlines on axial, coronal and sagittal CT slices and corrects them with a brush measured in millimetres, fill holes and remove island; saving rebuilds only the changed 3D models, keeps the AI's original outline and logs every edit. An **AI fix** tool (MONAI VISTA3D) redraws a structure around the clinician's clicks, with changes kept within a reach set in millimetres |
| **Viewer** | Smooth shading, studio lighting and anatomical colours; light copies of each model (at most 2,000 triangles) for wireframe and X-ray; rendering only when the view changes; automatic light models in browsers without graphics acceleration |

<img src="docs/images/ct-slice-overlay.jpg" alt="CT slice through the chest at heart level inside the 3D view, with coloured outlines of the reconstructed structures" width="60%">

<sub>The CT slice view at heart level.</sub>

<img src="docs/images/accuracy-colour-map.jpg" alt="Heart and great vessels in the LAO view, coloured by surface accuracy: almost entirely green, within 0.5 mm of the AI outline, with a few amber specks near 1 mm" width="60%">

<sub>The accuracy colour map on the heart and great vessels (LAO view): each point of the surface is coloured by its distance from the AI outline, green within 0.5 mm, amber about 1 mm, red 1.5 mm or more.</sub>

## Our own AI models

MEDSYS's first in-house segmentation models, trained in November 2026 on one RTX 5080 with
nnU-Net v2 and our own training schedule: training sets cropped to the target organ, milestone
checkpoints, early stopping and a time limit ([`research/medsys_train.py`](research/medsys_train.py)).

**Data.** The public TotalSegmentator dataset v1 (Wasserthal et al., 2023; 1,204 CT scans;
CC BY 4.0). Its own test split was locked away: no test scan was used for training or for choosing
the model.

**Cardiac model:** heart muscle, the four chambers, aorta and pulmonary artery. 789 training scans,
150 epochs, 2.4 hours. Scored on the 49 locked test scans that contain the heart, with the heart
located by TotalSegmentator first and nothing given by hand:

| Structure | MEDSYS cardiac | TotalSegmentator, fast 3 mm (app default) | TotalSegmentator, full 1.5 mm |
|---|---|---|---|
| Left ventricle | **0.955** | — | — |
| Right ventricle | **0.948** | — | — |
| Right atrium | **0.936** | — | — |
| Left atrium | **0.931** | — | — |
| Heart muscle | **0.925** | — | — |
| Pulmonary artery | **0.853** | — | — |
| Whole heart | **0.970** | 0.892 | 0.899 |
| Aorta | 0.816 | 0.918 | **0.963** |
| Seconds per scan (RTX 5080) | **2.1** after locating | 24.2 | 78.4 |

<sub>Dice: overlap with the reference outline, 1.0 = identical. "—": not produced by that model;
TotalSegmentator's chambers need its separately licensed heart-chamber task, which was not scored.
Surface distances (NSD, HD95), volume error and 95% bootstrap intervals are in the
[full report](docs/validation/cardiac_vs_totalseg.md).</sub>

Read with care:
- **Aorta.** The model sees a box around the heart, while the reference aorta runs on into the
  abdomen, so its aorta score is low by design. In the app, TotalSegmentator keeps the aorta.
- **Whole heart.** Part of the gap is a definition difference: the reference heart is the chambers
  plus the muscle, which is what our model learned; TotalSegmentator v2 draws its own boundary.
- **References.** The reference outlines were made with model help and corrected by people.
  TotalSegmentator v2 was trained on a larger set that includes these scans; whether it kept this
  test split out was not checked.
- These are research results, not clinical accuracy.

**In the app.** Choose the **MEDSYS** engine at upload. TotalSegmentator outlines the body and
locates the heart; our model outlines the chambers, the heart muscle and the pulmonary artery in
a box around it, and TotalSegmentator keeps the aorta. On the sample chest CT this gives 84
structures in 36 s, against 79 in 26 s with TotalSegmentator alone. Without the model folder
(`models/medsys_cardiac`, available on request) the option is greyed out.

**Brain and spine model (work in progress):** brain, vertebrae C1–L5 and sacrum, 1,115 training
scans. Training stopped at 100 epochs on its time limit while still improving (validation Dice
0.39, 0.70 and 0.83 at epochs 50, 75 and 100). On 65 locked test scans: lumbar vertebrae and
sacrum 0.72–0.88, thoracic 0.68–0.87, cervical 0.52–0.82 and brain 0.67, with most errors from
neighbouring vertebrae being confused. Longer training is next.

**Weights** are not stored in this repository. Researchers can request them by opening a GitHub
issue.

<details>
<summary><b>Reproducing the models</b></summary>

Download the dataset (Zenodo record 6802614, 28.4 GB) to `data/totalseg_v1/`, then:

```bash
python -P research/train_cardiac.py           # unzip, build the training set, plan for 10 GB of GPU memory, train
python -P research/predict_eval.py --dataset Dataset501_MedsysCardiac --ref <dataset folder>
python -u -P research/compare_totalseg.py     # the comparison with TotalSegmentator above
python -u -P research/overnight.py            # the brain and spine model, end to end
```

</details>

## Research question

Automated pipelines can turn a CT scan into a 3D model in minutes, but they do not say how far
that model's surface may be from the real anatomy. Error enters at every stage (acquisition
resolution, segmentation, blurring, surface extraction, smoothing, simplification), and the
stages interact. The thesis is **measure → predict → decide**:

| | Question | Status |
|---|---|---|
| **RQ1 — Measure** | Which pipeline stages, and which interactions between them, contribute most to final geometric error? | Done on phantoms, 41 spleen and 41 held-out pancreas scans, both engine modes; external check on 54 AMOS scans and a CT-ORG pilot |
| **RQ2 — Predict** | Can final-mesh error be predicted without ground truth, with calibrated coverage? | Planned |
| **RQ3 — Decide** | Can those predictions select the cheapest pipeline that meets a task's accuracy requirement? | Planned |

Production and research run the same reconstruction code ([`reconstruction.py`](reconstruction.py)),
so every result below describes the meshes the app actually ships.

## Research results

<img src="docs/images/study-overview.png" alt="Study design: Tier 1 scores phantom reconstructions against exact surfaces; Tier 2 resamples expert-labelled CT before segmentation and scores meshes against the expert reference surface" width="100%">

Two references, one factorial design. **Tier 1** reconstructs four analytic phantoms (sphere, thin
capsule, torus, rounded box) at four voxel spacings under 97 configurations, 7,760 meshes, and
scores them against their exact surfaces. **Tier 2** resamples expert-labelled CT (Medical
Segmentation Decathlon: 41 spleen scans, and 41 pancreas scans held out with six hypotheses fixed
before any was processed) to four resolution levels *before* segmentation, segments them with
TotalSegmentator in fast (3 mm) and full (1.5 mm) mode, and reconstructs both the expert mask and
the engine's mask under 49 configurations: 49,200 meshes, plus coarsening-sensitivity runs, 57,944
in total.

### Tier 2: what resolution does to a correct segmentation and to an AI engine

Spleen, TotalSegmentator fast mode. Mean across scans; distances are ASSD in mm against the expert
reference surface; `slice5` covers the 14 scans it actually resampled.

| Source | Resolution | Dice | ASSD, canonical | ASSD, production | Closed meshes |
|---|---|---|---|---|---|
| Expert mask | native | – | 0.000 | 0.234 | 98% |
| | 1.5 mm | 0.985 | 0.204 | 0.374 | 95% |
| | 3 mm | 0.968 | 0.418 | 0.517 | 98% |
| | 5 mm slices | 0.971 | 0.445 | 0.425 | 93% |
| TotalSegmentator (fast) | native | 0.940 | 0.901 | 0.948 | 66% |
| | 1.5 mm | 0.940 | 0.905 | 0.958 | 90% |
| | 3 mm | 0.940 | 0.907 | 0.914 | 95% |
| | 5 mm slices | 0.926 | 1.079 | 1.048 | 50% |

<img src="docs/images/assd-by-resolution.png" alt="ASSD to the reference surface by resolution level for the expert mask and for TotalSegmentator, canonical and production settings" width="100%">

**Key findings**

- **Coarser scans move even a perfect segmentation, and Dice hides it.** The expert mask's surface
  moves 0.20, 0.42 and 0.45 mm at 1.5 mm, 3 mm and 5 mm slices while Dice stays at or above 0.968.
- **A simple sampling relationship.** That movement follows ASSD ≈ 0.177 × Δ (95% CI 0.171–0.184,
  R² 0.76), where Δ is the sampling added by coarsening. It predicts held-out scans almost as well
  (leave-one-scan-out R² 0.75, mean absolute error 0.037 mm), and agrees with the 0.14 × voxel floor
  measured on exact phantom surfaces.
- **For an AI engine, the patient dominates.** Patient-to-patient variation explains 89.5% of
  TotalSegmentator's error variance (95% CI 65.0–95.2%; 94.2% in a random-intercept model).
  Its error does not change from native to 3 mm grids (0.901 → 0.907 mm) but rises by 0.188 mm
  with 5 mm slices.
- **Stages interact, so errors cannot simply be added.** On phantoms, interactions carry about a
  third of the error variance, and smoothing helps compact shapes but quadruples the thin capsule's
  error at 2 mm (0.425 → 1.696 mm).
- **Decimation costs topology, not geometry.** On unsmoothed meshes, removing up to 50% of faces
  leaves the surface unchanged in 34–39 of 41 scans, yet at 75% only 57–83% of meshes stay closed.
- **A practical fix.** Meshing TotalSegmentator's output on its own 3 mm grid raises closed meshes
  from 66% to 95% and cuts the median mesh from 19,520 to 2,600 faces. At identical physical
  settings, the accuracy change is negligible (−0.017 mm); the gain is topology and size.

### Held-out organ and full-resolution mode

| | Spleen | Pancreas (held out) |
|---|---|---|
| Engine ASSD at native resolution, fast / full mode | 0.901 / 0.790 mm | 2.722 / 3.021 mm |
| Share of engine error variance from the scan | 89.5% | 99.9% |
| Sampling relationship (slope) | 0.177 (the fit) | 0.180; spleen fit predicts it within 0.030 mm |

Of the six hypotheses fixed from the spleen before any pancreas scan was processed, four held,
one held partly (meshing on the engine's grid again closed 25 points more meshes, but cost
0.085 mm) and one did not (a 3 mm grid raised the pancreas error by 0.120 mm, beyond the ±0.10 mm
margin). Full mode is better on native spleen scans but loses 0.42 mm on 3 mm input and does not
help the pancreas. Much of the pancreas error is tumour the engine leaves out.

### Tier 1: reconstruction error against exact surfaces

ASSD in mm (HD95 in brackets) of the canonical reconstruction, mean of five placements. It is
about 0.14 × the voxel size and sets the floor below which anatomy results cannot be interpreted.

| Phantom | 0.5 mm | 1 mm | 2 mm | 0.8 × 0.8 × 5 mm |
|---|---|---|---|---|
| Sphere | 0.070 (0.17) | 0.147 (0.34) | 0.271 (0.75) | 0.495 (1.62) |
| Capsule, r 2 mm | 0.069 (0.17) | 0.144 (0.35) | 0.331 (0.77) | 0.634 (1.95) |
| Torus | 0.068 (0.16) | 0.138 (0.33) | 0.278 (0.66) | 0.499 (1.61) |
| Rounded box | 0.072 (0.17) | 0.145 (0.33) | 0.297 (0.68) | 0.525 (1.72) |

Voxel spacing is the largest factor (38.8% of error variance, 95% CI 36.1–42.0%; 68.6% on a log
scale). The app's default settings shrink the 2 mm capsule by 1.13 mm at 2 mm voxels, more than
half its radius, because their blur is set in voxels.

### Compute cost

One 192-slice 1 mm brain MRI on an RTX 5080 (16 GB) and a 6-core CPU, PyTorch 2.12 with CUDA 13.0.

| Stage | CPU | GPU | Speed-up |
|---|---|---|---|
| MedSAM refinement | 432.8 s | 24.5 s | 17.7× |
| Whole MRI pipeline | 540 s | 132 s | 4.1× |
| TotalSegmentator MRI, fast (3 mm) | 24.2 s | 29.2–30.5 s warm | none |
| TotalSegmentator MRI, full (1.5 mm) | 60.2 s | 38.7 s warm | 1.6× |

On CT, TotalSegmentator fast mode took 17–30 s per scan on the GPU across the 96 Tier 2 runs.
Most of that was not inference: each job started a new process that reloaded PyTorch and the
model, and on Windows nnU-Net and TotalSegmentator spawn helper processes that do the same.
The app now keeps a **persistent GPU worker** (`gpu_worker.py`) with the models loaded, which
runs that work in-process. On a 64-slice chest CT:

| Stage | Per-job process | Persistent GPU worker |
|---|---|---|
| TotalSegmentator CT, fast (3 mm) | 28.7 s | 5.3 s (5.4×) |
| Whole job, 79 structures meshed one by one (19 Oct 2026) | 75 s | 52 s |

The masks match TotalSegmentator's own output to within its run-to-run variation (nnU-Net uses
cuDNN autotuning, so two processes can differ in a few hundred of 2.3 million voxels).

That left meshing as the slowest step: the structures were meshed one after another, each with
its accuracy estimate. They are now meshed in a pool of up to 12 processes
(`segmentation_pipeline.mesh_structures`); threads barely help because the work holds Python's
lock (29 s on 8 threads), and more than 12 processes gained nothing on a 24-thread CPU. The output
is byte-identical to meshing one by one. Same chest CT, warm GPU worker, mean of two runs:

| Stage | One by one | 12 processes |
|---|---|---|
| Meshing 79 structures, with the accuracy estimate | 57.3 s | 10.7 s (5.4×) |
| Whole job | 67.5 s | 21.0 s (3.2×) |

## Validation

The research measures the method; these tests check what the application itself delivers. Full
report: [`docs/validation/validation-report.pdf`](docs/validation/validation-report.pdf).

| Test | Question | What was done | Result |
|---|---|---|---|
| 1 · Accuracy estimate ([`card_validation.py`](research/card_validation.py)) | Is the accuracy the app shows honest? | The app's own meshing code on all 82 scans, both modes and 4 grids (590 meshes); each line of the estimate compared with the true error, leave one scan out. About 4 min | Resolution limit inside its interval for 98% of held-out pancreas grids; smoothing shift correct to 0.022 mm; watertight flag right for 590 of 590. The engine figure was overconfident on coarse grids (as low as 15% in its middle half); fixed, it holds 50% and 86% in its 9-in-10 range (targets 50% and 90%) |
| 2 · Repeatability ([`repeatability.py`](research/repeatability.py)) | Does the same scan always give the same model? | 10 scans, 184 runs: persistent GPU worker, a new GPU process each run, and the CPU. About 2 h | Identical masks in all 80 repeats on the worker; a new process or the CPU changed at most 96 organ voxels and moved the mesh by at most 0.025 mm |
| 3 · Printed phantom ([`physical_phantom.py`](research/physical_phantom.py)) | Is it accurate on a real object? | Seven printable shapes with exact surfaces (sphere, box, torus, 2/4/6 mm tubes, a bifurcation), a print-and-scan [protocol](docs/validation/phantom/README.md) and an analysis tested on simulated CT that reads a scanner's USB export in any folder layout | Ready; awaiting a CT scanner session |
| 4 · New hospitals ([`card_external.py`](research/card_external.py)) | Does it hold on data from other centres? | A pilot on 5 AMOS and 5 CT-ORG scans, then the card frozen as shipped on 54 unseen AMOS scans (710 spleen and pancreas meshes, both modes). About 6 min | Resolution limit within ±0.11 mm on 92% of 248 grids; watertight flag right for 710 of 710; true error never below the resolution limit. The engine range is too narrow on the new centre: 30% in its middle half and 64% in its 9-in-10 range (targets 50% and 90%). Pancreas figures run high because AMOS labels exclude the tumour that the study's labels include. Recalibration across centres is next |

**Fixed because of the tests:** the engine figure now uses the reference measured on the study
grid closest to the scan; the resolution range's lower bound moved from 0.14 to 0.13; the
repeat-check no longer treats two blank values as different; label values are rounded before use
(CT-ORG stores them as floats just below the integer); structures outside a scan's field of view
are recorded instead of stopping a run; and MSD Task08 hepatic vessels was dropped as test data,
because TotalSegmentator's own liver-vessel model is trained on it.

**How accurate is a model?** About 0.1 voxel against the scan itself (the meshing step), 0.76 to
0.90 mm against an expert's outline for the spleen and about 2 mm for the pancreas, and not yet
measured against the real organ (test 3).

## Paper

**Stage-Wise Attribution of Geometric Error in Automatic Anatomical Surface Reconstruction From
Computed Tomography.** Sameer Morya and Sarthak Wage. IEEE conference format, 6 pages.

- PDF (revised after review: held-out pancreas, both engine modes): [`docs/paper/medsys-paper.pdf`](docs/paper/medsys-paper.pdf);
  the first version is attached to release [`v1.0-paper`](https://github.com/Organic42/MEDSYS/releases/tag/v1.0-paper)
- Supplement S1–S14, including repeatability (S13) and the accuracy estimate (S14):
  [`docs/paper/supplement/medsys-supplement.pdf`](docs/paper/supplement/medsys-supplement.pdf)
- Point-by-point response to the review: [`docs/paper/response-to-review.pdf`](docs/paper/response-to-review.pdf)
- Source and reproduction steps: [`docs/paper/`](docs/paper/)
- Longer Tier 2 report: [`docs/tier2-report/`](docs/tier2-report/)

## Reproducing the results

Every table and figure is generated from the saved per-mesh results in
[`research/results/`](research/results/), so they can be rebuilt without re-running the experiments.

```bash
pip install -r requirements-full.txt

# Rebuild the paper's statistics, tables and figures from the saved results
python -m research.paper_stats --tier1 research/results/tier1_phantoms_20261002-222422_full \
       --tier2 research/results/tier2_spleen_two_modes_20261018-210930 \
       --pancreas research/results/tier2_pancreas_heldout_20261018-223006 --out docs/paper

# Or re-run the experiments (seed 2026)
python -m research.phantom_experiment --preset full      # 7,760 meshes, about 3 min on 6 cores
python -m research.tier2 --dataset msd_spleen --data data/msd/Task09_Spleen --preset full --engines ts_fast,ts_full --workers 5
python -m research.tier2 --dataset msd_pancreas --data data/msd/Task07_Pancreas --preset full --sample 41 --engines ts_fast,ts_full

# Validation of the application (needs the Tier 2 engine cache)
python -m research.card_validation --workers 8           # test 1, about 4 min
python -m research.repeatability                         # test 2, about 2 h on one GPU
python -m research.tier2 --dataset amos --data data/amos/amos22 --preset pilot --sample 5 --engines ts_fast,ts_full
python -m research.card_external                         # test 4, on the cached AMOS masks
python docs/validation/make_report.py --pdf              # validation report from the saved runs

# Tests
pytest                                                   # 162 tests
```

Full commands, software versions and a map from each paper item to its source:
[`docs/paper/README.md`](docs/paper/README.md). Experiment details:
[`research/README.md`](research/README.md).

## Running MEDSYS

```bash
pip install -r requirements-full.txt
python app.py                         # http://127.0.0.1:8000

docker compose up --build             # API + Redis + workers
python segmentation_pipeline.py --input <dicom_dir> --name <dataset> --engine medsys   # or totalseg, heuristic
```

<details>
<summary><strong>Deployment options</strong></summary>

<br>

- **Hugging Face Spaces:** `Dockerfile.web` with `requirements-web.txt` builds a CPU-only image
  without PyTorch or TotalSegmentator; the front matter at the top of this file configures the
  Space. The UI detects missing engines through `/api/capabilities`. The image runs in **public
  demo mode** (`publicdemo.py`): each visitor sees only their own scans plus a preloaded sample
  chest CT, uploaded DICOMs are deleted as soon as a job finishes and results after an hour,
  uploads are capped at 200 MB and three jobs at a time, and a banner asks for anonymised or
  public scans only. Publish with `hf auth login`, then
  `python deploy/hf_space.py <username>/<space-name>`.
- **Windows:** `python -m PyInstaller medsys.spec --noconfirm` produces `dist/MEDSYS/`, which runs
  without Python.
- **GPU:** install a CUDA build of PyTorch that supports your card. RTX 50-series cards need
  CUDA 12.8 or newer. Jobs fall back to the CPU when no GPU is found. With a GPU, `app.py` (or
  `worker.py` under Redis) starts the persistent GPU worker, which keeps TotalSegmentator and
  MedSAM loaded between jobs; `/api/capabilities` reports it as `gpu_worker: warm`. If it is
  not running or a request fails, the job runs the step in its own process as before. Set
  `VRSEG_GPU_WORKER_MODE=off` to disable it. `VRSEG_ACCURACY=off` skips the per-mesh accuracy
  estimate, which adds about 0.1 s per mesh.
- **Meshing processes:** TotalSegmentator structures are meshed in `min(12, CPU count)`
  processes. Set `VRSEG_MESH_WORKERS` to another number, or to `1` to mesh in the job's own
  process; if the pool cannot start, the job meshes one by one.

</details>

<details>
<summary><strong>Pipelines</strong></summary>

<br>

- **CT (classical):** Hounsfield units → windowing → body mask → lungs (border clearing) →
  skeleton (HU > 200) → soft tissue → meshes.
- **MRI brain (classical):** N4 bias correction → non-local-means denoising → BET skull strip →
  optional box-prompted MedSAM refinement → grey/white matter/CSF by Gaussian mixture → meshes.
- **PET:** activity normalisation → hotspot by tumour-to-background ratio → maximum-intensity
  projections and meshes.
- **TotalSegmentator:** DICOM → NIfTI → nnU-Net (CT or MR task, 3 mm fast mode in the app) →
  one mesh per structure.

Every route meshes through [`reconstruction.py`](reconstruction.py): Gaussian blur of the mask,
marching cubes, Taubin smoothing and decimation, with explicit, recordable parameters.

</details>

<details>
<summary><strong>Architecture</strong></summary>

<br>

```
Browser ──upload──▶ FastAPI (app.py) ──▶ job queue (in-process, or Redis + RQ)
                                              │
                                              ▼
                      segmentation_pipeline.py (subprocess per job)
                      ├─ modality detection and routing
                      ├─ classical engine / TotalSegmentator / MEDSYS (TotalSegmentator + own heart model)
                      └─ reconstruction.py ──▶ meshes + report.json
                                              │
              SQLite job store ◀──────────────┤
                                              ▼
                      Workbench (three.js) ◀── /api/datasets, /output/<dataset>/*.stl
```

Job state lives in SQLite, so it survives restarts and is shared by the API and workers. Each
segmentation runs as a subprocess, so a crashing job cannot take the service down.

</details>

## Repository structure

```
MEDSYS/
├── reconstruction.py          # Shared mesh reconstruction (production and research)
├── segmentation_pipeline.py   # Modality-aware segmentation pipelines
├── accuracy.py                # Per-mesh accuracy estimate
├── gpu_worker.py, medsam.py   # Persistent GPU worker; MedSAM loading and refinement
├── publicdemo.py              # Public demo mode: per-visitor data, retention, limits
├── validate.py                # Reference comparison: Dice, IoU, HD95, ASSD
├── cardiac.py, benchmark.py   # Cardiac measurements; segmentation benchmark (Dice, NSD, HD95)
├── review.py, vista_fix.py    # Review & correct; VISTA3D click-to-fix
├── research/                  # Experiments, validation tests, paper statistics, own-model training and benchmarks
│   └── results/               # Per-mesh results behind the paper and the validation (compressed)
├── docs/
│   ├── paper/                 # The paper, supplement and response to review
│   ├── validation/            # Validation report, figures, printed-phantom protocol
│   ├── tier2-report/          # Detailed Tier 2 report
│   └── images/                # README screenshots and figures
├── tests/                     # 162 tests: pipeline, accuracy estimate, GPU worker, public demo, phantoms, Tier 2
├── samples/                   # Public de-identified chest CT used by the demo
├── deploy/                    # Hugging Face Space publisher
├── app.py, tasks.py, worker.py, jobstore.py, config.py   # Web service and job handling
├── web/                       # Workbench
└── Dockerfile, Dockerfile.web, docker-compose.yml, requirements*.txt
```

## Roadmap

**Research**
- [x] Tier 1: phantom experiment with exact surfaces
- [x] Tier 2: 41 expert-labelled CT scans with acquisition resolution as a factor
- [x] Scan-clustered attribution and validation of the sampling relationship
- [x] Paper draft (IEEE conference format)
- [x] Held-out second organ: MSD Pancreas, 41 scans, hypotheses fixed beforehand
- [x] TotalSegmentator full-resolution (1.5 mm) model
- [x] External-data pilot: AMOS and CT-ORG (liver, lungs, bone, aorta, vena cava)
- [x] Full external run: the shipped card on 54 unseen AMOS scans (710 meshes)
- [ ] Recalibration of the engine figure across centres, tested on held-out external scans
- [ ] Agreement with experts: MEDSYS against inter-annotator variation
- [ ] Third dataset with real thin and thick reconstructions of the same scans
- [ ] Systematic, logged literature search to confirm novelty
- [ ] RQ2: ground-truth-free error prediction with calibrated intervals
- [ ] RQ3: accuracy-constrained pipeline selection

**Platform**
- [x] Shared, parameterised reconstruction module
- [x] GPU inference with measured CPU and GPU timings
- [x] Browser-side mesh checks
- [x] Accuracy estimate per mesh, from the study's results (`accuracy.py`)
- [x] Persistent GPU worker (`gpu_worker.py`)
- [x] Validation of the accuracy estimate and of repeatability ([`docs/validation/`](docs/validation/))
- [x] Public demo mode with a de-identified sample scan
- [ ] Physical phantom in a real CT scanner (kit, protocol and analysis ready; the analysis reads a scanner's USB export)
- [x] Parallel meshing across CPU cores (`mesh_structures`: 57 s to 11 s for 79 CT structures)
- [x] Every accuracy line labelled by its basis: measured, estimated or study benchmark
- [x] Review & correct with an AI fix (MONAI VISTA3D)
- [x] Own cardiac segmentation model, benchmarked against TotalSegmentator on 49 locked test scans
- [x] Own cardiac model inside the app as the MEDSYS engine (TotalSegmentator keeps the aorta)
- [ ] Brain and spine model: longer training
- [ ] Pilot with Somaiya Hospital, Mumbai: first demonstration to clinicians, December 2026
- [ ] Mesh TotalSegmentator output on its working grid (confirm on CT-ORG first)
- [ ] Blur specified in millimetres in production
- [ ] Verified de-identification and opaque dataset identifiers
- [ ] DICOM-SEG export and a provenance record on every output

**Vision.** A patient-specific digital twin built from each scan, which surgeons can explore and
rehearse on in virtual reality before an operation. The measured 3D models MEDSYS builds today are
its first layer.

## Status

A working research prototype. The platform runs end to end and its 162 tests pass. RQ1 has results
on phantoms and on two organs (spleen, and the pancreas held out; 41 scans each) with both
TotalSegmentator modes. Validation tests check what the app itself delivers: its accuracy
estimate against the true error of 590 of its meshes, the repeatability of the same scan across
184 runs, and the estimate frozen as shipped on 710 meshes from 54 unseen AMOS scans, after a
pilot on AMOS and CT-ORG ([report](docs/validation/validation-report.pdf)). A printed-phantom
test is ready and waits for scanner time. Our own cardiac model is trained, benchmarked
and runs in the app as the MEDSYS engine; the brain and spine model is still in training.

**Limitations.** Real-anatomy results cover two organs from one public dataset and one engine. On
external data the resolution limit and watertight flag hold, but the engine figure's range is too
narrow (30% in its middle half against 50%) and needs recalibration across centres.
Coarser acquisition was simulated by resampling, not by rescanning. The reference surfaces carry
the native scan's own sampling error, so differences below about 0.2–0.5 mm cannot be called
anatomical error. No claim here should be read as clinical accuracy.

## Requirements

- Python 3.10+
- `requirements-full.txt` for all engines; `requirements-web.txt` for the lightweight image
- Optional: an NVIDIA GPU with a matching CUDA build of PyTorch (MedSAM and TotalSegmentator)
- Optional: Docker

## Citation

```bibtex
@misc{morya2026medsys,
  author = {Morya, Sameer and Wage, Sarthak},
  title  = {Stage-Wise Attribution of Geometric Error in Automatic Anatomical Surface
            Reconstruction From Computed Tomography},
  year   = {2026},
  note   = {MEDSYS, release v1.0-paper},
  url    = {https://github.com/Organic42/MEDSYS}
}
```

MEDSYS builds on TotalSegmentator (Wasserthal et al., *Radiology: Artificial Intelligence*, 2023),
nnU-Net (Isensee et al., *Nature Methods*, 2021), MedSAM, BET, N4ITK and marching cubes, and the
Tier 2 data come from the Medical Segmentation Decathlon (Antonelli et al., *Nature
Communications*, 2022); the external pilot uses AMOS (Ji et al., NeurIPS 2022, CC BY 4.0) and
CT-ORG (Rister et al., *Scientific Data*, 2020, CC BY 3.0); please cite them where you use them.

## Authors

- **Sameer Morya**
- **Sarthak Wage** ([Organic42](https://github.com/Organic42))

Issues and pull requests are welcome. Please run `pytest` before submitting, and never commit
patient data, DICOM files, model checkpoints or pipeline output (`.gitignore` excludes them).

## Disclaimer

MEDSYS is provided for **research and education only**. It is not a medical device, has not been
evaluated by any regulatory body, and must not be used to diagnose, treat or otherwise make
clinical decisions. Outputs from any engine may contain errors. Always defer to qualified
clinicians and validated clinical software.

## License

MIT. See [LICENSE](LICENSE). Tier 2 results in `research/results/` are derived from CC-BY-SA 4.0
data and shared under that licence.
