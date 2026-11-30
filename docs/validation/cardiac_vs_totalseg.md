# Segmentation benchmark (2026-11-30)

Mean over test cases, with the 95% bootstrap confidence interval in brackets.

## dice

| Structure | MEDSYS Dataset501_MedsysCardiac fold 0 (checkpoint_best.pth), region given | MEDSYS Dataset501_MedsysCardiac fold 0 (checkpoint_best.pth), region found by TotalSegmentator | TotalSegmentator total, full 1.5 mm | TotalSegmentator total, fast 3 mm (app default) |
|---|---|---|---|---|
| heart_myocardium | 0.925 [0.910, 0.936] (n=49) | 0.925 [0.911, 0.935] (n=49) | — | — |
| heart_atrium_left | 0.938 [0.913, 0.957] (n=47) | 0.931 [0.900, 0.955] (n=47) | — | — |
| heart_ventricle_left | 0.956 [0.946, 0.963] (n=49) | 0.955 [0.946, 0.963] (n=49) | — | — |
| heart_atrium_right | 0.938 [0.921, 0.951] (n=49) | 0.936 [0.920, 0.950] (n=49) | — | — |
| heart_ventricle_right | 0.948 [0.935, 0.959] (n=49) | 0.948 [0.935, 0.958] (n=49) | — | — |
| aorta | 0.811 [0.765, 0.852] (n=49) | 0.816 [0.773, 0.856] (n=49) | 0.963 [0.957, 0.968] (n=49) | 0.918 [0.913, 0.922] (n=49) |
| pulmonary_artery | 0.854 [0.767, 0.927] (n=39) | 0.853 [0.766, 0.926] (n=39) | — | — |
| heart | 0.972 [0.966, 0.976] (n=49) | 0.970 [0.964, 0.975] (n=49) | 0.899 [0.891, 0.908] (n=49) | 0.892 [0.884, 0.901] (n=49) |

## nsd_1mm

| Structure | MEDSYS Dataset501_MedsysCardiac fold 0 (checkpoint_best.pth), region given | MEDSYS Dataset501_MedsysCardiac fold 0 (checkpoint_best.pth), region found by TotalSegmentator | TotalSegmentator total, full 1.5 mm | TotalSegmentator total, fast 3 mm (app default) |
|---|---|---|---|---|
| heart_myocardium | 0.574 [0.542, 0.603] (n=49) | 0.571 [0.539, 0.600] (n=49) | — | — |
| heart_atrium_left | 0.639 [0.606, 0.671] (n=47) | 0.630 [0.592, 0.667] (n=47) | — | — |
| heart_ventricle_left | 0.565 [0.531, 0.596] (n=49) | 0.559 [0.525, 0.590] (n=49) | — | — |
| heart_atrium_right | 0.523 [0.491, 0.557] (n=49) | 0.508 [0.476, 0.540] (n=49) | — | — |
| heart_ventricle_right | 0.555 [0.524, 0.583] (n=49) | 0.551 [0.521, 0.579] (n=49) | — | — |
| aorta | 0.635 [0.594, 0.674] (n=49) | 0.638 [0.598, 0.675] (n=49) | 0.745 [0.719, 0.772] (n=49) | 0.487 [0.470, 0.502] (n=49) |
| pulmonary_artery | 0.582 [0.524, 0.631] (n=39) | 0.574 [0.516, 0.625] (n=39) | — | — |
| heart | 0.614 [0.587, 0.640] (n=49) | 0.607 [0.580, 0.633] (n=49) | 0.323 [0.289, 0.361] (n=49) | 0.300 [0.268, 0.337] (n=49) |

## hd95_mm

| Structure | MEDSYS Dataset501_MedsysCardiac fold 0 (checkpoint_best.pth), region given | MEDSYS Dataset501_MedsysCardiac fold 0 (checkpoint_best.pth), region found by TotalSegmentator | TotalSegmentator total, full 1.5 mm | TotalSegmentator total, fast 3 mm (app default) |
|---|---|---|---|---|
| heart_myocardium | 2.033 [1.700, 2.554] (n=49) | 2.051 [1.727, 2.548] (n=49) | — | — |
| heart_atrium_left | 2.584 [1.766, 3.729] (n=47) | 3.027 [1.787, 4.906] (n=47) | — | — |
| heart_ventricle_left | 2.029 [1.738, 2.451] (n=49) | 1.973 [1.726, 2.310] (n=49) | — | — |
| heart_atrium_right | 2.556 [2.256, 2.894] (n=49) | 2.566 [2.275, 2.882] (n=49) | — | — |
| heart_ventricle_right | 3.094 [2.093, 4.795] (n=49) | 3.119 [2.103, 4.827] (n=49) | — | — |
| aorta | 84.476 [70.928, 97.512] (n=49) | 86.151 [72.191, 99.443] (n=49) | 2.678 [2.127, 3.338] (n=49) | 2.991 [2.500, 3.580] (n=49) |
| pulmonary_artery | 2.944 [1.815, 5.008] (n=39) | 2.988 [1.823, 4.886] (n=39) | — | — |
| heart | 2.189 [1.801, 2.680] (n=49) | 2.655 [1.831, 4.025] (n=49) | 23.473 [19.826, 27.086] (n=49) | 23.369 [19.663, 27.020] (n=49) |

## volume_error_pct

| Structure | MEDSYS Dataset501_MedsysCardiac fold 0 (checkpoint_best.pth), region given | MEDSYS Dataset501_MedsysCardiac fold 0 (checkpoint_best.pth), region found by TotalSegmentator | TotalSegmentator total, full 1.5 mm | TotalSegmentator total, fast 3 mm (app default) |
|---|---|---|---|---|
| heart_myocardium | 2.682 [1.641, 4.068] (n=49) | 2.814 [1.773, 4.114] (n=49) | — | — |
| heart_atrium_left | 3.919 [0.495, 8.201] (n=47) | 6.285 [0.961, 13.324] (n=47) | — | — |
| heart_ventricle_left | 2.139 [0.198, 4.590] (n=49) | 1.806 [-0.043, 4.153] (n=49) | — | — |
| heart_atrium_right | 1.724 [-1.766, 4.925] (n=49) | 1.943 [-1.519, 5.262] (n=49) | — | — |
| heart_ventricle_right | 1.135 [-0.743, 3.311] (n=49) | 1.304 [-0.494, 3.474] (n=49) | — | — |
| aorta | -25.908 [-31.709, -20.398] (n=49) | -24.216 [-30.130, -18.818] (n=49) | 5.490 [4.343, 6.763] (n=49) | 4.153 [2.777, 5.431] (n=49) |
| pulmonary_artery | 3.906 [-0.403, 9.889] (n=39) | 3.803 [-0.086, 9.215] (n=39) | — | — |
| heart | 1.584 [0.745, 2.659] (n=49) | 1.827 [0.810, 3.066] (n=49) | 2.490 [0.531, 4.818] (n=49) | 2.349 [0.688, 4.006] (n=49) |

## Seconds per scan (RTX 5080)

| Engine | Mean | Note |
|---|---|---|
| TotalSegmentator total, fast 3 mm (app default) | 24.2 | whole body, model loaded each scan |
| TotalSegmentator total, full 1.5 mm | 78.4 | whole body, model loaded each scan |
| MEDSYS cardiac (after locating) | 2.1 | whole run divided by scans, incl. loading, cropping, scoring |

## Notes

- 49 locked test scans (the TotalSegmentator v1 dataset's own test split) that contain the heart; the MEDSYS model never saw them in training.
- Reference outlines: TotalSegmentator v1 dataset (Wasserthal et al., 2023, CC BY 4.0). They were made with model help and then corrected by people, so they may lean toward TotalSegmentator.
- TotalSegmentator v2 was trained on a larger dataset that includes these v1 scans; whether it kept this test split out of training is not checked here.
- "Region given": the model is told the heart box from the reference. "Region found by TotalSegmentator": the box comes from TotalSegmentator's own heart outline, nothing given.
- Test-time mirroring is off for MEDSYS.
- TotalSegmentator's total task outlines the heart as one organ; its chambers need the heartchambers_highres task, which needs a TotalSegmentator licence (not installed on this PC, so not scored).
- Whole heart: the reference's heart is its chambers plus muscle (v1 definition), which is what the MEDSYS model learned. TotalSegmentator v2 outlines the heart as one organ with its own boundary, so part of its lower score (and its 23 mm HD95) is a definition difference, not only error.
- Aorta: the MEDSYS model sees only the box around the heart, while the reference aorta runs into the abdomen, hence its 84 mm HD95. In the app, TotalSegmentator should keep the aorta and MEDSYS take the chambers, muscle, pulmonary artery and whole heart.
- Locating with TotalSegmentator instead of the reference changes the MEDSYS scores by at most 0.007 Dice: the real-world chain holds up.
