"""Predict a locked test set with a MedsysTrainer model and score it (benchmark.py).

    python -P research/predict_eval.py --dataset Dataset501_MedsysCardiac --plans nnUNetPlans_10G
                                       --ref DATASET_DIR [--checkpoint checkpoint_best.pth]

The model was trained on crops around its target, so by default each test
scan is cut to that region first (--locate ref: the box around the reference
outline with the training margins; in the app, TotalSegmentator's outline
plays this part), predicted, and pasted back into the whole scan. --locate
none predicts the whole scan as is. --locate-root DIR takes the box from
another engine's outlines instead of the reference (DIR/<case>/<structure>.nii.gz,
e.g. TotalSegmentator's own heart): the real-world test, nothing given.

Writes, in the model folder: test_pred/ (one label map per case), test_split/
(one mask per structure, the layout benchmark.py reads), benchmark.json and
benchmark.md. Test-time mirroring is off to keep the run short; turning it on
usually adds a little accuracy at 8 times the inference time.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--plans', default='nnUNetPlans_10G')
    ap.add_argument('--ref', required=True, help='TotalSegmentator dataset folder with <case>/segmentations')
    ap.add_argument('--checkpoint', default='checkpoint_best.pth')
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0, help='score only the first N test cases (a quick check)')
    ap.add_argument('--locate', choices=('ref', 'none'), default='ref')
    ap.add_argument('--task', choices=('cardiac', 'neuro'), default='cardiac')
    ap.add_argument('--locate-root', help="find the region from this engine's outlines, not the reference")
    a = ap.parse_args()

    import nibabel as nib
    import torch
    import nnunetv2.inference.predict_from_raw_data as pfr
    from nnunetv2.paths import nnUNet_raw, nnUNet_results
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    import benchmark

    # MedsysTrainer only changes the training schedule; the network is nnU-Net's own.
    find = pfr.recursive_find_python_class
    pfr.recursive_find_python_class = lambda folder, name, module: (
        nnUNetTrainer if name == 'MedsysTrainer' else find(folder, name, module))

    model_dir = os.path.join(nnUNet_results, a.dataset, f'MedsysTrainer__{a.plans}__3d_fullres')
    raw = os.path.join(nnUNet_raw, a.dataset)
    with open(os.path.join(raw, 'cases_test.txt'), encoding='utf-8') as fh:
        cases = [c.strip() for c in fh if c.strip()]
    if a.limit:
        cases = cases[:a.limit]
    with open(os.path.join(raw, 'dataset.json'), encoding='utf-8') as fh:
        labels = {k: v for k, v in json.load(fh)['labels'].items() if v}

    pred_dir = os.path.join(model_dir, 'test_pred')
    predictor = pfr.nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                                    perform_everything_on_device=True, device=torch.device('cuda'),
                                    allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(model_dir, use_folds=(a.fold,), checkpoint_name=a.checkpoint)
    tag = ((f'_check{a.limit}' if a.limit else '') + ('_whole' if a.locate == 'none' else '')
           + ('_located' if a.locate == 'ref' and a.locate_root else ''))
    pred_dir = pred_dir + tag
    inputs, boxes = [], {}
    if a.locate == 'ref':
        import importlib.util
        spec = importlib.util.spec_from_file_location('prep', os.path.join(os.path.dirname(__file__), 'prepare_cardiac_dataset.py'))
        prep = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prep)
        t = prep.TASKS[a.task]
        crop_dir = os.path.join(model_dir, 'test_crops' + tag)
        os.makedirs(crop_dir, exist_ok=True)
        for c in cases:
            ct = nib.load(os.path.join(raw, 'imagesTs', f'{c}_0000.nii.gz'))
            key = np.zeros(ct.shape[:3], bool)
            src = a.locate_root or a.ref
            for n in t['key']:
                m, _ = benchmark.load_mask(src, c, n, ct.shape[:3])
                key |= m
            if not key.any() and a.task == 'cardiac':     # an engine with one 'heart' outline
                key, _ = benchmark.load_mask(src, c, 'heart', ct.shape[:3])
            zooms = [float(z) for z in ct.header.get_zooms()[:3]]
            if key.any():
                boxes[c] = prep.heart_box(key, ct.affine, zooms, t['margin_mm'], t['superior_mm'])
            else:                                          # nothing found: predict the whole scan
                boxes[c] = tuple(slice(0, s) for s in ct.shape[:3])
            p = os.path.join(crop_dir, f'{c}_0000.nii.gz')
            if not os.path.exists(p):
                nib.save(ct.slicer[boxes[c]], p)
            inputs.append([p])
    else:
        inputs = [[os.path.join(raw, 'imagesTs', f'{c}_0000.nii.gz')] for c in cases]
    predictor.predict_from_files(inputs, [os.path.join(pred_dir, c) for c in cases], save_probabilities=False,
                                 overwrite=False, num_processes_preprocessing=3,
                                 num_processes_segmentation_export=3)

    split = os.path.join(model_dir, 'test_split' + tag)
    for case in cases:
        img = nib.load(os.path.join(pred_dir, f'{case}.nii.gz'))
        lab = np.asanyarray(img.dataobj)
        if case in boxes:                                # paste the crop back into the whole scan
            full = nib.load(os.path.join(raw, 'imagesTs', f'{case}_0000.nii.gz'))
            whole = np.zeros(full.shape[:3], lab.dtype)
            whole[boxes[case]] = lab
            lab, img = whole, full
        os.makedirs(os.path.join(split, case), exist_ok=True)
        for name, lid in labels.items():
            out = nib.Nifti1Image((lab == lid).astype(np.uint8), img.affine)
            nib.save(out, os.path.join(split, case, f'{name}.nii.gz'))

    structures = list(labels) + (['heart'] if 'heart_myocardium' in labels else [])
    res = benchmark.score_engine(split, a.ref, cases, structures,
                                 engine=f'MEDSYS {a.dataset} fold {a.fold} ({a.checkpoint})'
                                        + (', whole scan' if a.locate == 'none' else
                                           ', region found by TotalSegmentator' if a.locate_root else
                                           ', region given'))
    stem = 'benchmark' + tag
    with open(os.path.join(model_dir, f'{stem}.json'), 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1)
    with open(os.path.join(model_dir, f'{stem}.md'), 'w', encoding='utf-8') as fh:
        fh.write(benchmark.report([res]))
    dice = [r['dice'] for r in res['rows']]
    print(f'{len(cases)} test cases, {len(res["rows"])} scores, mean Dice {np.mean(dice):.3f}', flush=True)


if __name__ == '__main__':
    main()
