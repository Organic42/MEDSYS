"""Turn the TotalSegmentator v1 dataset into an nnU-Net training set for the
MEDSYS cardiac model.

    python -P research/prepare_cardiac_dataset.py DATASET_DIR NNUNET_RAW [--workers 8]

DATASET_DIR holds meta.csv and one folder per case (s0000/ct.nii.gz and
s0000/segmentations/<structure>.nii.gz). Source: Wasserthal et al., 2023,
TotalSegmentator dataset v1, zenodo.org/records/6802614, CC BY 4.0.

Writes NNUNET_RAW/Dataset501_MedsysCardiac/ in nnU-Net v2 layout: imagesTr/
and labelsTr/ for the dataset's train and val cases, imagesTs/ for its test
cases (their reference masks stay in DATASET_DIR for benchmark.py), plus
dataset.json, cases_train.txt, cases_test.txt and a summary of what was kept.

Only scans that contain the heart are used (at least MIN_HEART_ML of
chambers and muscle together); a scan that only grazes the heart teaches
little and would be scored on almost nothing.
"""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

LABELS = {'background': 0, 'heart_myocardium': 1, 'heart_atrium_left': 2,
          'heart_ventricle_left': 3, 'heart_atrium_right': 4, 'heart_ventricle_right': 5,
          'aorta': 6, 'pulmonary_artery': 7}
HEART = ('heart_myocardium', 'heart_atrium_left', 'heart_ventricle_left',
         'heart_atrium_right', 'heart_ventricle_right')
MIN_HEART_ML = 50.0
NAME = 'Dataset501_MedsysCardiac'


def read_meta(dataset_dir):
    with open(os.path.join(dataset_dir, 'meta.csv'), encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh, delimiter=';'))
    return {r['image_id']: r for r in rows}


def convert(args):
    """One case: its label map, or the reason it was left out."""
    import nibabel as nib
    case, dataset_dir, out_dir, split = args
    src = os.path.join(dataset_dir, case)
    ct = nib.load(os.path.join(src, 'ct.nii.gz'))
    labels = np.zeros(ct.shape[:3], np.uint8)
    heart_vox = 0
    for name, lid in LABELS.items():
        if lid == 0:
            continue
        p = os.path.join(src, 'segmentations', f'{name}.nii.gz')
        if not os.path.exists(p):
            continue
        m = np.asanyarray(nib.load(p).dataobj) > 0
        labels[m] = lid
        if name in HEART:
            heart_vox += int(m.sum())
    vox_ml = float(np.prod(ct.header.get_zooms()[:3])) / 1000.0
    heart_ml = heart_vox * vox_ml
    if heart_ml < MIN_HEART_ML:
        return case, split, None, heart_ml
    img_dir = os.path.join(out_dir, 'imagesTs' if split == 'test' else 'imagesTr')
    nib.save(ct, os.path.join(img_dir, f'{case}_0000.nii.gz'))
    if split != 'test':
        lab = nib.Nifti1Image(labels, ct.affine, ct.header)
        lab.set_data_dtype(np.uint8)
        nib.save(lab, os.path.join(out_dir, 'labelsTr', f'{case}.nii.gz'))
    return case, split, {n: int((labels == i).sum()) for n, i in LABELS.items() if i}, heart_ml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset_dir')
    ap.add_argument('nnunet_raw')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    meta = read_meta(a.dataset_dir)
    out = os.path.join(a.nnunet_raw, NAME)
    for d in ('imagesTr', 'labelsTr', 'imagesTs'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    jobs = [(c, a.dataset_dir, out, r.get('split', 'train')) for c, r in sorted(meta.items())
            if os.path.isdir(os.path.join(a.dataset_dir, c))]
    kept = {'train': [], 'val': [], 'test': []}
    skipped = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (case, split, counts, heart_ml) in enumerate(ex.map(convert, jobs, chunksize=4), 1):
            if counts is None:
                skipped += 1
            else:
                kept.setdefault(split, []).append(case)
            if i % 50 == 0:
                print(f'{i}/{len(jobs)} cases read, {sum(map(len, kept.values()))} kept', flush=True)
    train = sorted(kept['train'] + kept['val'])
    with open(os.path.join(out, 'dataset.json'), 'w', encoding='utf-8') as fh:
        json.dump({'channel_names': {'0': 'CT'}, 'labels': LABELS, 'numTraining': len(train),
                   'file_ending': '.nii.gz',
                   'licence': 'Derived from the TotalSegmentator dataset v1 (Wasserthal et al., 2023), CC BY 4.0'},
                  fh, indent=1)
    for name, cases in (('cases_train.txt', train), ('cases_test.txt', sorted(kept['test']))):
        with open(os.path.join(out, name), 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(cases) + '\n')
    summary = {'train_and_val': len(train), 'test_locked': len(kept['test']),
               'skipped_without_heart': skipped, 'min_heart_ml': MIN_HEART_ML}
    with open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, indent=1)
    print(summary)


if __name__ == '__main__':
    main()
