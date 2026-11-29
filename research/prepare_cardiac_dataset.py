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

Training scans are cropped to the heart: the box around its chambers and
muscle, widened by MARGIN_MM on every side and SUPERIOR_MM toward the head so
the aortic arch stays in. Most of a whole-body scan is far from the heart;
cropping cuts preprocessing and puts every training patch where the anatomy
is. Test scans stay whole, so the benchmark measures the real task (find the
heart in a full scan, then segment it).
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
MARGIN_MM = 40.0
SUPERIOR_MM = 80.0
NAME = 'Dataset501_MedsysCardiac'

_SPINE = [f'vertebrae_{p}{i}' for p, n in (('C', 7), ('T', 12), ('L', 5)) for i in range(1, n + 1)]
# Each task: its labels, the structures whose box sets the crop and whose volume
# decides inclusion, the minimum volume, the crop margins, the dataset name.
TASKS = {
    'cardiac': {'labels': LABELS, 'key': HEART, 'min_ml': MIN_HEART_ML, 'margin_mm': MARGIN_MM,
                'superior_mm': SUPERIOR_MM, 'name': NAME},
    'neuro': {'labels': {'background': 0, 'brain': 1, **{v: i + 2 for i, v in enumerate(_SPINE)},
                         'sacrum': len(_SPINE) + 2},
              'key': tuple(['brain'] + _SPINE + ['sacrum']), 'min_ml': 20.0, 'margin_mm': 20.0,
              'superior_mm': 20.0, 'name': 'Dataset502_MedsysNeuro'},
}


def read_meta(dataset_dir):
    with open(os.path.join(dataset_dir, 'meta.csv'), encoding='utf-8-sig') as fh:   # the file starts with a BOM
        rows = list(csv.DictReader(fh, delimiter=';'))
    return {r['image_id']: r for r in rows}


def heart_box(heart, affine, zooms, margin_mm=MARGIN_MM, superior_mm=SUPERIOR_MM):
    """Slices around a mask, margin_mm wide and superior_mm toward the head."""
    import nibabel as nib
    idx = np.argwhere(heart)
    lo, hi = idx.min(0).astype(float), idx.max(0).astype(float) + 1
    codes = nib.aff2axcodes(affine)
    for ax in range(3):
        before = after = margin_mm / zooms[ax]
        if codes[ax] == 'S':
            after = superior_mm / zooms[ax]
        elif codes[ax] == 'I':
            before = superior_mm / zooms[ax]
        lo[ax] -= before
        hi[ax] += after
    lo = np.maximum(np.floor(lo), 0).astype(int)
    hi = np.minimum(np.ceil(hi), heart.shape).astype(int)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def convert(args):
    """One case: its label counts, or None when left out (heart_ml -1 = the
    scan is missing or damaged; anything half-written for it is removed)."""
    case, _dataset_dir, out_dir, _split = args[:4]
    try:
        return _convert(args)
    except Exception:  # noqa: BLE001  (a damaged scan must not stop the whole build)
        for rel in (('imagesTr', f'{case}_0000.nii.gz'), ('labelsTr', f'{case}.nii.gz'),
                    ('imagesTs', f'{case}_0000.nii.gz')):
            p = os.path.join(out_dir, *rel)
            if os.path.exists(p):
                os.remove(p)
        return case, _split, None, -1.0


def _convert(args):
    """One case: its label map, or the reason it was left out."""
    import nibabel as nib
    case, dataset_dir, out_dir, split = args[:4]
    t = TASKS[args[4] if len(args) > 4 else 'cardiac']
    src = os.path.join(dataset_dir, case)
    ct = nib.load(os.path.join(src, 'ct.nii.gz'))
    labels = np.zeros(ct.shape[:3], np.uint8)
    heart = np.zeros(ct.shape[:3], bool)
    for name, lid in t['labels'].items():
        if lid == 0:
            continue
        p = os.path.join(src, 'segmentations', f'{name}.nii.gz')
        if not os.path.exists(p):
            continue
        m = np.asanyarray(nib.load(p).dataobj) > 0
        labels[m] = lid
        if name in t['key']:
            heart |= m
    zooms = [float(z) for z in ct.header.get_zooms()[:3]]
    heart_ml = int(heart.sum()) * float(np.prod(zooms)) / 1000.0
    if heart_ml < t['min_ml']:
        return case, split, None, heart_ml
    if split == 'test':                      # whole scan: the benchmark finds the heart itself
        nib.save(ct, os.path.join(out_dir, 'imagesTs', f'{case}_0000.nii.gz'))
    else:
        box = heart_box(heart, ct.affine, zooms, t['margin_mm'], t['superior_mm'])
        lab = nib.Nifti1Image(labels, ct.affine, ct.header)
        lab.set_data_dtype(np.uint8)
        nib.save(ct.slicer[box], os.path.join(out_dir, 'imagesTr', f'{case}_0000.nii.gz'))
        nib.save(lab.slicer[box], os.path.join(out_dir, 'labelsTr', f'{case}.nii.gz'))
    return case, split, {n: int((labels == i).sum()) for n, i in t['labels'].items() if i}, heart_ml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset_dir')
    ap.add_argument('nnunet_raw')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--task', choices=sorted(TASKS), default='cardiac')
    a = ap.parse_args()
    t = TASKS[a.task]
    meta = read_meta(a.dataset_dir)
    out = os.path.join(a.nnunet_raw, t['name'])
    for d in ('imagesTr', 'labelsTr', 'imagesTs'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    jobs = [(c, a.dataset_dir, out, r.get('split', 'train'), a.task) for c, r in sorted(meta.items())
            if os.path.isdir(os.path.join(a.dataset_dir, c))]
    kept = {'train': [], 'val': [], 'test': []}
    skipped = unreadable = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (case, split, counts, heart_ml) in enumerate(ex.map(convert, jobs, chunksize=4), 1):
            if counts is None and heart_ml < 0:
                unreadable += 1
            elif counts is None:
                skipped += 1
            else:
                kept.setdefault(split, []).append(case)
            if i % 50 == 0:
                print(f'{i}/{len(jobs)} cases read, {sum(map(len, kept.values()))} kept', flush=True)
    train = sorted(kept['train'] + kept['val'])
    with open(os.path.join(out, 'dataset.json'), 'w', encoding='utf-8') as fh:
        json.dump({'channel_names': {'0': 'CT'}, 'labels': t['labels'], 'numTraining': len(train),
                   'file_ending': '.nii.gz',
                   'licence': 'Derived from the TotalSegmentator dataset v1 (Wasserthal et al., 2023), CC BY 4.0'},
                  fh, indent=1)
    for name, cases in (('cases_train.txt', train), ('cases_test.txt', sorted(kept['test']))):
        with open(os.path.join(out, name), 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(cases) + '\n')
    summary = {'train_and_val': len(train), 'test_locked': len(kept['test']),
               'skipped_without_heart': skipped, 'skipped_unreadable': unreadable, 'min_heart_ml': t['min_ml'],
               'crop_margin_mm': t['margin_mm'], 'crop_superior_mm': t['superior_mm'], 'task': a.task}
    with open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, indent=1)
    print(summary)


if __name__ == '__main__':
    main()
