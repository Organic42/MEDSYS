"""The MEDSYS cardiac model inside the application.

The team's own nnU-Net model (research/medsys_train.py, trained on the
TotalSegmentator dataset v1, CC BY 4.0) outlines the heart muscle, the four
chambers, the aorta and the pulmonary artery. It was trained on boxes around
the heart, so here, as in its benchmark (docs/validation/cardiac_vs_totalseg.md):

  1. TotalSegmentator's whole-heart mask from the main run locates the heart;
  2. the box around it, with the training margins, is cut from the scan and
     turned to the training orientation (RAS), which nnU-Net does not do itself;
  3. the model predicts the box, and the labels are turned back and pasted
     into the whole scan;
  4. the chambers, the muscle and the pulmonary artery are written next to
     TotalSegmentator's masks. The aorta stays TotalSegmentator's: the model
     sees only the box, while TotalSegmentator follows the whole vessel.

On 49 unseen scans: chambers 0.93-0.96 Dice, whole heart 0.970. Research
results, not for diagnosis.

The model folder (plans.json, dataset.json, fold_0/checkpoint_best.pth) is
models/medsys_cardiac, or VRSEG_CARDIAC_MODEL; VRSEG_OWN_CARDIAC=off turns the
step off. With no model folder the application falls back to TotalSegmentator's
licensed heart-chamber task, or to the single heart.
"""
import os
import shutil
import tempfile

import numpy as np

import config

MODEL_DIR = os.path.abspath(os.environ.get('VRSEG_CARDIAC_MODEL',
                                           os.path.join(config.RUNTIME_DIR, 'models', 'medsys_cardiac')))
CHECKPOINT = 'checkpoint_best.pth'
NAME = 'MEDSYS cardiac model'
LABELS = {1: 'heart_myocardium', 2: 'heart_atrium_left', 3: 'heart_ventricle_left', 4: 'heart_atrium_right',
          5: 'heart_ventricle_right', 6: 'aorta', 7: 'pulmonary_artery'}
KEEP_FROM_ENGINE = ('aorta',)          # structures the main engine keeps
MARGIN_MM, SUPERIOR_MM = 40.0, 80.0    # the training crop (research/prepare_cardiac_dataset.py)
MIN_HEART_ML = 50.0                    # a scan that only grazes the heart is left alone


def available():
    if os.environ.get('VRSEG_OWN_CARDIAC', 'on').lower() == 'off':
        return False
    return all(os.path.exists(os.path.join(MODEL_DIR, p))
               for p in ('plans.json', 'dataset.json', os.path.join('fold_0', CHECKPOINT)))


def heart_box(mask, affine, zooms, margin_mm=MARGIN_MM, superior_mm=SUPERIOR_MM):
    """Slices around a mask, margin_mm wide on every side and superior_mm toward the head."""
    import nibabel as nib
    idx = np.argwhere(mask)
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
    hi = np.minimum(np.ceil(hi), mask.shape).astype(int)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def to_ras(img):
    """The image turned to RAS (the training orientation)."""
    import nibabel as nib
    return nib.as_closest_canonical(img)


def from_ras(arr, ref_affine):
    """A RAS-ordered array turned back to the axis order of ref_affine."""
    import nibabel as nib
    from nibabel import orientations as o
    back = o.ornt_transform(o.axcodes2ornt(('R', 'A', 'S')), nib.io_orientation(ref_affine))
    return o.apply_orientation(arr, back)


def locate(seg_dir, ct):
    """The box around TotalSegmentator's heart in the scan's grid, or None when there is no heart."""
    import nibabel as nib
    p = os.path.join(seg_dir, 'heart.nii.gz')
    if not os.path.exists(p):
        return None
    heart = np.asanyarray(nib.load(p).dataobj) > 0
    if heart.shape != ct.shape[:3]:
        return None
    zooms = [float(z) for z in ct.header.get_zooms()[:3]]
    if heart.sum() * float(np.prod(zooms)) / 1000.0 < MIN_HEART_ML:
        return None
    return heart_box(heart, ct.affine, zooms)


def load_predictor(device=None):
    """nnU-Net's predictor with the MEDSYS cardiac model, settings as in its benchmark."""
    import torch
    import nnunetv2.inference.predict_from_raw_data as pfr
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    # MedsysTrainer changes only the training schedule; the network is nnU-Net's own
    find = pfr.recursive_find_python_class
    pfr.recursive_find_python_class = lambda folder, n, module: nnUNetTrainer if n == 'MedsysTrainer' else find(folder, n, module)
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pred = pfr.nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                               perform_everything_on_device=device.type == 'cuda', device=device,
                               verbose=False, allow_tqdm=False)
    pred.initialize_from_trained_model_folder(MODEL_DIR, use_folds=(0,), checkpoint_name=CHECKPOINT)
    return pred


def predict(nifti, seg_dir, predictor=None):
    """Write the model's heart structures into seg_dir. Returns their names ([] when no heart is found)."""
    import nibabel as nib
    ct = nib.load(nifti)
    box = locate(seg_dir, ct)
    if box is None:
        return []
    if predictor is None:
        predictor = load_predictor()
    crop = ct.slicer[box]
    tmp = tempfile.mkdtemp(prefix='medsys_cardiac_', dir=config.UPLOAD_ROOT if os.path.isdir(config.UPLOAD_ROOT) else None)
    try:
        src = os.path.join(tmp, 'case_0000.nii.gz')
        nib.save(to_ras(crop), src)
        out = os.path.join(tmp, 'pred')
        os.makedirs(out, exist_ok=True)
        predictor.predict_from_files_sequential([[src]], out, save_probabilities=False, overwrite=True,
                                                folder_with_segs_from_prev_stage=None)
        lab = from_ras(np.asanyarray(nib.load(os.path.join(out, 'case.nii.gz')).dataobj), crop.affine)
        if lab.shape != crop.shape[:3]:
            raise RuntimeError(f'prediction grid {lab.shape} does not match the crop {crop.shape[:3]}')
        whole = np.zeros(ct.shape[:3], np.uint8)
        whole[box] = lab
        written = []
        for value, name in LABELS.items():
            if name in KEEP_FROM_ENGINE:
                continue
            m = whole == value
            if not m.any():
                continue
            img = nib.Nifti1Image(m.astype(np.uint8), ct.affine)
            img.set_data_dtype(np.uint8)
            nib.save(img, os.path.join(seg_dir, f'{name}.nii.gz'))
            written.append(name)
        return written
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
