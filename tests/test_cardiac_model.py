"""cardiac_model.py: the heart box, the turn to the training orientation and back, and the paste-back.

A stand-in predictor labels everything on the patient's right as heart muscle; after the
round trip through RAS the written mask must still lie on the right in world coordinates,
whatever the scan's own axis order. That is what keeps left and right chambers apart.
"""
import os

import numpy as np
import pytest

nib = pytest.importorskip('nibabel')

import cardiac_model  # noqa: E402


def scan(codes='LAS', shape=(60, 50, 40), zoom=2.0):
    flip = np.diag([-zoom if codes[0] == 'L' else zoom, -zoom if codes[1] == 'P' else zoom,
                    -zoom if codes[2] == 'I' else zoom, 1.0])
    data = np.random.default_rng(0).normal(0, 100, shape).astype(np.float32)
    return nib.Nifti1Image(data, flip)


def world_x(img, mask):
    idx = np.argwhere(mask)
    return (img.affine[:3, :3] @ idx.T + img.affine[:3, 3:4])[0]


@pytest.mark.parametrize('codes', ['LAS', 'RAS', 'LPS', 'RPI'])
def test_ras_round_trip(codes):
    img = scan(codes)
    ras = cardiac_model.to_ras(img)
    assert ''.join(nib.aff2axcodes(ras.affine)) == 'RAS'
    back = cardiac_model.from_ras(np.asanyarray(ras.dataobj), img.affine)
    assert np.array_equal(back, np.asanyarray(img.dataobj))


def test_heart_box_widens_toward_the_head():
    img = scan('LAS')
    heart = np.zeros(img.shape, bool)
    heart[20:40, 20:30, 10:20] = True
    box = cardiac_model.heart_box(heart, img.affine, [2.0] * 3, margin_mm=4.0, superior_mm=10.0)
    assert box[0] == slice(18, 42) and box[1] == slice(18, 32)
    assert box[2] == slice(8, 25)                   # 2 voxels below, 5 above (S is up in LAS)


class FakePredictor:
    """Labels the patient's right half of the crop 1 (heart muscle) and the left half 3."""
    def predict_from_files_sequential(self, inputs, out, **_kw):
        img = nib.load(inputs[0][0])
        assert ''.join(nib.aff2axcodes(img.affine)) == 'RAS'
        xs = world_x(img, np.ones(img.shape, bool)).reshape(img.shape)
        lab = np.where(xs > np.median(xs), 1, 3).astype(np.uint8)
        nib.save(nib.Nifti1Image(lab, img.affine), os.path.join(out, 'case.nii.gz'))


@pytest.mark.parametrize('codes', ['LAS', 'RPI'])
def test_predict_keeps_left_and_right(tmp_path, codes):
    img = scan(codes)
    nifti = tmp_path / 'ct.nii.gz'
    nib.save(img, nifti)
    seg = tmp_path / 'seg'
    seg.mkdir()
    heart = np.zeros(img.shape, np.uint8)
    heart[20:40, 15:35, 10:30] = 1                 # 8,000 voxels of 8 mm3 = 64 ml
    nib.save(nib.Nifti1Image(heart, img.affine), seg / 'heart.nii.gz')
    nib.save(nib.Nifti1Image(heart, img.affine), seg / 'aorta.nii.gz')
    names = cardiac_model.predict(str(nifti), str(seg), FakePredictor())
    assert set(names) == {'heart_myocardium', 'heart_ventricle_left'}
    myo = np.asanyarray(nib.load(seg / 'heart_myocardium.nii.gz').dataobj) > 0
    lv = np.asanyarray(nib.load(seg / 'heart_ventricle_left.nii.gz').dataobj) > 0
    assert myo.shape == img.shape and myo.any() and lv.any()
    assert world_x(img, myo).min() > world_x(img, lv).max()      # muscle stays on the right, LV on the left
    assert np.array_equal(np.asanyarray(nib.load(seg / 'aorta.nii.gz').dataobj), heart)   # engine's aorta kept


def test_no_heart_means_nothing_is_written(tmp_path):
    img = scan()
    nifti = tmp_path / 'ct.nii.gz'
    nib.save(img, nifti)
    seg = tmp_path / 'seg'
    seg.mkdir()
    small = np.zeros(img.shape, np.uint8)
    small[0:2, 0:2, 0:2] = 1                        # far below 50 ml
    nib.save(nib.Nifti1Image(small, img.affine), seg / 'heart.nii.gz')
    assert cardiac_model.predict(str(nifti), str(seg), FakePredictor()) == []
    assert sorted(os.listdir(seg)) == ['heart.nii.gz']
