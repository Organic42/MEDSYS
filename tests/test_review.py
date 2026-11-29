"""Radiologist review (review.py): orientation, brush, edits, save and rebuild."""
import json
import os

import numpy as np
import pytest

import review


def _affine(codes, spacing=(1.0, 1.0, 1.0)):
    """An affine whose array axes run toward the given patient directions."""
    axis = {'L': 0, 'R': 0, 'P': 1, 'A': 1, 'S': 2, 'I': 2}
    sign = {'R': 1, 'A': 1, 'S': 1, 'L': -1, 'P': -1, 'I': -1}   # RAS+ world, as NIfTI
    a = np.zeros((4, 4))
    for i, c in enumerate(codes):
        a[axis[c], i] = sign[c] * spacing[i]
    a[3, 3] = 1
    return a


@pytest.mark.parametrize('codes', [('L', 'A', 'S'), ('R', 'A', 'S'), ('L', 'P', 'S'), ('P', 'S', 'L')])
def test_orientation_round_trip(codes):
    pytest.importorskip('nibabel')
    arr = np.random.default_rng(0).integers(0, 5, size=(4, 5, 6)).astype(np.uint8)
    canon, _ = review._to_canon(arr, _affine(codes))
    assert np.array_equal(review._from_canon(canon, _affine(codes)), arr)


def test_axial_slice_follows_the_radiological_convention():
    """A voxel at the patient's front left shows top right on an axial slice."""
    pytest.importorskip('nibabel')
    arr = np.zeros((10, 10, 3), np.uint8)
    arr[8, 8, 1] = 1                       # LAS: x toward left, y toward front
    canon, _ = review._to_canon(arr, _affine(('L', 'A', 'S')))
    sl = review.slice_view(canon, 'axial', 1)
    r, c = np.argwhere(sl)[0]
    assert r < 5 and c > 5                 # front = top, patient's left = right of screen
    cor = review.slice_view(canon, 'coronal', np.argwhere(canon)[0][1])
    r, c = np.argwhere(cor)[0]
    assert c > 5                           # patient's left on the screen's right
    assert r == canon.shape[2] - 1 - 1     # head at the top: slice 1 of 3 from the feet


def test_slice_view_writes_through():
    vol = np.zeros((4, 5, 6), np.uint8)
    for view, index in (('axial', 2), ('coronal', 1), ('sagittal', 3)):
        review.slice_view(vol, view, index)[...] = 7
    assert vol[:, :, 2].all() and vol[:, 1, :].all() and vol[3, :, :].all()


def test_brush_is_round_in_millimetres():
    m = review.brush_mask((41, 41), [(20, 20)], radius_mm=4.0, px_mm=(2.0, 1.0))
    rows, cols = np.nonzero(m)
    assert rows.max() - rows.min() == 4    # +-2 pixels of 2 mm
    assert cols.max() - cols.min() == 8    # +-4 pixels of 1 mm


def test_brush_follows_the_stroke_and_stays_inside():
    m = review.brush_mask((20, 30), [(0, 5), (29, 5)], radius_mm=1.0, px_mm=(1.0, 1.0))
    assert m[5].all() and not m[10].any()
    assert review.brush_mask((10, 10), [(-50, -50)], 2.0, (1.0, 1.0)).sum() == 0


def test_paint_respects_other_structures_unless_overwrite():
    sl = np.zeros((10, 10), np.uint8)
    sl[:, 5:] = 2
    mask = np.ones_like(sl, bool)
    review.paint(sl, 1, mask)
    assert (sl[:, :5] == 1).all() and (sl[:, 5:] == 2).all()
    review.paint(sl, 1, mask, overwrite=True)
    assert (sl == 1).all()


def test_erase_fill_and_island():
    sl = np.zeros((12, 12), np.uint8)
    sl[2:9, 2:9] = 1
    sl[4:7, 4:7] = 0                       # a hole
    sl[10, 10] = 1                         # an island
    sl[0, 0] = 2
    review.fill_holes(sl, 1)
    assert (sl[2:9, 2:9] == 1).all()
    review.remove_island(sl, 1, col=10, row=10)
    assert sl[10, 10] == 0 and sl[5, 5] == 1
    review.erase(sl, 1, np.ones_like(sl, bool))
    assert (sl == 0).sum() == sl.size - 1 and sl[0, 0] == 2


def _dataset(tmp_path):
    nib = pytest.importorskip('nibabel')
    aff = _affine(('L', 'A', 'S'), (1.0, 1.0, 2.0))
    seg = tmp_path / 'segmentations'
    seg.mkdir()
    shape = (30, 30, 16)
    x, y, z = np.meshgrid(np.arange(30), np.arange(30), np.arange(16), indexing='ij')
    ball = ((x - 10) ** 2 + (y - 15) ** 2 + ((z - 8) * 2) ** 2) <= 36
    box = (x >= 18) & (x < 26) & (y >= 10) & (y < 20) & (z >= 4) & (z < 12)
    for name, m in (('aorta', ball), ('liver', box)):
        nib.save(nib.Nifti1Image(m.astype(np.uint8), aff), str(seg / f'{name}.nii.gz'))
    ct = np.full(shape, -1000, np.int16)
    ct[ball] = 300
    nib.save(nib.Nifti1Image(ct, aff), str(tmp_path / 'ct.nii.gz'))
    return tmp_path


def test_session_edit_undo_save_and_reload(tmp_path):
    nib = pytest.importorskip('nibabel')
    ds = _dataset(tmp_path)
    s = review.ReviewSession(str(ds))
    meta = s.meta()
    assert [x['name'] for x in meta['structures']] == ['aorta', 'liver'] and meta['ct']
    geo = meta['views']['axial']
    assert (geo['rows'], geo['cols'], geo['count']) == (30, 30, 16)
    raw = s.slice_bytes('axial', 8)
    assert len(raw) == 30 * 30 * 2 + 30 * 30
    before = s.labels.copy()

    n = s.edit('paint', 'axial', 8, 1, points=[(2, 2)], radius_mm=1.0)
    assert n > 0 and s.meta()['dirty'] == ['aorta']
    assert s.undo() == ('axial', 8) and np.array_equal(s.labels, before)

    s.edit('paint', 'axial', 8, 1, points=[(2, 2)], radius_mm=1.0)
    out = s.save(remesh=False)
    assert out['saved'] == ['aorta']
    assert (ds / 'segmentations' / '_original' / 'aorta.nii.gz').exists()
    saved = np.asanyarray(nib.load(str(ds / 'segmentations' / 'aorta.nii.gz')).dataobj)
    orig = np.asanyarray(nib.load(str(ds / 'segmentations' / '_original' / 'aorta.nii.gz')).dataobj)
    assert saved.sum() > orig.sum() and (saved >= orig).all()
    log = [json.loads(line) for line in open(ds / 'review' / 'edits.jsonl', encoding='utf-8')]
    assert [e['op'] for e in log] == ['paint', 'undo', 'paint', 'save']

    again = review.ReviewSession(str(ds))             # reads the cache, which save refreshed
    assert np.array_equal(again.labels, s.labels)


def test_bad_requests_are_refused(tmp_path):
    s = review.ReviewSession(str(_dataset(tmp_path)))
    with pytest.raises(review.ReviewError):
        s.slice_bytes('oblique', 0)
    with pytest.raises(review.ReviewError):
        s.slice_bytes('axial', 99)
    with pytest.raises(review.ReviewError):
        s.edit('paint', 'axial', 3, 9, points=[(1, 1)])


def test_save_rebuilds_the_changed_mesh(tmp_path):
    pytest.importorskip('pyvista')
    ds = _dataset(tmp_path)
    with open(ds / 'report.json', 'w') as fh:
        json.dump({'structures': {}, 'finish': 'standard'}, fh)
    s = review.ReviewSession(str(ds))
    s.edit('paint', 'axial', 8, 2, points=[(20, 12), (24, 16)], radius_mm=2.0)
    out = s.save()
    assert out['meshed'] == ['liver']
    assert (ds / 'liver.stl').exists() and (ds / 'lite' / 'liver.stl').exists()
    report = json.load(open(ds / 'report.json'))
    assert report['structures']['liver']['volume_cm3'] > 0 and 'reviewed_at' in report


def test_to_voxel_inverts_slice_view(tmp_path):
    s = review.ReviewSession(str(_dataset(tmp_path)))
    vol = np.arange(np.prod(s.shape)).reshape(s.shape)
    for view, index in (('axial', 5), ('coronal', 12), ('sagittal', 20)):
        sl = review.slice_view(vol, view, index)
        r, c = 3, 7
        assert vol[s.to_voxel(view, index, c, r)] == sl[r, c]


def test_ai_fix_changes_only_within_reach_and_undoes(tmp_path, monkeypatch):
    import sys
    import types
    ds = _dataset(tmp_path)
    s = review.ReviewSession(str(ds))
    # a stand-in model: claims the whole box is aorta
    fake = types.SimpleNamespace(
        predict=lambda ct, sp, pts, flags, cls: (tuple(slice(0, n) for n in ct.shape), np.ones(ct.shape, bool)),
        class_id=lambda name: None, available=lambda: True)
    monkeypatch.setitem(sys.modules, 'vista_fix', fake)
    before = s.labels.copy()
    n = s.ai_fix('axial', 8, 1, [(16, 15, 1)], reach_mm=3.0)   # the ball's edge, next to the liver
    assert n > 0
    changed = np.argwhere(before != s.labels)
    x, y, z = s.to_voxel('axial', 8, 16, 15)
    dist = np.sqrt((((changed - [x, y, z]) * np.asarray(s.spacing)) ** 2).sum(1))
    assert dist.max() <= 3.0                                  # nothing beyond the reach
    assert (s.labels[before == 2] == 2).all()                  # the liver kept, no overwrite
    s.undo()
    assert np.array_equal(s.labels, before)
    with pytest.raises(review.ReviewError):
        s.ai_fix('axial', 8, 1, [(10, 15, 0)])                 # needs a click inside
