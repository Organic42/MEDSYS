"""research/prepare_cardiac_dataset.py on a tiny stand-in for the TotalSegmentator dataset."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      'research', 'prepare_cardiac_dataset.py')


def test_builds_an_nnunet_dataset_and_keeps_the_test_split_out(tmp_path):
    nib = pytest.importorskip('nibabel')
    src = tmp_path / 'ts'
    rows = ['image_id;age;gender;institute;study_type;split']
    for case, split, heart in (('s0001', 'train', True), ('s0002', 'val', True),
                               ('s0003', 'test', True), ('s0004', 'train', False)):
        d = src / case / 'segmentations'
        d.mkdir(parents=True)
        aff = np.diag([2.0, 2.0, 2.0, 1.0])                # 8 mm3 voxels
        nib.save(nib.Nifti1Image(np.zeros((40, 40, 40), np.int16), aff), str(src / case / 'ct.nii.gz'))
        lv = np.zeros((40, 40, 40), np.uint8)
        if heart:
            lv[5:25, 5:25, 5:25] = 1                       # 8000 voxels = 64 ml
        nib.save(nib.Nifti1Image(lv, aff), str(d / 'heart_ventricle_left.nii.gz'))
        ao = np.zeros((40, 40, 40), np.uint8)
        ao[30:35, 30:35, :] = 1
        nib.save(nib.Nifti1Image(ao, aff), str(d / 'aorta.nii.gz'))
        rows.append(f'{case};60;m;A;ct;{split}')
    (src / 'meta.csv').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    out = tmp_path / 'raw'
    subprocess.run([sys.executable, SCRIPT, str(src), str(out), '--workers', '1'], check=True)
    ds = out / 'Dataset501_MedsysCardiac'
    assert sorted(os.listdir(ds / 'labelsTr')) == ['s0001.nii.gz', 's0002.nii.gz']
    assert os.listdir(ds / 'imagesTs') == ['s0003_0000.nii.gz']
    assert (ds / 'cases_test.txt').read_text().split() == ['s0003']
    meta = json.loads((ds / 'dataset.json').read_text())
    assert meta['numTraining'] == 2 and meta['labels']['aorta'] == 6
    lab = np.asanyarray(nib.load(str(ds / 'labelsTr' / 's0001.nii.gz')).dataobj)
    assert set(np.unique(lab)) == {0, 3, 6}
    assert json.loads((ds / 'summary.json').read_text())['skipped_without_heart'] == 1
