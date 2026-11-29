"""Benchmark harness (benchmark.py): metrics, loading, scoring and the report."""
import numpy as np
import pytest

import benchmark


def _ball(shape, c, r):
    g = np.ogrid[tuple(slice(0, n) for n in shape)]
    return sum((x - ci) ** 2 for x, ci in zip(g, c)) <= r * r


def test_perfect_prediction_scores_perfectly():
    gt = _ball((40, 40, 40), (20, 20, 20), 8)
    out = benchmark.score(gt, gt, (1.0, 1.0, 1.0))
    assert out['dice'] == 1.0 and out['nsd_1mm'] == 1.0 and out['hd95_mm'] == 0
    assert out['volume_error_pct'] == 0


def test_shift_lowers_surface_agreement():
    gt = _ball((40, 40, 40), (20, 20, 20), 8)
    pred = _ball((40, 40, 40), (22, 20, 20), 8)         # 2 mm off
    out = benchmark.score(pred, gt, (1.0, 1.0, 1.0))
    assert 0.5 < out['dice'] < 1.0
    assert out['nsd_1mm'] < 1.0
    assert 1.5 <= out['hd95_mm'] <= 2.5
    tol = benchmark.nsd(pred, gt, (1.0, 1.0, 1.0), tol=3.0)
    assert tol == 1.0                                     # every point within 3 mm


def test_missing_prediction():
    gt = _ball((20, 20, 20), (10, 10, 10), 4)
    out = benchmark.score(np.zeros_like(gt), gt, (1.0, 1.0, 1.0))
    assert out['dice'] == 0 and out['nsd_1mm'] == 0 and out['volume_error_pct'] == -100.0


def test_bootstrap_ci_brackets_the_mean():
    m, lo, hi = benchmark.bootstrap_ci([0.8, 0.9, 0.85, 0.95, 0.7, 0.88])
    assert lo <= m <= hi and hi - lo < 0.2
    assert benchmark.bootstrap_ci([]) == (None, None, None)


def test_score_engine_and_report(tmp_path):
    nib = pytest.importorskip('nibabel')
    aff = np.eye(4)
    for root, shift in (('ref', 0), ('pred', 1)):
        for case in ('s0001', 's0002'):
            d = tmp_path / root / case / ('segmentations' if root == 'ref' else '')
            d.mkdir(parents=True, exist_ok=True)
            for i, name in enumerate(benchmark.HEART_PARTS):
                m = _ball((30, 30, 30), (6 + 4 * i + shift, 15, 15), 2)
                nib.save(nib.Nifti1Image(m.astype(np.uint8), aff), str(d / f'{name}.nii.gz'))
    res = benchmark.score_engine(str(tmp_path / 'pred'), str(tmp_path / 'ref'), ['s0001', 's0002'],
                                 ['heart', 'heart_ventricle_left', 'aorta'], 'test')
    names = {r['structure'] for r in res['rows']}
    assert names == {'heart', 'heart_ventricle_left'}       # aorta absent from both: skipped
    md = benchmark.report([res])
    assert '| heart |' in md and 'test' in md
