"""Benchmark segmentation engines against expert reference outlines.

Every engine writes its predictions in one layout, one mask per structure:

    <pred_root>/<case>/<structure>.nii.gz

and the reference outlines sit in the same layout (TotalSegmentator's own
dataset already does: <case>/segmentations/<structure>.nii.gz). This module
scores any engine the same way, so engines are compared like for like:

    python benchmark.py score --pred preds/totalseg --ref data/... --cases test.txt
                              --structures heart aorta ... --engine TotalSegmentator
                              --out results/totalseg.json
    python benchmark.py report results/*.json --out results/report.md

Metrics per structure and case: Dice, normalised surface distance at 1 mm
(the share of both surfaces within 1 mm of the other), 95th-percentile and
mean surface distance (compute_metrics in validate.py), and volume error.
Summaries give the mean with a bootstrap 95% confidence interval over cases.

Derived structures: 'heart' can be scored as the union of the chambers and
the heart muscle (HEART_PARTS) when the reference has no single heart label.
"""
import argparse
import datetime
import json
import os

import numpy as np

HEART_PARTS = ('heart_myocardium', 'heart_atrium_left', 'heart_ventricle_left',
               'heart_atrium_right', 'heart_ventricle_right')
CARDIAC = HEART_PARTS + ('aorta', 'pulmonary_artery')
NSD_TOL_MM = 1.0


# ── metrics ──────────────────────────────────────────────────────────────

def _crop(pred, gt, margin=3):
    """Both masks cut to their joint bounding box plus a margin (speed only)."""
    both = pred | gt
    if not both.any():
        return pred, gt
    idx = np.argwhere(both)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, both.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    return pred[box], gt[box]


def nsd(pred, gt, spacing, tol=NSD_TOL_MM):
    """Normalised surface distance: the share of both surfaces lying within tol
    mm of the other surface (1 = every boundary point within tolerance)."""
    from scipy import ndimage
    from scipy.ndimage import distance_transform_edt
    if not pred.any() and not gt.any():
        return 1.0
    if not pred.any() or not gt.any():
        return 0.0
    ps = pred ^ ndimage.binary_erosion(pred)
    gs = gt ^ ndimage.binary_erosion(gt)
    d_pg = distance_transform_edt(~gs, sampling=spacing)[ps]
    d_gp = distance_transform_edt(~ps, sampling=spacing)[gs]
    return float(((d_pg <= tol).sum() + (d_gp <= tol).sum()) / (len(d_pg) + len(d_gp)))


def score(pred, gt, spacing):
    """All metrics for one structure in one case (boolean volumes, same grid)."""
    from validate import compute_metrics
    pred, gt = _crop(np.asarray(pred, bool), np.asarray(gt, bool))
    out = compute_metrics(pred, gt, spacing)
    out['nsd_1mm'] = round(nsd(pred, gt, spacing), 4)
    g = out['gt_cm3']
    out['volume_error_pct'] = round(100.0 * (out['pred_cm3'] - g) / g, 1) if g else None
    return out


# ── loading ──────────────────────────────────────────────────────────────

def _mask_path(root, case, name):
    for rel in (os.path.join(case, f'{name}.nii.gz'),
                os.path.join(case, 'segmentations', f'{name}.nii.gz')):
        p = os.path.join(root, rel)
        if os.path.exists(p):
            return p
    return None


def load_mask(root, case, name, shape=None):
    """A structure's mask, or the union of the heart's parts for 'heart' when
    there is no heart file. Missing = empty (an engine that finds nothing)."""
    import nibabel as nib
    p = _mask_path(root, case, name)
    if p:
        img = nib.load(p)
        return np.asanyarray(img.dataobj) > 0, tuple(float(z) for z in img.header.get_zooms()[:3])
    if name == 'heart':
        parts = [load_mask(root, case, n, shape) for n in HEART_PARTS if _mask_path(root, case, n)]
        if parts:
            m = np.zeros(parts[0][0].shape, bool)
            for pm, _ in parts:
                m |= pm
            return m, parts[0][1]
    return (np.zeros(shape, bool) if shape else None), None


# ── scoring an engine ────────────────────────────────────────────────────

def score_engine(pred_root, ref_root, cases, structures, engine=''):
    rows = []
    for case in cases:
        for name in structures:
            gt, spacing = load_mask(ref_root, case, name)
            if gt is None:
                continue                         # the reference lacks this structure here
            pred, _ = load_mask(pred_root, case, name, gt.shape)
            if pred.shape != gt.shape:
                raise ValueError(f'{case}/{name}: prediction grid {pred.shape} != reference {gt.shape}')
            if not gt.any() and not pred.any():
                continue                         # absent from the scan and rightly not found
            rows.append({'case': case, 'structure': name, **score(pred, gt, spacing)})
    return {'engine': engine, 'pred_root': pred_root, 'ref_root': ref_root,
            'n_cases': len(cases), 'structures': list(structures), 'rows': rows,
            'created': datetime.datetime.now().isoformat(timespec='seconds'),
            'nsd_tolerance_mm': NSD_TOL_MM}


def bootstrap_ci(values, n=2000, seed=0):
    """Mean and its 95% bootstrap confidence interval."""
    v = np.asarray([x for x in values if x is not None], float)
    if len(v) == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(result, metric):
    """Per structure: (n, mean, ci_low, ci_high) of one metric."""
    out = {}
    for name in result['structures']:
        vals = [r[metric] for r in result['rows'] if r['structure'] == name]
        m, lo, hi = bootstrap_ci(vals)
        out[name] = (len(vals), m, lo, hi)
    return out


def report(results, metrics=('dice', 'nsd_1mm', 'hd95_mm', 'volume_error_pct')):
    """A markdown table per metric: structures down, engines across."""
    names = []
    for r in results:
        names += [n for n in r['structures'] if n not in names]
    lines = [f"# Segmentation benchmark ({datetime.date.today().isoformat()})", '',
             'Mean over test cases, with the 95% bootstrap confidence interval in brackets.', '']
    for metric in metrics:
        lines += [f'## {metric}', '', '| Structure | ' + ' | '.join(r['engine'] for r in results) + ' |',
                  '|---|' + '---|' * len(results)]
        sums = [summarize(r, metric) for r in results]
        for name in names:
            cells = []
            for s in sums:
                n, m, lo, hi = s.get(name, (0, None, None, None))
                cells.append('—' if m is None else f'{m:.3f} [{lo:.3f}, {hi:.3f}] (n={n})')
            lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
        lines.append('')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('score')
    s.add_argument('--pred', required=True)
    s.add_argument('--ref', required=True)
    s.add_argument('--cases', required=True, help='a text file with one case id per line')
    s.add_argument('--structures', nargs='+', default=list(CARDIAC))
    s.add_argument('--engine', default='')
    s.add_argument('--out', required=True)
    r = sub.add_parser('report')
    r.add_argument('results', nargs='+')
    r.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd == 'score':
        with open(a.cases, encoding='utf-8') as fh:
            cases = [c.strip() for c in fh if c.strip()]
        res = score_engine(a.pred, a.ref, cases, a.structures, a.engine)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, 'w', encoding='utf-8') as fh:
            json.dump(res, fh, indent=1)
        print(f'{len(res["rows"])} structure scores written to {a.out}')
    else:
        results = []
        for p in a.results:
            with open(p, encoding='utf-8') as fh:
                results.append(json.load(fh))
        with open(a.out, 'w', encoding='utf-8') as fh:
            fh.write(report(results))
        print(f'report written to {a.out}')


if __name__ == '__main__':
    main()
