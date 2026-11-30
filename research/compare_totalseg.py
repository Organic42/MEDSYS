"""Our cardiac model against TotalSegmentator on the same locked test scans.

    python -u -P research/compare_totalseg.py [--limit N] [--out docs/validation/...md]

Engines, all scored by benchmark.py against the TotalSegmentator v1 reference:
  1. TotalSegmentator 'total', fast (3 mm): what the app runs by default
  2. TotalSegmentator 'total', full (1.5 mm): the app's detailed setting
  2b. TotalSegmentator 'heartchambers_highres', its heart model (only with its
      licence installed; skipped otherwise)
  3. MEDSYS cardiac, region given (last night's score, read from benchmark.json)
  4. MEDSYS cardiac, region found by TotalSegmentator (1): the real-world chain

TotalSegmentator runs once per case and engine (skipped when already done), so
a stopped run restarts where it left off. Seconds per scan are recorded too.
Each engine is scored only on the structures it outputs.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
NN = os.path.join(ROOT, 'data', 'nnunet')
REF = os.path.join(ROOT, 'data', 'totalseg_v1', 'extracted', 'Totalsegmentator_dataset')
DATASET = 'Dataset501_MedsysCardiac'
PLANS = 'nnUNetPlans_10G'
OUT = os.path.join(NN, 'compare')
CARDIAC = ['heart_myocardium', 'heart_atrium_left', 'heart_ventricle_left', 'heart_atrium_right',
           'heart_ventricle_right', 'aorta', 'pulmonary_artery', 'heart']
ENGINES = {'ts_total_fast': dict(task='total', fast=True),
           'ts_total_full': dict(task='total', fast=False),
           'ts_heart_highres': dict(task='heartchambers_highres', fast=False)}
LABELS = {'ts_total_fast': 'TotalSegmentator total, fast 3 mm (app default)',
          'ts_total_full': 'TotalSegmentator total, full 1.5 mm',
          'ts_heart_highres': 'TotalSegmentator heartchambers_highres'}


def log(msg):
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}', flush=True)


def run_ts(cases, name, opts):
    from totalsegmentator.python_api import totalsegmentator
    times = {}
    tfile = os.path.join(OUT, name, 'seconds.json')
    if os.path.exists(tfile):
        times = json.load(open(tfile, encoding='utf-8'))
    for i, c in enumerate(cases, 1):
        dest = os.path.join(OUT, name, c)
        if os.path.exists(os.path.join(dest, '.done')):
            continue
        os.makedirs(dest, exist_ok=True)
        t0 = time.time()
        totalsegmentator(os.path.join(NN, 'raw', DATASET, 'imagesTs', f'{c}_0000.nii.gz'), dest,
                         ml=False, device='gpu', quiet=True, **opts)
        times[c] = round(time.time() - t0, 1)
        open(os.path.join(dest, '.done'), 'w').close()
        with open(tfile, 'w', encoding='utf-8') as fh:
            json.dump(times, fh, indent=1)
        log(f'{name}: {i}/{len(cases)} {c} {times[c]} s')
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'docs', 'validation', 'cardiac_vs_totalseg.md'))
    a = ap.parse_args()
    import benchmark
    if sys.platform == 'win32':                   # keep the PC awake while this runs (no settings changed)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    with open(os.path.join(NN, 'raw', DATASET, 'cases_test.txt'), encoding='utf-8') as fh:
        cases = [c.strip() for c in fh if c.strip()]
    if a.limit:
        cases = cases[:a.limit]

    results, seconds = [], {}
    for name, opts in ENGINES.items():
        log(f'running {name} on {len(cases)} test scans')
        try:
            times = run_ts(cases, name, opts)
        except SystemExit:                        # TotalSegmentator exits when its licence is missing
            log(f'{name} skipped: TotalSegmentator needs a licence for it')
            continue
        seconds[name] = [times[c] for c in cases if c in times]
        made = {f[:-7] for c in cases for f in os.listdir(os.path.join(OUT, name, c)) if f.endswith('.nii.gz')}
        structs = [s for s in CARDIAC if s in made or (s == 'heart' and 'heart_myocardium' in made)]
        res = benchmark.score_engine(os.path.join(OUT, name), REF, cases, structs, engine=LABELS[name])
        with open(os.path.join(OUT, f'{name}.json'), 'w', encoding='utf-8') as fh:
            json.dump(res, fh, indent=1)
        results.append(res)
        log(f'{name} scored on {structs}')

    model = os.path.join(NN, 'results', DATASET, f'MedsysTrainer__{PLANS}__3d_fullres')
    log('MEDSYS cardiac with the region found by TotalSegmentator (total, fast)')
    env = dict(os.environ, nnUNet_raw=os.path.join(NN, 'raw'), nnUNet_preprocessed=os.path.join(NN, 'preprocessed'),
               nnUNet_results=os.path.join(NN, 'results'), nnUNet_compile='f', PYTHONUTF8='1')
    cmd = [sys.executable, '-u', '-P', os.path.join(HERE, 'predict_eval.py'), '--dataset', DATASET, '--plans', PLANS,
           '--ref', REF, '--locate-root', os.path.join(OUT, 'ts_total_fast')]
    if a.limit:
        cmd += ['--limit', str(a.limit)]
    t0 = time.time()
    subprocess.check_call(cmd, env=env)
    seconds['medsys_located'] = [round((time.time() - t0) / len(cases), 1)]   # incl. model loading
    tag = (f'_check{a.limit}' if a.limit else '')
    ours = []
    for stem in ('benchmark' + tag, 'benchmark' + tag + '_located'):
        with open(os.path.join(model, stem + '.json'), encoding='utf-8') as fh:
            ours.append(json.load(fh))
    results = ours + results[::-1]

    rep = benchmark.report(results)
    lines = [rep, '## Seconds per scan (RTX 5080)', '',
             '| Engine | Mean | Note |', '|---|---|---|',
             *[f'| {LABELS[k]} | {sum(v) / max(1, len(v)):.1f} | whole body, model loaded each scan |'
               for k, v in seconds.items() if k in LABELS and v],
             f"| MEDSYS cardiac (after locating) | {seconds['medsys_located'][0]:.1f} | "
             'whole run divided by scans, incl. loading, cropping, scoring |', '',
             '## Notes', '',
             f'- {len(cases)} locked test scans (the TotalSegmentator v1 dataset\'s own test split) that contain '
             'the heart; the MEDSYS model never saw them in training.',
             '- Reference outlines: TotalSegmentator v1 dataset (Wasserthal et al., 2023, CC BY 4.0). They were '
             'made with model help and then corrected by people, so they may lean toward TotalSegmentator.',
             '- TotalSegmentator v2 was trained on a larger dataset that includes these v1 scans; whether it '
             'kept this test split out of training is not checked here.',
             '- "Region given": the model is told the heart box from the reference. "Region found by '
             'TotalSegmentator": the box comes from TotalSegmentator\'s own heart outline, nothing given.',
             '- Test-time mirroring is off for MEDSYS.',
             "- TotalSegmentator's total task outlines the heart as one organ; its chambers need the "
             'heartchambers_highres task, which needs a TotalSegmentator licence'
             + ('' if 'ts_heart_highres' in seconds else ' (not installed on this PC, so not scored)') + '.', '']
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))
    log(f'report written to {a.out}')


if __name__ == '__main__':
    main()
