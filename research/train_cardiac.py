"""Build and train the MEDSYS cardiac model (nnU-Net v2), end to end.

    python -P research/train_cardiac.py [--fold 0] [--wait-log DOWNLOAD_LOG] [--root data]
                                        [--gpu-gb 10]

Stages, each skipped when already done, so a stopped run simply restarts:
  1. wait for the dataset download to report "MD5 OK" (only with --wait-log)
  2. unzip data/totalseg_v1/Totalsegmentator_dataset.zip
  3. build the nnU-Net set (research/prepare_cardiac_dataset.py)
  4. plan and preprocess (3d_fullres) for GPU_GB of graphics memory, so the
     patch and batch fill the card (nnU-Net plans for 8 GB by default)
  5. train one fold with MedsysTrainer (research/medsys_train.py): at most 300
     epochs, early stopping, milestone snapshots; continues from its last
     checkpoint if there is one

Paths: <root>/totalseg_v1 and <root>/nnunet/{raw,preprocessed,results}.
Everything goes to <root>/nnunet/train_cardiac.log. On Windows the PC is kept
awake while this runs (SetThreadExecutionState; no power setting changes)
and released when it ends. torch.compile is off (nnUNet_compile=f): it needs
Triton, which Windows lacks.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_ID = 501
DATASET = 'Dataset501_MedsysCardiac'
TRAINER = 'MedsysTrainer'


def log(msg, fh):
    line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
    print(line, flush=True)
    fh.write(line + '\n')
    fh.flush()


def keep_awake(on):
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def tool(name):
    """An nnU-Net console script, found next to this Python's user scripts."""
    import sysconfig
    for scheme in ('nt_user', 'nt', 'posix_user', 'posix_prefix'):
        try:
            d = sysconfig.get_path('scripts', scheme)
        except KeyError:
            continue
        for ext in ('.exe', ''):
            p = os.path.join(d, name + ext)
            if os.path.exists(p):
                return p
    return name


def run(cmd, env, fh):
    log('$ ' + ' '.join(cmd), fh)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding='utf-8', errors='replace')
    for line in p.stdout:
        fh.write(line)
        fh.flush()
    if p.wait() != 0:
        raise RuntimeError(f'{cmd[0]} failed with exit code {p.returncode}')


def unzip(path, dest):
    """Extract member by member: resumes (skips files already complete) and
    skips members that fail their CRC check instead of stopping. The published
    TotalSegmentator v1 zip matches Zenodo's MD5 yet holds at least one member
    with a bad CRC (s0864/ct.nii.gz); its case is left out downstream."""
    bad = []
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            target = os.path.join(dest, *[p for p in info.filename.split('/') if p not in ('', '..')])
            if info.is_dir():
                os.makedirs(target, exist_ok=True)
                continue
            if os.path.exists(target) and os.path.getsize(target) == info.file_size:
                continue
            try:
                z.extract(info, dest)                 # zipfile drops absolute and '..' parts of names
            except zipfile.BadZipFile:
                bad.append(info.filename)
                if os.path.exists(target):
                    os.remove(target)
    return bad


def find_dataset_dir(root):
    for d, _dirs, files in os.walk(root):
        if 'meta.csv' in files:
            return d
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', default='0')
    ap.add_argument('--wait-log')
    ap.add_argument('--gpu-gb', type=int, default=10)
    ap.add_argument('--root', default=os.path.join(os.path.dirname(HERE), 'data'))
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    nn = os.path.join(a.root, 'nnunet')
    for sub in ('raw', 'preprocessed', 'results'):
        os.makedirs(os.path.join(nn, sub), exist_ok=True)
    env = dict(os.environ, nnUNet_raw=os.path.join(nn, 'raw'), nnUNet_preprocessed=os.path.join(nn, 'preprocessed'),
               nnUNet_results=os.path.join(nn, 'results'), nnUNet_compile='f', PYTHONUTF8='1',
               nnUNet_n_proc_DA=str(min(16, os.cpu_count() or 8)))
    plans = f'nnUNetPlans_{a.gpu_gb}G'
    with open(os.path.join(nn, 'train_cardiac.log'), 'a', encoding='utf-8') as fh:
        keep_awake(True)
        try:
            if a.wait_log:
                log('waiting for the dataset download to verify', fh)
                while True:
                    text = open(a.wait_log, encoding='utf-8', errors='replace').read() if os.path.exists(a.wait_log) else ''
                    if 'MD5 OK' in text:
                        break
                    if 'MISMATCH' in text or 'exited with code' in text:
                        raise RuntimeError('the dataset download did not verify')
                    time.sleep(60)
                log('download verified', fh)

            src = os.path.join(a.root, 'totalseg_v1')
            extracted = os.path.join(src, 'extracted')
            if not os.path.exists(os.path.join(extracted, '.done')):
                log('unzipping the dataset', fh)
                bad = unzip(os.path.join(src, 'Totalsegmentator_dataset.zip'), extracted)
                with open(os.path.join(extracted, 'bad_members.txt'), 'w', encoding='utf-8') as out:
                    out.write(''.join(f'{b}\n' for b in bad))
                log(f'unzipped; {len(bad)} corrupt file(s) in the published zip skipped: {bad}', fh)
                open(os.path.join(extracted, '.done'), 'w').close()
            ds_dir = find_dataset_dir(extracted)
            if not ds_dir:
                raise RuntimeError('no meta.csv in the unzipped dataset')
            log(f'dataset at {ds_dir}', fh)

            if not os.path.exists(os.path.join(nn, 'raw', DATASET, 'summary.json')):
                log('building the nnU-Net training set', fh)
                run([sys.executable, '-P', os.path.join(HERE, 'prepare_cardiac_dataset.py'), ds_dir,
                     os.path.join(nn, 'raw'), '--workers', str(a.workers)], env, fh)
            log(open(os.path.join(nn, 'raw', DATASET, 'summary.json')).read().strip(), fh)

            if not os.path.exists(os.path.join(nn, 'preprocessed', DATASET, f'{plans}.json')):
                log(f'planning and preprocessing for {a.gpu_gb} GB of graphics memory', fh)
                run([tool('nnUNetv2_plan_and_preprocess'), '-d', str(DATASET_ID), '-c', '3d_fullres',
                     '-np', str(a.workers), '--verify_dataset_integrity',
                     '-gpu_memory_target', str(a.gpu_gb), '-overwrite_plans_name', plans], env, fh)
            p = json.load(open(os.path.join(nn, 'preprocessed', DATASET, f'{plans}.json')))
            c = p['configurations']['3d_fullres']
            log(f"plan: patch {c['patch_size']}, batch {c['batch_size']}, spacing {c['spacing']}", fh)

            fold_dir = os.path.join(nn, 'results', DATASET, f'{TRAINER}__{plans}__3d_fullres', f'fold_{a.fold}')
            if os.path.exists(os.path.join(fold_dir, 'checkpoint_final.pth')):
                log(f'fold {a.fold} already trained', fh)
                return
            cmd = [sys.executable, '-u', '-P', os.path.join(HERE, 'medsys_train.py'), '--fold', str(a.fold), '--plans', plans]
            if os.path.exists(os.path.join(fold_dir, 'checkpoint_latest.pth')):
                cmd.append('--continue')
            log(f'training fold {a.fold}', fh)
            run(cmd, env, fh)
            log(f'fold {a.fold} done', fh)
        except Exception as e:  # noqa: BLE001  (logged, then the hold is released)
            log(f'stopped: {e}', fh)
            raise
        finally:
            keep_awake(False)


if __name__ == '__main__':
    main()
