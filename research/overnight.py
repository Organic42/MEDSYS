"""The overnight run of 30 Nov 2026: finish the cardiac model, score it, then
build and train the brain and spine model, score it, and put the PC to sleep.

    python -u -P research/overnight.py

Each step logs to data/nnunet/overnight.log; a failed scoring step is logged
and the run goes on. The PC is kept awake while this runs, then sleeps.
"""
import datetime
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NN = os.path.join(ROOT, 'data', 'nnunet')
REF = os.path.join(ROOT, 'data', 'totalseg_v1', 'extracted', 'Totalsegmentator_dataset')
PLANS = 'nnUNetPlans_10G'
CARDIAC, NEURO = 'Dataset501_MedsysCardiac', 'Dataset502_MedsysNeuro'
TRAIN_UNTIL = datetime.datetime(2026, 11, 30, 5, 25)       # neuro training stops by then
LOG = open(os.path.join(NN, 'overnight.log'), 'a', encoding='utf-8')
ENV = dict(os.environ, nnUNet_raw=os.path.join(NN, 'raw'), nnUNet_preprocessed=os.path.join(NN, 'preprocessed'),
           nnUNet_results=os.path.join(NN, 'results'), nnUNet_compile='f', PYTHONUTF8='1',
           nnUNet_n_proc_DA=str(min(16, os.cpu_count() or 8)))


def log(msg):
    line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
    print(line, flush=True)
    LOG.write(line + '\n')
    LOG.flush()


def run(cmd, env=ENV, fatal=True):
    log('$ ' + ' '.join(cmd))
    with open(os.path.join(NN, 'train_cardiac.log'), 'a', encoding='utf-8') as out:   # the log the window follows
        code = subprocess.call(cmd, env=env, stdout=out, stderr=subprocess.STDOUT)
    log(f'exit code {code}')
    if code and fatal:
        raise RuntimeError(f'{cmd[1] if len(cmd) > 1 else cmd[0]} failed')
    return code


def awake(on):
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def tool(name):
    import sysconfig
    for scheme in ('nt_user', 'nt'):
        p = os.path.join(sysconfig.get_path('scripts', scheme), name + '.exe')
        if os.path.exists(p):
            return p
    return name


def fold_dir(dataset):
    return os.path.join(NN, 'results', dataset, f'MedsysTrainer__{PLANS}__3d_fullres', 'fold_0')


def main():
    awake(True)
    py = [sys.executable, '-u', '-P']
    try:
        log('waiting for the cardiac model to finish')
        start = os.path.getsize(os.path.join(NN, 'train_cardiac.log'))
        while True:                                           # its training, final validation and exit
            with open(os.path.join(NN, 'train_cardiac.log'), encoding='utf-8', errors='replace') as fh:
                fh.seek(max(0, start - 200))
                text = fh.read()
            if 'fold 0 done' in text or os.path.exists(os.path.join(fold_dir(CARDIAC), 'validation', 'summary.json')):
                break
            if 'stopped:' in text:
                raise RuntimeError('the cardiac run stopped')
            time.sleep(60)
        log('cardiac model trained; scoring it on the locked test set')
        run(py + [os.path.join(HERE, 'predict_eval.py'), '--dataset', CARDIAC, '--plans', PLANS, '--ref', REF],
            fatal=False)

        log('building the brain and spine training set')
        if not os.path.exists(os.path.join(NN, 'raw', NEURO, 'summary.json')):
            run(py + [os.path.join(HERE, 'prepare_cardiac_dataset.py'), REF, os.path.join(NN, 'raw'),
                      '--workers', '8', '--task', 'neuro'])
        if not os.path.exists(os.path.join(NN, 'preprocessed', NEURO, f'{PLANS}.json')):
            run([tool('nnUNetv2_plan_and_preprocess'), '-d', '502', '-c', '3d_fullres', '-np', '8',
                 '--verify_dataset_integrity', '-gpu_memory_target', '10', '-overwrite_plans_name', PLANS])
        env = dict(ENV, MEDSYS_EPOCHS='100', MEDSYS_MIN_EPOCHS='40', MEDSYS_PATIENCE='20',
                   MEDSYS_MILESTONES='25,50,75,100', MEDSYS_DEADLINE=str(TRAIN_UNTIL.timestamp()))
        log('training the brain and spine model until 05:25 at the latest')
        run(py + [os.path.join(HERE, 'medsys_train.py'), '--fold', '0', '--plans', PLANS, '--dataset', NEURO],
            env=env)
        log('scoring the brain and spine model')
        run(py + [os.path.join(HERE, 'predict_eval.py'), '--dataset', NEURO, '--plans', PLANS, '--ref', REF,
                  '--task', 'neuro'],
            fatal=False)
        log('overnight run complete')
    except Exception as e:  # noqa: BLE001
        log(f'stopped: {e}')
    finally:
        awake(False)
        log('putting the PC to sleep')
        if sys.platform == 'win32':
            subprocess.call(['powershell', '-NoProfile', '-Command',
                             "Add-Type -AssemblyName System.Windows.Forms; "
                             "[System.Windows.Forms.Application]::SetSuspendState('Suspend', $false, $false)"])


if __name__ == '__main__':
    main()
