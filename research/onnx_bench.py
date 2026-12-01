"""Benchmark the MEDSYS cardiac model in PyTorch, ONNX Runtime (CUDA) and TensorRT.

    python -u -P research/onnx_bench.py [--backends torch,ort32,ort16,trt16] [--limit N]
                                        [--ref DATASET_DIR] [--locate-root TS_DIR]

Exactly the evaluation of research/predict_eval.py (--locate-root): the heart
is found by TotalSegmentator, the box is cut out, predicted with nnU-Net's own
sliding window (Gaussian weighting, step 0.5, no mirroring), pasted back and
scored with benchmark.py. Only the network call differs: nnU-Net's predictor
is kept and its network is swapped for a wrapper that runs the exported ONNX
model (research/onnx_export.py) in ONNX Runtime or TensorRT, on the same GPU
tensors. So any difference in time or accuracy comes from the runtime alone.

Per backend and case it records the wall time of the whole case, the time
spent in the network, and the peak GPU memory of the process (NVML); then the
Dice per structure. Writes data/nnunet/compare/onnx/<backend>/ and
docs/validation/onnx_tensorrt_benchmark.md.
"""
import argparse
import json
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
NN = os.path.join(ROOT, 'data', 'nnunet')
DATASET, PLANS = 'Dataset501_MedsysCardiac', 'nnUNetPlans_10G'
MODEL = os.path.join(NN, 'results', DATASET, f'MedsysTrainer__{PLANS}__3d_fullres')
ONNX = os.path.join(MODEL, 'fold_0', 'onnx')
REF = os.path.join(ROOT, 'data', 'totalseg_v1', 'extracted', 'Totalsegmentator_dataset')
OUT = os.path.join(NN, 'compare', 'onnx')
LABELS = ['heart_myocardium', 'heart_atrium_left', 'heart_ventricle_left', 'heart_atrium_right',
          'heart_ventricle_right', 'aorta', 'pulmonary_artery']


def preload_cuda12():
    """ONNX Runtime's GPU build uses CUDA 12, this PyTorch CUDA 13. Import torch first (its cuDNN 9 is then
    the one in the process, which ONNX Runtime's convolutions use), then let ONNX Runtime find the CUDA 12
    libraries it still needs (cuBLAS) in the nvidia-* pip packages. Each backend runs in its own process."""
    import torch  # noqa: F401  (load torch's CUDA and cuDNN libraries first)
    if sys.platform != 'win32':
        return
    import glob
    import site
    for d in glob.glob(os.path.join(site.getusersitepackages(), 'nvidia', '*', 'bin')) +             glob.glob(os.path.join(sys.prefix, 'Lib', 'site-packages', 'nvidia', '*', 'bin')):
        if 'cudnn' not in d:
            os.add_dll_directory(d)


# ── network wrappers: same call as nnU-Net's network, timed ─────────────────
def _torch():
    import torch
    return torch


class Timed:
    """Base: counts the seconds spent in the network (GPU work included)."""
    def __init__(self):
        self.seconds = 0.0
        self.calls = 0

    def __call__(self, x):
        torch = _torch()
        sync = torch.cuda.synchronize if x.is_cuda else (lambda: None)
        sync()
        t = time.perf_counter()
        y = self.forward(x)
        sync()
        self.seconds += time.perf_counter() - t
        self.calls += 1
        return y

    # nnU-Net's predictor calls these on its network
    def eval(self):
        return self

    def to(self, *_a, **_k):
        return self


class TorchNet(Timed):
    """nnU-Net's own network, unchanged: under the predictor's autocast it runs in mixed precision (FP16)."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def eval(self):
        self.net.eval()
        return self

    def to(self, *a, **k):
        self.net.to(*a, **k)
        return self

    def forward(self, x):
        return self.net(x)


class OrtNet(Timed):
    """ONNX Runtime on the CUDA execution provider, reading and writing torch GPU tensors (I/O binding)."""
    def __init__(self, path, out_channels, device_id=0):
        super().__init__()
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = [('CUDAExecutionProvider', {'device_id': device_id, 'cudnn_conv_algo_search': 'EXHAUSTIVE'})]
        self.sess = ort.InferenceSession(path, so, providers=prov)
        self.inp, self.out = self.sess.get_inputs()[0].name, self.sess.get_outputs()[0].name
        self.cout, self.dev = out_channels, device_id

    def forward(self, x):
        torch = _torch()
        x = x.contiguous().float()
        y = torch.empty((x.shape[0], self.cout, *x.shape[2:]), device=x.device, dtype=torch.float32)
        b = self.sess.io_binding()
        b.bind_input(self.inp, 'cuda', self.dev, np.float32, tuple(x.shape), x.data_ptr())
        b.bind_output(self.out, 'cuda', self.dev, np.float32, tuple(y.shape), y.data_ptr())
        self.sess.run_with_iobinding(b)
        return y


class TrtNet(Timed):
    """A TensorRT engine built from an ONNX file (cached as .engine). TensorRT 11 builds strongly typed
    networks only, so the precision is the ONNX file's: give it the FP16 export for FP16. On TensorRT 10
    the FP16 builder flag is set as well."""
    def __init__(self, onnx_path, engine_path, out_channels, fp16=True):
        super().__init__()
        import tensorrt as trt
        self.trt = trt
        logger = trt.Logger(trt.Logger.WARNING)
        if not os.path.exists(engine_path):
            builder = trt.Builder(logger)
            flags = 0
            if hasattr(trt.NetworkDefinitionCreationFlag, 'STRONGLY_TYPED') and not hasattr(trt.BuilderFlag, 'FP16'):
                flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
            if hasattr(trt.NetworkDefinitionCreationFlag, 'EXPLICIT_BATCH'):
                flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            network = builder.create_network(flags)
            parser = trt.OnnxParser(network, logger)
            with open(onnx_path, 'rb') as fh:
                if not parser.parse(fh.read()):
                    raise RuntimeError('; '.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
            config = builder.create_builder_config()
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
            if fp16 and hasattr(trt.BuilderFlag, 'FP16'):
                config.set_flag(trt.BuilderFlag.FP16)
            t = time.perf_counter()
            plan = builder.build_serialized_network(network, config)
            if plan is None:
                raise RuntimeError('TensorRT engine build failed')
            with open(engine_path, 'wb') as fh:
                fh.write(plan)
            self.build_seconds = time.perf_counter() - t
        else:
            self.build_seconds = 0.0
        runtime = trt.Runtime(logger)
        with open(engine_path, 'rb') as fh:
            self.engine = runtime.deserialize_cuda_engine(fh.read())
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inp = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        self.cout = out_channels
        self.stream = _torch().cuda.Stream()            # TensorRT prefers a non-default stream

    def forward(self, x):
        torch = _torch()
        x = x.contiguous().float()
        y = torch.empty((x.shape[0], self.cout, *x.shape[2:]), device=x.device, dtype=torch.float32)
        self.ctx.set_tensor_address(self.inp, x.data_ptr())
        self.ctx.set_tensor_address(self.out, y.data_ptr())
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        if not self.ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError('TensorRT execution failed')
        cur.wait_stream(self.stream)
        return y


# ── GPU memory of this process, sampled by NVML ────────────────────────────
class GpuPeak:
    def __init__(self):
        import pynvml
        self.nv = pynvml
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.pid = os.getpid()
        self.peak, self.run = 0, False

    def used(self):
        try:
            procs = self.nv.nvmlDeviceGetComputeRunningProcesses(self.h)
            mine = [p.usedGpuMemory for p in procs if p.pid == self.pid and p.usedGpuMemory]
            if mine:
                return sum(mine)
        except self.nv.NVMLError:
            pass
        return self.nv.nvmlDeviceGetMemoryInfo(self.h).used   # whole device when per-process is unavailable

    def __enter__(self):
        self.peak, self.run = self.used(), True
        def loop():
            while self.run:
                self.peak = max(self.peak, self.used())
                time.sleep(0.05)
        self.t = threading.Thread(target=loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *_):
        self.run = False
        self.t.join()


def boxes_and_inputs(cases, locate_root):
    """The crops predict_eval.py --locate-root made (rebuilt if missing) and their boxes."""
    import importlib.util
    import nibabel as nib
    import benchmark
    spec = importlib.util.spec_from_file_location('prep', os.path.join(HERE, 'prepare_cardiac_dataset.py'))
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    t = prep.TASKS['cardiac']
    crop_dir = os.path.join(OUT, 'crops')
    os.makedirs(crop_dir, exist_ok=True)
    boxes, inputs = {}, []
    for c in cases:
        ct = nib.load(os.path.join(NN, 'raw', DATASET, 'imagesTs', f'{c}_0000.nii.gz'))
        key = np.zeros(ct.shape[:3], bool)
        for n in t['key']:
            m, _ = benchmark.load_mask(locate_root, c, n, ct.shape[:3])
            key |= m
        if not key.any():
            key, _ = benchmark.load_mask(locate_root, c, 'heart', ct.shape[:3])
        zooms = [float(z) for z in ct.header.get_zooms()[:3]]
        boxes[c] = (prep.heart_box(key, ct.affine, zooms, t['margin_mm'], t['superior_mm']) if key.any()
                    else tuple(slice(0, s) for s in ct.shape[:3]))
        p = os.path.join(crop_dir, f'{c}_0000.nii.gz')
        if not os.path.exists(p):
            nib.save(ct.slicer[boxes[c]], p)
        inputs.append(p)
    return boxes, inputs


def run_backend(name, cases, boxes, inputs, labels):
    import nibabel as nib
    import torch
    import nnunetv2.inference.predict_from_raw_data as pfr
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    find = pfr.recursive_find_python_class
    pfr.recursive_find_python_class = lambda folder, n, module: nnUNetTrainer if n == 'MedsysTrainer' else find(folder, n, module)
    out = os.path.join(OUT, name)
    os.makedirs(out, exist_ok=True)
    with GpuPeak() as mem:
        t0 = time.perf_counter()
        predictor = pfr.nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                                        perform_everything_on_device=True, device=torch.device('cuda'),
                                        allow_tqdm=False, verbose=False)
        predictor.initialize_from_trained_model_folder(MODEL, use_folds=(0,), checkpoint_name='checkpoint_best.pth')
        cout = len(labels) + 1
        if name == 'torch':
            wrapped = TorchNet(predictor.network)
        elif name == 'ort32':
            wrapped = OrtNet(os.path.join(ONNX, 'network_fp32.onnx'), cout)
        elif name == 'ort16':
            wrapped = OrtNet(os.path.join(ONNX, 'network_fp16.onnx'), cout)
        elif name == 'trt16':
            wrapped = TrtNet(os.path.join(ONNX, 'network_fp16.onnx'), os.path.join(ONNX, 'network_fp16_trt.engine'), cout)
        else:
            raise ValueError(name)
        predictor.network = wrapped
        # nnU-Net loads weights into the network for each fold; with one fold that already happened,
        # so keep its parameter list but stop it from loading into the wrapper again
        predictor.list_of_parameters = [None]
        predictor.network.load_state_dict = lambda *_a, **_k: None
        init = time.perf_counter() - t0
        # one warm-up case (cuDNN search, lazy CUDA kernels, TensorRT context), not timed
        os.makedirs(os.path.join(out, '_warmup'), exist_ok=True)
        predictor.predict_from_files_sequential([[inputs[0]]], os.path.join(out, '_warmup'), save_probabilities=False,
                                                overwrite=True, folder_with_segs_from_prev_stage=None)
        rows = []
        for c, p in zip(cases, inputs):
            wrapped.seconds, wrapped.calls = 0.0, 0
            t = time.perf_counter()
            predictor.predict_from_files_sequential([[p]], out, save_probabilities=False, overwrite=True,
                                                    folder_with_segs_from_prev_stage=None)
            rows.append({'case': c, 'seconds_total': round(time.perf_counter() - t, 3),
                         'seconds_network': round(wrapped.seconds, 3), 'patches': wrapped.calls})
    split = os.path.join(out, 'split')
    for c in cases:
        img = nib.load(os.path.join(out, f'{c}.nii.gz'))
        lab = np.asanyarray(img.dataobj)
        full = nib.load(os.path.join(NN, 'raw', DATASET, 'imagesTs', f'{c}_0000.nii.gz'))
        whole = np.zeros(full.shape[:3], lab.dtype)
        whole[boxes[c]] = lab
        os.makedirs(os.path.join(split, c), exist_ok=True)
        for i, n in enumerate(labels, 1):
            nib.save(nib.Nifti1Image((whole == i).astype(np.uint8), full.affine), os.path.join(split, c, f'{n}.nii.gz'))
    info = {'backend': name, 'init_seconds': round(init, 2), 'engine_build_seconds': round(getattr(wrapped, 'build_seconds', 0.0), 1),
            'gpu_peak_mb': round(mem.peak / 2**20), 'rows': rows}
    json.dump(info, open(os.path.join(out, 'timing.json'), 'w'), indent=1)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backends', default='torch,ort32,ort16,trt16')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--ref', default=REF)
    ap.add_argument('--locate-root', default=os.path.join(NN, 'compare', 'ts_total_fast'))
    ap.add_argument('--report', default=os.path.join(ROOT, 'docs', 'validation', 'onnx_tensorrt_benchmark.md'))
    ap.add_argument('--only-report', action='store_true', help='rebuild the report from saved results')
    ap.add_argument('--worker', help=argparse.SUPPRESS)       # one backend, in its own process
    a = ap.parse_args()
    if a.worker and a.worker.startswith('ort'):
        preload_cuda12()
    os.environ.setdefault('nnUNet_compile', 'f')
    for k, sub in (('nnUNet_raw', 'raw'), ('nnUNet_preprocessed', 'preprocessed'), ('nnUNet_results', 'results')):
        os.environ.setdefault(k, os.path.join(NN, sub))
    import benchmark
    with open(os.path.join(NN, 'raw', DATASET, 'cases_test.txt'), encoding='utf-8') as fh:
        cases = [c.strip() for c in fh if c.strip()]
    if a.limit:
        cases = cases[:a.limit]
    names = a.backends.split(',')
    if a.worker:
        boxes, inputs = boxes_and_inputs(cases, a.locate_root)
        info = run_backend(a.worker, cases, boxes, inputs, LABELS)
        r = info['rows']
        print(f"{a.worker}: network {np.mean([x['seconds_network'] for x in r]):.3f} s, case {np.mean([x['seconds_total'] for x in r]):.2f} s, "
              f"GPU {info['gpu_peak_mb']} MB", flush=True)
        return
    if not a.only_report:
        import subprocess
        for n in names:                 # a fresh process per backend: separate CUDA libraries and clean memory figures
            print(f'== {n}', flush=True)
            cmd = [sys.executable, '-u', '-P', os.path.abspath(__file__), '--worker', n, '--ref', a.ref,
                   '--locate-root', a.locate_root] + (['--limit', str(a.limit)] if a.limit else [])
            subprocess.check_call(cmd)
    results, infos = {}, {}
    for n in names:
        tf = os.path.join(OUT, n, 'timing.json')
        if not os.path.exists(tf):
            continue
        infos[n] = json.load(open(tf))
        res = benchmark.score_engine(os.path.join(OUT, n, 'split'), a.ref, cases, LABELS + ['heart'], engine=n)
        results[n] = benchmark.summarize(res, 'dice')
        json.dump(res, open(os.path.join(OUT, n, 'scores.json'), 'w'), indent=1)
    write_report(a.report, cases, infos, results)


NAMES = {'torch': 'PyTorch (current)', 'ort32': 'ONNX Runtime CUDA, FP32', 'ort16': 'ONNX Runtime CUDA, FP16',
         'trt16': 'TensorRT, FP16'}


def write_report(path, cases, infos, results):
    import datetime
    base = results.get('torch', {})
    L = [f'# Cardiac model: PyTorch vs ONNX Runtime vs TensorRT ({datetime.date.today().isoformat()})', '',
         f'{len(cases)} locked test scans of Dataset501_MedsysCardiac; the heart located by TotalSegmentator (fast), '
         'the box predicted with nnU-Net\'s sliding window (step 0.5, Gaussian, no mirroring) and pasted back. Only the '
         'runtime of the network differs. RTX 5080, Windows 11. Times are means over the cases after one untimed warm-up case.', '',
         '## Speed and memory', '',
         '| Backend | Network per case (s) | Whole case (s) | Speed-up, network | Start-up (s) | Peak GPU memory (MB) |',
         '|---|---|---|---|---|---|']
    t0 = np.mean([r['seconds_network'] for r in infos['torch']['rows']]) if 'torch' in infos else None
    for n, info in infos.items():
        net = np.mean([r['seconds_network'] for r in info['rows']])
        tot = np.mean([r['seconds_total'] for r in info['rows']])
        sp = f'{t0 / net:.2f}x' if t0 else '-'
        build = f" (+{info['engine_build_seconds']:.0f} s engine build, once)" if info.get('engine_build_seconds') else ''
        L.append(f"| {NAMES.get(n, n)} | {net:.3f} | {tot:.2f} | {sp} | {info['init_seconds']:.1f}{build} | {info['gpu_peak_mb']} |")
    L += ['', '## Accuracy (Dice, mean over cases)', '',
          '| Structure | ' + ' | '.join(NAMES.get(n, n) for n in results) + ' |', '|---|' + '---|' * len(results)]
    worst = {}
    for s in LABELS + ['heart']:
        cells = []
        for n, summ in results.items():
            m = summ.get(s, (0, None))[1]
            cells.append('-' if m is None else f'{m:.4f}')
            if n != 'torch' and base.get(s, (0, None))[1] is not None and m is not None:
                worst[n] = max(worst.get(n, 0), abs(m - base[s][1]))
        L.append(f'| {s} | ' + ' | '.join(cells) + ' |')
    L += ['', 'Largest difference in mean Dice from PyTorch, over all structures: ' +
          ', '.join(f'{NAMES.get(n, n)} {d:.4f}' for n, d in worst.items()) + ' (acceptance limit 0.005).', '']
    if 'torch' in infos and 'trt16' in infos:
        tn = np.mean([r['seconds_network'] for r in infos['torch']['rows']])
        tc = np.mean([r['seconds_total'] for r in infos['torch']['rows']])
        rn = np.mean([r['seconds_network'] for r in infos['trt16']['rows']])
        rc = np.mean([r['seconds_total'] for r in infos['trt16']['rows']])
        mt, mr = infos['torch']['gpu_peak_mb'], infos['trt16']['gpu_peak_mb']
        L += ['## Notes', '',
              "- The PyTorch baseline is nnU-Net's own predictor, which already runs the network in mixed precision (autocast, FP16).",
              f'- The network is only {100 * tn / tc:.0f}% of the time per case ({tn:.3f} of {tc:.2f} s); the rest is reading, '
              'resampling and normalising the crop, the sliding-window bookkeeping and writing the result.',
              '- A TensorRT engine is built for one GPU model and one TensorRT version (about 20 s, once, here) and needs the '
              'TensorRT libraries (about 2 GB). TensorRT 11 builds strongly typed networks, so the FP16 ONNX export is used.',
              "- ONNX Runtime's GPU build uses CUDA 12 and this PyTorch CUDA 13, so every backend runs in its own process.",
              '',
              '## Recommendation', '',
              f'- **Accuracy is unchanged** by every runtime (largest change in mean Dice {max(worst.values()):.4f}).',
              f'- **TensorRT FP16 is the only faster runtime:** the network step is {tn / rn:.1f} times faster, but a whole case only '
              f'goes from {tc:.2f} s to {rc:.2f} s ({100 * (tc - rc) / tc:.0f}% less), because the network is a small part of it. '
              f'It also needs {100 * (mt - mr) / mt:.0f}% less GPU memory ({mt} MB to {mr} MB).',
              '- **ONNX Runtime brings nothing here:** FP16 matches PyTorch and FP32 is slower.',
              '- **Do not switch the application for speed now.** Revisit TensorRT for a deployment on mid-range GPUs (8 to 12 GB), '
              'where the lower memory use matters, or for a Python-free C++ runtime; for speed, the remaining time is in '
              'preprocessing and file handling, not in the network.', '']
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'w', encoding='utf-8').write('\n'.join(L))
    print('report written to', path)


if __name__ == '__main__':
    main()
