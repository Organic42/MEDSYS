# Cardiac model: PyTorch vs ONNX Runtime vs TensorRT (2026-12-01)

49 locked test scans of Dataset501_MedsysCardiac; the heart located by TotalSegmentator (fast), the box predicted with nnU-Net's sliding window (step 0.5, Gaussian, no mirroring) and pasted back. Only the runtime of the network differs. RTX 5080, Windows 11. Times are means over the cases after one untimed warm-up case.

## Speed and memory

| Backend | Network per case (s) | Whole case (s) | Speed-up, network | Start-up (s) | Peak GPU memory (MB) |
|---|---|---|---|---|---|
| PyTorch (current) | 0.094 | 0.53 | 1.00x | 0.4 | 5428 |
| ONNX Runtime CUDA, FP32 | 0.163 | 0.57 | 0.57x | 0.7 | 8209 |
| ONNX Runtime CUDA, FP16 | 0.096 | 0.51 | 0.98x | 0.6 | 5009 |
| TensorRT, FP16 | 0.050 | 0.45 | 1.86x | 0.7 | 3533 |

## Accuracy (Dice, mean over cases)

| Structure | PyTorch (current) | ONNX Runtime CUDA, FP32 | ONNX Runtime CUDA, FP16 | TensorRT, FP16 |
|---|---|---|---|---|
| heart_myocardium | 0.9247 | 0.9247 | 0.9246 | 0.9247 |
| heart_atrium_left | 0.9307 | 0.9307 | 0.9304 | 0.9308 |
| heart_ventricle_left | 0.9555 | 0.9555 | 0.9555 | 0.9555 |
| heart_atrium_right | 0.9365 | 0.9365 | 0.9365 | 0.9364 |
| heart_ventricle_right | 0.9480 | 0.9479 | 0.9479 | 0.9480 |
| aorta | 0.8163 | 0.8163 | 0.8163 | 0.8163 |
| pulmonary_artery | 0.8525 | 0.8525 | 0.8525 | 0.8525 |
| heart | 0.9701 | 0.9701 | 0.9701 | 0.9701 |

Largest difference in mean Dice from PyTorch, over all structures: ONNX Runtime CUDA, FP32 0.0000, ONNX Runtime CUDA, FP16 0.0003, TensorRT, FP16 0.0001 (acceptance limit 0.005).

## Notes

- The PyTorch baseline is nnU-Net's own predictor, which already runs the network in mixed precision (autocast, FP16).
- The network is only 18% of the time per case (0.094 of 0.53 s); the rest is reading, resampling and normalising the crop, the sliding-window bookkeeping and writing the result.
- A TensorRT engine is built for one GPU model and one TensorRT version (about 20 s, once, here) and needs the TensorRT libraries (about 2 GB). TensorRT 11 builds strongly typed networks, so the FP16 ONNX export is used.
- ONNX Runtime's GPU build uses CUDA 12 and this PyTorch CUDA 13, so every backend runs in its own process.

## Recommendation

- **Accuracy is unchanged** by every runtime (largest change in mean Dice 0.0003).
- **TensorRT FP16 is the only faster runtime:** the network step is 1.9 times faster, but a whole case only goes from 0.53 s to 0.45 s (14% less), because the network is a small part of it. It also needs 35% less GPU memory (5428 MB to 3533 MB).
- **ONNX Runtime brings nothing here:** FP16 matches PyTorch and FP32 is slower.
- **Do not switch the application for speed now.** Revisit TensorRT for a deployment on mid-range GPUs (8 to 12 GB), where the lower memory use matters, or for a Python-free C++ runtime; for speed, the remaining time is in preprocessing and file handling, not in the network.
