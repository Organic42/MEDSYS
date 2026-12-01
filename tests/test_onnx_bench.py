"""The ONNX runtime wrappers of research/onnx_bench.py give the same output as PyTorch.

Uses a tiny Conv3d model exported by research/onnx_export.py --fixture (tests/fixtures/);
skipped where ONNX Runtime is not installed.
"""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip('torch')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'research'))
FIX = os.path.join(HERE, 'fixtures')

import onnx_bench  # noqa: E402


def tiny_torch():
    w = np.load(os.path.join(FIX, 'tiny_conv3d.npz'))
    net = torch.nn.Sequential(torch.nn.Conv3d(1, 3, 3, padding=1), torch.nn.LeakyReLU(0.01)).eval()
    with torch.no_grad():
        net[0].weight.copy_(torch.from_numpy(w['weight']))
        net[0].bias.copy_(torch.from_numpy(w['bias']))
    return net


def test_timed_wrapper_passes_through_and_counts():
    net = tiny_torch()
    wrapped = onnx_bench.TorchNet(net)
    x = torch.randn(1, 1, 8, 8, 8)
    with torch.no_grad():
        assert torch.equal(wrapped(x), net(x))
    assert wrapped.calls == 1 and wrapped.seconds >= 0
    assert wrapped.eval() is wrapped and wrapped.to('cpu') is wrapped


def test_onnx_matches_torch_on_cpu():
    ort = pytest.importorskip('onnxruntime')
    sess = ort.InferenceSession(os.path.join(FIX, 'tiny_conv3d.onnx'), providers=['CPUExecutionProvider'])
    x = torch.randn(1, 1, 8, 8, 8)
    with torch.no_grad():
        ref = tiny_torch()(x).numpy()
    out = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
    np.testing.assert_allclose(out, ref, atol=1e-5)


def test_ort_wrapper_on_gpu_matches_torch():
    ort = pytest.importorskip('onnxruntime')
    if not torch.cuda.is_available() or 'CUDAExecutionProvider' not in ort.get_available_providers():
        pytest.skip('no CUDA execution provider')
    wrapped = onnx_bench.OrtNet(os.path.join(FIX, 'tiny_conv3d.onnx'), out_channels=3)
    x = torch.randn(1, 1, 8, 8, 8, device='cuda')
    with torch.no_grad():
        ref = tiny_torch().cuda()(x)
    y = wrapped(x)
    assert y.shape == ref.shape and y.is_cuda
    assert torch.allclose(y, ref, atol=1e-4)
