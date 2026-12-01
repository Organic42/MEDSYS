"""Export a trained nnU-Net (MEDSYS) network to ONNX, in FP32 and FP16.

    <python with torch, onnx, dynamic_network_architectures> research/onnx_export.py MODEL_DIR [--fold 0]
        [--checkpoint checkpoint_best.pth] [--opset 17]

MODEL_DIR is an nnU-Net results folder (plans.json, dataset.json, fold_N/).
Writes MODEL_DIR/fold_N/onnx/network_fp32.onnx and network_fp16.onnx (FP16
weights and arithmetic, FP32 input and output) for one fixed patch, the
plans' patch size, with batch size 1, plus export.json with the shapes.

It needs only torch, onnx and dynamic_network_architectures, not nnU-Net
itself, so it can run in a separate environment: the `onnx` package has no
build for Python 3.14 on Windows, so the MEDSYS workstation exports with a
small Python 3.10 environment (CPU PyTorch is enough) and benchmarks in its
main one (research/onnx_bench.py).

    --fixture DIR  writes a tiny Conv3d model (tiny_conv3d.onnx and its
                   weights, tiny_conv3d.npz) for tests/test_onnx_bench.py
"""
import argparse
import json
import os
import pydoc


def build_network(model_dir, fold, checkpoint):
    import torch
    plans = json.load(open(os.path.join(model_dir, 'plans.json'), encoding='utf-8'))
    ds = json.load(open(os.path.join(model_dir, 'dataset.json'), encoding='utf-8'))
    cfg = plans['configurations']['3d_fullres']
    arch = cfg['architecture']
    kwargs = dict(arch['arch_kwargs'])
    for k in arch['_kw_requires_import']:
        if kwargs.get(k) is not None:
            kwargs[k] = pydoc.locate(kwargs[k])
    kwargs['deep_supervision'] = False
    cls = pydoc.locate(arch['network_class_name'])
    net = cls(input_channels=len(ds['channel_names']), num_classes=len(ds['labels']), **kwargs)
    ck = torch.load(os.path.join(model_dir, f'fold_{fold}', checkpoint), map_location='cpu', weights_only=False)
    sd = {k.replace('_orig_mod.', ''): v for k, v in ck['network_weights'].items()}
    net.load_state_dict(sd)
    return net.eval(), cfg['patch_size'], len(ds['channel_names']), len(ds['labels'])


def to_fp16(src, dst):
    """FP16 weights and compute with FP32 input and output (Cast nodes at both ends)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import numpy as np
    m = onnx.load(src)
    g = m.graph
    for init in g.initializer:
        if init.data_type == TensorProto.FLOAT:
            init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name))
    for vi in list(g.value_info):
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16
    for n in g.node:                                    # constants and casts produced inside the graph
        if n.op_type == 'Constant':
            for a in n.attribute:
                if a.t and a.t.data_type == TensorProto.FLOAT:
                    a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float16)))
        if n.op_type == 'Cast':
            for a in n.attribute:
                if a.name == 'to' and a.i == TensorProto.FLOAT:
                    a.i = TensorProto.FLOAT16
    inp, out = g.input[0].name, g.output[0].name
    for n in g.node:
        n.input[:] = [inp + '_fp16' if x == inp else x for x in n.input]
        n.output[:] = [out + '_fp16' if x == out else x for x in n.output]
    g.node.insert(0, helper.make_node('Cast', [inp], [inp + '_fp16'], to=TensorProto.FLOAT16, name='input_to_fp16'))
    g.node.append(helper.make_node('Cast', [out + '_fp16'], [out], to=TensorProto.FLOAT, name='output_to_fp32'))
    onnx.checker.check_model(m)
    onnx.save(m, dst)


def export(net, shape, path, opset):
    import torch
    x = torch.zeros(shape, dtype=torch.float32)
    torch.onnx.export(net, (x,), path, input_names=['input'], output_names=['logits'],
                      opset_version=opset, dynamo=False, do_constant_folding=True)


def fixture(out_dir):
    import numpy as np
    import torch
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv3d(1, 3, 3, padding=1), torch.nn.LeakyReLU(0.01)).eval()
    export(net, (1, 1, 8, 8, 8), os.path.join(out_dir, 'tiny_conv3d.onnx'), 17)
    np.savez(os.path.join(out_dir, 'tiny_conv3d.npz'), weight=net[0].weight.detach().numpy(),
             bias=net[0].bias.detach().numpy())
    print('fixture written to', out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model_dir', nargs='?')
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--checkpoint', default='checkpoint_best.pth')
    ap.add_argument('--opset', type=int, default=17)
    ap.add_argument('--fixture')
    a = ap.parse_args()
    if a.fixture:
        return fixture(a.fixture)
    import torch
    net, patch, cin, cout = build_network(a.model_dir, a.fold, a.checkpoint)
    out = os.path.join(a.model_dir, f'fold_{a.fold}', 'onnx')
    os.makedirs(out, exist_ok=True)
    shape = (1, cin, *patch)
    p32, p16 = os.path.join(out, 'network_fp32.onnx'), os.path.join(out, 'network_fp16.onnx')
    export(net, shape, p32, a.opset)
    to_fp16(p32, p16)
    with torch.no_grad():                               # reference output for a fixed random input
        torch.manual_seed(0)
        x = torch.randn(shape)
        y = net(x)
    import numpy as np
    np.savez_compressed(os.path.join(out, 'reference_io.npz'), x=x.numpy(), y=y.numpy())
    json.dump({'input_shape': list(shape), 'output_channels': cout, 'opset': a.opset, 'checkpoint': a.checkpoint,
               'torch': torch.__version__}, open(os.path.join(out, 'export.json'), 'w'), indent=1)
    print('exported', p32, os.path.getsize(p32) // 1024, 'KB;', p16, os.path.getsize(p16) // 1024, 'KB')


if __name__ == '__main__':
    main()
