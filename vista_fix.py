"""Click-to-fix with VISTA3D: correct a structure from a few clicks.

VISTA3D is NVIDIA's 3-D CT segmentation model (He et al., CVPR 2025). Its
code is Apache 2.0; its weights are under the NVIDIA Open Model License,
which allows commercial use. NVIDIA describes the model as for research, not
clinical use. The weights live in models/vista3d (downloaded from
huggingface.co/nvidia/NV-Segment-CT, not part of the repository):

    python vista_fix.py download        # about 870 MB, once per machine

How a fix works. The clicks pick a region: a cube of 128 voxels at 1.5 mm
(192 mm) centred on them, cut from the CT, resampled to the model's 1.5 mm
grid, turned to the RAS layout it was trained on and scaled as in training.
The model returns the structure inside that cube, guided by the clicks
(positive: part of the structure; negative: not part of it) and, when the
structure is one it knows, by its name. review.py then changes the structure
only within a set reach of the clicks, so one fix never rewrites parts of the
outline the reader did not point at.
"""
import json
import os
import threading

import numpy as np

import config

MODEL_DIR = os.path.join(config.RUNTIME_DIR, 'models', 'vista3d')
WEIGHTS = os.path.join(MODEL_DIR, 'vista3d_pretrained_model', 'model.safetensors')
SPACING_MM = 1.5
ROI = 128
HU_LO, HU_HI = -963.8247715525971, 1053.678477684517      # the model's training intensity range

_net = None
_device = None
_lock = threading.Lock()


def available():
    if not os.path.exists(WEIGHTS):
        return False
    try:
        import monai.networks.nets  # noqa: F401
        import safetensors  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _model():
    """The network, loaded once and kept on the GPU (or the CPU without one)."""
    global _net, _device
    if _net is None:
        import torch
        from monai.networks.nets import vista3d132
        from safetensors.torch import load_file
        state = {k.removeprefix('network.'): v for k, v in load_file(WEIGHTS).items()}
        net = vista3d132(encoder_embed_dim=48, in_channels=1)
        net.load_state_dict(state)
        _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        _net = net.eval().to(_device)
    return _net, _device


def _words(name):
    return frozenset(name.replace('_', ' ').lower().split())


_CLASSES = None


def class_id(name):
    """The model's own index for a TotalSegmentator structure name, matched by
    its words in any order ('kidney_right' = 'right kidney'), or None."""
    global _CLASSES
    if _CLASSES is None:
        with open(os.path.join(MODEL_DIR, 'metadata.json'), encoding='utf-8') as fh:
            defs = json.load(fh)['network_data_format']['outputs']['pred']['channel_def']
        _CLASSES = {_words(v): int(k) for k, v in defs.items() if int(k) > 0}
    return _CLASSES.get(_words(name))


def predict(ct, spacing, points, labels, cls=None):
    """Segment one structure near the clicks.

    ct: the CT in the canonical LPS layout (review.py), int16 HU.
    spacing: its voxel size in mm (x, y, z).
    points: clicks as canonical voxel coordinates (x, y, z); labels: 1 for
    inside the structure, 0 for outside. cls: the model's class index or None.
    Returns (box, mask): the tuple of slices the model looked at, and a
    boolean mask of the structure on the CT's own grid inside that box.
    """
    import torch
    import torch.nn.functional as F
    net, dev = _model()
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    pos = pts[np.asarray(labels) == 1]
    centre = (pos if len(pos) else pts).mean(0)
    sp = np.asarray(spacing, dtype=float)
    half = np.ceil(ROI * SPACING_MM / 2 / sp).astype(int)
    lo = np.maximum(np.round(centre).astype(int) - half, 0)
    hi = np.minimum(np.round(centre).astype(int) + half, ct.shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    crop = np.asarray(ct[box], dtype=np.float32)
    size = [max(1, min(ROI, int(round((b - a) * s / SPACING_MM)))) for a, b, s in zip(lo, hi, sp)]
    with _lock, torch.no_grad():
        x = torch.from_numpy(crop)[None, None].to(dev)
        x = F.interpolate(x, size=size, mode='trilinear', align_corners=False)
        x = ((x - HU_LO) / (HU_HI - HU_LO)).clamp(0, 1)
        x = torch.flip(x, dims=[2, 3])                      # LPS -> RAS, the layout it was trained on
        x = F.pad(x, (0, ROI - size[2], 0, ROI - size[1], 0, ROI - size[0]))
        # clicks onto the resampled, flipped grid (voxel centres stay centres)
        q = (pts - lo + 0.5) * (np.array(size) / (hi - lo)) - 0.5
        q[:, 0] = size[0] - 1 - q[:, 0]
        q[:, 1] = size[1] - 1 - q[:, 1]
        coords = torch.tensor(q[None], dtype=torch.float32, device=dev)
        plabels = torch.tensor(np.asarray(labels)[None], dtype=torch.long, device=dev)
        cv = torch.tensor([[cls]], device=dev) if cls else None
        with torch.autocast(device_type=dev.type, enabled=dev.type == 'cuda'):
            logits = net(x, point_coords=coords, point_labels=plabels, class_vector=cv, prompt_class=cv)
        logits = logits.float()[:, :, :size[0], :size[1], :size[2]]
        logits = torch.flip(logits, dims=[2, 3])            # back to LPS
        logits = F.interpolate(logits, size=list(crop.shape), mode='trilinear', align_corners=False)
        mask = (logits[0, 0] > 0).cpu().numpy()
    return box, mask


def download():
    """Fetch the weights and the model's own notes and licences (not the two
    duplicate weight files in other formats)."""
    from huggingface_hub import snapshot_download
    snapshot_download('nvidia/NV-Segment-CT', local_dir=MODEL_DIR, allow_patterns=[
        '*.json', '*.txt', 'LICENSE', 'README.md',
        'vista3d_pretrained_model/config.json', 'vista3d_pretrained_model/model.safetensors'])


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['download']:
        download()
        print('VISTA3D ready' if available() else 'download incomplete')
    else:
        print(__doc__)
