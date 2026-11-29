"""Radiologist review: see a scan slice by slice and correct its structures.

A ReviewSession holds one dataset's CT (ct.nii.gz) and one label volume made
from its TotalSegmentator masks (segmentations/<name>.nii.gz), in memory.

Orientation. Both are turned (transposes and flips only, never resampled) to
one fixed array layout, LPS: index x runs toward the patient's left, y toward
the back, z toward the head. Slices then go out in the radiological
convention a reader expects:

    axial     seen from the feet: patient's right on the left, front at the top
    coronal   seen from the front: patient's right on the left, head at the top
    sagittal  seen from the patient's left: front on the left, head at the top

Saving turns the labels back to each mask file's own layout and header, so the
files keep lining up with the CT and the meshes.

Edits are 2-D, on the slice shown: a brush measured in millimetres (paint or
erase), fill holes, remove an island. Each edit can be undone. save() writes
every changed structure back (keeping the original under
segmentations/_original/ the first time), logs it to review/edits.jsonl and
rebuilds only the changed 3D models.
"""
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CANON = ('L', 'P', 'S')
VIEWS = ('axial', 'coronal', 'sagittal')
UNDO_LIMIT = 100
MAX_SESSIONS = 2          # a CT session holds about 350 MB for a 512 x 512 x 431 scan
CARDIAC_NAMES = ('heart', 'aorta', 'atrial_appendage_left')


class ReviewError(ValueError):
    """A request the session cannot carry out (bad view, index or structure)."""


# ── orientation ──────────────────────────────────────────────────────────

def _to_canon(arr, affine):
    import nibabel.orientations as nio
    t = nio.ornt_transform(nio.io_orientation(affine), nio.axcodes2ornt(CANON))
    return nio.apply_orientation(arr, t), t


def _from_canon(arr, affine):
    import nibabel.orientations as nio
    t = nio.ornt_transform(nio.axcodes2ornt(CANON), nio.io_orientation(affine))
    return nio.apply_orientation(arr, t)


def _canon_spacing(zooms, transform):
    """Voxel size in mm along the canonical x, y, z axes."""
    out = [0.0, 0.0, 0.0]
    for i, (axis, _flip) in enumerate(transform):
        out[int(axis)] = float(zooms[i])
    return tuple(out)


def slice_view(vol, view, index):
    """The display slice of a canonical (LPS) volume, as a writable view:
    rows top to bottom, columns left to right, radiological convention."""
    if view == 'axial':
        return vol[:, :, index].T           # rows: front -> back, cols: right -> left
    if view == 'coronal':
        return vol[:, index, ::-1].T        # rows: head -> feet, cols: right -> left
    if view == 'sagittal':
        return vol[index, :, ::-1].T        # rows: head -> feet, cols: front -> back
    raise ReviewError(f'unknown view {view!r}')


def view_geometry(shape, spacing):
    """Per view: slice count, slice size (rows, cols) and pixel size (row mm, col mm)."""
    (nx, ny, nz), (sx, sy, sz) = shape, spacing
    return {
        'axial': {'count': nz, 'rows': ny, 'cols': nx, 'px_mm': [sy, sx], 'step_mm': sz},
        'coronal': {'count': ny, 'rows': nz, 'cols': nx, 'px_mm': [sz, sx], 'step_mm': sy},
        'sagittal': {'count': nx, 'rows': nz, 'cols': ny, 'px_mm': [sz, sy], 'step_mm': sx},
    }


# ── 2-D editing primitives (pure functions, tested on their own) ─────────

def brush_mask(shape, points, radius_mm, px_mm):
    """Pixels within radius_mm of the polyline through points.

    points are (col, row) in slice pixels, pixel centres on whole numbers;
    px_mm is (row mm, col mm), so the brush stays round in millimetres on a
    slice whose pixels are not square."""
    rows, cols = shape
    rmm, cmm = float(px_mm[0]), float(px_mm[1])
    radius = max(float(radius_mm), 0.5 * max(rmm, cmm))     # never thinner than one pixel
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    out = np.zeros(shape, dtype=bool)
    if len(pts) == 0:
        return out
    rc, rr = radius / cmm, radius / rmm
    c0 = max(int(np.floor(pts[:, 0].min() - rc)), 0)
    c1 = min(int(np.ceil(pts[:, 0].max() + rc)) + 1, cols)
    r0 = max(int(np.floor(pts[:, 1].min() - rr)), 0)
    r1 = min(int(np.ceil(pts[:, 1].max() + rr)) + 1, rows)
    if c0 >= c1 or r0 >= r1:
        return out
    yy, xx = np.mgrid[r0:r1, c0:c1]
    X, Y = xx * cmm, yy * rmm
    P = pts * np.array([cmm, rmm])
    d2 = (X - P[0, 0]) ** 2 + (Y - P[0, 1]) ** 2
    for (ax, ay), (bx, by) in zip(P[:-1], P[1:]):
        vx, vy = bx - ax, by - ay
        n2 = vx * vx + vy * vy
        if n2 == 0:
            continue
        t = np.clip(((X - ax) * vx + (Y - ay) * vy) / n2, 0.0, 1.0)
        d2 = np.minimum(d2, (X - ax - t * vx) ** 2 + (Y - ay - t * vy) ** 2)
    out[r0:r1, c0:c1] = d2 <= radius * radius
    return out


def paint(sl, label, mask, overwrite=False):
    """Set label where mask is. Without overwrite only empty pixels change."""
    m = mask if overwrite else mask & ((sl == 0) | (sl == label))
    sl[m] = label


def erase(sl, label, mask):
    sl[mask & (sl == label)] = 0


def fill_holes(sl, label):
    """Fill the holes of one structure on this slice, where nothing else is."""
    from scipy import ndimage
    filled = ndimage.binary_fill_holes(sl == label)
    sl[filled & (sl == 0)] = label


def remove_island(sl, label, col, row):
    """Remove the connected piece of the structure under (col, row)."""
    from scipy import ndimage
    r, c = int(round(row)), int(round(col))
    if not (0 <= r < sl.shape[0] and 0 <= c < sl.shape[1]) or sl[r, c] != label:
        return
    comps, _ = ndimage.label(sl == label, structure=np.ones((3, 3), bool))
    sl[comps == comps[r, c]] = 0


# ── the session ──────────────────────────────────────────────────────────

class ReviewSession:
    def __init__(self, ds_dir):
        import nibabel as nib
        self.ds_dir = ds_dir
        self.seg_dir = os.path.join(ds_dir, 'segmentations')
        self.work_dir = os.path.join(ds_dir, 'review')
        if not os.path.isdir(self.seg_dir):
            raise ReviewError('this scan has no segmentation masks to review')
        self.names = sorted(f[:-7] for f in os.listdir(self.seg_dir) if f.endswith('.nii.gz'))
        if not self.names:
            raise ReviewError('this scan has no segmentation masks to review')
        ref = nib.load(os.path.join(self.seg_dir, f'{self.names[0]}.nii.gz'))
        self.affine = ref.affine
        self.ref_shape = ref.shape[:3]
        _, self.transform = _to_canon(np.zeros((1, 1, 1)), self.affine)
        self.spacing = _canon_spacing(ref.header.get_zooms()[:3], self.transform)
        self.dtype = np.uint8 if len(self.names) < 256 else np.uint16
        self.labels = self._load_labels()
        self.shape = self.labels.shape
        self.ct = self._load_ct()
        self.geometry = view_geometry(self.shape, self.spacing)
        self.lock = threading.RLock()
        self.undo_stack = []
        self.dirty = set()
        self.edits = 0

    # loading ------------------------------------------------------------
    def _sources(self):
        out = {}
        for n in self.names:
            st = os.stat(os.path.join(self.seg_dir, f'{n}.nii.gz'))
            out[n] = [st.st_mtime_ns, st.st_size]
        return out

    def _load_labels(self):
        """One label volume from all masks, cached in review/ after the first build."""
        cache, index = os.path.join(self.work_dir, 'labels.npy'), os.path.join(self.work_dir, 'labels.json')
        sources = self._sources()
        try:
            with open(index, encoding='utf-8') as fh:
                meta = json.load(fh)
            if meta.get('names') == self.names and meta.get('sources') == sources:
                return np.load(cache)
        except (OSError, ValueError):
            pass
        import nibabel as nib

        canon_shape = [0, 0, 0]
        for i, (axis, _flip) in enumerate(self.transform):
            canon_shape[int(axis)] = self.ref_shape[i]
        labels = np.zeros(canon_shape, dtype=self.dtype)
        write = threading.Lock()

        def one(lid, name):
            # Each thread writes its own structure straight in, so only the
            # masks being decompressed are ever held at once.
            img = nib.load(os.path.join(self.seg_dir, f'{name}.nii.gz'))
            if img.shape[:3] != self.ref_shape or not np.allclose(img.affine, self.affine, atol=1e-3):
                raise ReviewError(f'{name}: mask grid differs from the others')
            idx = np.nonzero(_to_canon(np.asanyarray(img.dataobj) > 0, self.affine)[0])
            with write:                          # where masks overlap, the later name wins
                labels[idx] = np.maximum(labels[idx], lid)

        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
            for f in [ex.submit(one, lid, n) for lid, n in enumerate(self.names, start=1)]:
                f.result()
        self._write_cache(labels, sources)
        return labels

    def _write_cache(self, labels, sources):
        os.makedirs(self.work_dir, exist_ok=True)
        np.save(os.path.join(self.work_dir, 'labels.npy'), labels)
        with open(os.path.join(self.work_dir, 'labels.json'), 'w', encoding='utf-8') as fh:
            json.dump({'names': self.names, 'sources': sources}, fh)

    def _load_ct(self):
        """The CT in Hounsfield units (int16), or None when the scan was not kept."""
        path = os.path.join(self.ds_dir, 'ct.nii.gz')
        if not os.path.exists(path):
            return None
        import nibabel as nib
        img = nib.load(path)
        if img.shape[:3] != self.ref_shape or not np.allclose(img.affine, self.affine, atol=1e-3):
            return None
        data = np.asanyarray(img.dataobj)
        if data.ndim > 3:
            data = data[..., 0]
        ct = _to_canon(data, self.affine)[0]
        if ct.dtype != np.int16:
            ct = np.clip(np.rint(ct), -32768, 32767).astype(np.int16)
        return np.ascontiguousarray(ct)

    # reading ------------------------------------------------------------
    def _boxes(self):
        """Each structure's bounding box as [[x0, x1], [y0, y1], [z0, z1]] (end
        exclusive), so the viewer can jump to a structure's slices."""
        from scipy import ndimage
        found = ndimage.find_objects(self.labels, max_label=len(self.names))
        return [None if b is None else [[int(s.start), int(s.stop)] for s in b] for b in found]

    def meta(self):
        counts = np.bincount(self.labels.ravel(), minlength=len(self.names) + 1)
        boxes = self._boxes()
        return {
            'structures': [{'id': i + 1, 'name': n, 'voxels': int(counts[i + 1]), 'box': boxes[i]}
                           for i, n in enumerate(self.names)],
            'shape': list(self.shape), 'spacing_mm': list(self.spacing),
            'views': self.geometry, 'ct': self.ct is not None,
            'label_bytes': np.dtype(self.dtype).itemsize,
            'ai_fix': self.ct is not None and _ai_available(),
            'unsaved': self.edits, 'dirty': [self.names[i - 1] for i in sorted(self.dirty)],
        }

    def _check(self, view, index):
        if view not in VIEWS:
            raise ReviewError(f'unknown view {view!r}')
        count = self.geometry[view]['count']
        if not 0 <= int(index) < count:
            raise ReviewError(f'slice {index} is outside 0..{count - 1}')
        return int(index)

    def slice_bytes(self, view, index):
        """CT slice (int16, little-endian) followed by the label slice."""
        index = self._check(view, index)
        with self.lock:
            lab = np.ascontiguousarray(slice_view(self.labels, view, index))
            if self.ct is not None:
                ct = np.ascontiguousarray(slice_view(self.ct, view, index)).astype('<i2')
            else:
                ct = np.zeros(lab.shape, '<i2')
        return ct.tobytes() + lab.astype(lab.dtype.newbyteorder('<')).tobytes()

    def label_bytes(self, view, index):
        index = self._check(view, index)
        with self.lock:
            lab = np.ascontiguousarray(slice_view(self.labels, view, index))
        return lab.astype(lab.dtype.newbyteorder('<')).tobytes()

    # editing ------------------------------------------------------------
    def edit(self, op, view, index, label, points=None, radius_mm=3.0, overwrite=False):
        """Apply one edit to one slice; returns the number of pixels changed."""
        index = self._check(view, index)
        label = int(label)
        if not 1 <= label <= len(self.names):
            raise ReviewError(f'unknown structure id {label}')
        with self.lock:
            sl = slice_view(self.labels, view, index)
            before = sl.copy()
            geo = self.geometry[view]
            if op in ('paint', 'erase'):
                if not points:
                    raise ReviewError('a brush stroke needs at least one point')
                mask = brush_mask(sl.shape, points, radius_mm, geo['px_mm'])
                if op == 'paint':
                    paint(sl, label, mask, overwrite)
                else:
                    erase(sl, label, mask)
            elif op == 'fill':
                fill_holes(sl, label)
            elif op == 'island':
                if not points:
                    raise ReviewError('remove island needs the point clicked')
                remove_island(sl, label, *points[0])
            else:
                raise ReviewError(f'unknown edit {op!r}')
            changed = before != sl
            n = int(changed.sum())
            if n:
                touched = set(np.unique(before[changed]).tolist()) | set(np.unique(sl[changed]).tolist())
                touched.discard(0)
                self.dirty |= touched
                self.undo_stack.append((view, index, None, before))
                del self.undo_stack[:-UNDO_LIMIT]
                self.edits += 1
                self._log({'op': op, 'view': view, 'slice': index,
                           'structure': self.names[label - 1], 'pixels': n})
            return n

    def to_voxel(self, view, index, col, row):
        """Canonical voxel (x, y, z) of a display pixel; the inverse of slice_view."""
        c, r, top = int(round(col)), int(round(row)), self.shape[2] - 1
        if view == 'axial':
            return c, r, index
        if view == 'coronal':
            return c, index, top - r
        return index, c, top - r

    def ai_fix(self, view, index, label, clicks, reach_mm=25.0, overwrite=False):
        """Correct one structure from clicks with VISTA3D (vista_fix.py).

        clicks: (col, row, 1 inside | 0 outside) on the slice shown. Only voxels
        within reach_mm of a click change, so the rest of the outline stays as
        it was. Returns the number of voxels changed."""
        import vista_fix
        index = self._check(view, index)
        label = int(label)
        if not 1 <= label <= len(self.names):
            raise ReviewError(f'unknown structure id {label}')
        if self.ct is None:
            raise ReviewError('AI fix needs the CT, which was not kept for this scan')
        if not clicks or not any(int(k[2]) == 1 for k in clicks):
            raise ReviewError('AI fix needs at least one click inside the structure')
        pts = [self.to_voxel(view, index, k[0], k[1]) for k in clicks]
        flags = [1 if int(k[2]) == 1 else 0 for k in clicks]
        name = self.names[label - 1]
        box, pred = vista_fix.predict(self.ct, self.spacing, pts, flags, vista_fix.class_id(name))
        with self.lock:
            # the part of the model's box within reach of the clicks
            sp = np.asarray(self.spacing)
            reach = np.ceil(reach_mm / sp).astype(int)
            p = np.asarray(pts)
            lo = np.maximum(p.min(0) - reach, [b.start for b in box])
            hi = np.minimum(p.max(0) + reach + 1, [b.stop for b in box])
            sub = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
            local = tuple(slice(s.start - b.start, s.stop - b.start) for s, b in zip(sub, box))
            grid = np.ogrid[sub[0], sub[1], sub[2]]
            near = np.zeros(tuple(s.stop - s.start for s in sub), bool)
            for q in p:
                d2 = sum(((g - c) * s) ** 2 for g, c, s in zip(grid, q, sp))
                near |= d2 <= reach_mm ** 2
            region = self.labels[sub]
            before = region.copy()
            m = pred[local]
            add = near & m & (overwrite | (region == 0) | (region == label))
            region[add] = label
            region[near & ~m & (region == label)] = 0
            changed = before != region
            n = int(changed.sum())
            if n:
                touched = set(np.unique(before[changed]).tolist()) | set(np.unique(region[changed]).tolist())
                touched.discard(0)
                self.dirty |= touched
                self.undo_stack.append((view, index, sub, before))
                del self.undo_stack[:-UNDO_LIMIT]
                self.edits += 1
                self._log({'op': 'ai_fix', 'view': view, 'slice': index, 'structure': name,
                           'clicks': len(pts), 'voxels': n, 'model': 'VISTA3D'})
            return n

    def undo(self):
        """Undo the last edit; returns (view, index) or None when nothing is left."""
        with self.lock:
            if not self.undo_stack:
                return None
            view, index, box, before = self.undo_stack.pop()
            if box is None:
                slice_view(self.labels, view, index)[...] = before
            else:
                self.labels[box] = before
            self.edits = max(0, self.edits - 1)
            self._log({'op': 'undo', 'view': view, 'slice': index})
            return view, index

    def _log(self, entry):
        os.makedirs(self.work_dir, exist_ok=True)
        entry = {'time': time.strftime('%Y-%m-%dT%H:%M:%S'), **entry}
        with open(os.path.join(self.work_dir, 'edits.jsonl'), 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(entry) + '\n')

    # saving -------------------------------------------------------------
    def save(self, remesh=True):
        """Write every changed structure back, then rebuild its 3D model."""
        import nibabel as nib
        with self.lock:
            changed = [self.names[i - 1] for i in sorted(self.dirty)]
            if not changed:
                return {'saved': [], 'meshed': [], 'removed': [], 'seconds': 0.0}
            t0 = time.time()
            backup = os.path.join(self.seg_dir, '_original')
            os.makedirs(backup, exist_ok=True)
            paths = []
            for name in changed:
                path = os.path.join(self.seg_dir, f'{name}.nii.gz')
                keep = os.path.join(backup, f'{name}.nii.gz')
                if not os.path.exists(keep):
                    shutil.copy2(path, keep)
                img = nib.load(path)
                lid = self.names.index(name) + 1
                mask = _from_canon((self.labels == lid).astype(np.uint8), self.affine)
                out = nib.Nifti1Image(mask, img.affine, img.header)
                out.set_data_dtype(np.uint8)
                nib.save(out, path)
                paths.append(path)
            self._write_cache(self.labels, self._sources())
            self.dirty.clear()
            self.undo_stack.clear()
            self.edits = 0
            self._log({'op': 'save', 'structures': changed})
        result = {'saved': changed, 'meshed': [], 'removed': []}
        if remesh:
            result.update(remesh_structures(self.ds_dir, paths))
        result['seconds'] = round(time.time() - t0, 1)
        return result


def _ai_available():
    try:
        import vista_fix
        return vista_fix.available()
    except Exception:  # noqa: BLE001  (an optional tool must never break review)
        return False


# ── rebuilding meshes after a save ───────────────────────────────────────

def _remove_mesh(ds_dir, name):
    for rel in (f'{name}.stl', f'{name}.obj', f'{name}.ply', f'{name}.vtk',
                os.path.join('lite', f'{name}.stl'), os.path.join('shift', f'{name}.bin')):
        p = os.path.join(ds_dir, rel)
        if os.path.exists(p):
            os.remove(p)


def remesh_structures(ds_dir, mask_paths):
    """Rebuild the meshes of the given mask files with the dataset's own finish,
    and bring report.json, accuracy.json and cardiac.json up to date."""
    import accuracy
    import segmentation_pipeline as sp
    report_path = os.path.join(ds_dir, 'report.json')
    report = {}
    if os.path.exists(report_path):
        with open(report_path, encoding='utf-8') as fh:
            report = json.load(fh)
    finish = report.get('finish', 'standard')
    if len(mask_paths) > 2:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        workers = sp.mesh_workers(len(mask_paths))
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as ex:
            results = list(ex.map(sp._mesh_structure, mask_paths, [ds_dir] * len(mask_paths),
                                  [finish] * len(mask_paths)))
    else:
        results = [sp._mesh_structure(p, ds_dir, finish) for p in mask_paths]
    meshed, removed = [], []
    structures = report.setdefault('structures', {})
    for path, r in zip(mask_paths, results):
        name = os.path.basename(path)[:-7]
        if r:
            meshed.append(name)
            structures[name] = {'volume_cm3': r['volume_cm3'], 'faces': r['faces']}
        else:                                   # too small to mesh now: drop the old model
            removed.append(name)
            structures.pop(name, None)
            _remove_mesh(ds_dir, name)
    accuracy.record_entries(ds_dir, [(r['name'], *r['accuracy']) for r in results if r and r['accuracy']])
    if report:
        report['num_structures'] = len(structures)
        report['reviewed_at'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        with open(report_path, 'w', encoding='utf-8') as fh:
            json.dump(report, fh, indent=2)
    names = meshed + removed
    if any(n in CARDIAC_NAMES or n.startswith('heart_') for n in names):
        try:
            import cardiac
            cardiac.measure(os.path.join(ds_dir, 'segmentations'), ds_dir)
        except Exception as e:  # noqa: BLE001  (measurements must never cost a save)
            print(f'cardiac measurements skipped: {e}', flush=True)
    return {'meshed': meshed, 'removed': removed}


# ── session registry ─────────────────────────────────────────────────────

_SESSIONS = {}
_REGISTRY = threading.Lock()


def session(ds_dir, reload=False):
    """The open session for a dataset, loading it the first time. At most
    MAX_SESSIONS stay in memory; a session with unsaved edits is never dropped."""
    key = os.path.realpath(ds_dir)
    with _REGISTRY:
        s = _SESSIONS.get(key)
        if s is not None and not reload:
            return s
        _SESSIONS.pop(key, None)
        while len(_SESSIONS) >= MAX_SESSIONS:
            clean = [k for k, v in _SESSIONS.items() if not v.edits]
            if not clean:
                break
            _SESSIONS.pop(clean[0])
        s = ReviewSession(key)
        _SESSIONS[key] = s
        return s


def available(ds_dir):
    """Whether a dataset can be reviewed: its masks are kept (and, ideally, its CT)."""
    seg = os.path.join(ds_dir, 'segmentations')
    try:
        has_masks = any(f.endswith('.nii.gz') for f in os.listdir(seg))
    except OSError:
        return False
    return has_masks
