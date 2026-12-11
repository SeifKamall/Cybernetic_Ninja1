"""glTF 2.0 (.glb / .gltf) 3D Asset Loader for ModernGL PBR Rendering.

Allows dropping Blender-authored 3D models into `assets/` (e.g. `assets/katana.glb`,
`assets/enemy_gangster.glb`) while failing gracefully when `pygltflib` or external
files are not present.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional
import struct

import numpy as np

try:
    from pygltflib import GLTF2
    HAS_PYGLTF = True
except ImportError:
    HAS_PYGLTF = False


_COMPONENT_FMT = {
    5120: ("b", 1, np.int8),
    5121: ("B", 1, np.uint8),
    5122: ("h", 2, np.int16),
    5123: ("H", 2, np.uint16),
    5125: ("I", 4, np.uint32),
    5126: ("f", 4, np.float32),
}

_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


def _read_accessor(gltf: "GLTF2", blob: bytes, accessor_idx: int) -> np.ndarray:
    acc = gltf.accessors[accessor_idx]
    bv = gltf.bufferViews[acc.bufferView]
    _, comp_size, dtype = _COMPONENT_FMT[acc.componentType]
    num_comp = _TYPE_COUNT[acc.type]
    offset = (bv.byteOffset or 0) + (acc.byteOffset or 0)
    stride = bv.byteStride or (comp_size * num_comp)

    if stride == comp_size * num_comp:
        arr = np.frombuffer(blob, dtype=dtype, count=acc.count * num_comp, offset=offset)
        return arr.reshape((acc.count, num_comp)) if num_comp > 1 else arr.copy()

    out = np.zeros((acc.count, num_comp), dtype=dtype)
    elem_bytes = comp_size * num_comp
    for i in range(acc.count):
        start = offset + i * stride
        out[i] = np.frombuffer(blob, dtype=dtype, count=num_comp, offset=start)
    return out


def load_glb_vertex_array(
    path: Path,
    default_color=(0.75, 0.78, 0.84),
    default_accent=(0.10, 0.94, 1.00),
    emit: float = 0.0,
) -> Optional[np.ndarray]:
    """Load a .glb mesh into the 18-float interleaved vertex layout used by Renderer.

    Layout per vertex:
        pos(3), norm(3), col(3), acc(3), face_uv(4), emit(1), kind(1)
    Returns None if pygltflib is unavailable or the file does not exist.
    """
    if not HAS_PYGLTF or not path.exists():
        return None
    try:
        gltf = GLTF2().load(str(path))
        blob = gltf.binary_blob()
        if blob is None:
            return None

        verts = []
        for mesh in gltf.meshes:
            for prim in mesh.primitives:
                attrs = prim.attributes
                if attrs.POSITION is None:
                    continue
                pos = _read_accessor(gltf, blob, attrs.POSITION).astype(np.float32)
                if attrs.NORMAL is not None:
                    nrm = _read_accessor(gltf, blob, attrs.NORMAL).astype(np.float32)
                else:
                    nrm = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(pos), 1))
                if attrs.TEXCOORD_0 is not None:
                    uv = _read_accessor(gltf, blob, attrs.TEXCOORD_0).astype(np.float32)
                else:
                    uv = np.zeros((len(pos), 2), dtype=np.float32)

                if prim.indices is not None:
                    idx = _read_accessor(gltf, blob, prim.indices).astype(np.int64).ravel()
                else:
                    idx = np.arange(len(pos), dtype=np.int64)

                n_verts = len(idx)
                batch = np.zeros((n_verts, 18), dtype=np.float32)
                batch[:, 0:3] = pos[idx]
                batch[:, 3:6] = nrm[idx]
                batch[:, 6:9] = default_color
                batch[:, 9:12] = default_accent
                batch[:, 12:14] = uv[idx]
                batch[:, 14:16] = 1.0
                batch[:, 16] = emit
                batch[:, 17] = 0.0
                verts.append(batch)

        if not verts:
            return None
        return np.ascontiguousarray(np.vstack(verts), dtype=np.float32)
    except Exception:
        return None
