"""Provenance of every part of a reconstructed skull and the "hybrid" completed mesh.

The completion (and the mirroring) works on a voxel volume: its output surface re-creates the original bone at the
voxel resolution, with smoothing, and thin structures (teeth, orbital walls, nasal bones) can be lost or thickened.
The hybrid mesh keeps the ORIGINAL scan triangles exactly and adds only the reconstructed surface that lies away
from them; each vertex carries its provenance:

    0 = observed (original scan)   1 = mirrored (symmetry)   2 = model / templates
"""
from __future__ import annotations

import numpy as np
import open3d as o3d

LABELS = {0: "observat", 1: "oglindit", 2: "model"}
COLORS = {0: (0.92, 0.88, 0.78), 1: (0.35, 0.60, 0.95), 2: (0.30, 0.75, 0.35)}     # beige / blue / green


def _distance(mesh, P) -> np.ndarray:
    sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return sc.compute_distance(o3d.core.Tensor(np.asarray(P, np.float32))).numpy()


def labels_from_colors(mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    """Provenance of a reconstructed mesh from its provenance colours (nearest of beige / blue / green)."""
    if not mesh.has_vertex_colors():
        return np.zeros(len(mesh.vertices), np.uint8)
    C = np.asarray(mesh.vertex_colors)
    ref = np.array([COLORS[k] for k in (0, 1, 2)])
    return np.argmin(((C[:, None, :] - ref[None]) ** 2).sum(-1), axis=1).astype(np.uint8)


def deviation(original: o3d.geometry.TriangleMesh, rebuilt: o3d.geometry.TriangleMesh, n=200000) -> dict:
    """How far the original bone surface lies from its re-created version (mm)."""
    P = np.asarray(original.sample_points_uniformly(n).points)
    d = _distance(rebuilt, P)
    return dict(mediana_mm=round(float(np.median(d)), 3), p95_mm=round(float(np.percentile(d, 95)), 3),
                p99_mm=round(float(np.percentile(d, 99)), 3), max_mm=round(float(d.max()), 2),
                peste_0_5_mm_procent=round(float(100 * np.mean(d > 0.5)), 2),
                peste_1_mm_procent=round(float(100 * np.mean(d > 1.0)), 2))


def hybrid(original: o3d.geometry.TriangleMesh, rebuilt: o3d.geometry.TriangleMesh, labels=None, gap=0.6,
           return_index=False):
    """Original triangles, unchanged + the triangles of the rebuilt mesh lying farther than `gap` from the original
    surface (the added bone). Returns (mesh coloured by provenance, per-vertex labels). Not watertight: a seam of
    about `gap` remains where added bone meets original bone; the closed (voxel) mesh stays available for that.
    return_index: also the index, in `rebuilt`, of every hybrid vertex (-1 for original vertices) – to carry
    per-vertex values (e.g. the uncertainty) over to the hybrid."""
    labels = labels_from_colors(rebuilt) if labels is None else np.asarray(labels, np.uint8)
    Vr, Fr = np.asarray(rebuilt.vertices), np.asarray(rebuilt.triangles)
    far = _distance(original, Vr) > gap
    keep = far[Fr].all(1)
    used = np.unique(Fr[keep])
    remap = -np.ones(len(Vr), np.int64); remap[used] = np.arange(len(used))
    Vo, Fo = np.asarray(original.vertices), np.asarray(original.triangles)
    V = np.vstack([Vo, Vr[used]])
    F = np.vstack([Fo, remap[Fr[keep]] + len(Vo)])
    lab = np.concatenate([np.zeros(len(Vo), np.uint8), np.maximum(labels[used], 1)])   # added bone is never "observed"
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    m.vertex_colors = o3d.utility.Vector3dVector(np.array([COLORS[int(k)] for k in range(3)])[lab])
    m.compute_vertex_normals()
    if return_index:
        return m, lab, np.concatenate([-np.ones(len(Vo), np.int64), used])
    return m, lab


def summary(labels: np.ndarray, mesh: o3d.geometry.TriangleMesh) -> dict:
    """Surface area by provenance (cm²)."""
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    fl = np.asarray(labels)[F].max(1)
    return {LABELS[k]: round(float(a[fl == k].sum() / 100), 1) for k in (0, 1, 2)}
