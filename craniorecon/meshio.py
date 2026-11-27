"""Mesh I/O and basic cleanup (open3d / pymeshlab)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d


def load_mesh(path: str | Path, decimate_to: int | None = None) -> o3d.geometry.TriangleMesh:
    m = o3d.io.read_triangle_mesh(str(path))
    if len(m.triangles) == 0:
        raise ValueError(f"Nu am putut citi triunghiuri din {path}")
    m.remove_duplicated_vertices()
    m.remove_degenerate_triangles()
    m.remove_unreferenced_vertices()
    if decimate_to and len(m.triangles) > decimate_to:
        m = m.simplify_quadric_decimation(decimate_to)
    m.compute_vertex_normals()
    return m


def save_mesh(mesh: o3d.geometry.TriangleMesh, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(path), mesh, write_ascii=False, compressed=False)


def transformed(mesh: o3d.geometry.TriangleMesh, R: np.ndarray, t: np.ndarray | None = None,
                flip_faces: bool = False) -> o3d.geometry.TriangleMesh:
    """Return a copy with vertices x' = R x + t. flip_faces for reflections (det R < 0)."""
    out = o3d.geometry.TriangleMesh(mesh)
    V = np.asarray(out.vertices) @ np.asarray(R).T
    if t is not None:
        V = V + np.asarray(t)
    out.vertices = o3d.utility.Vector3dVector(V)
    if flip_faces:
        F = np.asarray(out.triangles)[:, ::-1].copy()
        out.triangles = o3d.utility.Vector3iVector(F)
    out.compute_vertex_normals()
    return out


def close_holes(mesh: o3d.geometry.TriangleMesh, max_hole_edges: int = 2000) -> o3d.geometry.TriangleMesh:
    """Close scan holes (boundary loops) so that inside/outside is well defined."""
    import pymeshlab
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles)))
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    ms.meshing_close_holes(maxholesize=max_hole_edges, newfaceselected=False)
    m = ms.current_mesh()
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertex_matrix()),
                                    o3d.utility.Vector3iVector(m.face_matrix()))
    out.compute_vertex_normals()
    return out


def boundary_loops(mesh: o3d.geometry.TriangleMesh) -> int:
    F = np.asarray(mesh.triangles)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return int((c == 1).sum())
