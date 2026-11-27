"""Etapa 0: aduce craniul și mandibula în cadrul aliniat de utilizator (CRANIU-ALINIAT.PLY).

CRANIU-ALINIAT.PLY = CRANIU.ply (craniu + mandibulă, aceeași ordine a vertecșilor) după o
transformare rigidă. Calculăm transformarea exact (Procrustes pe vertecși corespondenți),
apoi o aplicăm pe craniu (craniu_fara_manibula.obj) și pe mandibulă (MANDIBULA.obj, înregistrată
pe copia ei din CRANIU.ply).

Convenție cadru aliniat: x = stânga subiectului, y = posterior, z = superior (LPS).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from .meshio import load_mesh, save_mesh, transformed


def procrustes(A: np.ndarray, B: np.ndarray):
    ca, cb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def register_global(src_mesh, tgt_points, voxel=2.0, seeds=5):
    src = src_mesh.sample_points_uniformly(40000)
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(tgt_points))
    for p in (src, tgt):
        p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4, max_nn=30))
    sd, td = src.voxel_down_sample(voxel), tgt.voxel_down_sample(voxel)
    for p in (sd, td):
        p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 2, max_nn=30))
    feat = lambda p: o3d.pipelines.registration.compute_fpfh_feature(
        p, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 5, max_nn=100))
    fs, ft = feat(sd), feat(td)
    best = None
    for s in range(seeds):
        o3d.utility.random.seed(s)
        r = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            sd, td, fs, ft, True, voxel * 1.5,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 3,
            [o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(voxel * 1.5)],
            o3d.pipelines.registration.RANSACConvergenceCriteria(400000, 0.999))
        r2 = o3d.pipelines.registration.registration_icp(
            src, tgt, 1.5, r.transformation, o3d.pipelines.registration.TransformationEstimationPointToPlane())
        if best is None or r2.fitness > best.fitness:
            best = r2
    return best


def run(scan_dir="SKULL-SCAN", out_dir="results/00_aliniat"):
    scan, out = Path(scan_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print("[0] transformarea CRANIU.ply -> CRANIU-ALINIAT.PLY")
    a = np.asarray(o3d.io.read_triangle_mesh(str(scan / "CRANIU.ply")).vertices)
    b = np.asarray(o3d.io.read_triangle_mesh(str(scan / "CRANIU-ALINIAT.PLY")).vertices)
    if a.shape != b.shape:
        raise ValueError("CRANIU.ply și CRANIU-ALINIAT.PLY nu au aceiași vertecși")
    R, t = procrustes(a, b)
    res = np.linalg.norm(a @ R.T + t - b, axis=1)
    print(f"    reziduu max {res.max():.4f} mm (transformare rigidă exactă)")

    print("[1] craniu fără mandibulă -> cadrul aliniat")
    cr = transformed(load_mesh(scan / "craniu_fara_manibula.obj"), R, t)
    save_mesh(cr, out / "craniu_aliniat.ply")

    print("[2] mandibula: înregistrare MANDIBULA.obj pe copia din CRANIU-ALINIAT.PLY")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(cr))
    d = scene.compute_distance(o3d.core.Tensor(b.astype(np.float32))).numpy()
    mand_pts = b[d > 1.5]
    md = load_mesh(scan / "MANDIBULA.obj")
    reg = register_global(md, mand_pts)
    print(f"    potrivire {reg.fitness:.3f}, rmse {reg.inlier_rmse:.3f} mm")
    md_al = o3d.geometry.TriangleMesh(md); md_al.transform(reg.transformation); md_al.compute_vertex_normals()
    save_mesh(md_al, out / "mandibula_aliniata.ply")
    json.dump({"CRANIU_to_ALINIAT": {"R": R.tolist(), "t": t.tolist()},
               "MANDIBULA_to_ALINIAT_4x4": np.asarray(reg.transformation).tolist(),
               "mandible_fitness": reg.fitness, "mandible_rmse_mm": reg.inlier_rmse,
               "frame": "x = stânga subiectului, y = posterior, z = superior (LPS), mm"},
              open(out / "transformari.json", "w"), indent=2)
    print("gata ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", default="SKULL-SCAN")
    ap.add_argument("--out", default="results/00_aliniat")
    a = ap.parse_args()
    run(a.scan, a.out)
