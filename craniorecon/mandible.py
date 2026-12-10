"""Mandibula: puncte cheie, lateralitate, evaluarea articulării, oglindire.

Toate calculele se fac în cadrul anatomic al craniului (x = dreapta = normala planului
mediosagital, y = anterior, z = superior, originea pe plan), deci planul de simetrie este x = 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


@dataclass
class MandibleKeypoints:
    condyle: np.ndarray       # top of the preserved condyle
    gonion: np.ndarray
    anterior_end: np.ndarray  # most anterior point of the broken body (past the symphysis)
    a: np.ndarray             # intrinsic anterior
    s: np.ndarray             # intrinsic superior
    lat: np.ndarray           # outward lateral normal of the preserved side
    side: str                 # 'dreapta' / 'stânga'


def keypoints(P: np.ndarray) -> MandibleKeypoints:
    """Heuristic, pose-independent landmarks of a HEMI-mandible (body + one ramus).

    Anterior end = the end of the longest axis where the arch curves medially;
    condyle = farthest point from it; gonion = farthest from the condyle-anterior line
    (inferior side); superior = away from gonion; chirality: lat . (a x s) > 0 -> right.
    """
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    e1, e3 = Vt[0], Vt[2]
    t = (P - c) @ e1
    best = None
    for sgn in (1, -1):
        tip = P[sgn * t > np.percentile(sgn * t, 88)]
        rest = P[np.abs(t) < np.percentile(np.abs(t), 60)]
        dev = ((tip - c) @ e3).mean() - ((rest - c) @ e3).mean()
        if best is None or abs(dev) > abs(best[1]):
            best = (sgn, dev, tip)
    sgn, dev, tip = best
    E_ant = tip[np.argmax(sgn * ((tip - c) @ e1))]
    medial = np.sign(dev) * e3
    condyle = P[np.argmax(np.linalg.norm(P - E_ant, axis=1))]
    ax = (condyle - E_ant) / np.linalg.norm(condyle - E_ant)
    perp = (P - E_ant) - np.outer((P - E_ant) @ ax, ax)
    perp -= np.outer(perp @ medial, medial)
    k = np.argmax(np.linalg.norm(perp, axis=1))
    gon = P[k]
    s = -perp[k] / np.linalg.norm(perp[k])
    a = E_ant - condyle; a -= (a @ s) * s; a -= (a @ medial) * medial; a /= np.linalg.norm(a)
    lat = -medial
    side = "dreapta" if lat @ np.cross(a, s) > 0 else "stânga"
    return MandibleKeypoints(condyle, gon, E_ant, a, s, lat, side)


def condyle_top(P: np.ndarray, kp: MandibleKeypoints, radius: float = 12.0) -> np.ndarray:
    """Most superior point of the condylar head (in the intrinsic superior direction)."""
    near = P[np.linalg.norm(P - kp.condyle, axis=1) < radius]
    return near[np.argmax(near @ kp.s)]


def teeth_points(P: np.ndarray, kp: MandibleKeypoints, band: float = 7.0) -> np.ndarray:
    """Crown region: along the body, points within `band` mm of the local top (intrinsic superior)."""
    u = (P - kp.condyle) @ kp.a
    body = P[u > np.percentile(u, 35)]          # exclude the ramus
    ub = (body - kp.condyle) @ kp.a
    hb = body @ kp.s
    out = []
    for lo in np.arange(ub.min(), ub.max(), 4.0):
        m = (ub >= lo) & (ub < lo + 4.0)
        if m.sum() < 50:
            continue
        top = np.percentile(hb[m], 99)
        out.append(body[m][hb[m] > top - band])
    return np.vstack(out)


def condyle_head_centre(P: np.ndarray, kp: MandibleKeypoints, below: float = 6.0, radius: float = 14.0) -> np.ndarray:
    """Centre of the condylar head of the preserved side: centroid of the head cap (surface within `below` mm of the
    top), moved to the mediolateral midpoint of the cap. The top itself lies on a ~20 mm wide mediolateral ridge
    and can sit several mm medial or lateral (4 mm on the project specimen): pair the fossa centre with this point."""
    top = condyle_top(P, kp)
    H = P[(np.linalg.norm(P - top, axis=1) < radius) & ((P - top) @ kp.s > -below)]
    c = H.mean(0)
    lat = H @ kp.lat
    return c + ((lat.min() + lat.max()) / 2 - c @ kp.lat) * kp.lat


def mirror_x(X: np.ndarray) -> np.ndarray:
    return X * np.array([-1.0, 1.0, 1.0])


def symphysis_mismatch(P: np.ndarray, max_d: float = 4.0) -> dict:
    """Mandible vs. its own mirror image about x = 0, on the region where both exist.

    In correct articulation the mandible's symmetry plane coincides with the cranial MSP,
    so the original part that crosses the midline must coincide with the mirrored copy.
    """
    M = mirror_x(P)
    d, _ = cKDTree(P).query(M, distance_upper_bound=max_d)
    ok = np.isfinite(d)
    lateral_shift = np.median(P[:, 0])  # informative only
    return dict(overlap_fraction=float(ok.mean()), rmse_mm=float(np.sqrt(np.mean(d[ok] ** 2))) if ok.any() else np.nan,
                median_mm=float(np.median(d[ok])) if ok.any() else np.nan, n_overlap=int(ok.sum()))


def evaluate_articulation(mand: o3d.geometry.TriangleMesh, cranium: o3d.geometry.TriangleMesh,
                          upper_teeth_region: np.ndarray | None = None) -> dict:
    """Metrics of the current mandible pose w.r.t. the (mirror-completed) cranium; frame = anatomic."""
    import igl
    P = np.asarray(mand.sample_points_uniformly(80000).points)
    kp = keypoints(P)
    ct = condyle_top(P, kp)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(cranium))
    # gap from condyle top to the fossa roof (ray along cranial superior +z)
    ray = np.array([[*ct, 0, 0, 1]], np.float32)
    gap = float(scene.cast_rays(o3d.core.Tensor(ray))["t_hit"].numpy()[0])
    # collisions: mandible points inside the cranium solid
    Vc = np.asarray(cranium.vertices, np.float64); Fc = np.asarray(cranium.triangles, np.int64)
    sub = P[::8]
    wn = igl.fast_winding_number(Vc, Fc, sub.astype(np.float64))
    inside = wn > 0.5
    depth = scene.compute_distance(o3d.core.Tensor(sub[inside].astype(np.float32))).numpy() if inside.any() else np.zeros(0)
    # teeth gap
    T = teeth_points(P, kp)
    dT = scene.compute_distance(o3d.core.Tensor(T.astype(np.float32))).numpy()
    res = dict(side=kp.side,
               condyle_top=ct.round(2).tolist(),
               condyle_lateral_from_msp_mm=float(ct[0]),
               condyle_to_fossa_gap_mm=gap,
               intrinsic_axes_vs_cranial=dict(anterior_dot_A=float(kp.a[1]), superior_dot_S=float(kp.s[2]),
                                              lateral_dot_R=float(kp.lat[0])),
               collision_fraction=float(inside.mean()),
               collision_max_depth_mm=float(depth.max()) if len(depth) else 0.0,
               teeth_to_cranium_median_mm=float(np.median(dT)), teeth_to_cranium_p10_mm=float(np.percentile(dT, 10)),
               symphysis=symphysis_mismatch(P))
    return res, kp
