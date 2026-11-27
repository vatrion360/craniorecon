"""Articularea mandibulei cu craniul (cadru anatomic: x = dreapta, y = anterior, z = superior, MSP: x = 0).

Metoda folosită: close_jaw() = inversul deschiderii gurii, pornind din poziția dată de utilizator:
rotație în jurul condilului (închidere + ruliu/girație mici) și deplasarea condilului înapoi/în sus,
cu limite anatomice. Energia:
  E = w_occ * ocluzie  +  w_pen * penetrare
- ocluzie: cuspizii mandibulari (vârful coroanelor) trebuie să atingă suprafața ocluzală maxilară
  (dinți originali + oglindiți); se folosește distanța cu semn față de suprafața maxilară
  (normala orientată în jos/spre exterior; < 0 = penetrare)
- simetrie: partea mandibulei care trece de linia mediană trebuie să coincidă cu imaginea ei
  în oglindă față de x = 0 (planul de simetrie al mandibulei = planul mediosagital al craniului)
Fosele glenoide lipsesc la acest specimen, deci nu se folosește o constrângere de condil;
poziția condilului rezultă și se raportează (verificare de plauzibilitate).
"""
from __future__ import annotations

import numpy as np
import open3d as o3d
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .mandible import keypoints, teeth_points, condyle_top, mirror_x


def _column_extreme(X, cell=2.0, lowest=True):
    key = np.floor(X[:, :2] / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    ext = np.full(inv.max() + 1, np.inf if lowest else -np.inf)
    (np.minimum if lowest else np.maximum).at(ext, inv, X[:, 2])
    return ext[inv]


def upper_occlusal_surface(cranium: o3d.geometry.TriangleMesh, arch_depth: float = 55.0, band: float = 3.0):
    """Maxillary crowns: lowest bone per 2 mm column inside the dental arch (anatomic frame)."""
    pc = cranium.sample_points_uniformly(800000)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.5, max_nn=30))
    X = np.asarray(pc.points); N = np.asarray(pc.normals)
    # dental arch: the most anterior-inferior bone; its depth ~ prosthion .. M3 (~50 mm)
    face = X[X[:, 1] > X[:, 1].max() - 40.0]
    z_teeth = np.percentile(face[:, 2], 2)
    sel = (X[:, 1] > X[:, 1].max() - arch_depth) & (np.abs(X[:, 0]) < 38) & (X[:, 2] < z_teeth + 14.0)
    X, N = X[sel], N[sel]
    keep = X[:, 2] < _column_extreme(X, lowest=True) + band
    X, N = X[keep], N[keep]
    N = np.where((N[:, 2] > 0)[:, None], -N, N)    # occlusal normals point down
    return X, N


def lower_cusps(P: np.ndarray, band: float = 2.5, level_tol: float = 7.0) -> np.ndarray:
    """Mandibular crowns: highest bone per 2 mm column at occlusal-plane level (excludes the ramus)."""
    top = _column_extreme(P, lowest=False)
    cand = P[P[:, 2] > top - band]
    # occlusal level: median column-top over the anterior 60 % of the mandible
    ant = cand[cand[:, 1] > np.percentile(P[:, 1], 40)]
    level = np.median(ant[:, 2])
    return cand[np.abs(cand[:, 2] - level) < level_tol]


class Articulator:
    def __init__(self, mand: o3d.geometry.TriangleMesh, cranium: o3d.geometry.TriangleMesh,
                 w_occ=1.0, w_pen=20.0, w_sym=1.0, cusp_band=2.0):
        self.P = np.asarray(mand.sample_points_uniformly(60000).points)
        self.c = self.P.mean(0)
        self.kp = keypoints(self.P)
        self.cusps = lower_cusps(self.P)                                   # crown tops (initial pose)
        self.tree_local = cKDTree(self.P)
        # symmetry sample: points near the midline in the initial pose
        self.sym_pts = self.P[np.abs(self.P[:, 0]) < 12.0][::2]
        self.UX, self.UN = upper_occlusal_surface(cranium)
        self.utree = cKDTree(self.UX)
        # whole-cranium surface with outward normals, for penetration of the (bilateral) mandible
        pc = cranium.sample_points_uniformly(500000)
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.5, max_nn=30))
        pc.orient_normals_consistent_tangent_plane(15) if False else None
        cn = np.asarray(cranium.vertex_normals)
        ctree_v = cKDTree(np.asarray(cranium.vertices))
        _, vi = ctree_v.query(np.asarray(pc.points))
        self.CX = np.asarray(pc.points); self.CN = cn[vi]            # outward normals from the mesh
        self.ctree = cKDTree(self.CX)
        self.body_pts = self.P[::12]
        self.w = (w_occ, w_pen, w_sym)

    def apply(self, x, X):
        R = Rotation.from_rotvec(x[:3]).as_matrix()
        return (X - self.c) @ R.T + self.c + x[3:]

    def penetration(self, X):
        d, i = self.ctree.query(X, distance_upper_bound=6.0)
        ok = np.isfinite(d)
        s = np.einsum("ij,ij->i", X[ok] - self.CX[i[ok]], self.CN[i[ok]])   # <0: inside the bone
        return np.sum(np.maximum(-s, 0) ** 2) / len(X)

    def terms(self, x):
        C = self.apply(x, self.cusps)
        C = np.vstack([C, mirror_x(C)])          # full lower dentition (preserved + mirrored side)
        d, i = self.utree.query(C, distance_upper_bound=12.0)
        ok = np.isfinite(d)
        s = np.einsum("ij,ij->i", C[ok] - self.UX[i[ok]], self.UN[i[ok]])   # >0 gap, <0 penetration
        gap = np.maximum(s, 0); pen = np.maximum(-s, 0)
        # contact: the closest 40 % of cusps should touch
        k = max(5, int(0.4 * len(gap)))
        occ = np.mean(np.sort(gap)[:k] ** 2) if len(gap) else 100.0
        coverage_pen = (1 - ok.mean()) * 25.0                    # cusps with no antagonist nearby
        pen_c = np.mean(pen ** 2) if len(pen) else 0.0
        B = self.apply(x, self.body_pts)
        pen_c += self.penetration(np.vstack([B, mirror_x(B)]))
        S = self.apply(x, self.sym_pts)
        M = mirror_x(S)
        R = Rotation.from_rotvec(x[:3]).as_matrix()
        M_local = (M - self.c - x[3:]) @ R + self.c
        ds, _ = self.tree_local.query(M_local)
        sym = np.mean(np.minimum(ds, 3.0) ** 2)
        return occ + coverage_pen, pen_c, sym

    def energy(self, x):
        o, p, s = self.terms(x)
        return self.w[0] * o + self.w[1] * p + self.w[2] * s

    # NOTE (2026-11-26, specimen tests): a free 6-DOF optimisation of this energy, or a
    # symmetry-only fit at the symphysis, is NOT anatomically safe: the condyle was dragged
    # 15-19 mm back/down onto the mastoid, or the arch was rotated 25°. Use close_jaw().

    def close_jaw(self, condyle: np.ndarray, back=(-12.0, 1.0), up=(-2.0, 8.0), lateral=(-5.0, 5.0),
                  max_tilt_deg=4.0, max_hinge_deg=30.0, w_down=2.0):
        """Reverse of mouth opening: rotation about the condyle (hinge + small roll/yaw) and
        translation of the condyle backwards/upwards (towards the missing fossa), never downwards.
        Objective: bilateral occlusion + no penetration (+ small penalty on condyle descent)."""
        def pose(p):
            R = Rotation.from_euler("xyz", p[:3], degrees=True).as_matrix()
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = condyle - R @ condyle + p[3:]
            return T
        def to_x(T):
            R = T[:3, :3]; t = T[:3, 3] - (self.c - R @ self.c)
            return np.concatenate([Rotation.from_matrix(R).as_rotvec(), t])
        def f(p):
            o, pen, _ = self.terms(to_x(pose(p)))
            return self.w[0] * o + self.w[1] * pen + w_down * max(-p[5], 0) ** 2
        bounds = [(-5.0, max_hinge_deg), (-max_tilt_deg, max_tilt_deg), (-max_tilt_deg, max_tilt_deg),
                  lateral, back, up]
        best = None
        for th0 in (0.0, 5.0, 10.0, 15.0, 20.0):
            for dy0 in (0.0, -6.0):
                r = minimize(f, np.array([th0, 0, 0, 0, dy0, 0.0]), method="Powell", bounds=bounds,
                             options=dict(xtol=1e-4, ftol=1e-6, maxiter=6000))
                if best is None or r.fun < best.fun:
                    best = r
        T = pose(best.x)
        p = best.x
        return dict(T=T, hinge_deg=float(p[0]), roll_deg=float(p[1]), yaw_deg=float(p[2]),
                    condyle_shift_mm=dict(x=float(p[3]), y=float(p[4]), z=float(p[5])),
                    condyle=(T[:3, :3] @ condyle + T[:3, 3]).tolist(), energy=float(best.fun),
                    terms=[float(v) for v in self.terms(to_x(T))])

    def transform4x4(self, x):
        R = Rotation.from_rotvec(x[:3]).as_matrix()
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = self.c - R @ self.c + x[3:]
        return T
