"""Anatomical frame and midsagittal plane (MSP).

Convention: RAS (x = Right, y = Anterior, z = Superior), millimetres.
The MSP is found by registering the bone onto its own mirror image (trimmed
point-to-plane ICP); a reflection composed with the ICP rigid motion is again a
reflection, whose fixed plane is the refined MSP.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json

import numpy as np
import open3d as o3d


def axes_matrix(anterior: str, superior: str) -> np.ndarray:
    """Rotation scanner->RAS from the scanner axes that point anterior / superior.

    Example for this specimen: anterior='-x', superior='+y'  (right = -z).
    """
    def vec(s):
        sign = -1.0 if s.startswith("-") else 1.0
        ax = {"x": 0, "y": 1, "z": 2}[s[-1].lower()]
        v = np.zeros(3); v[ax] = sign
        return v
    A, S = vec(anterior), vec(superior)
    R = np.cross(A, S)  # right-handed: R x A = S  <=>  A x S = R
    M = np.stack([R, A, S])  # rows: scanner->RAS
    if abs(np.linalg.det(M) - 1) > 1e-6:
        raise ValueError("Axe invalide pentru cadrul anatomic")
    return M


@dataclass
class Plane:
    normal: list   # unit, pointing to the RIGHT side
    d: float       # plane: n.x = d

    @property
    def n(self) -> np.ndarray:
        return np.asarray(self.normal, float)

    def signed(self, X: np.ndarray) -> np.ndarray:
        return X @ self.n - self.d

    def reflect(self, X: np.ndarray) -> np.ndarray:
        return X - 2.0 * self.signed(X)[:, None] * self.n[None, :]

    def reflection_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.n
        H = np.eye(3) - 2 * np.outer(n, n)
        return H, 2 * self.d * n

    def save(self, path):
        json.dump(asdict(self), open(path, "w"), indent=2)

    @staticmethod
    def load(path) -> "Plane":
        return Plane(**json.load(open(path)))


def _plane_from_reflection(M: np.ndarray, t: np.ndarray, X0: np.ndarray, ref_axis: np.ndarray) -> Plane:
    w, U = np.linalg.eig(M)
    k = np.argmin(np.abs(w + 1))
    n = np.real(U[:, k]); n /= np.linalg.norm(n)
    if n @ ref_axis < 0:
        n = -n
    img = M @ X0 + t
    d = float(((X0 + img) / 2) @ n)
    return Plane(n.tolist(), d)


def _clamp_tilt(pl: Plane, ref: np.ndarray, max_deg: float, X0: np.ndarray) -> Plane:
    n = pl.n
    ang = np.degrees(np.arccos(np.clip(n @ ref, -1, 1)))
    if ang <= max_deg:
        return pl
    axis = np.cross(ref, n); axis /= np.linalg.norm(axis)
    th = np.radians(max_deg)
    n2 = ref * np.cos(th) + np.cross(axis, ref) * np.sin(th)
    # keep the plane through the same point on it nearest to X0
    p = X0 - pl.signed(X0[None])[0] * n
    return Plane(n2.tolist(), float(p @ n2))


def best_offset(points: np.ndarray, normal: np.ndarray, d0: float, span: float = 15.0, step: float = 0.5) -> float:
    """1-D search of the plane offset (normal fixed) minimising the mirror distance."""
    from scipy.spatial import cKDTree
    tree = cKDTree(points)
    best = (np.inf, d0)
    for d in np.arange(d0 - span, d0 + span + 1e-9, step):
        P = points - 2 * ((points @ normal - d)[:, None]) * normal
        dist, _ = tree.query(P[::4], distance_upper_bound=4.0)
        ok = np.isfinite(dist)
        score = np.mean(np.where(ok, np.minimum(dist, 4.0), 4.0))
        if score < best[0]:
            best = (score, d)
    return float(best[1])


def fit_midsagittal_plane(points: np.ndarray, init: Plane, n_starts: int = 9,
                          schedule=(8.0, 4.0, 2.0, 1.2), verbose: bool = True,
                          max_tilt_deg: float | None = None, start_spread_deg: float = 8.0) -> tuple[Plane, dict]:
    """Multi-start mirror-ICP. points: (N,3) RAS, init normal ~ +x (towards the subject's right).

    Mirror-ICP alone is ill-posed on a near-spherical vault (many planes fit), so when an
    externally aligned frame exists, pass max_tilt_deg to allow only small corrections.
    """
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4.0, max_nn=30))
    rng = np.random.default_rng(0)
    starts = [init]
    for _ in range(n_starts - 1):
        yaw, pitch = np.radians(rng.uniform(-start_spread_deg, start_spread_deg, 2))
        n0 = init.n
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
        n1 = Ry @ Rz @ n0
        starts.append(Plane(n1.tolist(), float(init.d + rng.uniform(-6, 6))))
    best, best_stats = None, None
    X0 = points.mean(0)
    for si, pl in enumerate(starts):
        for thr in schedule:
            src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pl.reflect(points)))
            reg = o3d.pipelines.registration.registration_icp(
                src, tgt, thr, np.eye(4),
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80))
            H, h = pl.reflection_matrix()
            T = reg.transformation
            M = T[:3, :3] @ H
            t = T[:3, :3] @ h + T[:3, 3]
            pl = _plane_from_reflection(M, t, X0, init.n)
            if max_tilt_deg is not None:
                pl = _clamp_tilt(pl, init.n, max_tilt_deg, X0)
        # final evaluation at 1.5 mm
        src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pl.reflect(points)))
        ev = o3d.pipelines.registration.evaluate_registration(src, tgt, 1.5, np.eye(4))
        stats = dict(start=si, fitness=ev.fitness, rmse=ev.inlier_rmse,
                     tilt_deg=float(np.degrees(np.arccos(abs(pl.n @ init.n)))))
        if verbose:
            print(f"  start {si}: overlap {ev.fitness:.3f}  rmse {ev.inlier_rmse:.2f} mm  n={np.round(pl.n, 4)} d={pl.d:.2f}")
        if best is None or ev.fitness > best_stats["fitness"] + 1e-3 or (
                abs(ev.fitness - best_stats["fitness"]) <= 1e-3 and ev.inlier_rmse < best_stats["rmse"]):
            best, best_stats = pl, stats
    # spread of converged solutions = stability indicator
    return best, best_stats


def msp_frame(plane: Plane, anterior_hint=(0, 1, 0)) -> np.ndarray:
    """Orthonormal rows (R, A, S) with R = plane normal."""
    n = plane.n
    A = np.asarray(anterior_hint, float); A = A - (A @ n) * n; A /= np.linalg.norm(A)
    S = np.cross(n, A)
    return np.stack([n, A, S])
