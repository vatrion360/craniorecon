"""Starea unei sesiuni de lucru (fără interfață): craniu + mandibulă, markeri, plane,
zone de excludere, oglindire și articulare. Interfața grafică (gui.py) doar o afișează/editează.

Toate coordonatele interne sunt RAS (x = dreapta, y = anterior, z = superior), mm, obținute din
cadrul fișierelor aliniate (LPS: x = stânga, y = posterior, z = superior).
Mandibula are o poză T (4x4, RAS) aplicată peste poziția din fișier; markerii, planul și
rezultatul oglindirii mandibulei sunt păstrate în poziția din fișier ("local").
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .articulate import Articulator
from .frame import Plane, axes_matrix, best_offset, msp_frame
from .landmarks import (Lever, MarkerSet, fit_plane, mirrored_point_spread, plane_uncertainty, suggest_cranium,
                        suggest_mandible)
from .mandible import condyle_head_centre, condyle_top, keypoints, mirror_x
from .meshio import load_mesh, save_mesh, transformed
from .mirror import mirror_complete, mirror_mesh, provenance_colors
from .voxel import to_mesh

ROOT = Path(__file__).resolve().parents[1]
M_IN_TO_RAS = axes_matrix("-y", "+z")        # aligned file (LPS) -> RAS (= diag(-1,-1,1))


def h(R=None, t=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def apply_T(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


def plane_transform(pl: Plane, T: np.ndarray) -> Plane:
    n = T[:3, :3] @ pl.n
    p = T[:3, :3] @ (pl.d * pl.n) + T[:3, 3]
    return Plane(n.tolist(), float(p @ n))


def _pick(part):
    """Mirrored result if available, otherwise the original mesh."""
    return part.result if part.result is not None else part.mesh


def rot_between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


@dataclass
class Part:
    name: str                          # 'craniu' | 'mandibula'
    mesh: o3d.geometry.TriangleMesh    # full resolution, RAS, local pose
    disp: o3d.geometry.TriangleMesh    # decimated for display / picking
    plane0: Plane
    plane: Plane
    markers: MarkerSet
    exclude: list = field(default_factory=list)       # [(centre(list), radius)]
    result: o3d.geometry.TriangleMesh | None = None    # mirrored completion (local pose), coloured
    plane_report: dict = field(default_factory=dict)
    mirror_stats: dict = field(default_factory=dict)
    source: str | None = None                          # file the mesh was loaded from


DEFAULT_CRANIUM = ROOT / "results/00_aliniat/craniu_aliniat.ply"
DEFAULT_MANDIBLE = ROOT / "results/00_aliniat/mandibula_aliniata.ply"
DEFAULT_PLANE = ROOT / "results/01_craniu/plan_mediosagital_RAS.json"
FRAMES = {"aliniat": M_IN_TO_RAS, "ras": np.eye(3)}
UNITS = {1.0: "mm", 10.0: "cm", 1000.0: "m"}
UNIT_FACTOR = {v: k for k, v in UNITS.items()}
PLAUSIBLE_MM = (25.0, 400.0)      # diagonal of anything from a small cranial fragment to a whole skull


def relocate(path, root: Path = ROOT):
    """A path stored in a saved session, or the same file under `root` if the project folder was moved:
    the part from the last 'results' folder onward is re-rooted at root/results. None stays None."""
    if not path or Path(path).exists():
        return path
    parts = Path(path).parts
    low = [p.lower() for p in parts]
    if "results" in low:
        k = len(low) - 1 - low[::-1].index("results")
        cand = Path(root).joinpath(*parts[k:])
        if cand.exists():
            return str(cand)
    return path


def mesh_diagonal(mesh_or_points) -> float:
    V = np.asarray(mesh_or_points.vertices if hasattr(mesh_or_points, "vertices") else mesh_or_points)
    return float(np.linalg.norm(np.ptp(V, axis=0)))


def detect_units(diag: float) -> tuple:
    """Units whose size in mm is plausible for bone (25–400 mm diagonal). Returns (factor or None, candidates):
    one candidate = unambiguous; several (e.g. 40 → 40 mm fragment or 400 mm skull) = the user must choose."""
    cands = [f for f in (1.0, 10.0, 1000.0) if PLAUSIBLE_MM[0] <= diag * f <= PLAUSIBLE_MM[1]]
    return (cands[0] if len(cands) == 1 else None), cands


def unit_scale(mesh: o3d.geometry.TriangleMesh) -> float:
    """Factor to millimetres from the size of the object; when ambiguous, the reading that gives a size closest
    to a typical skull (~220 mm diagonal). The GUI asks instead of guessing (detect_units)."""
    d = mesh_diagonal(mesh)
    f, cands = detect_units(d)
    if f is not None:
        return f
    pool = cands or [1.0, 10.0, 1000.0]
    return min(pool, key=lambda c: abs(np.log(max(d * c, 1e-9) / 220.0)))


def auto_align(mesh_mm: o3d.geometry.TriangleMesh, log=print, n_pts=6000):
    """Rigid pose that puts a (possibly partial) skull, in mm, into the anatomical frame of the statistical
    model (x = right, y = anterior, z = superior, MSP ~ x = 0). Multi-start ICP from 84 orientations (octahedral +
    icosahedral rotation groups); score = 70th percentile of the specimen-to-model distance, so a partial
    specimen is not penalised for what it lacks. Returns (4x4, info)."""
    from scipy.spatial.transform import Rotation as Rot
    from .ssm import load_model, require_usable_model, to_mesh
    require_usable_model()
    ssm = load_model(kernel=False)                       # only the mean is used
    tgt_mesh = to_mesh(ssm.mean.reshape(-1, 3), ssm.F)
    tgt = tgt_mesh.sample_points_uniformly(30000)
    scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(tgt_mesh))
    P = np.asarray(mesh_mm.sample_points_uniformly(n_pts).points)
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    c, Mc = P.mean(0), np.asarray(tgt.points).mean(0)
    est = o3d.pipelines.registration.TransformationEstimationPointToPoint(False)
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40)
    best = (np.inf, None)
    rots = np.concatenate([Rot.create_group("O").as_matrix(), Rot.create_group("I").as_matrix()])
    for R0 in rots:
        T = h(R0, Mc - R0 @ c)
        for thr in (40.0, 20.0, 10.0):
            T = o3d.pipelines.registration.registration_icp(src, tgt, thr, T, est, crit).transformation
        Q = P @ T[:3, :3].T + T[:3, 3]
        score = float(np.percentile(scene.compute_distance(o3d.core.Tensor(Q.astype(np.float32))).numpy(), 70))
        if score < best[0]:
            best = (score, T)
    T = best[1]
    for thr in (8.0, 4.0):                       # refine with scale (other individual), keep the real size
        T = o3d.pipelines.registration.registration_icp(
            src, tgt, thr, T, o3d.pipelines.registration.TransformationEstimationPointToPoint(True), crit).transformation
    s = float(np.cbrt(np.linalg.det(T[:3, :3])))
    A = h(T[:3, :3] / s, T[:3, 3] / s)
    Q = P @ A[:3, :3].T + A[:3, 3]
    d = scene.compute_distance(o3d.core.Tensor((Q * s).astype(np.float32))).numpy()
    info = dict(potrivire_p70_mm=round(float(np.percentile(d, 70)), 2), scara_fata_de_model=round(s, 3))
    log(f"aliniere automată: potrivire pe model {info['potrivire_p70_mm']} mm (p70), mărime față de model ×{1 / s:.2f}"
        + (" – NESIGURĂ, verifică orientarea" if info["potrivire_p70_mm"] > 4.0 else ""))
    return A, info


def input_transform(raw: o3d.geometry.TriangleMesh, frame, log=print, units=None):
    """4x4 from the file's coordinates to the session world (RAS, mm). frame: 'aliniat' | 'ras' | 'auto' |
    a 4x4 matrix (a saved session). units: 'mm' | 'cm' | 'm' as confirmed by the user, or None = detect."""
    if not isinstance(frame, str):
        return np.asarray(frame, float), {}
    s = UNIT_FACTOR[units] if units in UNIT_FACTOR else unit_scale(raw)
    if units not in UNIT_FACTOR:
        log(f"unități detectate: {UNITS[s]} (diagonala fișierului {mesh_diagonal(raw):.4g})")
    if s != 1.0:
        log(f"unități: {UNITS[s]} → convertit în mm (fișierele salvate revin în {UNITS[s]})")
    if frame in FRAMES:
        return h(FRAMES[frame] * s), {"unitate": UNITS[s]}
    m = o3d.geometry.TriangleMesh(raw); m.scale(s, center=np.zeros(3))
    A, info = auto_align(m, log)
    return A @ h(np.eye(3) * s), dict(info, unitate=UNITS[s])


def read_mesh(path, T) -> o3d.geometry.TriangleMesh:
    """Mesh file -> session world (RAS, mm) with the 4x4 input transform T."""
    m = load_mesh(path)
    m.transform(np.asarray(T, float))
    m.compute_vertex_normals()
    return m


def is_project_specimen(S) -> bool:
    src = S.parts["craniu"].source
    return bool(src) and Path(src).resolve() == DEFAULT_CRANIUM.resolve()


def specimen_dir(S, base, project_sub="") -> Path:
    """Per-specimen output folder: base/<cranium file stem>; the project's own specimen keeps its historical
    folder (base/project_sub), so earlier results stay where the documentation says they are."""
    base = Path(base)
    if is_project_specimen(S):
        return base / project_sub if project_sub else base
    return base / "specimene" / Path(S.parts["craniu"].source).stem


class Session:
    """cranium_path / mandible_path None + defaults=True: the project's specimen (results/00_aliniat), as the
    command-line tools expect. defaults=False (the GUI): only what is given; the mandible is optional."""

    def __init__(self, cranium_path=None, mandible_path=None, stage1_plane=None, log=print, frame="aliniat",
                 defaults=True, units=None):
        self.log = log
        if defaults:
            cranium_path = cranium_path or DEFAULT_CRANIUM
            mandible_path = mandible_path or DEFAULT_MANDIBLE
        if cranium_path is None:
            raise ValueError("lipsește craniul")
        same_specimen = Path(cranium_path).resolve() == DEFAULT_CRANIUM.resolve()
        # the stage-1 plane is in the 'aliniat' RAS frame: valid only when this session uses that frame
        aliniat = (frame == "aliniat") if isinstance(frame, str) else np.allclose(np.asarray(frame, float), h(M_IN_TO_RAS))
        stage1_plane = stage1_plane or (DEFAULT_PLANE if same_specimen and aliniat else None)
        self.frame = frame if isinstance(frame, str) else "matrice"
        raw = load_mesh(cranium_path)
        self.T_in, self.align_info = input_transform(raw, frame, log, units)   # file coordinates -> RAS mm
        cr = o3d.geometry.TriangleMesh(raw); cr.transform(self.T_in); cr.compute_vertex_normals()
        if stage1_plane is not None and Path(stage1_plane).exists():
            p0 = Plane.load(stage1_plane)
        else:                                   # aligned file: MSP ~ x = const, best mirror offset
            P = np.asarray(cr.simplify_quadric_decimation(300000).sample_points_uniformly(80000).points)
            p0 = Plane([1, 0, 0], best_offset(P, np.array([1.0, 0, 0]), float(np.median(P[:, 0]))))
        self.parts = {"craniu": self._new_part("craniu", cr, p0, cranium_path)}
        if mandible_path is not None:
            self.parts["mandibula"] = self._new_part("mandibula", read_mesh(mandible_path, self.T_in), p0, mandible_path)
        self.T_mand = np.eye(4)         # current pose of the mandible (RAS)
        self._art = None                # cached Articulator (built in the cranial anatomic frame)
        self.cond_local = None          # condyle top of the preserved hemi-mandible (local pose)
        self._cc_auto = None            # (condylar head centre, side) computed from the mandible mesh (local)
        self.segments = {}              # part -> segment.SegmentSet (labels on Part.disp faces)

    def _new_part(self, name, m, p0, path):
        P = Part(name, m, self._disp(m, 700000 if name == "craniu" else 250000), p0, Plane(p0.normal, p0.d),
                 MarkerSet.empty(name))
        P.source = str(path)
        return P

    @property
    def has_mandible(self) -> bool:
        return "mandibula" in self.parts

    @staticmethod
    def _disp(m, n):
        d = m.simplify_quadric_decimation(n) if len(m.triangles) > n else o3d.geometry.TriangleMesh(m)
        d.compute_vertex_normals()
        return d

    def import_part(self, part: str, path, frame="sesiune"):
        """Replace (or add) the cranium or the mandible from a mesh file (e.g. a completed skull).
        frame = 'aliniat' (same frame as CRANIU-ALINIAT.PLY, LPS) or 'ras'. The mesh is taken exactly
        where the file puts it: an imported mandible gets an identity pose. Markers, plane and exclusion
        zones are kept (same specimen, same frame); a previous mirrored result is dropped.
        frame 'sesiune' (default): the same file coordinates as the open specimen."""
        m = read_mesh(path, self.T_in if frame == "sesiune" else input_transform(load_mesh(path), frame, self.log)[0])
        if part not in self.parts:
            p0 = self.parts["craniu"].plane0
            self.parts[part] = self._new_part(part, m, p0, path)
        P = self.parts[part]
        P.mesh, P.disp, P.result, P.mirror_stats = m, self._disp(m, 700000 if part == "craniu" else 250000), None, {}
        if part in self.segments:                         # carry the segments over to the new surface
            from .segment import SegmentSet
            old, new = self.segments[part], SegmentSet(part, P.disp)
            d, i = cKDTree(old.C).query(new.C)
            new.labels = np.where(d < 2.0, old.labels[i], 0).astype(np.int16); new.segs = old.segs
            self.segments[part] = new
        P.source = str(path)
        for a in ("_disp_pv", "_res_disp", "_res_src"):          # display caches of the GUI
            P.__dict__.pop(a, None)
        if part == "mandibula":
            self.T_mand = np.eye(4); self.cond_local = None; self._cc_auto = None
        self._art = None
        return {"triunghiuri": len(m.triangles), "culori": m.has_vertex_colors()}

    @staticmethod
    def sources_of(folder):
        """(cranium, mandible, frame) a saved session was made from: sesiune.json, or – for sessions saved
        before it existed inside this project – the project's specimen. Paths that no longer exist (the
        project folder was moved) are looked up again under this project's results/ folder."""
        f = Path(folder) / "sesiune.json"
        if f.exists():
            d = json.load(open(f, encoding="utf-8"))
            return (relocate(d.get("craniu")), relocate(d.get("mandibula")),
                    d.get("T_intrare_4x4") or d.get("cadru", "aliniat"))
        if Path(folder).resolve().is_relative_to(ROOT.resolve()) and DEFAULT_CRANIUM.exists():
            return str(DEFAULT_CRANIUM), str(DEFAULT_MANDIBLE) if DEFAULT_MANDIBLE.exists() else None, "aliniat"
        return None, None, "aliniat"

    # ------------------------------------------------------------------ markers / planes
    def suggest(self, part: str) -> list:
        p = self.parts[part]
        f = suggest_cranium if part == "craniu" else suggest_mandible
        keys = f(p.mesh, p.plane, p.markers)
        if part == "mandibula":                  # condylar head centre of the preserved side (pairs with the fossa)
            c, side, _ = self.condyle_centre_local(auto_only=True)
            m = p.markers.get(f"cc_{'dr' if side > 0 else 'st'}")
            if m is not None and m.source != "manual" and not p.markers.in_round:
                m.pos, m.source, m.active, m.samples = c.tolist(), "auto", True, []
                keys.append(m.key)
        return keys

    def condyle_centre_local(self, auto_only=False) -> tuple:
        """Condylar head centre of the preserved side, mandible local coordinates: the 'cc' marker if placed and
        active, else computed from the mesh (condyle_head_centre). Returns (point, side +1 right / -1 left, source)."""
        p = self.parts["mandibula"]
        if not auto_only:
            for m in p.markers.placed():
                if m.code == "cc":
                    return np.asarray(m.pos, float), (1.0 if m.side == "dr" else -1.0), m.source or "manual"
        if self._cc_auto is None:
            P = np.asarray(p.mesh.sample_points_uniformly(120000).points)
            kp = keypoints(P)
            c = condyle_head_centre(P, kp)
            # side relative to the plane's normal (+x = right): geometric, so it agrees with the plane fit's sign
            sd = float(p.plane0.signed(c[None])[0])
            self._cc_auto = (c, float(np.sign(sd)) if abs(sd) > 5 else (1.0 if kp.side == "dreapta" else -1.0))
        return self._cc_auto[0], self._cc_auto[1], "auto"

    def fossa_info(self) -> dict | None:
        """Distance of the fossa-centre markers ('fg', cranium) from the cranial plane: the half-width the
        mirrored mandible must have. One fossa is enough; with both, h is their mean and asym_mm their difference."""
        pc = self.parts["craniu"]
        hs = {m.side: abs(float(pc.plane.signed(np.asarray(m.pos, float)[None])[0]))
              for m in pc.markers.placed() if m.code == "fg"}
        if not hs:
            return None
        return dict(h_mm=float(np.mean(list(hs.values()))), h_st_mm=hs.get("st"), h_dr_mm=hs.get("dr"),
                    asym_mm=(hs["dr"] - hs["st"]) if len(hs) == 2 else None, n=len(hs))

    def _far_point(self, part):
        """Point whose mirror image measures the plane's uncertainty: the condylar head centre (mandible), or the
        bone point farthest from the plane (cranium)."""
        p = self.parts[part]
        if part == "mandibula":
            return self.condyle_centre_local()[0], "condil (centrul capului)"
        V = np.asarray(p.disp.vertices)
        return V[np.argmax(np.abs(p.plane.signed(V)))], "punctul cel mai lateral"

    def fit(self, part: str, use_prior=True, use_fossae=False, sigma_h=1.8, unc_n=200) -> dict:
        """Plane from the markers. Mandible + use_fossae: the condylar head centre must lie at the fossae's
        distance from the cranial plane (Lever, sigma_h mm); the prior then no longer pulls the plane.
        The report adds the plane's random uncertainty (Monte Carlo; noise = the pooled SD of repeated blind
        placements, else 0.5 mm assumed) and, for the mandible, how far the mirrored condyle moves between the
        markers-only plane with and without the prior: a large value means the markers do not fix the plane
        and the (arbitrary) initial plane did."""
        p = self.parts[part]
        if p.markers.in_round:
            raise ValueError("Rundă de plasare deschisă: închide-o sau anuleaz-o întâi.")
        prior = p.plane0 if use_prior else None
        levers, extra = [], {}
        if part == "mandibula" and use_fossae:
            fi = self.fossa_info()
            if fi is None:
                raise ValueError("Plasează pe craniu centrul fosei mandibulare (fg), măcar pe o parte, "
                                 "apoi recalculează planul craniului dacă e cazul.")
            c, side, src = self.condyle_centre_local()
            levers = [Lever(c, side, fi["h_mm"], float(sigma_h), "condil–fosă")]
            extra["fose"] = dict(fi, sigma_h_mm=float(sigma_h), condil_sursa=src, latime_condili_mm=2 * fi["h_mm"])
        plane, rep = fit_plane(p.markers, prior=prior, levers=levers)
        rep["prior_used"] = bool(prior is not None and not levers)
        far, far_label = self._far_point(part)
        if part == "mandibula":
            try:
                with_prior, _ = fit_plane(p.markers, prior=p.plane0)
                without, rep0 = fit_plane(p.markers, prior=None)
                rep["sensibilitate_prior_mm"] = float(mirrored_point_spread([without], with_prior, far)[0])
                if levers:
                    # what the fossae changed (vs. the same fit without them) and what they cost the markers.
                    # Not a check of h: with symphysis-only markers a wrong h is absorbed by turning the plane at
                    # almost no RMS cost; only fg asymmetry or a real bilateral pair can contradict it
                    base = with_prior if use_prior else without
                    rep["fata_de_markeri"] = dict(
                        unghi_deg=float(np.degrees(np.arccos(np.clip(abs(plane.n @ base.n), -1, 1)))),
                        condil_mm=float(mirrored_point_spread([plane], base, far)[0]),
                        rms_markeri_singuri_mm=float(rep0["rms_mm"]),
                        rms_crestere_mm=float(rep["rms_mm"] - rep0["rms_mm"]))
            except ValueError:
                pass
            rep["latime_condili_mm"] = float(2 * abs(plane.signed(np.asarray(far)[None])[0]))
        sp = p.markers.spread()
        sigma = sp["sigma_mm"] or 0.5
        unc = plane_uncertainty(p.markers, plane, far, sigma, prior=prior, levers=levers, n=unc_n)
        rep["incertitudine"] = dict(unc, punct=far_label, pooled_sd_mm=sp["pooled_sd_mm"],
                                    sigma_sursa="plasări repetate" if sp["sigma_mm"] else "presupus (o singură plasare)")
        rep.update(extra)
        p.plane, p.plane_report = plane, rep
        return rep

    def reset_plane(self, part: str):
        p = self.parts[part]
        p.plane = Plane(p.plane0.normal, p.plane0.d); p.plane_report = {}

    def mirror_preview(self, part: str) -> o3d.geometry.TriangleMesh:
        p = self.parts[part]
        return mirror_mesh(p.disp, p.plane)

    # ------------------------------------------------------------------ mirroring
    def run_mirror(self, part: str, spacing=None, t_core=None, radial_tol=None, midline_bridge=3.0):
        p = self.parts[part]
        if part == "craniu":
            kw = dict(spacing=spacing or 0.4, t_core=t_core or 3.0, radial_tol=7.0 if radial_tol is None else radial_tol)
        else:
            kw = dict(spacing=spacing or 0.3, t_core=t_core or 2.5, grow=3.5, min_core_mm3=20.0,
                      radial_tol=0.0 if radial_tol is None else radial_tol)
        res = mirror_complete(p.mesh, p.plane, exclude=p.exclude, midline_bridge=midline_bridge, **kw)
        full = to_mesh(res.result, res.grid, sigma_vox=0.6)
        lab, col = provenance_colors(full, p.mesh)
        full.vertex_colors = o3d.utility.Vector3dVector(col)
        p.result, p.mirror_stats = full, res.stats
        self._art = None
        return res.stats

    # ------------------------------------------------------------------ articulation
    def cranial_frame(self) -> np.ndarray:
        """4x4 RAS -> cranial anatomic frame (x = MSP normal, origin on the plane)."""
        pl = self.parts["craniu"].plane
        F = msp_frame(pl)
        return h(F, -F @ (pl.d * pl.n))

    def condyle_world(self) -> np.ndarray:
        if self.cond_local is None:
            P = np.asarray(self.parts["mandibula"].mesh.sample_points_uniformly(60000).points)
            self.cond_local = condyle_top(P, keypoints(P))
        return apply_T(self.T_mand, self.cond_local[None])[0]

    def mandible_plane_world(self) -> Plane:
        return plane_transform(self.parts["mandibula"].plane, self.T_mand)

    def align_planes(self) -> dict:
        """Rigid motion making the mandible's symmetry plane coincide with the cranial MSP
        (minimal rotation about the condyle + shift along the normal)."""
        pc = self.parts["craniu"].plane
        pm = self.mandible_plane_world()
        piv = self.condyle_world()
        R = rot_between(pm.n, pc.n)
        Ta = h(R, piv - R @ piv)
        pm2 = plane_transform(pm, Ta)
        Ta = h(None, (pc.d - pm2.d) * pc.n) @ Ta
        self.T_mand = Ta @ self.T_mand
        ang = float(np.degrees(np.arccos(np.clip(pm.n @ pc.n, -1, 1))))
        return dict(rotation_deg=ang, shift_mm=float(pc.d - pm2.d))

    def _articulator(self):
        """Articulator in the cranial frame, with the mandible at the CURRENT pose as reference."""
        F = self.cranial_frame()
        cr = _pick(self.parts["craniu"])
        md = _pick(self.parts["mandibula"])
        key = (id(cr), id(md), tuple(np.round(F, 6).ravel()))
        if self._art is None or self._art[0] != key:
            crA = o3d.geometry.TriangleMesh(cr); crA.transform(F); crA.compute_vertex_normals()
            mdA = o3d.geometry.TriangleMesh(md); mdA.transform(F @ self.T_mand); mdA.compute_vertex_normals()
            A = Articulator(mdA, crA)
            self._art = (key, A, self.T_mand.copy())
        return self._art

    def _x_of_current(self):
        key, A, Tref = self._articulator()
        F = self.cranial_frame()
        Trel = F @ self.T_mand @ np.linalg.inv(Tref) @ np.linalg.inv(F)
        R = Trel[:3, :3]; t = Trel[:3, 3] - (A.c - R @ A.c)
        return A, np.concatenate([Rotation.from_matrix(R).as_rotvec(), t])

    def occlusion_report(self) -> dict:
        A, x = self._x_of_current()
        C = A.apply(x, A.cusps); C = np.vstack([C, mirror_x(C)])
        d, i = A.utree.query(C, distance_upper_bound=12.0)
        ok = np.isfinite(d)
        s = np.einsum("ij,ij->i", C[ok] - A.UX[i[ok]], A.UN[i[ok]])
        o, pen, sym = A.terms(x)
        cond = apply_T(self.cranial_frame(), self.condyle_world()[None])[0]
        return dict(contact_fraction_lt_0_5mm=float(np.mean(np.abs(s) < 0.5)) if len(s) else 0.0,
                    closest_gap_p10_mm=float(np.percentile(s, 10)) if len(s) else np.nan,
                    penetration_fraction=float(np.mean(s < -0.3)) if len(s) else 0.0,
                    penetration_max_mm=float(max(0.0, -s.min())) if len(s) else 0.0,
                    occlusion_term=float(o), penetration_term=float(pen),
                    condyle_lateral_mm=float(cond[0]), condyle_anterior_mm=float(cond[1]), condyle_superior_mm=float(cond[2]))

    def auto_close(self) -> dict:
        A, x0 = self._x_of_current()
        F = self.cranial_frame()
        cond = apply_T(F, self.condyle_world()[None])[0]
        # current pose relative to the articulator reference
        Rcur = Rotation.from_rotvec(x0[:3]).as_matrix()
        # work on the current pose: shift points to the current pose first
        Tcur = h(Rcur, A.c - Rcur @ A.c + x0[3:])
        A2 = Articulator.__new__(Articulator); A2.__dict__.update(A.__dict__)
        A2.P = apply_T(Tcur, A.P); A2.c = A2.P.mean(0); A2.cusps = apply_T(Tcur, A.cusps)
        A2.body_pts = apply_T(Tcur, A.body_pts); A2.sym_pts = apply_T(Tcur, A.sym_pts)
        from scipy.spatial import cKDTree
        A2.tree_local = cKDTree(A2.P)
        res = A2.close_jaw(cond, lateral=(-0.5, 0.5), max_tilt_deg=0.5)
        Tc = res.pop("T")                                  # in the anatomic frame
        self.T_mand = np.linalg.inv(F) @ Tc @ F @ self.T_mand
        return res

    def nudge(self, hinge_deg=0.0, ap_mm=0.0, vert_mm=0.0, lat_mm=0.0, roll_deg=0.0):
        """Manual adjustment in the cranial frame: rotation about the transverse axis through
        the condyle (positive = closing), roll about the antero-posterior axis through the midline at
        condyle height (positive = LEFT side down, right side up), translations (anterior, superior, right)."""
        F = self.cranial_frame(); Fi = np.linalg.inv(F)
        c = apply_T(F, self.condyle_world()[None])[0]
        R = Rotation.from_euler("x", hinge_deg, degrees=True).as_matrix()
        Tl = h(R, c - R @ c + np.array([lat_mm, ap_mm, vert_mm]))
        if roll_deg:
            p = np.array([0.0, c[1], c[2]])
            Rr = Rotation.from_euler("y", -roll_deg, degrees=True).as_matrix()   # +y rotation raises the left side
            Tl = h(Rr, p - Rr @ p) @ Tl
        self.T_mand = Fi @ Tl @ F @ self.T_mand

    # ------------------------------------------------------------------ loading a saved session
    def load_saved(self, folder) -> list:
        """Restore markers, planes, exclusion zones, mandible pose and (if present) mirrored results."""
        folder = Path(folder); done = []
        Mi = self.T_in
        art = folder / "articulare.json"
        if art.exists():
            self.T_mand = np.array(json.load(open(art))["T_mandibula_RAS_4x4"]); done.append("poza mandibulei")
        for name, p in self.parts.items():
            mk, pl = folder / f"markeri_{name}.json", folder / f"plan_{name}.json"
            if mk.exists():
                p.markers = MarkerSet.load(mk); done.append(f"markeri {name}")
            if pl.exists():
                d = json.load(open(pl, encoding="utf-8"))
                p.plane = Plane(d["plane_RAS"]["normal"], d["plane_RAS"]["d"])
                if "plane_initial_RAS" in d:        # the prior of the saved fit (else recomputed from a random
                    p.plane0 = Plane(d["plane_initial_RAS"]["normal"], d["plane_initial_RAS"]["d"])   # sample)
                p.plane_report = d.get("report", {}); p.exclude = [tuple(e) for e in d.get("exclude", [])]
                p.mirror_stats = d.get("mirror_stats", {}); done.append(f"plan {name}")
            res = folder / f"{name}_cadru_aliniat.ply"
            if res.exists():
                m = o3d.io.read_triangle_mesh(str(res))
                if m.has_vertex_colors():               # coloured = mirrored result
                    m.transform(Mi)
                    if name == "mandibula":
                        m.transform(np.linalg.inv(self.T_mand))   # saved posed -> local
                    m.compute_vertex_normals(); p.result = m; done.append(f"rezultat {name}")
        from .segment import SegmentSet
        for name, p in self.parts.items():
            ss = SegmentSet.load(folder, name, p.disp)
            if ss is not None:
                self.segments[name] = ss; done.append(f"segmente {name}")
        self._art = None
        return done

    # ------------------------------------------------------------------ saving
    def save(self, out_dir=None) -> Path:
        out = Path(out_dir or ROOT / "results/03_gui"); out.mkdir(parents=True, exist_ok=True)
        Minv = np.linalg.inv(self.T_in)                 # RAS mm -> the input files' coordinates and units
        for name, p in self.parts.items():
            p.markers.save(out / f"markeri_{name}.json")
            p.markers.to_fcsv(out / f"markeri_{name}_RAS.fcsv",
                              None if name == "craniu" else self.T_mand)
            json.dump({"plane_RAS": {"normal": p.plane.normal, "d": p.plane.d},
                       "plane_initial_RAS": {"normal": p.plane0.normal, "d": p.plane0.d},
                       "report": p.plane_report, "exclude": p.exclude, "mirror_stats": p.mirror_stats},
                      open(out / f"plan_{name}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        cr = _pick(self.parts["craniu"])
        meshes = [("craniu", cr)]
        if self.has_mandible:
            md = o3d.geometry.TriangleMesh(_pick(self.parts["mandibula"])); md.transform(self.T_mand)
            meshes.append(("mandibula", md))
        for nm, m in meshes:
            mi = o3d.geometry.TriangleMesh(m); mi.transform(Minv); save_mesh(mi, out / f"{nm}_cadru_aliniat.ply")
        if self.has_mandible:
            comb = o3d.geometry.TriangleMesh(cr) + meshes[1][1]; comb.transform(Minv)
            save_mesh(comb, out / "CRANIU_MANDIBULA_cadru_aliniat.ply")
        for ss in self.segments.values():
            ss.save(out)
        json.dump({"craniu": self.parts["craniu"].source,
                   "mandibula": self.parts["mandibula"].source if self.has_mandible else None, "cadru": self.frame,
                   "T_intrare_4x4": self.T_in.tolist(), "aliniere": self.align_info},
                  open(out / "sesiune.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        json.dump({"T_mandibula_RAS_4x4": self.T_mand.tolist(),
                   "T_mandibula_cadru_aliniat_4x4": (Minv @ self.T_mand @ self.T_in).tolist()},
                  open(out / "articulare.json", "w"), indent=1)
        return out
