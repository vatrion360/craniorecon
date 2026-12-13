"""Analiză antropologică asistată, DOAR pe osul original (scanarea), fără nimic reconstruit:

1. **Etichetarea oaselor** – atlasul BodyParts3D (oase individuale) se deformează pe forma medie a modelului
   statistic (o singură dată pe referință); fiecare vertex al modelului primește osul. Modelul potrivit pe
   specimen are aceeași topologie, deci etichetele trec direct pe specimen.
2. **Inventar** (câmpurile Osteoware, coduri Buikstra & Ubelaker): ce fracțiune din suprafața fiecărui os
   (al modelului potrivit) e acoperită de osul original.
3. **Screening** pe suprafața calotei:
   - abateri locale de la suprafața netedă (cuadrică pe un inel 5–15 mm): depresiuni, elevații, șanțuri;
   - rugozitate fină (~1 mm): zone poroase / erodate;
   - margini de fractură (benzile care unesc tabla externă de cea internă): lungime, grosime, unghi, rugozitate.
   Rezultatele sunt **candidați pentru expert**, nu diagnostice. Fără culoare, criteriile cromatice ale
   tafonomiei (colorația marginilor) nu se pot evalua.

Cadrul de lucru: cadrul cranian (x = dreapta, y = anterior, z = superior, planul mediosagital la x = 0).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .osteoware import BONE_CODES, INV_FIELDS, completeness_code

ROOT = Path(__file__).resolve().parents[1]
from .paths import BP3D  # noqa: E402
OUT = ROOT / "results/10_raport"

BONES = ["frontal", "parietal", "occipital", "temporal", "sfenoid", "zigomatic", "maxilar", "palatin", "nazal",
         "lacrimal", "vomer"]
BONE_RO = {"frontal": "frontal", "parietal": "parietal", "occipital": "occipital", "temporal": "temporal",
           "sfenoid": "sfenoid", "zigomatic": "zigomatic", "maxilar": "maxilar", "palatin": "palatin",
           "nazal": "nazal", "lacrimal": "lacrimal", "vomer": "vomer"}
_BP_NAME = {"frontal bone": "frontal", "parietal bone": "parietal", "occipital bone": "occipital",
            "temporal bone": "temporal", "sphenoid bone": "sfenoid", "zygomatic bone": "zigomatic",
            "maxilla": "maxilar", "palatine bone": "palatin", "nasal bone": "nazal", "lacrimal bone": "lacrimal",
            "vomer": "vomer"}
PAIRED = {"parietal", "temporal", "zigomatic", "maxilar", "palatin", "nazal", "lacrimal"}


def side_of(x: np.ndarray, mid=4.0) -> np.ndarray:
    """'dr' / 'st' / 'median' from the cranial x coordinate."""
    return np.where(x > mid, "dr", np.where(x < -mid, "st", "median"))


# ---------------------------------------------------------------------------- 1. bone labels
def load_atlas():
    """BodyParts3D skull bones in cranial-frame orientation (BP3D: x = left, y = posterior -> flip x, y)."""
    man = json.load(open(BP3D / "manifest.json", encoding="utf-8"))
    names = {}
    for c in man["concepts"]:
        names.setdefault(c["element file id"], c["name"])
    Vs, Fs, labs, off = [], [], [], 0
    for fid, nm in sorted(names.items()):
        if nm not in _BP_NAME:
            continue
        m = o3d.io.read_triangle_mesh(str(BP3D / "skull" / f"{fid}.obj"))
        V = np.asarray(m.vertices) * np.array([-1.0, -1.0, 1.0])
        F = np.asarray(m.triangles)[:, ::-1] + off            # the x, y flip keeps handedness (det = +1)
        Vs.append(V); Fs.append(F); labs.append(np.full(len(V), BONES.index(_BP_NAME[nm]))); off += len(V)
    return np.vstack(Vs), np.vstack(Fs), np.concatenate(labs)


def bone_labels(ssm=None, force=False, log=print) -> np.ndarray:
    """Bone index (into BONES, -1 = unknown) for each vertex of the statistical model of the active reference."""
    from .ssm import load_model, nonrigid_icp, ref_dir, require_usable_model, to_mesh
    require_usable_model()                                 # also for cached labels: they come from that model
    f = ref_dir() / "etichete_oase.npz"
    if f.exists() and not force:
        return np.load(f)["labels"]
    ssm = ssm or load_model(kernel=False)                  # only the mean is used
    M = ssm.mean.reshape(-1, 3); target = to_mesh(M, ssm.F)
    Va, Fa, la = load_atlas()
    # similarity: vault-top centroids + scale from the vault extent, then ICP with scaling (atlas -> model)
    vt = lambda Q: Q[Q[:, 2] > Q[:, 2].max() - 60]
    s0 = np.ptp(vt(M)[:, :2], 0).mean() / np.ptp(vt(Va)[:, :2], 0).mean()
    T = np.eye(4); T[:3, :3] *= s0; T[:3, 3] = vt(M).mean(0) - s0 * vt(Va).mean(0)
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Va))
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(M))
    for thr in (20.0, 10.0, 5.0):
        T = o3d.pipelines.registration.registration_icp(
            src, tgt, thr, T, o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60)).transformation
    Vs = Va @ T[:3, :3].T + T[:3, 3]
    log("atlas BodyParts3D: deformare nerigidă pe forma medie a modelului…")
    Vd, st = nonrigid_icp(Vs, Fa, target)
    d, i = cKDTree(Vd).query(M)
    labels = np.where(d < 6.0, la[i], -1)
    np.savez_compressed(f, labels=labels, names=np.array(BONES), atlas_fit=json.dumps(st))
    log(f"etichete oase: {np.mean(labels >= 0) * 100:.0f}% din model etichetat (potrivire atlas mediană "
        f"{st['fit_median']:.2f} mm)")
    return labels


# ---------------------------------------------------------------------------- inputs
def original_meshes(S):
    """The specimen's bone as opened in the session (the imported files, never the mirrored / completed
    results) in the session world frame (RAS); the mandible, if any, in its current pose."""
    out = {"craniu": o3d.geometry.TriangleMesh(S.parts["craniu"].mesh)}
    if "mandibula" in S.parts:
        out["mandibula"] = o3d.geometry.TriangleMesh(S.parts["mandibula"].mesh); out["mandibula"].transform(S.T_mand)
    return out


def report_dir(S) -> Path:
    """One report folder per specimen: results/10_raport/<cranium file name>."""
    src = S.parts["craniu"].source
    return OUT / (Path(src).stem if src else "specimen")


def fitted_model(S, cran_c: o3d.geometry.TriangleMesh, log=print):
    """Statistical model fitted on the specimen (observed bone: mirrored result if available, else original)."""
    from .ssm import fit_partial, load_model, observed_points, require_usable_model
    require_usable_model()
    ssm = load_model(kernel=False)      # the PCA model: the labels and the departure screening were checked with it
    base = S.parts["craniu"].result if S.parts["craniu"].result is not None else None
    obs = cran_c
    if base is not None:
        obs = o3d.geometry.TriangleMesh(base); obs.transform(S.cranial_frame())
    P, N = observed_points(obs)
    X, _, info = fit_partial(ssm, P, N, sigma=2.0, log=lambda *a: None)
    log(f"model potrivit pe specimen: rezidual median {info.get("resid_median", 0):.2f} mm")
    return ssm, X, info


# ---------------------------------------------------------------------------- geometry helpers
def vertex_area(V, F):
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    return np.bincount(F.ravel(), np.repeat(a / 3, 3), len(V))


def local_roughness(Vfull: np.ndarray, tree: cKDTree, centres: np.ndarray, k=48, chunk=40000) -> np.ndarray:
    """Std of the residual to the local plane (k nearest scan vertices, ~1 mm radius at this resolution)."""
    out = np.empty(len(centres))
    for s in range(0, len(centres), chunk):
        _, idx = tree.query(centres[s:s + chunk], k=k)
        Q = Vfull[idx]; Q = Q - Q.mean(1, keepdims=True)
        C = np.einsum("nki,nkj->nij", Q, Q) / k
        out[s:s + chunk] = np.sqrt(np.maximum(np.linalg.eigvalsh(C)[:, 0], 0))
    return out


def quadric_height(P: np.ndarray, N: np.ndarray, centres: np.ndarray, cn: np.ndarray, r_in=5.0, r_out=15.0,
                   min_pts=60) -> np.ndarray:
    """Height (mm, + = outward) of each centre above the quadric fitted on the annulus r_in..r_out of the
    surrounding outer-table points: features smaller than ~2*r_in show up entirely."""
    tree = cKDTree(P)
    h = np.full(len(centres), np.nan)
    lists = tree.query_ball_point(centres, r_out)
    for i, (c, n, ids) in enumerate(zip(centres, cn, lists)):
        if len(ids) < min_pts:
            continue
        Q = P[ids] - c
        ok = (N[ids] @ n) > 0.6                                   # same sheet (no inner table / other side)
        r = np.linalg.norm(Q - np.outer(Q @ n, n), axis=1)
        ok &= (r > r_in)
        if ok.sum() < min_pts:
            continue
        Q = Q[ok]
        a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); a /= np.linalg.norm(a); b = np.cross(n, a)
        u, v, w = Q @ a, Q @ b, Q @ n
        A = np.stack([u * u, u * v, v * v, u, v, np.ones_like(u)], 1)
        coef, *_ = np.linalg.lstsq(A, w, rcond=None)
        h[i] = -coef[5]                                            # centre is at w = 0; surface at w = f
    return h


def cluster_points(P: np.ndarray, link=3.5, min_n=3):
    if len(P) == 0:
        return []
    pairs = cKDTree(P).query_pairs(link, output_type="ndarray")
    A = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
    n, lab = connected_components(A, directed=False)
    return [np.flatnonzero(lab == k) for k in range(n) if (lab == k).sum() >= min_n]


def extent(P: np.ndarray, pad=0.0):
    """Lengths of the two main axes (mm) of a point cluster on the surface."""
    if len(P) < 3:
        return 2 * pad, 2 * pad
    Q = P - P.mean(0)
    _, _, Vt = np.linalg.svd(Q, full_matrices=False)
    e = np.ptp(Q @ Vt[:2].T, 0)
    return float(e[0] + 2 * pad), float(e[1] + 2 * pad)


def thickness_by_bone(thick, bone):
    out = {}
    for i, b in enumerate(BONES):
        t = thick[(bone == i) & np.isfinite(thick)]
        if len(t) > 300:
            out[b] = dict(mediana=round(float(np.median(t)), 1), p90=round(float(np.percentile(t, 90)), 1), n=int(len(t)))
    return out


# ---------------------------------------------------------------------------- 2. inventory
def inventory(cran_c, mand_c, X, F, labels, mand_plane_c, log=print) -> list[dict]:
    """Per Osteoware field: % of the bone's model surface covered by original bone (≤ 3 mm)."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(cran_c))
    d = scene.compute_distance(o3d.core.Tensor(X.astype(np.float32))).numpy()
    present = d < 3.0
    area = vertex_area(X, F)
    side = side_of(X[:, 0])

    def pct(mask):
        a = area[mask].sum()
        return None if a <= 0 else float(100 * area[mask & present].sum() / a)

    # mandible: preserved part vs its own mirror image; condyles from the ramus profile
    from .mandible import condyle_top, keypoints
    mand_pct, ct, cside = 0.0, None, None
    if mand_c is not None:
        Pm = np.asarray(mand_c.sample_points_uniformly(60000).points)
        n, dd = np.asarray(mand_plane_c.n), mand_plane_c.d
        Pmir = Pm - 2 * ((Pm @ n) - dd)[:, None] * n
        miss = cKDTree(Pm).query(Pmir)[0] > 3.0
        mand_pct = float(100 * len(Pm) / (len(Pm) + miss.sum()))
        try:
            ct = condyle_top(Pm, keypoints(Pm)); cside = "dr" if (ct @ n - dd) > 0 else "st"
        except Exception:
            ct, cside = None, None
    # TMJ (glenoid fossa): temporal-bone model vertices within 14 mm above the condyle head (and its mirror)
    tmj = {}
    if ct is not None:
        for sd, sg in (("dr", 1), ("st", -1)):
            c = ct.copy(); c[0] = sg * abs(c[0]); c[2] += 3.0
            tmj[sd] = (np.linalg.norm(X - c, axis=1) < 14.0) & (labels == BONES.index("temporal"))
    rows = []
    for field, lab, bone, sd in INV_FIELDS:
        if bone == "mandibula":
            p = mand_pct
        elif bone == "condil":
            p = 100.0 if sd == cside else 0.0
        elif bone == "tmj":
            p = pct(tmj[sd]) if sd in tmj and tmj[sd].any() else None
        else:
            m = labels == BONES.index(bone)
            if sd is not None:
                m &= side == sd
            p = pct(m)
        rows.append(dict(field=field, label=lab, pct=None if p is None else round(p, 1), code_auto=completeness_code(p)))
    log("inventar: " + ", ".join(f"{r['field']} {r['pct']:.0f}%" for r in rows if r["pct"] is not None))
    return rows


def segment_inventory(S, X, labels, Fm, log=print) -> dict:
    """Osteoware inventory % from the user's bone segments (step 'Segmente'): the part of each bone's model surface
    (fitted model, atlas labels) lying ≤ 3 mm from faces of a segment of that bone; the better of all surfaces and
    the outer surface only (a segment painted only from outside is complete). {field: %}"""
    from .frame import Plane
    from .mirror import braincase_centre
    from .ssm import vertex_normals
    out = {}
    F = S.cranial_frame()
    ss = S.segments.get("craniu")
    if ss is not None and ss.segs:
        Cc = ss.C @ F[:3, :3].T + F[:3, 3]
        nX = vertex_normals(X, Fm); ctr = braincase_centre(X, Plane([1.0, 0.0, 0.0], 0.0))
        outer = ((X - ctr) * nX).sum(1) > 0
        sideX, area = side_of(X[:, 0]), vertex_area(X, Fm)
        for field, lab, bone, sd in INV_FIELDS:
            if bone not in BONES:
                continue
            ids = [s.id for s in ss.segs.values() if s.kind == "os" and s.bone == bone and (sd is None or s.side in (sd, None))]
            if not ids:
                continue
            fm = np.isin(ss.labels, ids)
            if sd is not None:
                fm &= (Cc[:, 0] < 0) if sd == "st" else (Cc[:, 0] >= 0)
            M = labels == BONES.index(bone)
            if sd is not None:
                M &= sideX == sd
            if not M.any():
                continue
            if not fm.any():
                out[field] = 0.0; continue
            cov = cKDTree(Cc[fm]).query(X)[0] <= 3.0
            pa = area[M & cov].sum() / area[M].sum()
            po = area[M & outer & cov].sum() / max(area[M & outer].sum(), 1e-9)
            out[field] = round(100 * float(max(pa, po)), 1)
    sm = S.segments.get("mandibula")
    if sm is not None and sm.segs and "mandibula" in S.parts:
        from .session import plane_transform
        Tm = F @ S.T_mand
        mpl = plane_transform(plane_transform(S.parts["mandibula"].plane, S.T_mand), F)
        n, dd = np.asarray(mpl.n), mpl.d
        ids = [s.id for s in sm.segs.values() if s.kind == "os" and s.bone == "mandibula"]
        fm = np.isin(sm.labels, ids)
        if ids and fm.any():
            P = sm.C[fm] @ Tm[:3, :3].T + Tm[:3, 3]
            w = sm.area[fm]
            mir = P - 2 * ((P @ n) - dd)[:, None] * n
            miss = cKDTree(P).query(mir)[0] > 3.0
            out["Mandib"] = round(float(100 * w.sum() / (w.sum() + w[miss].sum())), 1)
        for sd, field in (("st", "Lcondyl"), ("dr", "Rcondyl")):
            cid = [s.id for s in sm.segs.values() if s.bone == "condil" and s.side == sd]
            if any(s.bone == "condil" for s in sm.segs.values()):
                out[field] = 100.0 if cid and sm.area[np.isin(sm.labels, cid)].sum() > 30 else 0.0
    if out:
        log("inventar din segmente: " + ", ".join(f"{k} {v:.0f}%" for k, v in out.items()))
    return out


def apply_segment_inventory(rows: list, seg: dict) -> list:
    for r in rows:
        if r["field"] in seg:
            r["pct_seg"] = seg[r["field"]]; r["code_auto"] = completeness_code(seg[r["field"]]); r["sursa"] = "segmente"
        else:
            r.pop("pct_seg", None); r["code_auto"] = completeness_code(r["pct"]); r["sursa"] = "atlas"
    return rows


def update_inventory_from_segments(S, out, log=print) -> dict:
    """Fast: the fitted model of the last analysis (harti.npz) + the current segments -> analiza.json updated."""
    out = Path(out)
    res = json.load(open(out / "analiza.json", encoding="utf-8"))
    d = np.load(out / "harti.npz")
    if "X_model" not in d:
        raise RuntimeError("analiza e mai veche: rulează din nou ▶ Analizează")
    seg = segment_inventory(S, d["X_model"], d["lab_model"], d["F_model"], log)
    apply_segment_inventory(res["inventar"], seg)
    json.dump(res, open(out / "analiza.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    return res


def segment_findings(S, maps=None) -> list:
    """Lesion / damage segments (step 'Segmente') as report entries: bone (segment's own, else the atlas bone under
    it), side, size, area and aspect (cranium: outer table = ectocranial, inner = endocranial)."""
    from .frame import Plane
    from .mirror import braincase_centre
    from .osteoware import BONE_CODES
    out = []
    F = S.cranial_frame()
    tree = None
    if maps is not None and "V_RAS" in maps:
        ok = maps["bone"] >= 0
        tree = (cKDTree(maps["V_RAS"][ok]), maps["bone"][ok])
    for part, ss in S.segments.items():
        T = S.T_mand if part == "mandibula" else np.eye(4)
        centre = None
        if part == "craniu":
            Vc = ss.V @ F[:3, :3].T + F[:3, 3]
            centre = braincase_centre(Vc, Plane([1.0, 0.0, 0.0], 0.0))
        for s in ss.segs.values():
            if s.kind not in ("leziune", "deteriorare"):
                continue
            m = ss.labels == s.id
            if not m.any():
                continue
            Pw = ss.C[m] @ T[:3, :3].T + T[:3, 3]
            Pc = Pw @ F[:3, :3].T + F[:3, 3]
            bone = s.bone
            if bone is None and part == "craniu" and tree is not None:
                lb = tree[1][tree[0].query(Pw)[1]]
                bone = BONES[np.bincount(lb).argmax()]
            if part == "mandibula" and bone is None:
                bone = "mandibula"
            side = s.side or side_of(np.array([Pc[:, 0].mean()]))[0]
            aspect = 1
            if centre is not None:
                Nc = ss.N[m] @ F[:3, :3].T
                rad = Pc - centre; rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-9)
                aspect = 1 if np.average((Nc * rad).sum(1), weights=ss.area[m]) >= 0 else 2
            L1, L2 = extent(Pc)
            a = float(ss.area[m].sum())
            out.append(dict(id=f"S{part[0].upper()}{s.id}", source="segment", part=part, kind=f"seg_{s.kind}", title=s.name,
                            bone=bone or "craniu", side=str(side), size=[round(L1, 1), round(L2, 1)], depth=round(a / 100, 2),
                            area_mm2=round(a), centre_RAS=Pw[np.argmin(np.linalg.norm(Pw - Pw.mean(0), axis=1))].tolist(),
                            details=(f"delimitat de observator ({s.name}); {'tabla externă (ectocranian)' if aspect == 1 else 'tabla internă (endocranian)'}"
                                     + (f"; {s.note}" if s.note else "")),
                            code=None, aspect=aspect, bone_code=BONE_CODES.get(bone, 200),
                            side_code={"dr": 1, "st": 2, "median": 4}.get(side, 5)))
    return out


# ---------------------------------------------------------------------------- 3. screening
def classify_surface(V, N, centre):
    """1 = outer table, 2 = inner table, 3 = break / margin band, 0 = other; plus vault mask."""
    d = V - centre
    r = np.linalg.norm(d, axis=1); rh = d / np.maximum(r[:, None], 1e-9)
    s = (N * rh).sum(1)
    el = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    az = np.degrees(np.arctan2(-d[:, 0], d[:, 1]))
    face = (np.abs(az) < 45) & (el < 22)          # below the brow ridge; the frontal squama stays in the vault
    vault = (el > -15) & ~face
    cls = np.zeros(len(V), np.int8)
    cls[s > 0.55] = 1; cls[s < -0.55] = 2; cls[np.abs(s) <= 0.55] = 3
    return cls, vault, s


def screening(cran_c: o3d.geometry.TriangleMesh, X, labels, log=print, faces=700000):
    """Candidates on the vault of the ORIGINAL cranium (cranial frame)."""
    from .frame import Plane
    from .mirror import braincase_centre
    t0 = time.time()
    Vf = np.asarray(cran_c.vertices)
    tree_f = cKDTree(Vf)
    edge_len = float(np.median(np.linalg.norm(Vf[np.asarray(cran_c.triangles)[:, 0]] - Vf[np.asarray(cran_c.triangles)[:, 1]], axis=1)))
    dm = cran_c.simplify_quadric_decimation(faces) if len(cran_c.triangles) > faces else o3d.geometry.TriangleMesh(cran_c)
    dm.compute_vertex_normals()
    V, F, N = np.asarray(dm.vertices), np.asarray(dm.triangles), np.asarray(dm.vertex_normals)
    centre = braincase_centre(V, Plane([1.0, 0.0, 0.0], 0.0))
    cls, vault, s = classify_surface(V, N, centre)
    log(f"suprafață: tabla externă {np.mean(cls == 1) * 100:.0f}%, internă {np.mean(cls == 2) * 100:.0f}%, "
        f"margini {np.mean((cls == 3) & vault) * 100:.1f}% (calotă)")
    # bone of each specimen vertex: nearest fitted-model vertex
    lab_ok = np.flatnonzero(labels >= 0)
    dlab, ilab = cKDTree(X[lab_ok]).query(V)
    bone = np.where(dlab < 12.0, labels[lab_ok][ilab], -1)
    # vault thickness: ray from each outer-table vertex inwards to the inner table
    scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(dm))
    oi = np.flatnonzero((cls == 1) & vault)
    rays = np.hstack([V[oi] - 0.05 * N[oi], -N[oi]]).astype(np.float32)
    th = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    thick = np.full(len(V), np.nan)
    thick[oi] = np.where(th < 16.0, th + 0.05, np.nan)
    outer = (cls == 1) & vault
    inner = cls == 2
    t_out, t_in = cKDTree(V[outer]), cKDTree(V[inner]) if inner.any() else None

    # ---- break margins
    edge = (cls == 3) & vault
    ev = np.flatnonzero(edge)
    margins, margin_mask = [], np.zeros(len(V), bool)
    if len(ev):
        E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        E = E[edge[E[:, 0]] & edge[E[:, 1]]]
        A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(V), len(V)))
        _, lab = connected_components(A, directed=False)
        area = vertex_area(V, F)
        d_o, i_o = t_out.query(V[ev])
        d_i = t_in.query(V[ev])[0] if t_in is not None else np.full(len(ev), np.inf)
        Vo, No = V[outer], N[outer]
        no = np.zeros((len(ev), 3))
        for j, ids in enumerate(t_out.query_ball_point(V[ev], 9.0)):
            ids = [k for k in ids if np.linalg.norm(Vo[k] - V[ev[j]]) > 3.0]
            if ids:
                no[j] = No[ids].mean(0)
        no /= np.maximum(np.linalg.norm(no, axis=1, keepdims=True), 1e-9)
        ang = np.degrees(np.arccos(np.clip((N[ev] * no).sum(1), -1, 1)))
        thick_tree = cKDTree(V[np.isfinite(thick)]); thick_val = thick[np.isfinite(thick)]
        rough_e = local_roughness(Vf, tree_f, V[ev])
        comp = lab[ev]
        for k in np.unique(comp):
            sel = comp == k
            ids = ev[sel]
            a = area[ids].sum()
            ok = sel & (d_o < 10) & (d_i < 10)
            if a < 25 or ok.sum() < 10:
                continue
            dd, jj = thick_tree.query(V[ids], k=8, distance_upper_bound=8.0)
            tv = thick_val[jj[np.isfinite(dd)]] if np.isfinite(dd).any() else np.array([np.nan])
            tk = float(np.nanmedian(tv)) if np.isfinite(tv).any() else float(np.median(d_o[ok] + d_i[ok]))
            margins.append(dict(ids=ids, area=float(a), thickness=tk, length=float(a / max(tk, 1.0)),
                                angle_dev=float(np.median(np.abs(ang[ok] - 90))), rough=float(np.median(rough_e[sel]))))
            margin_mask[ids] = True
    # ---- fine roughness of the outer vault (pores / erosion)
    near_edge = np.zeros(len(V), bool)
    if margin_mask.any():
        near_edge = cKDTree(V[margin_mask]).query(V, distance_upper_bound=6.0)[0] < 6.0
    ov = np.flatnonzero(outer & ~near_edge)
    rough = np.full(len(V), np.nan)
    rough[ov] = local_roughness(Vf, tree_f, V[ov])
    r_med = float(np.nanmedian(rough[ov])) if len(ov) else float("nan")
    for m in margins:
        m["rough_rel"] = m["rough"] / r_med if r_med > 0 else float("nan")
        m["class"] = ("aspect de fractură postmortem (os uscat): margine dreaptă, neregulată"
                      if m["angle_dev"] < 20 and m["rough_rel"] > 1.8 else
                      "compatibil cu fractură perimortem (os proaspăt): margine oblică, netedă – de verificat"
                      if m["angle_dev"] > 30 and m["rough_rel"] < 1.5 else "nedeterminat")
    # ---- local shape deviation on the outer vault (2 mm grid of centres)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(V[outer])); pc.normals = o3d.utility.Vector3dVector(N[outer])
    p1 = pc.voxel_down_sample(1.0)
    P1, N1 = np.asarray(p1.points), np.asarray(p1.normals)
    N1 /= np.maximum(np.linalg.norm(N1, axis=1, keepdims=True), 1e-9)
    c2 = pc.voxel_down_sample(2.0)
    C2 = np.asarray(c2.points); n2 = np.asarray(c2.normals); n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-9)
    keep = np.ones(len(C2), bool)
    if margin_mask.any():
        keep = cKDTree(V[margin_mask]).query(C2, distance_upper_bound=7.0)[0] >= 7.0
    C2, n2 = C2[keep], n2[keep]
    h = quadric_height(P1, N1, C2, n2)
    okh = np.isfinite(h)
    dev = np.full(len(V), np.nan)
    if okh.any():
        dd, ii = cKDTree(C2[okh]).query(V, distance_upper_bound=2.5)
        sel = (dd < 2.5) & outer
        dev[sel] = h[okh][ii[sel]]
    log(f"abateri calculate în {okh.sum()} puncte; rugozitate mediană {r_med:.3f} mm; {len(margins)} margini "
        f"({time.time() - t0:.0f} s)")

    cands = []

    def bone_side(P):
        lb = bone[cKDTree(V).query(P)[1]]
        lb = lb[lb >= 0]
        b = BONES[np.bincount(lb).argmax()] if len(lb) else "craniu"
        sdv = side_of(np.array([P[:, 0].mean()]))[0]
        return b, sdv

    def suture_like(P):
        """Cluster lying across a bone boundary of the model (two bones or the two parietals)."""
        d, i = cKDTree(X).query(P, distance_upper_bound=6.0)
        i = i[d < 6.0]
        if not len(i):
            return False
        keys = {(labels[j], X[j, 0] > 0 if BONES[labels[j]] in PAIRED else None) for j in i if labels[j] >= 0}
        return len(keys) >= 2

    # depressions / elevations / grooves
    for sign, thr in ((-1, 0.9), (1, 0.7)):
        idx = np.flatnonzero(okh)[sign * h[okh] > thr]
        for cl in cluster_points(C2[idx], link=3.5, min_n=2):
            P = C2[idx[cl]]; hv = h[idx[cl]]
            L1, L2 = extent(P, pad=2.0)
            b, sd = bone_side(P)
            elong = L1 / max(L2, 1e-6)
            c = dict(centre=P[np.argmax(sign * hv)].tolist(), size=[round(L1, 1), round(L2, 1)],
                     depth=round(float(np.max(sign * hv)), 2), bone=b, side=sd, n=len(P))
            if sign < 0 and elong > 3.0 and L2 < 7:
                if suture_like(P):
                    continue                                       # open suture: expected anatomy
                c.update(kind="sant", title="Șanț / linie îngustă",
                         details="probabil fisură sau linie de reconstituire (tafonomic); exclude vase / impresiuni",
                         code=(5, 2, 29))
            elif sign < 0:
                if L1 > 45:
                    continue                                       # broad shape variation, not a lesion
                c.update(kind="depresiune", title="Depresiune circumscrisă",
                         details="posibil traumatism vindecat (fractură depresivă a tablei externe) sau leziune litică",
                         code=(5, 2, 26))
            else:
                if L1 > 25 or suture_like(P):
                    continue
                c.update(kind="elevatie", title="Elevație rotunjită",
                         details="posibil osteom în buton; exclude protuberanțe anatomice (tubercul parietal, inion)",
                         code=(4, 8, 81))
            cands.append(c)
    # rough / porous patches
    rthr = max(np.nanpercentile(rough[ov], 97), 2.0 * r_med) if len(ov) else np.inf
    hi = ov[rough[ov] > rthr]
    area = vertex_area(V, F)
    for cl in cluster_points(V[hi], link=2.0, min_n=25):
        ids = hi[cl]; a = float(area[ids].sum())
        if a < 60:
            continue
        P = V[ids]; L1, L2 = extent(P)
        b, sd = bone_side(P)
        near_sut = suture_like(P)
        cands.append(dict(kind="porozitate", title="Zonă rugoasă / poroasă", centre=P.mean(0).tolist(),
                          size=[round(L1, 1), round(L2, 1)], depth=round(float(np.median(rough[ids]) / r_med), 1),
                          bone=b, side=sd, n=len(ids), area_mm2=round(a),
                          details=("rugozitate de " f"{np.median(rough[ids]) / r_med:.1f}× mediana calotei; posibil "
                                   "hiperostoză poroasă sau eroziune / abraziune tafonomică"),
                          code=(6, 4, 42 if near_sut else 43)))
    # thickened vault (diploic expansion): ray thickness well above the vault median
    tv = thick[np.isfinite(thick)]
    if len(tv) > 1000:
        tmed = float(np.median(tv)); thr_t = max(1.6 * tmed, 9.0)
        hi_t = np.flatnonzero(np.isfinite(thick) & (thick > thr_t) & ~near_edge)
        for cl in cluster_points(V[hi_t], link=2.5, min_n=40):
            ids = hi_t[cl]
            if area[ids].sum() < 150:
                continue
            P = V[ids]; L1, L2 = extent(P); b_, sd = bone_side(P); tm = float(np.median(thick[ids]))
            cands.append(dict(kind="ingrosare", title="Calotă îngroșată", centre=P.mean(0).tolist(),
                              size=[round(L1, 1), round(L2, 1)], depth=round(tm, 1), bone=b_, side=sd, n=len(ids),
                              details=(f"grosime {tm:.1f} mm față de mediana calotei {tmed:.1f} mm; posibilă expansiune "
                                       "diploică – sau zonă groasă anatomic (protuberanță occipitală, creste)"),
                              code=(6, 5, 52)))
    # orbital roofs (cribra orbitalia): downward-facing surface of the frontal bone in the orbits
    orb = (bone == BONES.index("frontal")) & (N[:, 2] < -0.55) & (np.abs(V[:, 0]) > 12) & (V[:, 1] > centre[1] + 30)
    orb_stats = {}
    if orb.sum() > 200:
        ro = local_roughness(Vf, tree_f, V[orb])
        for sd in ("dr", "st"):
            m = side_of(V[orb][:, 0]) == sd
            if m.sum() > 200:
                rel = float(np.median(ro[m]) / r_med)
                orb_stats[sd] = dict(rugozitate_rel=round(rel, 2), n=int(m.sum()))
                if rel > 1.6:
                    P = V[orb][m]
                    cands.append(dict(kind="orbita", title="Acoperiș orbitar rugos", centre=P.mean(0).tolist(),
                                      size=list(map(lambda x: round(x, 1), extent(P))), depth=round(rel, 1),
                                      bone="frontal", side=sd, n=int(m.sum()),
                                      details=f"rugozitate de {rel:.1f}× mediana calotei; posibil cribra orbitalia",
                                      code=(6, 4, 41)))
    # sort and number
    order = {"depresiune": 0, "elevatie": 1, "porozitate": 2, "ingrosare": 3, "orbita": 4, "sant": 5}
    cands.sort(key=lambda c: (order[c["kind"]], -c["depth"]))
    for k, c in enumerate(cands, 1):
        c.update(id=k, status="necontrolat", note="", bone_code=BONE_CODES.get(c["bone"], 200),
                 side_code={"dr": 1, "st": 2, "median": 4}[c["side"]], aspect=1)
    mg = [dict(id=k, centre=V[m["ids"]].mean(0).tolist(), length_mm=round(m["length"]), thickness_mm=round(m["thickness"], 1),
               angle_dev_deg=round(m["angle_dev"]), rough_rel=round(m["rough_rel"], 2), cls=m["class"],
               bone=bone_side(V[m["ids"]])[0], side=bone_side(V[m["ids"]])[1])
          for k, m in enumerate(sorted(margins, key=lambda m: -m["length"]), 1)]
    mcls = np.zeros(len(V), np.int8)
    for m in margins:
        mcls[m["ids"]] = 1 if m["class"].startswith("aspect") else 2 if m["class"].startswith("compatibil") else 3
    mth = [m["thickness"] for m in margins]
    stats = dict(rezolutie_scanare_mm=round(edge_len, 3), rugozitate_calota_mediana_mm=round(r_med, 4),
                 prag_rugozitate_mm=round(float(rthr), 4) if np.isfinite(rthr) else None,
                 grosime_calota_la_margini_mm=dict(mediana=round(float(np.median(mth)), 1),
                                                   p10=round(float(np.percentile(mth, 10)), 1),
                                                   p90=round(float(np.percentile(mth, 90)), 1)) if mth else None,
                 grosime_calota_mm=thickness_by_bone(thick, bone),
                 orbite=orb_stats, secunde=round(time.time() - t0))
    maps = dict(V=V, F=F, cls=cls, vault=vault, bone=bone, dev=dev, rough=rough / r_med if r_med > 0 else rough,
                margin=mcls, thick=thick)
    return cands, mg, stats, maps


# ---------------------------------------------------------------------------- 4. everything
def analyse(S, log=print, out=None) -> dict:
    """Inventory + screening of the session's specimen. Saves analiza.json + harti.npz in report_dir(S)."""
    t0 = time.time()
    out = Path(out or report_dir(S)); out.mkdir(parents=True, exist_ok=True)
    F = S.cranial_frame()
    orig = original_meshes(S)
    cran_c = o3d.geometry.TriangleMesh(orig["craniu"]); cran_c.transform(F)
    from .session import plane_transform
    mand_c = mpl = None
    if "mandibula" in orig:
        mand_c = o3d.geometry.TriangleMesh(orig["mandibula"]); mand_c.transform(F)
        mpl = plane_transform(plane_transform(S.parts["mandibula"].plane, S.T_mand), F)
    else:
        log("fără mandibulă: câmpurile mandibulei și ale fosei mandibulare rămân necompletate")
    log("potrivirea modelului statistic pe specimen…")
    ssm, X, info = fitted_model(S, cran_c, log)
    labels = bone_labels(ssm, log=log)
    inv = inventory(cran_c, mand_c, X, ssm.F, labels, mpl, log)
    apply_segment_inventory(inv, segment_inventory(S, X, labels, ssm.F, log))
    log("screening pe calotă (abateri locale, rugozitate, margini de fractură)…")
    cands, margins, stats, maps = screening(cran_c, X, labels, log)
    Finv = np.linalg.inv(F)
    w = lambda p: (Finv[:3, :3] @ np.asarray(p) + Finv[:3, 3]).tolist()
    for c in cands:
        c["centre_RAS"] = w(c.pop("centre"))
    for m in margins:
        m["centre_RAS"] = w(m.pop("centre"))
    tc, cnt, _ = orig["craniu"].cluster_connected_triangles()
    nfrag = int((np.asarray(cnt) > 2000).sum())
    ncls = {k: sum(1 for m in margins if m["cls"].startswith(k)) for k in ("aspect", "compatibil", "nedeterminat")}
    taph = dict(fragmente_scanare=nfrag, margini=len(margins),
                lungime_margini_mm=int(sum(m["length_mm"] for m in margins)),
                margini_postmortem=ncls["aspect"], margini_posibil_perimortem=ncls["compatibil"],
                margini_nedeterminate=ncls["nedeterminat"],
                sugestii=[k for k, v in (("Abrasion_Erosion", sum(c["kind"] == "porozitate" for c in cands) >= 4),) if v])
    from .ssm import active_ref
    res = dict(data=time.strftime("%Y-%m-%d %H:%M"), referinta_model=active_ref(), potrivire_model=info,
               fisiere=dict(craniu=S.parts["craniu"].source,
                            mandibula=S.parts["mandibula"].source if "mandibula" in S.parts else None),
               inventar=inv, candidati=cands, margini=margins, tafonomie_auto=taph, statistici=stats,
               secunde=round(time.time() - t0))
    json.dump(res, open(out / "analiza.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    Vw = maps["V"] @ Finv[:3, :3].T + Finv[:3, 3]
    np.savez_compressed(out / "harti.npz", V_RAS=Vw, F=maps["F"], cls=maps["cls"], vault=maps["vault"], bone=maps["bone"],
                        dev=maps["dev"], rough=maps["rough"], margin=maps["margin"], thick=maps["thick"],
                        X_model=X, lab_model=labels, F_model=ssm.F)
    log(f"analiză gata: {len(cands)} candidați, {len(margins)} margini de fractură ({res['secunde']} s)")
    return res


def load_maps(out=OUT):
    f = Path(out) / "harti.npz"
    return dict(np.load(f)) if f.exists() else None
