"""Etapa 3 (variantă): model statistic de formă (SSM) al craniului din MUG500+ și completare prin
model posterior (metoda Gaussian Process Morphable Models / scalismo, implementată direct în Python).

De ce: deformarea liberă (CPD) a unui singur șablon pe osul existent nu are limite anatomice. Mută
craniul cu ~6 mm în medie (până la 40 mm) fără să îmbunătățească potrivirea, iar zonele lipsă pot
ajunge în forme pe care nu le are niciun craniu real. Aici forma completată e limitată la variația
reală dintre cranii, iar incertitudinea vine din model (varianța posterioară).

Flux:
  1. referință: un craniu MUG500+ curat (A0034), componenta principală, decimat la ~29k vârfuri,
     în cadrul cranian al specimenului (aliniere de similaritate)
  2. corespondențe: referința e deformată pe FIECARE craniu complet din bibliotecă (bine pus: ambele
     sunt complete). ICP nerigid: puncte cele mai apropiate în ambele sensuri, cu normale compatibile
     (nu sare între tăblia internă și cea externă), câmp de deplasare regularizat cu laplacianul
     mesh-ului, de la rigid spre flexibil
  3. model: aliniere Procrustes generalizată (fără scară) + PCA => medie + moduri de variație
  4. potrivire pe osul existent (doar acolo unde specimenul are os): alternativ similaritate și
     coeficienți de formă cu prior gaussian (regresie posterioară) => forma completă cea mai probabilă
     + abaterea standard posterioară pe fiecare vârf
  5. transplant cu aceleași reguli ca la completarea din șabloane (mirror_complete + zona permisă)

Rulare:
  .venv\\Scripts\\python -m craniorecon.ssm build      # corespondențe pentru toată biblioteca (~30 min)
  .venv\\Scripts\\python -m craniorecon.ssm validate   # validare leave-one-out, adevăr nedeformat
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .complete import LIB, ROOT, SpecimenContext, drop_crumbs, load_registrations, load_template, usable_ids

from .paths import SSM_ROOT  # noqa: E402
SPEC_WORK = ROOT / "results/05_completare/sesiune"
REF_DEFAULT = "A0034"


def active_ref() -> str:
    """The reference skull of the model in use (results/08_ssm/referinta_activa.json)."""
    import os
    if os.environ.get("CRANIO_REF"):                    # override (CLI --ref, worker processes inherit it)
        return os.environ["CRANIO_REF"]
    f = SSM_ROOT / "referinta_activa.json"
    return json.load(open(f, encoding="utf-8"))["ref"] if f.exists() else REF_DEFAULT


def set_active_ref(ref: str):
    SSM_ROOT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(ref=ref), open(SSM_ROOT / "referinta_activa.json", "w", encoding="utf-8"))


def ref_dir(ref: str | None = None) -> Path:
    """One folder per reference skull: the model depends only on the reference, not on the specimen,
    so it is built once per reference (~45 min) and reused for every specimen."""
    return SSM_ROOT / f"ref_{ref or active_ref()}"


def _out(out) -> Path:
    return Path(out) if out is not None else ref_dir()

# (laplacian weight, max correspondence distance mm, min normal cosine, iterations): rigid -> flexible
NICP_SCHEDULE = ((1e5, 15.0, 0.3, 6), (2e4, 10.0, 0.4, 6), (5e3, 6.0, 0.5, 6), (1e3, 4.0, 0.5, 6),
                 (250.0, 3.0, 0.6, 6), (60.0, 2.5, 0.6, 5))


# ---------------------------------------------------------------------------- geometry helpers
def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.stack([sum(np.bincount(F[:, j], fn[:, c], len(V)) for j in range(3)) for c in range(3)], 1)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def uniform_laplacian(F: np.ndarray, n: int) -> sp.csr_matrix:
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    return (sp.identity(n) - sp.diags(1.0 / np.maximum(deg, 1)) @ A).tocsr()


def to_mesh(V, F) -> o3d.geometry.TriangleMesh:
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(V, float)), o3d.utility.Vector3iVector(F))
    m.compute_vertex_normals()
    return m


def umeyama(X: np.ndarray, Y: np.ndarray, scale=True):
    """Similarity (s, R, t) minimising |s R X + t - Y|."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (Xc ** 2).sum(1).mean()) if scale else 1.0
    return s, R, my - s * R @ mx


# ---------------------------------------------------------------------------- reference
def library_skull(cid: str, regs: dict) -> o3d.geometry.TriangleMesh:
    """Library skull (HQ mesh) in the specimen's cranial frame (similarity from the specimen ranking),
    without floating crumbs."""
    m = load_template(cid); m.transform(regs[cid]["T"])
    return drop_crumbs(m)


def build_reference(regs: dict, ref_id=None, faces=60000, out=None):
    ref_id = ref_id or active_ref(); out = _out(out) if out is not None else ref_dir(ref_id)
    import pymeshlab
    m = load_template(ref_id); m.transform(regs[ref_id]["T"])
    tri, n, _ = m.cluster_connected_triangles(); tri, n = np.asarray(tri), np.asarray(n)
    m.remove_triangles_by_mask(tri != n.argmax()); m.remove_unreferenced_vertices()
    ms = pymeshlab.MeshSet(); ms.add_mesh(pymeshlab.Mesh(np.asarray(m.vertices), np.asarray(m.triangles)))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=faces, preservetopology=True, preservenormal=True,
                                                planarquadric=True, qualitythr=0.5)
    ms.meshing_remove_unreferenced_vertices()
    cm = ms.current_mesh()
    V, F = cm.vertex_matrix().astype(float), cm.face_matrix().astype(np.int64)
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out) / "referinta.npz", V=V, F=F, id=ref_id)
    return V, F


def load_reference(out=None):
    out = _out(out)
    z = np.load(Path(out) / "referinta.npz")
    return z["V"], z["F"]


# ---------------------------------------------------------------------------- dense correspondence
def nonrigid_icp(V0: np.ndarray, F: np.ndarray, target: o3d.geometry.TriangleMesh, schedule=NICP_SCHEDULE,
                 n_back=80000, w_back=1.0):
    """Deform the reference (V0, F) onto a complete target surface. Returns (V, stats)."""
    n = len(V0)
    L = uniform_laplacian(F, n); LtL = (L.T @ L).tocsc()
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(target))
    TV, TF = np.asarray(target.vertices), np.asarray(target.triangles)
    tfn = np.cross(TV[TF[:, 1]] - TV[TF[:, 0]], TV[TF[:, 2]] - TV[TF[:, 0]])
    tfn /= np.maximum(np.linalg.norm(tfn, axis=1, keepdims=True), 1e-12)
    pc = target.sample_points_uniformly(n_back, use_triangle_normal=True)
    TP, TN = np.asarray(pc.points), np.asarray(pc.normals)
    V = V0.copy()
    for lam, tau, cmin, iters in schedule:
        for _ in range(iters):
            N = vertex_normals(V, F)
            cp = scene.compute_closest_points(o3d.core.Tensor(V.astype(np.float32)))
            C = cp["points"].numpy().astype(float); cn = tfn[cp["primitive_ids"].numpy()]
            df = np.linalg.norm(C - V, axis=1)
            wf = ((df < tau) & ((N * cn).sum(1) > cmin)).astype(float)
            # backward: each target sample pulls its nearest reference vertex
            db, ib = cKDTree(V).query(TP)
            okb = (db < tau) & ((TN * N[ib]).sum(1) > cmin)
            cnt = np.bincount(ib[okb], minlength=n).astype(float)
            sb = np.stack([np.bincount(ib[okb], TP[okb, c], n) for c in range(3)], 1)
            wb = w_back * (cnt > 0)
            mb = sb / np.maximum(cnt, 1)[:, None]
            W = wf + wb
            tgt = (wf[:, None] * C + wb[:, None] * mb) / np.maximum(W, 1e-12)[:, None]
            A = (sp.diags(W + 1e-8) + lam * LtL).tocsc()
            rhs = W[:, None] * (tgt - V0)
            U = splu(A).solve(rhs)
            V = V0 + U
    # quality: target -> deformed reference surface (coverage) and reference -> target (fit)
    cp = scene.compute_closest_points(o3d.core.Tensor(V.astype(np.float32)))
    dfit = np.linalg.norm(cp["points"].numpy() - V, axis=1)
    sc2 = o3d.t.geometry.RaycastingScene(); sc2.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(to_mesh(V, F)))
    dcov = sc2.compute_distance(o3d.core.Tensor(TP.astype(np.float32))).numpy()
    disp = np.linalg.norm(V - V0, axis=1)
    return V, dict(fit_median=float(np.median(dfit)), fit_p95=float(np.percentile(dfit, 95)),
                   cov_median=float(np.median(dcov)), cov_within2=float(np.mean(dcov < 2.0)),
                   disp_mean=float(disp.mean()), disp_max=float(disp.max()))


def _corr_one(cid: str, out_dir: str):
    import warnings; warnings.filterwarnings("ignore")
    t0 = time.time()
    regs = load_registrations(SPEC_WORK)
    V0, F = load_reference(Path(out_dir).parent)
    tgt = library_skull(cid, regs)
    # refine the similarity target -> reference on the full shapes (both complete)
    src = tgt.sample_points_uniformly(30000)
    ref = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(V0))
    T = np.eye(4)
    for thr in (10.0, 5.0, 2.5):
        T = o3d.pipelines.registration.registration_icp(
            src, ref, thr, T, o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60)).transformation
    tgt.transform(T); tgt.compute_vertex_normals()
    V, st = nonrigid_icp(V0, F, tgt)
    np.save(Path(out_dir) / f"{cid}.npy", V.astype(np.float32))
    st.update(id=cid, T_target=T.tolist(), seconds=round(time.time() - t0, 1))
    return st


def build_correspondences(ids=None, workers=10, out=None, ref=None, log=print):
    out = _out(out) if out is not None else ref_dir(ref); cdir = out / "corespondente"; cdir.mkdir(parents=True, exist_ok=True)
    if not (out / "referinta.npz").exists():
        build_reference(load_registrations(SPEC_WORK), ref_id=ref or active_ref(), out=out)
    ids = ids or usable_ids()
    meta = out / "corespondente.jsonl"
    done = {json.loads(l)["id"] for l in open(meta, encoding="utf-8")} if meta.exists() else set()
    todo = [c for c in ids if c not in done]
    log(f"corespondențe: {len(todo)} cranii de procesat ({len(done)} gata), {workers} procese")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex, open(meta, "a", encoding="utf-8") as fo:
        futs = {ex.submit(_corr_one, c, str(cdir)): c for c in todo}
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                fo.write(json.dumps(fu.result()) + "\n"); fo.flush()
            except Exception as e:
                log(f"  {futs[fu]}: eroare {e}")
            if k % 20 == 0 or k == len(todo):
                el = time.time() - t0
                log(f"  {k}/{len(todo)} ({el/60:.1f} min, ~{el/k*(len(todo)-k)/60:.0f} min rămase)")


def correspondence_qc(out=None, max_fit=0.6, min_cov=0.5):
    """Keep skulls the reference fitted well. Coverage of the target is naturally < 1: the targets
    also contain internal CT structures, crumbs, sometimes the atlas or a mandible."""
    rows = [json.loads(l) for l in open(_out(out) / "corespondente.jsonl", encoding="utf-8")]
    ok = [r["id"] for r in rows if r["fit_median"] <= max_fit and r["cov_within2"] >= min_cov]
    return ok, rows


# ---------------------------------------------------------------------------- model
@dataclass
class SSM:
    mean: np.ndarray        # (n, 3) cranial frame
    U: np.ndarray           # (3n, k) modes scaled by their standard deviation (b ~ N(0, I))
    F: np.ndarray
    ids: list
    var_ratio: np.ndarray   # cumulative explained variance

    def instance(self, b):
        return self.mean + (self.U @ b).reshape(-1, 3)


def build_ssm(ids: list, out=None, n_modes=None, gpa_iters=5) -> SSM:
    out = _out(out)
    V0, F = load_reference(out)
    cdir = Path(out) / "corespondente"
    X = np.stack([np.load(cdir / f"{c}.npy").astype(float) for c in ids])          # (N, n, 3)
    mean = V0.copy()
    for _ in range(gpa_iters):                                                     # GPA, rigid (keeps size)
        for i in range(len(X)):
            s, R, t = umeyama(X[i], mean, scale=False)
            X[i] = X[i] @ R.T + t
        new = X.mean(0)
        s, R, t = umeyama(new, V0, scale=False)                                    # keep the mean in the frame
        mean = new @ R.T + t
    D = (X - mean).reshape(len(X), -1)
    _, S, Vt = np.linalg.svd(D, full_matrices=False)
    var = S ** 2 / (len(X) - 1)
    k = n_modes or int(np.searchsorted(np.cumsum(var) / var.sum(), 0.98) + 1)
    k = min(k, len(X) - 1)
    U = (Vt[:k].T * np.sqrt(var[:k]))
    return SSM(mean, U, F, list(ids), np.cumsum(var)[:k] / var.sum())


def load_model(out=None, rebuild=False) -> SSM:
    """The full-library model (all skulls passing QC), cached in model.npz."""
    out = _out(out)
    f = out / "model.npz"
    ok_ids, _ = correspondence_qc(out)
    if f.exists() and not rebuild:
        z = np.load(f, allow_pickle=True)
        if list(z["ids"]) == ok_ids:
            return SSM(z["mean"], z["U"], z["F"], list(z["ids"]), z["var_ratio"])
    m = build_ssm(ok_ids, out)
    np.savez(f, mean=m.mean, U=m.U.astype(np.float32), F=m.F, ids=np.array(m.ids), var_ratio=m.var_ratio)
    return m


def initial_similarity(mean: np.ndarray, P: np.ndarray):
    """Model mean -> specimen similarity before the posterior fit. The model lives in the cranial frame of
    the specimen it was built with; another specimen's cranial frame has the same axes (MSP at x = 0,
    y anterior, z superior) but its origin and size can differ: vault-top centroids + ICP with scale
    (specimen -> model, so the model's extra parts are ignored). Returns (s, R, t) model -> specimen."""
    vt = lambda Q: Q[Q[:, 2] > Q[:, 2].max() - 70].mean(0)
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(mean))
    Tinv = np.eye(4); Tinv[:3, 3] = vt(mean) - vt(P)                 # specimen -> model
    for thr in (15.0, 8.0, 4.0):
        Tinv = o3d.pipelines.registration.registration_icp(
            src, tgt, thr, Tinv, o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40)).transformation
    T = np.linalg.inv(Tinv)
    s = float(np.cbrt(np.linalg.det(T[:3, :3])))
    return s, T[:3, :3] / s, T[:3, 3]


def symmetry_gaps(V: np.ndarray, F: np.ndarray, gap_mm=5.0, min_share=0.06, min_pts=400):
    """Regions where a skull surface has bone on ONE side only. The mirror image (x -> -x, then aligned on
    the skull by ICP: the skull's own symmetry plane) finds nothing within gap_mm. A skull is nearly
    symmetric, so a large one-sided gap is a missing structure (e.g. a broken zygomatic arch in a CT).
    For a fitted model it means the model cannot produce that structure: a defect of its reference skull.
    Reported when the lonely points are ≥ min_share of that region's points on that side and ≥ min_pts.
    Returns a list of (region, side that LACKS the bone, share)."""
    from .frame import Plane
    from .mirror import braincase_centre
    from .validate import REGIONS, region_of
    m = to_mesh(V, F)
    P = np.asarray(m.sample_points_uniformly(120000).points)
    Pm = P * np.array([-1.0, 1.0, 1.0])
    a, b = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Pm)), o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    T = np.eye(4)
    for thr in (10.0, 5.0, 3.0):
        T = o3d.pipelines.registration.registration_icp(
            a, b, thr, T, o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40)).transformation
    Pm = Pm @ T[:3, :3].T + T[:3, 3]
    scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    d = scene.compute_distance(o3d.core.Tensor(Pm.astype(np.float32))).numpy()
    lonely = (d > gap_mm) & (np.abs(P[:, 0]) > 15)                  # bone whose mirror image has no bone
    rg = region_of(P, braincase_centre(V, Plane([1.0, 0.0, 0.0], 0.0)))
    out = []
    for k, name in enumerate(REGIONS):
        for sgn in (1, -1):
            sel = (rg == k) & (np.sign(P[:, 0]) == sgn)
            nlon = int((lonely & sel).sum())
            if sel.sum() and nlon >= min_pts and nlon / sel.sum() >= min_share:
                # bone present on side `sgn` without its mirror => the OTHER side lacks it
                out.append((name, "stânga" if sgn > 0 else "dreapta", round(nlon / sel.sum(), 3)))
    return out


def reference_quality(cid: str) -> dict:
    """Quality indicators of a library skull as a candidate REFERENCE for the model (specimen frame from the
    ranking registrations). The reference must be complete everywhere and cranium-only: whatever it lacks,
    the model can never reconstruct; whatever extra it carries (mandible, vertebrae) the model predicts too."""
    import warnings; warnings.filterwarnings("ignore")
    regs = load_registrations(SPEC_WORK)
    m = load_template(cid); m.transform(regs[cid]["T"])
    tri, n, _ = m.cluster_connected_triangles(); tri, n = np.asarray(tri), np.asarray(n)
    m.remove_triangles_by_mask(tri != n.argmax()); m.remove_unreferenced_vertices(); m.compute_vertex_normals()
    V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    P = np.asarray(m.sample_points_uniformly(200000).points)
    # landmarks of the specimen (the candidate is in its frame): maxillary teeth, condyle level, base cut
    ctx = SpecimenContext.load(SPEC_WORK / "ctx")
    Vc = np.asarray(ctx.cranium.vertices); yf = Vc[:, 1].max()
    z_teeth = float(Vc[Vc[:, 1] > yf - 40, 2].min())
    mand = (P[:, 1] > yf - 70) & (P[:, 2] < z_teeth - 8)               # bone below the maxillary teeth
    spine = (np.abs(P[:, 0]) < 25) & (P[:, 1] < yf - 70) & (P[:, 2] < ctx.z_cut - 10)
    arch = []
    for sgn in (-1, 1):                                                  # zygomatic arch continuity
        mx = []
        for y in np.arange(-5, 30, 2.5):
            Q = P[(P[:, 1] >= y) & (P[:, 1] < y + 2.5) & (P[:, 2] > -32) & (P[:, 2] < -5) & (sgn * P[:, 0] > 30)]
            mx.append(float((sgn * Q[:, 0]).max()) if len(Q) else 0.0)
        arch.append(min(mx))
    gaps = symmetry_gaps(V, F)
    r = dict(id=cid, arcada_stanga_mm=arch[0], arcada_dreapta_mm=arch[1],
             mandibula=bool(mand.mean() > 0.006), coloana=bool(spine.mean() > 0.003),
             lipsuri_unilaterale=[f"{g[0]} {g[1]}" for g in gaps], potrivire_specimen_mm=float(regs[cid]["score_rigid_mm"]))
    probs = []
    if min(arch) < 58 or abs(arch[0] - arch[1]) > 5:
        probs.append("arcadă zigomatică întreruptă")
    if r["mandibula"]:
        probs.append("mandibulă atașată")
    if r["coloana"]:
        probs.append("coloană atașată")
    if gaps:
        probs.append("lipsă unilaterală: " + ", ".join(r["lipsuri_unilaterale"]))
    r["probleme"] = probs
    return r


def rank_references(ids=None, workers=12, log=print) -> list:
    """Quality of every library skull as a reference; cached in results/08_ssm/referinte_candidate.json."""
    f = SSM_ROOT / "referinte_candidate.json"
    done = {r["id"]: r for r in json.load(open(f, encoding="utf-8"))} if f.exists() else {}
    ids = ids or [c for c in load_registrations(SPEC_WORK)]
    todo = [c for c in ids if c not in done]
    if todo:
        log(f"calitatea referințelor: {len(todo)} cranii, {workers} procese")
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(reference_quality, c): c for c in todo}
            for fu in as_completed(futs):
                try:
                    r = fu.result(); done[r["id"]] = r
                except Exception as e:
                    log(f"  {futs[fu]}: eroare {e}")
        SSM_ROOT.mkdir(parents=True, exist_ok=True)
        json.dump(list(done.values()), open(f, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    rows = [done[c] for c in ids if c in done]
    return sorted(rows, key=lambda r: (len(r["probleme"]), r["potrivire_specimen_mm"]))


def fit_partial(ssm: SSM, P: np.ndarray, N: np.ndarray, sigma=2.0,
                schedule=((12.0, 0.3, 8), (8.0, 0.4, 8), (5.0, 0.5, 8), (3.5, 0.5, 8), (2.5, 0.6, 6)), log=None):
    """Posterior fit of the SSM to observed bone points P (normals N), cranial frame.
    Returns (vertices in the cranial frame, per-vertex posterior std (mm), info)."""
    n, k = len(ssm.mean), ssm.U.shape[1]
    Ur = ssm.U.reshape(n, 3, k).astype(float)
    F = ssm.F
    b = np.zeros(k); s, R, t = initial_similarity(ssm.mean, P)
    for tau, cmin, iters in schedule:
        for _ in range(iters):
            X = ssm.instance(b); Xw = s * X @ R.T + t
            # closest point ON THE MODEL SURFACE (barycentric), not the nearest vertex: with ~2 mm vertex
            # spacing the nearest-vertex match biased the fit (narrower zygomatic arches)
            scene = o3d.t.geometry.RaycastingScene()
            scene.add_triangles(o3d.core.Tensor(Xw.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
            cp = scene.compute_closest_points(o3d.core.Tensor(P.astype(np.float32)))
            tri = cp["primitive_ids"].numpy().astype(np.int64); uv = cp["primitive_uvs"].numpy().astype(float)
            fn = np.cross(Xw[F[tri, 1]] - Xw[F[tri, 0]], Xw[F[tri, 2]] - Xw[F[tri, 0]])
            fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
            d = np.linalg.norm(cp["points"].numpy() - P, axis=1)
            ok = (d < tau) & ((N * fn).sum(1) > cmin)
            vi = F[tri[ok]]                                                         # (m, 3) vertex ids
            w = np.stack([1 - uv[ok, 0] - uv[ok, 1], uv[ok, 0], uv[ok, 1]], 1)     # barycentric weights
            Q = ((P[ok] - t) @ R) / s                                              # observations, model frame
            nq = N[ok] @ R                                                          # their normals, model frame
            sm = sigma / s
            # point-to-plane: the model may slide along the bone, only the normal distance is observed
            Uw = np.einsum("mj,mjik->mik", w, Ur[vi])                               # (m, 3, k)
            H = np.einsum("mi,mik->mk", nq, Uw)
            mu = np.einsum("mj,mji->mi", w, ssm.mean[vi])
            r = np.einsum("mi,mi->m", nq, Q - mu)
            A = H.T @ H / sm ** 2 + np.eye(k)
            b = np.linalg.solve(A, H.T @ r / sm ** 2)
            Xb = mu + np.einsum("mik,k->mi", Uw, b)
            s, R, t = umeyama(Xb, P[ok], scale=True)
        if log:
            log(f"  tau {tau}: {ok.sum()} puncte potrivite, rezid. median {np.median(d[ok]):.2f} mm, s {s:.3f}")
    X = ssm.instance(b); Xw = s * X @ R.T + t
    # posterior covariance of b -> per-vertex standard deviation ALONG THE SURFACE NORMAL (the part
    # that moves the surface; sliding along it does not change the shape), mm at the specimen scale
    Lc = np.linalg.cholesky(np.linalg.inv(A))
    M = (ssm.U @ Lc).reshape(n, 3, k)
    nm = vertex_normals(X, ssm.F)
    std = s * np.sqrt((np.einsum("vi,vik->vk", nm, M) ** 2).sum(1))
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(Xw.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    d = sc.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy()
    return Xw, std, dict(scale=s, n_obs=int(ok.sum()), resid_median=float(np.median(d[ok])),
                         b_norm=float(np.linalg.norm(b)), k=k)


def observed_points(mesh: o3d.geometry.TriangleMesh, n=40000):
    m = o3d.geometry.TriangleMesh(mesh); m.compute_triangle_normals()
    pc = m.sample_points_uniformly(n, use_triangle_normal=True)
    return np.asarray(pc.points), np.asarray(pc.normals)


def regional_error(path=None):
    """Expected error per region (p95 of the leave-one-out validation of this reference's model), or None."""
    p = Path(path) if path else ref_dir() / "erori_regiuni.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def complete_ssm(ctx: SpecimenContext, ssm: SSM, sigma=2.0, spacing=0.5, exclude=None, midline_bridge=6.0,
                 roi_kw=None, uncertainty="auto", attach=None, seam_smooth=0, log=print):
    """SSM posterior completion. Returns (mesh coloured by provenance, uncertainty per vertex, stats, fitted mesh).
    attach / seam_smooth: see complete.fuse_sources (the returned fitted mesh is the model before attaching).
    uncertainty: 'posterior' = model posterior std along the normal (the validation showed it is far too
    optimistic and hardly ranks the real errors); 'empiric' = p95 error of the validation in that region
    (honest magnitude); 'auto' = empiric when the validation file exists."""
    from .complete import fuse_sources
    t0 = time.time()
    P, N = observed_points(ctx.cranium)
    Xw, std, info = fit_partial(ssm, P, N, sigma=sigma, log=log)
    fitted = to_mesh(Xw, ssm.F)
    full, new, st = fuse_sources(ctx, [fitted], spacing=spacing, exclude=exclude, midline_bridge=midline_bridge,
                                 roi_kw=roi_kw, attach=attach, seam_smooth=seam_smooth)
    V = np.asarray(full.vertices)
    unc = np.zeros(len(V))
    reg_err = regional_error() if uncertainty in ("auto", "empiric") else None
    from . import uncertainty as unc_mod
    tab = unc_mod.load() if uncertainty in ("auto", "empiric") else None
    extra = {}
    if new.any():
        if tab:                     # region x distance to the preserved bone x quality of the fit (uncertainty.py)
            from .frame import Plane
            from .mirror import braincase_centre
            from .validate import region_of
            from .voxel import unsigned_distance_to_mesh
            rg = region_of(V[new], braincase_centre(np.asarray(ctx.cranium.vertices), Plane([1.0, 0.0, 0.0], 0.0)))
            dist = unsigned_distance_to_mesh(ctx.cranium, V[new])
            unc[new], far = unc_mod.predict(tab, rg, dist, info.get("resid_median"))
            lo, hi = tab.get("resid_range_mm", [None, None])
            extra = dict(incertitudine_model="regiune x distanță x potrivire", incertitudine_validare_cazuri=tab["n_cases"],
                         incertitudine_acoperire_loo_procent=tab.get("acoperire_loo", {}).get("distanta_medie"),
                         incertitudine_extrapolata_procent=round(float(100 * far.mean()), 1),
                         distanta_max_validata_mm=tab["max_dist_mm"],
                         potrivire_in_afara_validarii=bool(lo is not None and not lo <= info.get("resid_median", lo) <= hi))
            if far.any():
                log(f"ATENȚIE: {100 * far.mean():.0f}% din osul adăugat e la peste {tab['max_dist_mm']:.0f} mm de osul "
                    f"păstrat, dincolo de distanțele validate; incertitudinea de acolo e extrapolată")
        elif reg_err:
            from .frame import Plane
            from .mirror import braincase_centre
            from .validate import REGIONS, region_of
            rg = region_of(V[new], braincase_centre(np.asarray(ctx.cranium.vertices), Plane([1.0, 0.0, 0.0], 0.0)))
            unc[new] = [reg_err.get(REGIONS[r], reg_err["global"]) for r in rg]
        else:
            _, idx = cKDTree(Xw).query(V[new]); unc[new] = std[idx]
    gaps = symmetry_gaps(Xw, ssm.F)
    if gaps:
        log("ATENȚIE: modelul nu are os pe o singură parte în: " + ", ".join(f"{g[0]} {g[1]}" for g in gaps)
            + " – probabil un defect al craniului de referință; alege altă referință")
    st.update(info, mode="ssm", sigma=sigma, n_shapes=len(ssm.ids), templates=[f"SSM ({len(ssm.ids)} cranii)"],
              referinta=active_ref(), lipsuri_unilaterale_model=[f"{g[0]} {g[1]}" for g in gaps],
              geometry_from=["model statistic de formă"],
              uncertainty="empiric_distanta" if (tab and new.any()) else "empiric" if reg_err else "posterior", **extra,
              uncertainty_median_mm=float(np.median(unc[new])) if new.any() else 0.0,
              uncertainty_p90_mm=float(np.percentile(unc[new], 90)) if new.any() else 0.0,
              seconds=round(time.time() - t0, 1))
    return full, unc, st, fitted


# ---------------------------------------------------------------------------- validation
def validate(tests: list, out="results/07_validare_ssm", sigma=2.0, n_modes=None, log=print):
    from .frame import Plane
    from .mirror import braincase_centre
    from .validate import case_context, evaluate, summarize, synthetic_case
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ctx = SpecimenContext.load(SPEC_WORK / "ctx")
    regs = load_registrations(SPEC_WORK)
    ok_ids, _ = correspondence_qc()
    json.dump(dict(tests=tests, sigma=sigma, n_modes=n_modes, n_library=len(ok_ids)), open(out / "config.json", "w"), indent=1)
    centre = braincase_centre(np.asarray(ctx.cranium.vertices), Plane([1.0, 0.0, 0.0], 0.0))
    allres = {}
    for cid in tests:
        t0 = time.time()
        ssm = build_ssm([c for c in ok_ids if c != cid], n_modes=n_modes)         # leave the test skull out
        T, partial, truth_pts, vis = synthetic_case(ctx, regs[cid], cid)
        cctx = case_context(ctx, partial)
        full, unc, st, fitted = complete_ssm(cctx, ssm, sigma=sigma, uncertainty="posterior", log=lambda *a: None)
        ev = evaluate(full, unc, partial, T, truth_pts, vis, centre, ctx_for_zyg=ctx)
        ev.update(model=dict(k=st["k"], n_shapes=st["n_shapes"], resid_median=st["resid_median"], scale=st["scale"]),
                  seconds=round(time.time() - t0))
        cd = out / cid; cd.mkdir(exist_ok=True)
        o3d.io.write_triangle_mesh(str(cd / "partial.ply"), partial)
        o3d.io.write_triangle_mesh(str(cd / "completat.ply"), full)
        o3d.io.write_triangle_mesh(str(cd / "model_potrivit.ply"), fitted)
        o3d.io.write_triangle_mesh(str(cd / "adevar.ply"), T)
        np.save(cd / "incertitudine.npy", unc)
        json.dump({k: v for k, v in ev.items() if not k.startswith("_")}, open(cd / "rezultat.json", "w", encoding="utf-8"),
                  indent=1, ensure_ascii=False)
        g, bz = ev["global"], ev.get("bizigomatic", {})
        log(f"[{cid}] acuratețe mediană {g['acc_median']:.2f} mm (p95 {g['acc_p95']:.2f}); {100*g['comp_within_2mm']:.0f}% "
            f"din adevăr la ≤2 mm; bizigomatic {bz.get('adevar_mm', np.nan):.1f} -> {bz.get('reconstruit_mm', np.nan):.1f} mm; "
            f"Spearman {ev.get('calibrare', {}).get('spearman', np.nan):.2f} ({ev['seconds']} s)")
        allres[cid] = ev
    np.save(out / "toate.npy", allres, allow_pickle=True)
    summarize(allres, out)
    # expected error per region for the GUI uncertainty map (p95 of the accuracy, median over cases)
    from .validate import REGIONS
    reg = {name: float(np.median([r[name]["acc_p95"] for r in allres.values() if r.get(name, {}).get("acc_p95") is not None]))
           for name in ["global"] + REGIONS if any(r.get(name, {}).get("acc_p95") is not None for r in allres.values())}
    json.dump(reg, open(ref_dir() / "erori_regiuni.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return allres


TESTS_DEFAULT = "A0004,A0048,A0121,A0224,A0247,A0253,A0311,A0330,A0355,A0479"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "validate"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--ids", default=None, help="doar aceste cranii (virgulă)")
    ap.add_argument("--tests", default=TESTS_DEFAULT)
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--modes", type=int, default=None)
    ap.add_argument("--out", default=None, help="implicit results/07_validare_ssm_<referinta>")
    ap.add_argument("--ref", default=None, help="craniul de referință (implicit cel activ)")
    a = ap.parse_args()
    if a.ref:
        import os; os.environ["CRANIO_REF"] = a.ref
    a.out = a.out or f"results/07_validare_ssm_{active_ref()}"
    if a.cmd == "build":
        build_correspondences(a.ids.split(",") if a.ids else None, workers=a.workers)
    else:
        validate(a.tests.split(","), a.out, sigma=a.sigma, n_modes=a.modes)


if __name__ == "__main__":
    main()
