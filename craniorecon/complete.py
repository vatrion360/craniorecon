"""Etapa 3: completarea zonelor care lipsesc bilateral, din cranii de referință (MUG500+) deformate.

Flux:
  1. contextul specimenului, în cadrul craniului (x = dreapta = normala planului median,
     y = anterior, z = superior, origine pe plan): craniul completat (original + oglindit),
     mandibula articulată, limita inferioară a bazei (sub ea începe coloana șablonului)
  2. pentru fiecare șablon: aliniere inițială (calotă) cu mai multe unghiuri de înclinare,
     ICP cu scară, apoi CPD deformabil (Coherent Point Drift) DOAR pe osul existent al specimenului;
     scor = cât de bine acoperă șablonul deformat osul existent + cât a trebuit deformat
  3. transplant: vot majoritar al celor mai bune K șabloane, doar în zona permisă (ROI: deasupra
     bazei, departe de mandibula specimenului, aproape de osul existent), cu aceleași reguli ca la
     oglindire (fără strat peste osul existent, filtru radial, îmbinare la margini)
  4. incertitudine per vertex: distanța medie față de suprafețele șabloanelor individuale

Toate șabloanele MUG500+ sunt în LPS (același cadru ca fișierul aliniat), convertite în RAS.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
from .paths import LIB  # noqa: E402
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0])


@dataclass
class SpecimenContext:
    F: np.ndarray                       # 4x4 RAS -> cranial frame
    cranium: o3d.geometry.TriangleMesh  # completed cranium (cranial frame)
    mandible: o3d.geometry.TriangleMesh | None
    z_cut: float                        # template bone below this (posteriorly) is spine
    pts: np.ndarray                     # specimen surface samples (cranium)
    normals: np.ndarray

    def save(self, folder):
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        o3d.io.write_triangle_mesh(str(folder / "spec_cranium.ply"), self.cranium)
        if self.mandible is not None:
            o3d.io.write_triangle_mesh(str(folder / "spec_mandible.ply"), self.mandible)
        np.savez(folder / "spec_ctx.npz", F=self.F, z_cut=self.z_cut, pts=self.pts, normals=self.normals)

    @staticmethod
    def load(folder) -> "SpecimenContext":
        folder = Path(folder); d = np.load(folder / "spec_ctx.npz")
        md = folder / "spec_mandible.ply"
        return SpecimenContext(d["F"], o3d.io.read_triangle_mesh(str(folder / "spec_cranium.ply")),
                               o3d.io.read_triangle_mesh(str(md)) if md.exists() else None,
                               float(d["z_cut"]), d["pts"], d["normals"])


def specimen_context(session, n_pts=6000) -> SpecimenContext:
    F = session.cranial_frame()
    P = session.parts["craniu"]
    cr = o3d.geometry.TriangleMesh(P.result if P.result is not None else P.mesh); cr.transform(F)
    cr = cr.simplify_quadric_decimation(400000) if len(cr.triangles) > 400000 else cr
    cr.compute_vertex_normals()
    md = None
    if "mandibula" in session.parts:
        M = session.parts["mandibula"]
        md = o3d.geometry.TriangleMesh(M.result if M.result is not None else M.mesh); md.transform(F @ session.T_mand)
        md = md.simplify_quadric_decimation(150000) if len(md.triangles) > 150000 else md
    V = np.asarray(cr.vertices)
    occ = V[(V[:, 1] < V[:, 1].min() + 45) & (np.abs(V[:, 0]) < 30)]     # posterior midline: occipital
    z_cut = float(occ[:, 2].min() - 3.0)
    pc = cr.sample_points_uniformly(n_pts * 3).farthest_point_down_sample(n_pts)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4, max_nn=30))
    pc.orient_normals_consistent_tangent_plane(20)
    return SpecimenContext(F, cr, md, z_cut, np.asarray(pc.points), np.asarray(pc.normals))


# ---------------------------------------------------------------------------- one template
def load_template(cid, lib=LIB) -> o3d.geometry.TriangleMesh:
    hq = Path(lib) / "mesh_hq" / f"{cid}.ply"          # 250k faces: keeps thin bones (zygomatic arches)
    m = o3d.io.read_triangle_mesh(str(hq if hq.exists() else Path(lib) / "mesh_1mm" / f"{cid}.ply"))
    m.vertices = o3d.utility.Vector3dVector(np.asarray(m.vertices) @ LPS_TO_RAS.T)
    m.compute_vertex_normals()
    return m


def drop_crumbs(m: o3d.geometry.TriangleMesh, min_tri=2000) -> o3d.geometry.TriangleMesh:
    """Remove floating CT crumbs (loose teeth, noise, small detached fragments) in place."""
    tri, n, _ = m.cluster_connected_triangles()
    tri, n = np.asarray(tri), np.asarray(n)
    m.remove_triangles_by_mask(~np.isin(tri, np.where(n >= min_tri)[0])); m.remove_unreferenced_vertices()
    m.compute_vertex_normals()
    return m


def _vault(P, depth=70.0):
    return P[P[:, 2] > P[:, 2].max() - depth]


def register_template(tmpl: o3d.geometry.TriangleMesh, ctx: SpecimenContext, n_pts=1500,
                      pitches=(-25, -12, 0, 12, 25), beta_mm=30.0, alpha=3.0, w=0.1, iters=40, match_mm=6.0,
                      sigma0_mm=4.0):
    """Similarity (specimen -> template ICP, so extra template parts are ignored) + CPD on the
    template points that have a counterpart on the specimen; the missing regions follow the smooth
    displacement field. Returns dict(T (template -> specimen similarity), cpd params, scores)."""
    from pycpd import DeformableRegistration
    X = ctx.pts
    tpc = tmpl.sample_points_uniformly(40000)
    Y0 = np.asarray(tpc.points)
    tree_Y0 = cKDTree(Y0)
    vx, vy = _vault(X), _vault(Y0)
    s0 = np.ptp(vx[:, :2], axis=0).mean() / max(np.ptp(vy[:, :2], axis=0).mean(), 1e-6)
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X))           # specimen = source
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Y0))          # template = target
    best = None
    for p in pitches:
        R = Rotation.from_euler("x", p, degrees=True).as_matrix() * s0      # template -> specimen guess
        t = vx.mean(0) - (vy @ R.T).mean(0)
        Ti = np.eye(4); Ti[:3, :3] = R; Ti[:3, 3] = t
        Tinv = np.linalg.inv(Ti)                                            # specimen -> template
        for thr in (15.0, 8.0, 4.0, 2.5):
            r = o3d.pipelines.registration.registration_icp(
                src, tgt, thr, Tinv, o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50))
            Tinv = r.transformation
        Xt = X @ Tinv[:3, :3].T + Tinv[:3, 3]
        d, _ = tree_Y0.query(Xt)
        sc = float(np.median(d)) / float(np.cbrt(np.linalg.det(Tinv[:3, :3])))   # in specimen mm
        if best is None or sc < best[0]:
            best = (sc, np.linalg.inv(Tinv), p)
    sc_rigid, T, p_best = best
    Ys = Y0 @ T[:3, :3].T + T[:3, 3]                                        # template in specimen frame
    dX, _ = cKDTree(X).query(Ys)
    rng = np.random.default_rng(0)
    Yc = Ys[dX < match_mm]
    Yc = Yc[rng.choice(len(Yc), min(n_pts, len(Yc)), replace=False)]
    Xs = X[rng.choice(len(X), min(n_pts, len(X)), replace=False)]
    c, s = Xs.mean(0), 100.0
    # small initial variance: the similarity is already good; a large default sigma makes CPD jump
    # between the inner and outer table of the thin skull shell
    reg = DeformableRegistration(X=(Xs - c) / s, Y=(Yc - c) / s, alpha=alpha, beta=beta_mm / s, w=w,
                                 sigma2=(sigma0_mm / s) ** 2, max_iterations=iters, tolerance=1e-5)
    TY, _ = reg.register()
    TY = TY * s + c
    disp = np.linalg.norm(TY - Yc, axis=1)
    # coverage of the specimen by the deformed template (dense template points through the field)
    regd = dict(T=T, cpd=dict(Y=Yc, W=reg.W, beta=beta_mm, c=c, s=s))
    Yd = deform_points(Y0, regd)                     # same density as the rigid score
    d_after, _ = cKDTree(Yd).query(X)
    return dict(T=T, pitch=p_best, scale=float(np.cbrt(np.linalg.det(T[:3, :3]))), score_rigid_mm=sc_rigid,
                score_mm=float(np.median(d_after)), p90_mm=float(np.percentile(d_after, 90)),
                deform_mean_mm=float(disp.mean()), deform_max_mm=float(disp.max()),
                cpd=dict(Y=Yc, W=reg.W, beta=beta_mm, c=c, s=s))


def deform_points(P: np.ndarray, reg: dict) -> np.ndarray:
    """Apply the similarity + CPD displacement field to arbitrary template points (RAS)."""
    T, cp = reg["T"], reg["cpd"]
    Q = P @ T[:3, :3].T + T[:3, 3]
    Yn = (cp["Y"] - cp["c"]) / cp["s"]; Qn = (Q - cp["c"]) / cp["s"]
    b = cp["beta"] / cp["s"]
    out = np.empty_like(Qn)
    for i in range(0, len(Qn), 20000):                      # Gaussian kernel G(Q, Y) @ W
        q = Qn[i:i + 20000]
        d2 = ((q[:, None, :] - Yn[None, :, :]) ** 2).sum(-1)
        out[i:i + 20000] = q + np.exp(-d2 / (2 * b * b)) @ cp["W"]
    return out * cp["s"] + cp["c"]


def deformed_template(cid, reg, lib=LIB) -> o3d.geometry.TriangleMesh:
    m = load_template(cid, lib)
    m.vertices = o3d.utility.Vector3dVector(deform_points(np.asarray(m.vertices), reg))
    m.compute_vertex_normals()
    return m


# ---------------------------------------------------------------------------- ranking
def _rank_one(cid, ctx_dir):
    ctx = SpecimenContext.load(ctx_dir)
    t0 = time.time()
    r = register_template(load_template(cid), ctx)
    r["id"] = cid; r["seconds"] = round(time.time() - t0, 1)
    return r


def usable_ids(lib=LIB):
    """QC filter from the library metadata (plausible cranium volume & size)."""
    out = []
    for l in open(Path(lib) / "biblioteca.jsonl", encoding="utf-8"):
        m = json.loads(l)
        ext = m["extent_mm"]
        if 350 <= m["clean_bone_cm3"] <= 1300 and 115 <= min(ext[0], ext[1]) and max(ext) <= 300:
            out.append(m["id"])
    return sorted(out)


def rank_library(ctx: SpecimenContext, work_dir, ids=None, workers=14, log=print):
    work = Path(work_dir); work.mkdir(parents=True, exist_ok=True)
    ctx.save(work / "ctx")
    ids = ids or usable_ids()
    log(f"clasare: {len(ids)} șabloane, {workers} procese")
    res, t0 = {}, time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_rank_one, cid, str(work / "ctx")): cid for cid in ids}
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                r = fu.result(); res[r["id"]] = r
            except Exception as e:
                log(f"  {futs[fu]}: eroare {e}")
            if k % 40 == 0 or k == len(ids):
                log(f"  {k}/{len(ids)} ({(time.time()-t0)/60:.1f} min)")
    return _rank_and_save(res, work)


def rank_score(r):
    """Shape similarity before deformation dominates (after CPD almost every template fits);
    then residual fit after deformation and the amount of deformation needed."""
    return 0.6 * r["score_rigid_mm"] + 0.4 * r["score_mm"] + 0.1 * r["deform_mean_mm"]


def _rank_and_save(res: dict, work: Path):
    for r in res.values():
        r["rank_score"] = rank_score(r)
    order = sorted(res, key=lambda c: res[c]["rank_score"])
    np.save(work / "registrations.npy", {c: res[c] for c in order}, allow_pickle=True)
    table = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[c].items() if k not in ("T", "cpd")} for c in order]
    json.dump(table, open(work / "clasament.json", "w", encoding="utf-8"), indent=1)
    return [res[c] for c in order]


def rerank(work_dir):
    """Re-sort saved registrations with the current rank_score (no re-registration)."""
    return _rank_and_save(load_registrations(work_dir), Path(work_dir))


def load_registrations(work_dir) -> dict:
    return np.load(Path(work_dir) / "registrations.npy", allow_pickle=True).item()


# ---------------------------------------------------------------------------- completion
def make_roi(ctx: SpecimenContext, max_dist=30.0, mandible_clear=3.0, ramus_clear=12.0, use_mandible=True):
    """Allowed transplant zone: above the base cut (posteriorly), within max_dist of the specimen's
    existing bone, and away from the specimen's mandible: 12 mm below the condyle top (excludes the
    template's own ramus / coronoid / body, often in another opening position), only 3 mm above it
    (so the glenoid fossa can still be reconstructed).
    use_mandible=False: no mandible rule. For the statistical shape model (cranium only, it has no
    mandible of its own): the cranium is completed independently of the mandible's position, so
    conflicts with the mandible become visible instead of being hidden by the clearance."""
    from .voxel import unsigned_distance_to_mesh
    Vc = np.asarray(ctx.cranium.vertices)
    y_face = Vc[:, 1].max() - 60.0          # maxilla + dentition lie in the anterior 60 mm
    z_cond = None
    if use_mandible and ctx.mandible is not None and len(ctx.mandible.triangles):
        Vm = np.asarray(ctx.mandible.vertices)
        lat = Vm[np.abs(Vm[:, 0]) > 25]
        z_cond = float(lat[:, 2].max()) if len(lat) else None

    def roi(grid):
        mask = np.ones(grid.shape, bool)
        for k0 in range(0, grid.shape[2], 30):
            k1 = min(grid.shape[2], k0 + 30)
            Q = grid.centres_slab(k0, k1).reshape(-1, 3)
            ok = np.ones(len(Q), bool)
            ok &= ~((Q[:, 2] < ctx.z_cut) & (Q[:, 1] < y_face))      # spine / atlas: below the base, behind the face
            dc = unsigned_distance_to_mesh(ctx.cranium, Q)
            ok &= dc <= max_dist
            if z_cond is not None:
                dm = unsigned_distance_to_mesh(ctx.mandible, Q)
                clear = np.where(Q[:, 2] < z_cond - 3.0, ramus_clear, mandible_clear)
                ok &= dm > clear
            mask[:, :, k0:k1] = ok.reshape(grid.shape[0], grid.shape[1], k1 - k0)
        return mask
    return roi


def medoid(srcs: list, ctx: SpecimenContext, n=20000) -> tuple[int, np.ndarray]:
    """Index of the template whose surface in the MISSING zones is closest, on average, to all
    the others (most central shape) + the matrix of mean pairwise distances (mm)."""
    from .voxel import unsigned_distance_to_mesh
    roi_pts = []
    for s in srcs:
        P = np.asarray(s.sample_points_uniformly(n).points)
        d = unsigned_distance_to_mesh(ctx.cranium, P)
        roi_pts.append(P[(d > 2.0) & (d < 30.0)])              # parts that would be transplanted
    K = len(srcs); D = np.zeros((K, K))
    trees = [cKDTree(np.asarray(s.sample_points_uniformly(4 * n).points)) for s in srcs]
    for i in range(K):
        for j in range(K):
            if i != j and len(roi_pts[i]):
                D[i, j] = float(np.mean(trees[j].query(roi_pts[i])[0]))
    Ds = (D + D.T) / 2
    return int(np.argmin(Ds.sum(1))), Ds


def fuse_sources(ctx: SpecimenContext, sources: list, spacing=0.5, vote=0.5, exclude=None, midline_bridge=6.0,
                 roi_kw=None, attach=None, seam_smooth=0):
    """Transplant bone from source meshes (cranial frame) into the specimen's missing zones, with the
    mirroring rules (no layer over existing bone, radial filter, seam bridge) inside the allowed ROI.
    attach: True / dict of seam.attach_to_observed arguments -> each source is first attached to the preserved
    bone (no step at the defect edge); seam_smooth: Taubin iterations on the reconstructed side of the seam (0 = off).
    Returns (mesh coloured by provenance (green = transplanted), mask of new vertices, stats)."""
    from .frame import Plane
    from .mirror import mirror_complete
    from .voxel import to_mesh, unsigned_distance_to_mesh
    seam_st = None
    if attach:
        from .seam import attach_sources
        sources, seam_st = attach_sources(sources, ctx.cranium, attach)
    res = mirror_complete(ctx.cranium, Plane([1.0, 0.0, 0.0], 0.0), spacing=spacing, source_meshes=sources, vote=vote,
                          roi=make_roi(ctx, **(roi_kw or {})), t_core=2.0, grow=4.0, radial_tol=6.0, exclude=exclude,
                          min_core_mm3=30.0, midline_bridge=midline_bridge,
                          bridge_vault_z=float(np.asarray(ctx.cranium.vertices)[:, 2].max() - 70.0), verbose=True)
    full = to_mesh(res.result, res.grid, sigma_vox=0.6)
    V = np.asarray(full.vertices)
    new = unsigned_distance_to_mesh(ctx.cranium, V) > 0.6
    # provenance: keep the colours of the existing (original/mirrored) surface, green for templates
    col = np.tile([0.92, 0.88, 0.78], (len(V), 1))
    if ctx.cranium.has_vertex_colors():
        _, idx = cKDTree(np.asarray(ctx.cranium.vertices)).query(V)
        col = np.asarray(ctx.cranium.vertex_colors)[idx]
    col[new] = [0.3, 0.75, 0.35]
    full.vertex_colors = o3d.utility.Vector3dVector(col)
    stats = dict(res.stats); stats.pop("components", None)
    if seam_st is not None:
        stats["racordare"] = seam_st
    if seam_smooth:
        from .seam import smooth_seam
        stats["netezire_cusatura"] = dict(iteratii=int(seam_smooth), banda_mm=3.0,
                                          varfuri_mutate=smooth_seam(full, new, ctx.cranium, iters=int(seam_smooth)))
    return full, new, stats


def complete(ctx: SpecimenContext, regs: list, lib=LIB, spacing=0.5, vote=0.5, exclude=None, mode="medoid",
             geom_index=None, midline_bridge=6.0, roi_kw=None, attach=None, seam_smooth=0, log=print):
    """Completion from registered templates. mode='medoid': geometry from the most central template
    (thin bones stay intact), the others give the uncertainty; mode='vot': voxel majority vote.
    attach / seam_smooth: as in fuse_sources; every template is attached (the uncertainty compares them all).
    Returns (mesh coloured by provenance, uncertainty per vertex (mm), stats); cranial frame."""
    from .voxel import unsigned_distance_to_mesh
    t0 = time.time()
    srcs = []
    for r in regs:
        srcs.append(deformed_template(r["id"], r, lib)); log(f"  șablon {r['id']} deformat")
    seam_st = None
    if attach:
        from .seam import attach_sources
        srcs, seam_st = attach_sources(srcs, ctx.cranium, attach, log=log)
    geom, chosen = srcs, [r["id"] for r in regs]
    if geom_index is not None:                                 # user-chosen template
        geom, chosen = [srcs[geom_index]], [regs[geom_index]["id"]]
    elif mode == "medoid" and len(srcs) > 1:
        k, Dm = medoid(srcs, ctx)
        geom, chosen = [srcs[k]], [regs[k]["id"]]
        log(f"  șablon central (medoid): {regs[k]['id']} (distanță medie față de celelalte {Dm[k].sum()/(len(srcs)-1):.1f} mm)")
    full, new, res_stats = fuse_sources(ctx, geom, spacing=spacing, vote=vote, exclude=exclude,
                                        midline_bridge=midline_bridge, roi_kw=roi_kw, seam_smooth=seam_smooth)
    if seam_st is not None:
        res_stats["racordare"] = seam_st
    V = np.asarray(full.vertices)
    # uncertainty: mean distance of the new surface to each template surface
    unc = np.zeros(len(V))
    if new.any():
        dd = np.stack([unsigned_distance_to_mesh(s, V[new]) for s in srcs])
        unc[new] = dd.mean(0)
    stats = dict(res_stats, templates=[r["id"] for r in regs], geometry_from=chosen, mode=mode,
                 added_from_templates_cm3=res_stats["added_cm3"],
                 uncertainty_median_mm=float(np.median(unc[new])) if new.any() else 0.0,
                 uncertainty_p90_mm=float(np.percentile(unc[new], 90)) if new.any() else 0.0,
                 seconds=round(time.time() - t0, 1))
    return full, unc, stats
