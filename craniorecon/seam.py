"""Attaching a completion source to the preserved bone ("racordare"), before the voxel fusion.

A completion source (the statistical model fitted on the specimen, a deformed library template, an atlas) never lies
exactly on the specimen's bone: the posterior fit leaves residuals of a few tenths of a mm on average and up to a few
mm locally (e.g. maxilla / nasal walls). Where such a source continues into a defect, the transplanted bone starts
with a step against the fracture edge. The fusion closes only small steps (seam closing ~1 mm).

`attach_to_observed` removes the step for ANY missing region, with no bone-specific rule:
  1. anchors = source vertices lying over preserved bone: closest point on the specimen within `tau` mm, compatible
     normals, and the offset along the specimen's normal (a vertex beyond a fracture edge projects onto the edge
     with a mostly tangential offset and is NOT an anchor);
  2. anchors get their normal offset (sliding along the bone is not observed, so it is not imposed);
  3. the offset is extended over the rest of the source by a screened Laplacian on the source mesh (geodesic, does
     not jump across thin gaps such as an orbit): it equals the anchor offset at the seam and fades with a length
     `decay_mm` into the defect, so the middle of a large defect keeps the source's own (statistical) shape.
     Source components with no anchor are left unchanged.
   Offsets above `max_shift` (2 mm) are treated as mismatches: the cap keeps thin walls from being pulled onto the
   wrong surface, but it also ignores a real, larger offset of a whole block (e.g. the model's maxilla 2–5 mm off).

`morph_to_observed` ("morph", optional stage before attaching) handles larger offsets, e.g. a statistical model whose
midface stands 5–7 mm in front of a flatter real maxilla while the orbits fit. Closest points from the source do not
work there: on thin multi-walled bone (sinus / nasal walls) the nearest specimen surface is often another wall. The
morph pairs in the other direction: each sample of the preserved bone pulls the nearest source vertex whose normal
agrees, with a capture range shrinking from 12 to 4 mm. An offset is accepted by its COHERENCE, not its size: it must
agree (within 2 mm) with the median of the anchored source vertices around it (6 mm), and that median is the target,
so an isolated pair (a pit, the wall of the other table) is dropped. Anchors are hard; the rest of the source follows
by a screened harmonic extension, which never overshoots (a free part such as a zygomatic bone moves at most like the
bone it is attached to) and fades over `decay_mm` (30 mm) into the defect. The extension runs on the source surface,
where the two walls of a thin bone (the sides of a zygomatic arch, the tables of the vault, a sinus wall) are far
apart; left alone they would move independently and the bone would thin (a zygomatic arch went from 3.2 to 2.0 mm and
broke in the voxel fusion). Each vertex is therefore also tied, across the thickness (up to `wall_mm`, 10 mm), to the
opposite wall, so both walls move together.

`smooth_seam` is an optional local Taubin filter on the fused mesh: only reconstructed vertices within `band_mm`
of the preserved bone move (the preserved surface never does); Taubin does not shrink the bone.
"""
from __future__ import annotations

import numpy as np
import open3d as o3d
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree


def _face_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a2 = np.linalg.norm(fn, axis=1)
    return fn / np.maximum(a2, 1e-12)[:, None], 0.5 * a2


def _vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])        # area-weighted
    n = np.zeros_like(V)
    for c in range(3):
        np.add.at(n, F[:, c], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def screened_laplacian(V: np.ndarray, F: np.ndarray):
    """(L, m): an edge-length weighted Laplacian (w_ij = area around the edge / |e_ij|^2, never negative, unlike
    cotangent weights on bad triangles) and the vertex areas, so that u^T L u + u^T diag(m) u / l^2 approximates
    the integral of |grad u|^2 + u^2 / l^2 in mm on irregular meshes."""
    n = len(V)
    _, area = _face_normals(V, F)
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    ea = np.tile(area / 3.0, 3)
    E = np.sort(E, axis=1)
    key = E[:, 0].astype(np.int64) * n + E[:, 1]
    uk, inv = np.unique(key, return_inverse=True)
    ea = np.bincount(inv.ravel(), ea)
    i, j = uk // n, uk % n
    l2 = ((V[i] - V[j]) ** 2).sum(1)
    w = ea / np.maximum(l2, 1e-8)
    W = sp.coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    L = sp.diags(np.asarray(W.sum(1)).ravel()) - W
    m = np.bincount(F.ravel(), np.repeat(area / 3.0, 3), n)
    return L.tocsr(), m


def attach_to_observed(src: o3d.geometry.TriangleMesh, observed: o3d.geometry.TriangleMesh, tau: float = 4.0,
                       max_shift: float = 2.0, cos_min: float = 0.6, decay_mm: float = 12.0):
    """Source mesh moved so that it meets the observed bone without a step (see the module docstring).
    Same frame for both meshes. Returns (new mesh, stats)."""
    V = np.asarray(src.vertices, float); F = np.asarray(src.triangles, np.int64)
    n = len(V)
    stats = dict(tau_mm=tau, max_shift_mm=max_shift, cos_min=cos_min, decay_mm=decay_mm, varfuri=int(n))
    if n == 0 or len(F) == 0:
        return o3d.geometry.TriangleMesh(src), dict(stats, ancorate_procent=0.0)
    On = np.asarray(observed.triangles, np.int64)
    Ov = np.asarray(observed.vertices, float)
    ofn, _ = _face_normals(Ov, On)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(Ov.astype(np.float32)), o3d.core.Tensor(On.astype(np.uint32)))
    cp = sc.compute_closest_points(o3d.core.Tensor(V.astype(np.float32)))
    C = cp["points"].numpy().astype(float); Cn = ofn[cp["primitive_ids"].numpy().astype(np.int64)]
    off = C - V
    d = np.linalg.norm(off, axis=1)
    s = (off * Cn).sum(1)                                   # normal offset (+ = specimen outside the source)
    tang = np.linalg.norm(off - s[:, None] * Cn, axis=1)
    cand = (d < tau) & (np.abs(s) <= max_shift) & (tang <= 0.3 + 0.25 * d)
    Vn = _vertex_normals(V, F)
    dot = (Vn * Cn).sum(1)
    flipped = bool(cand.any() and np.sum(dot[cand] < 0) > np.sum(dot[cand] > 0))   # inward-wound source
    if flipped:
        dot = -dot
    anc = cand & (dot > cos_min)
    stats.update(normale_sursa_inversate=flipped, ancorate_procent=round(float(100 * anc.mean()), 1))
    if not anc.any():
        return o3d.geometry.TriangleMesh(src), stats
    Ua = s[anc, None] * Cn[anc]
    L, m = screened_laplacian(V, F)
    A = (L + sp.diags(m / decay_mm ** 2)).tocsr()
    free = np.where(~anc)[0]; fixed = np.where(anc)[0]
    U = np.zeros((n, 3)); U[fixed] = Ua
    if len(free):
        Aff = A[free][:, free].tocsc()
        rhs = -(A[free][:, fixed] @ Ua)
        Aff = Aff + sp.identity(len(free), format="csc") * 1e-9        # isolated vertices (no faces)
        U[free] = splu(Aff).solve(rhs)
    Vnew = V + U
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Vnew), o3d.utility.Vector3iVector(F))
    if src.has_vertex_colors():
        out.vertex_colors = src.vertex_colors
    out.compute_vertex_normals()
    ua = np.linalg.norm(Ua, axis=1)
    stats.update(deplasare_ancore_mediana_mm=round(float(np.median(ua)), 2),
                 deplasare_ancore_p95_mm=round(float(np.percentile(ua, 95)), 2))
    if len(free):
        dist, _ = cKDTree(V[fixed]).query(V[free])
        uf = np.linalg.norm(U[free], axis=1)
        prop = {}
        for lo, hi in ((0, 5), (5, 10), (10, 20), (20, np.inf)):
            k = (dist >= lo) & (dist < hi)
            if k.any():
                prop[f"{lo}-{hi if np.isfinite(hi) else '∞'} mm"] = dict(mediana_mm=round(float(np.median(uf[k])), 2),
                                                                           max_mm=round(float(uf[k].max()), 2))
        stats["deplasare_propagata_dupa_distanta_de_ancore"] = prop
    return out, stats


def _observed_scene(observed):
    Ov = np.asarray(observed.vertices, float); On = np.asarray(observed.triangles, np.int64)
    ofn, _ = _face_normals(Ov, On)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(Ov.astype(np.float32)), o3d.core.Tensor(On.astype(np.uint32)))
    return sc, ofn


def _distance_bins(V, U, fixed):
    free = np.setdiff1d(np.arange(len(V)), fixed)
    if not len(free) or not len(fixed):
        return {}
    dist, _ = cKDTree(V[fixed]).query(V[free])
    uf = np.linalg.norm(U[free], axis=1)
    out = {}
    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, np.inf)):
        k = (dist >= lo) & (dist < hi)
        if k.any():
            out[f"{lo}-{hi if np.isfinite(hi) else '∞'} mm"] = dict(mediana_mm=round(float(np.median(uf[k])), 2),
                                                                     max_mm=round(float(uf[k].max()), 2))
    return out


def _wall_partners(V, F, max_mm: float = 10.0, cos_max: float = -0.5):
    """Pairs across the thickness of the bone: from each vertex a ray INTO the bone (against the outward normal, the
    orientation is read from the signed volume) to the first surface within max_mm whose normal faces the other way,
    i.e. the other wall of the same plate (the two tables of the vault, the two sides of a zygomatic arch or of a
    sinus wall). Returns (i, j, b): vertex i, the vertices j of the hit triangle and their barycentric weights b."""
    fn, _ = _face_normals(V, F)
    Vn = _vertex_normals(V, F)
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0
    inward = -Vn if vol > 0 else Vn
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    r = sc.cast_rays(o3d.core.Tensor(np.hstack([V + 1e-3 * inward, inward]).astype(np.float32)))
    t = r["t_hit"].numpy(); pid = r["primitive_ids"].numpy().astype(np.int64); uv = r["primitive_uvs"].numpy()
    ok = np.isfinite(t) & (t > 0.05) & (t <= max_mm) & (pid >= 0) & (pid < len(F))
    i = np.where(ok)[0]
    i = i[(fn[pid[i]] * Vn[i]).sum(1) < cos_max]                    # the other wall faces the other way
    u, v = uv[i, 0].astype(float), uv[i, 1].astype(float)
    b = np.stack([1.0 - u - v, u, v], 1).clip(0.0, 1.0)
    return np.repeat(i, 3), F[pid[i]].ravel(), b.ravel()


def morph_to_observed(src: o3d.geometry.TriangleMesh, observed: o3d.geometry.TriangleMesh,
                      captures=(12.0, 12.0, 9.0, 9.0, 6.0, 4.0), cos_mins=(0.3, 0.3, 0.45, 0.45, 0.6, 0.6),
                      radius_mm: float = 6.0, agree_mm: float = 2.0, decay_mm: float = 30.0, max_pull: float = 15.0,
                      n_samples: int = 80000, k: int = 8, seed: int = 0, wall_mm: float = 10.0, wall_coupling: float = 2.0):
    """Coherent morph of the source onto the observed bone (see the module docstring). Returns (new mesh, stats).
    Each pass: every sample of the observed bone pulls the nearest of its k nearest source vertices whose normal
    agrees (cos > cos_min) within the capture range; a source vertex wants the mean normal offset of its samples; an
    offset that differs by more than agree_mm from the median of the anchored vertices within radius_mm is dropped and
    the median is used as the target (coherence); anchors are hard, the rest of the source follows by a screened
    harmonic extension (no overshoot: a free part moves at most like its anchors, fading over decay_mm)."""
    V0 = np.asarray(src.vertices, float); F = np.asarray(src.triangles, np.int64)
    n = len(V0)
    stats = dict(capturi_mm=list(captures), cos_min=list(cos_mins), raza_coerenta_mm=radius_mm, abatere_admisa_mm=agree_mm,
                 decay_mm=decay_mm, varfuri=int(n))
    if n == 0 or len(F) == 0:
        return o3d.geometry.TriangleMesh(src), dict(stats, ancorate_procent=0.0)
    om = o3d.geometry.TriangleMesh(observed); om.compute_triangle_normals()
    o3d.utility.random.seed(seed)
    pc = om.sample_points_uniformly(int(n_samples), use_triangle_normal=True)
    TP, TN = np.asarray(pc.points), np.asarray(pc.normals)
    L, m = screened_laplacian(V0, F)
    A = L + sp.diags(m / decay_mm ** 2)
    if wall_coupling > 0 and wall_mm > 0:
        # the two walls of a thin bone are far apart ALONG the surface, so a surface solve would move them independently
        # (a zygomatic arch pulled on its outer side only gets thinner and breaks in the voxel fusion): positive edges
        # across the thickness make them move together, and keep the no-overshoot property
        wi, wj, wb = _wall_partners(V0, F, wall_mm)
        wv = wall_coupling * np.asarray(L.diagonal()).ravel()[wi] * wb
        Wc = sp.coo_matrix((np.r_[wv, wv], (np.r_[wi, wj], np.r_[wj, wi])), shape=(n, n)).tocsr()
        A = A + sp.diags(np.asarray(Wc.sum(1)).ravel()) - Wc
        stats.update(cuplaj_pereti=dict(grosime_max_mm=wall_mm, pondere=wall_coupling,
                                        varfuri_cuplate_procent=round(float(100 * len(np.unique(wi)) / n), 1)))
    A = A.tocsr()
    U = np.zeros((n, 3)); anc = np.zeros(n, bool); flipped = None; passes = []; rejected = 0; Ua = np.zeros((0, 3))
    for tau, cmin in zip(captures, cos_mins):
        V = V0 + U; Nv = _vertex_normals(V, F)
        d, ii = cKDTree(V).query(TP, k=min(k, n))
        d, ii = d.reshape(len(TP), -1), ii.reshape(len(TP), -1)
        if flipped is None:                                    # inward-wound source: decided on the nearest pairs
            dot0 = (TN * Nv[ii[:, 0]]).sum(1)[d[:, 0] < tau]
            flipped = bool(len(dot0) and np.sum(dot0 < 0) > np.sum(dot0 > 0))
        if flipped:
            Nv = -Nv
        ok = ((TN[:, None, :] * Nv[ii]).sum(2) > cmin) & (d < tau)
        first = np.where(ok.any(1), ok.argmax(1), -1); sel = first >= 0
        ib = ii[sel, first[sel]]; Pb, Nb = TP[sel], TN[sel]
        near = np.linalg.norm(Pb - V0[ib], axis=1) <= max_pull     # no creeping towards far structures
        ib, Pb, Nb = ib[near], Pb[near], Nb[near]
        cnt = np.bincount(ib, minlength=n).astype(float); has = np.where(cnt > 0)[0]
        if not len(has):
            break
        mp = np.stack([np.bincount(ib, Pb[:, c], n) for c in range(3)], 1) / np.maximum(cnt, 1)[:, None]
        mn = np.stack([np.bincount(ib, Nb[:, c], n) for c in range(3)], 1)
        mn /= np.maximum(np.linalg.norm(mn, axis=1, keepdims=True), 1e-12)
        T = U[has] + (((mp[has] - V[has]) * mn[has]).sum(1))[:, None] * mn[has]   # total displacement wanted
        nb = cKDTree(V0[has]).query_ball_point(V0[has], radius_mm)
        med = np.array([np.median(T[j], axis=0) for j in nb])
        good = np.linalg.norm(T - med, axis=1) <= agree_mm
        anc = np.zeros(n, bool); anc[has[good]] = True; Ua = med[good]; rejected = int((~good).sum())
        free = np.where(~anc)[0]; fixed = np.where(anc)[0]
        U = np.zeros((n, 3)); U[fixed] = Ua
        if len(free):
            U[free] = splu((A[free][:, free] + sp.identity(len(free)) * 1e-9).tocsc()).solve(-(A[free][:, fixed] @ Ua))
        passes.append(dict(captura_mm=tau, perechi=int(len(has)), ancore=int(anc.sum()), respinse_incoerente=rejected))
    stats.update(normale_sursa_inversate=bool(flipped), ancorate_procent=round(float(100 * anc.mean()), 1), treceri=passes)
    if not anc.any():
        return o3d.geometry.TriangleMesh(src), stats
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V0 + U), o3d.utility.Vector3iVector(F))
    if src.has_vertex_colors():
        out.vertex_colors = src.vertex_colors
    out.compute_vertex_normals()
    ua = np.linalg.norm(Ua, axis=1)
    stats.update(deplasare_ancore_mediana_mm=round(float(np.median(ua)), 2),
                 deplasare_ancore_p95_mm=round(float(np.percentile(ua, 95)), 2),
                 deplasare_max_mm=round(float(np.linalg.norm(U, axis=1).max()), 2),
                 perechi_incoerente_procent=round(float(100 * rejected / max(passes[-1]["perechi"], 1)), 1),
                 deplasare_propagata_dupa_distanta_de_ancore=_distance_bins(V0, U, np.where(anc)[0]))
    return out, stats


def attach_sources(sources: list, observed: o3d.geometry.TriangleMesh, attach=True, log=None):
    """attach_to_observed on every source; attach = True (defaults) or a dict of its keyword arguments, where the
    extra key "morph" (True or a dict of morph_to_observed arguments) runs the coherent morph first.
    Returns (sources, stats per source)."""
    kw = dict(attach) if isinstance(attach, dict) else {}
    morph = kw.pop("morph", False)
    out, st = [], []
    for k, s in enumerate(sources):
        mst = None
        if morph:
            s, mst = morph_to_observed(s, observed, **(morph if isinstance(morph, dict) else {}))
        m, info = attach_to_observed(s, observed, **kw)
        if mst is not None:
            info["morph"] = mst
        out.append(m); st.append(info)
        if log:
            if mst is not None:
                log(f"  morph sursa {k + 1}/{len(sources)}: {mst['ancorate_procent']:.0f}% din vârfuri pe osul păstrat, "
                    f"deplasare mediană {mst.get('deplasare_ancore_mediana_mm', 0):.2f} mm (p95 "
                    f"{mst.get('deplasare_ancore_p95_mm', 0):.2f} mm), {mst.get('perechi_incoerente_procent', 0):.0f}% "
                    f"perechi respinse ca incoerente")
            log(f"  racordare sursa {k + 1}/{len(sources)}: {info['ancorate_procent']:.0f}% din vârfuri ancorate pe osul "
                f"păstrat, deplasare mediană {info.get('deplasare_ancore_mediana_mm', 0):.2f} mm")
    return out, st


def smooth_seam(mesh: o3d.geometry.TriangleMesh, movable: np.ndarray, observed: o3d.geometry.TriangleMesh,
                band_mm: float = 3.0, iters: int = 10, lam: float = 0.5, mu: float = -0.53):
    """Taubin smoothing (lam / mu steps, no shrinkage) of the `movable` vertices (reconstructed) that lie within
    `band_mm` of the observed bone; every other vertex is fixed. In place; returns the number of moved vertices."""
    V = np.asarray(mesh.vertices, float).copy(); F = np.asarray(mesh.triangles, np.int64)
    if iters <= 0 or not np.any(movable):
        return 0
    sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(observed))
    idx = np.where(movable)[0]
    dist = sc.compute_distance(o3d.core.Tensor(V[idx].astype(np.float32))).numpy()
    sel = np.zeros(len(V), bool); sel[idx[dist <= band_mm]] = True
    if not sel.any():
        return 0
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    Adj = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])),
                        shape=(len(V), len(V))).tocsr()
    Adj.data[:] = 1.0
    deg = np.maximum(np.asarray(Adj.sum(1)).ravel(), 1)
    for _ in range(iters):
        for f in (lam, mu):
            Lv = (Adj @ V) / deg[:, None] - V
            V[sel] += f * Lv[sel]
    mesh.vertices = o3d.utility.Vector3dVector(V)
    mesh.compute_vertex_normals()
    return int(sel.sum())
