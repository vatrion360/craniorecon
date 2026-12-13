"""Etapa 3.5: validare „leave-one-out" a completării din șabloane, cu tiparul de lipsă al specimenului.

Pentru fiecare craniu de test T (MUG500+, complet, adevăr cunoscut):
  1. T adus pe specimen doar prin similaritate (poziție, rotație, scară): un craniu real, nedeformat
     (protocolul vechi îl deforma și CPD, ceea ce putea crea forme pe care nu le are niciun craniu real)
  2. „specimen sintetic": păstrăm din T doar osul aflat la ≤ 3 mm de osul EXISTENT al specimenului
     (original + oglindit) => exact tiparul de conservare al specimenului, dar pe un craniu cu adevăr
  3. adevărul = osul lui T din zonele lipsă (aceeași zonă permisă ca la completare)
  4. completare cu exact același algoritm, din alte cranii (T exclus): clasare pe un grup de candidați,
     cele mai bune K, geometrie din medoid, incertitudine din ansamblu
  5. erori: acuratețe (suprafața reconstruită -> adevăr) și completitudine (adevăr -> reconstrucție),
     pe regiuni (sectoare din centrul neurocraniului), plus calibrarea hărții de incertitudine

Rulare:  .venv\\Scripts\\python -m craniorecon.validate --n 10 --out results/07_validare
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import cKDTree

from .complete import (SpecimenContext, _rank_one, complete, deformed_template, drop_crumbs, load_registrations,
                       load_template, make_roi, rank_score)
from .frame import Plane
from .mirror import braincase_centre
from .voxel import Grid, occupancy, to_mesh, unsigned_distance_to_mesh

REGIONS = ["calotă", "față / orbite", "lateral stânga", "lateral dreapta", "bază", "occipital"]


def region_of(P: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Sector of each point seen from the braincase centre (cranial frame: x=R, y=A, z=S)."""
    d = P - centre
    el = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    az = np.degrees(np.arctan2(-d[:, 0], d[:, 1]))            # 0 = anterior, +90 = LEFT
    out = np.full(len(P), 5)
    out[(np.abs(az) <= 140) & (az <= -40)] = 3
    out[(az >= 40) & (az <= 140)] = 2
    out[np.abs(az) < 40] = 1
    out[el < -45] = 4
    out[el > 40] = 0
    return out


def condyle_level(ctx: SpecimenContext) -> float:
    Vm = np.asarray(ctx.mandible.vertices)
    return float(Vm[np.abs(Vm[:, 0]) > 25][:, 2].max())


def bizygomatic(P: np.ndarray, ctx: SpecimenContext) -> float:
    """Max transverse width at the zygomatic-arch level: above the condyle top (so no mandible),
    in the middle third of the face depth."""
    yf = np.asarray(ctx.cranium.vertices)[:, 1].max(); zc = condyle_level(ctx)
    Q = P[(P[:, 1] > yf - 95) & (P[:, 1] < yf - 35) & (P[:, 2] > zc + 2) & (P[:, 2] < zc + 20)]
    return float(Q[:, 0].max() - Q[:, 0].min()) if len(Q) else float("nan")


def truth_skull(cid: str, reg: dict, deform: bool = False) -> o3d.geometry.TriangleMesh:
    """Test skull in the specimen frame. deform=False (default): similarity only, i.e. a real,
    undistorted skull; deform=True: also warped onto the specimen by CPD (old protocol, the warp
    can create shapes no real skull has)."""
    m = deformed_template(cid, reg) if deform else load_template(cid).transform(reg["T"])
    return drop_crumbs(m)            # floating CT crumbs are not anatomy to reconstruct


def cranial_surface(cid: str):
    """The test skull's cranium as captured by the dense SSM correspondence (reference topology:
    cranium only), in the specimen's cranial frame; None if not available."""
    from .ssm import load_reference, ref_dir, to_mesh
    SSM_DIR = ref_dir()
    f = SSM_DIR / "corespondente" / f"{cid}.npy"
    if not f.exists():
        return None
    meta = {json.loads(l)["id"]: json.loads(l) for l in open(SSM_DIR / "corespondente.jsonl", encoding="utf-8")}
    Ti = np.linalg.inv(np.asarray(meta[cid]["T_target"]))
    V = np.load(f).astype(float) @ Ti[:3, :3].T + Ti[:3, 3]
    return to_mesh(V, load_reference()[1])


def cranial_only(T: o3d.geometry.TriangleMesh, cid: str, max_mm=3.0) -> o3d.geometry.TriangleMesh:
    """Truth restricted to cranial anatomy: drops attached cervical vertebrae, mandible parts and
    other structures farther than max_mm from the skull's own cranial surface (they are not part
    of the cranium to reconstruct; the ROI spine rule does not catch an atlas lying forward)."""
    cs = cranial_surface(cid)
    if cs is None:
        return T
    m = o3d.geometry.TriangleMesh(T)
    m.remove_vertices_by_mask(unsigned_distance_to_mesh(cs, np.asarray(m.vertices)) > max_mm)
    m.compute_vertex_normals()
    return m


def specimen_observed_vertices(ctx: SpecimenContext, tol=2.5):
    """Which vertices of the cranial reference topology the specimen preserves (original + mirrored
    bone within tol of the SSM fitted to the specimen). Cached."""
    from .ssm import fit_partial, load_model, observed_points, ref_dir, require_usable_model
    require_usable_model()                           # also for a cached result: it comes from that model
    f = ref_dir() / "specimen_observat.npz"
    fp = specimen_fingerprint(ctx, tol)
    if f.exists():
        d = np.load(f)
        if str(d["fingerprint"]) == fp:              # only the specimen (and tolerance) it was computed for
            return d["obs"]
    model = load_model(kernel=False)         # the cut pattern stays the one of the PCA model (cached, results/07)
    P, N = observed_points(ctx.cranium)
    Xw, _, _ = fit_partial(model, P, N)
    obs = unsigned_distance_to_mesh(ctx.cranium, Xw) <= tol
    np.savez_compressed(f, obs=obs, fingerprint=fp)
    return obs


def specimen_fingerprint(ctx: SpecimenContext, tol=2.5) -> str:
    """Identity of a specimen context: its cranial frame, size, extent and a sample of its vertices."""
    import hashlib
    V = np.asarray(ctx.cranium.vertices)
    sample = V[:: max(1, len(V) // 2000)]
    h = hashlib.sha1()
    for a in (np.round(ctx.F, 4), np.array([len(V), len(ctx.cranium.triangles), tol]), np.round(V.min(0), 2),
              np.round(V.max(0), 2), np.round(sample, 2)):
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()


def _anatomic_distance(cid: str, ctx: SpecimenContext, grid: Grid):
    """Distance (mm) from every voxel to the test skull's surface in the anatomical regions the
    specimen preserves (transferred through the dense correspondence)."""
    cs = cranial_surface(cid)
    obs = specimen_observed_vertices(ctx)
    F = np.asarray(cs.triangles)
    sub = o3d.geometry.TriangleMesh(cs.vertices, o3d.utility.Vector3iVector(F[obs[F].all(1)]))
    P = np.asarray(sub.sample_points_uniformly(1_500_000).points)
    ijk = np.round((P - grid.origin) / grid.spacing).astype(int)
    ok = np.all((ijk >= 0) & (ijk < np.array(grid.shape)), 1)
    mark = np.zeros(grid.shape, bool); mark[tuple(ijk[ok].T)] = True
    return ndimage.distance_transform_edt(~mark) * grid.spacing


def arch_extent(P: np.ndarray, ctx: SpecimenContext, min_pts=30):
    """Lateral reach (mm from the midsagittal plane) of the points in the zygomatic-arch window, per
    side (left = -x, right = +x); NaN where the window holds too few points (that side's arch is not
    in the set). 99th percentile: robust to stray voxels."""
    Vc = np.asarray(ctx.cranium.vertices); yf = Vc[:, 1].max(); zc = condyle_level(ctx)
    Q = P[(P[:, 1] > yf - 95) & (P[:, 1] < yf - 35) & (P[:, 2] > zc + 2) & (P[:, 2] < zc + 20) & (np.abs(P[:, 0]) > 40)]
    out = []
    for sgn in (-1, 1):
        x = sgn * Q[:, 0]; x = x[x > 0]
        out.append(float(np.percentile(x, 99)) if len(x) >= min_pts else float("nan"))
    return out


def synthetic_case(ctx: SpecimenContext, reg: dict, cid: str, spacing=0.5, keep_mm=3.0, deform_truth=False,
                   only_cranial=True, pattern="anatomic"):
    """Ground-truth skull in the specimen frame, its partial version (specimen preservation pattern)
    and the truth points in the missing zones.
    pattern='anatomic' (default): the test skull keeps its bone within keep_mm of ITS OWN surface in the
      anatomical regions the specimen preserves (transfer through the dense correspondence). The
      missing zones are anatomically the specimen's, but the shape stays the test skull's.
    pattern='contur': bone within keep_mm of the SPECIMEN's bone. Biased: where the test skull is wider
      than the specimen, the cut leaves flat artificial walls on the specimen's outline (narrower face).
    Returns (truth mesh for the metrics, partial mesh, truth points, visible-from-outside flags)."""
    T = truth_skull(cid, reg, deform_truth)
    grid = Grid.around(np.asarray(ctx.cranium.vertices), spacing, margin=12.0)
    Ot = occupancy(T, grid)
    if pattern == "anatomic" and cranial_surface(cid) is not None:
        ds = _anatomic_distance(cid, ctx, grid)
    else:
        Os = occupancy(ctx.cranium, grid)
        ds = ndimage.distance_transform_edt(~Os) * spacing
    partial = Ot & (ds <= keep_mm)
    lab, n = ndimage.label(partial, structure=np.ones((3, 3, 3)))
    if n > 1:                                                     # drop crumbs
        v = np.bincount(lab.ravel()); v[0] = 0
        partial = np.isin(lab, np.where(v >= 2000)[0])
    roi = make_roi(ctx)(grid)
    miss = Ot & (ds > keep_mm) & roi
    surf = miss & ~ndimage.binary_erosion(Ot)                    # truth surface voxels in missing zones
    truth_pts = grid.to_world(np.argwhere(surf).astype(float))
    pm = to_mesh(partial, grid, sigma_vox=0.6)
    pm = pm.simplify_quadric_decimation(400000) if len(pm.triangles) > 400000 else pm
    pm.compute_vertex_normals()
    vis = visible_from_outside(T, truth_pts)
    if only_cranial:
        Tc = cranial_only(T, cid)
        cs = cranial_surface(cid)
        if cs is not None:
            keep = unsigned_distance_to_mesh(cs, truth_pts) <= 3.0
            truth_pts, vis = truth_pts[keep], vis[keep]
        T = Tc
    return T, pm, truth_pts, vis


def visible_from_outside(mesh: o3d.geometry.TriangleMesh, P: np.ndarray, n_dirs=60) -> np.ndarray:
    """True for points visible from at least one of n_dirs directions (rays leaving the point hit
    nothing). Excludes internal CT anatomy (sinus walls, ethmoid, turbinates, petrous interior) that
    a surface scan of a dry skull cannot capture either."""
    scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    i = np.arange(n_dirs) + 0.5
    phi, th = np.arccos(1 - 2 * i / n_dirs), np.pi * (1 + 5 ** 0.5) * i
    D = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    vis = np.zeros(len(P), bool)
    for d in D:
        todo = np.where(~vis)[0]
        if not len(todo):
            break
        r = np.hstack([P[todo] + d * 0.8, np.broadcast_to(d, (len(todo), 3))]).astype(np.float32)
        hit = np.isfinite(scene.cast_rays(o3d.core.Tensor(r))["t_hit"].numpy())
        vis[todo[~hit]] = True
    return vis


def case_context(ctx: SpecimenContext, partial: o3d.geometry.TriangleMesh, n_pts=6000) -> SpecimenContext:
    pc = partial.sample_points_uniformly(n_pts * 3).farthest_point_down_sample(n_pts)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4, max_nn=30))
    return SpecimenContext(ctx.F, partial, ctx.mandible, ctx.z_cut, np.asarray(pc.points), np.asarray(pc.normals))


def evaluate(full: o3d.geometry.TriangleMesh, unc: np.ndarray, partial: o3d.geometry.TriangleMesh,
             truth: o3d.geometry.TriangleMesh, truth_pts_all: np.ndarray, vis: np.ndarray, centre: np.ndarray,
             ctx_for_zyg: SpecimenContext | None = None) -> dict:
    """Main metrics on the externally visible truth surface; 'toate_structurile' includes internal CT anatomy."""
    V = np.asarray(full.vertices)
    new = unsigned_distance_to_mesh(partial, V) > 0.6
    Vn = V[new]
    acc = unsigned_distance_to_mesh(truth, Vn)                    # reconstructed -> truth
    comp_all = unsigned_distance_to_mesh(full, truth_pts_all)      # truth -> reconstructed
    truth_pts, comp = truth_pts_all[vis], comp_all[vis]
    ra, rc = region_of(Vn, centre), region_of(truth_pts, centre)
    out = {"global": dict(acc_median=float(np.median(acc)), acc_p95=float(np.percentile(acc, 95)),
                          comp_median=float(np.median(comp)), comp_p95=float(np.percentile(comp, 95)),
                          comp_within_2mm=float(np.mean(comp <= 2.0)), n_new=int(len(Vn)), n_truth=int(len(truth_pts))),
           "toate_structurile": dict(comp_median=float(np.median(comp_all)), comp_within_2mm=float(np.mean(comp_all <= 2.0)),
                                     visible_fraction=float(vis.mean()))}
    for k, name in enumerate(REGIONS):
        a, c = acc[ra == k], comp[rc == k]
        if len(c) < 50:
            continue
        out[name] = dict(acc_median=float(np.median(a)) if len(a) else None,
                         acc_p95=float(np.percentile(a, 95)) if len(a) else None,
                         comp_median=float(np.median(c)), comp_p95=float(np.percentile(c, 95)),
                         comp_within_2mm=float(np.mean(c <= 2.0)), n_truth=int(len(c)))
    # bizygomatic breadth (face width, key for facial reconstruction): measured on the MISSING part
    # only. Lateral reach of the reconstructed arch vs the true arch, per side, summed; the whole-skull
    # max breadth was misleading (preserved arch roots are often the widest point).
    if ctx_for_zyg is not None:
        et, er = arch_extent(truth_pts_all, ctx_for_zyg), arch_extent(Vn, ctx_for_zyg)
        ep = arch_extent(np.asarray(partial.vertices), ctx_for_zyg, min_pts=1)
        sides = [s for s in (0, 1) if np.isfinite(et[s])]
        if sides:
            # a side with nothing reconstructed in the window keeps the preserved reach (or 0)
            rr = [er[s] if np.isfinite(er[s]) else (ep[s] if np.isfinite(ep[s]) else 0.0) for s in (0, 1)]
            k = 2.0 / len(sides)
            out["bizigomatic"] = dict(adevar_mm=float(sum(et[s] for s in sides) * k),
                                      reconstruit_mm=float(sum(rr[s] for s in sides) * k),
                                      eroare_mm=float(sum(rr[s] - et[s] for s in sides) * k), laturi=len(sides))
    # uncertainty calibration: does the predicted uncertainty rank the real error?
    if len(Vn) > 100:
        from scipy.stats import spearmanr
        u = unc[new]
        out["calibrare"] = dict(spearman=float(spearmanr(u, acc).correlation),
                                eroare_mediana_pe_incertitudine={f"{lo}-{hi} mm": float(np.median(acc[(u >= lo) & (u < hi)]))
                                                                 for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 99))
                                                                 if ((u >= lo) & (u < hi)).sum() > 30})
        out["_acc"] = acc.tolist(); out["_unc"] = u.tolist()
    return out


def run_case(cid: str, ctx: SpecimenContext, regs_spec: dict, pool: list, out_dir: Path, K=8, workers=14, log=print,
             roi_kw=None):
    t0 = time.time()
    T, partial, truth_pts, vis = synthetic_case(ctx, regs_spec[cid], cid)
    cctx = case_context(ctx, partial)
    case_dir = out_dir / cid; (case_dir / "ctx").mkdir(parents=True, exist_ok=True)
    cctx.save(case_dir / "ctx")
    log(f"[{cid}] caz sintetic: {len(truth_pts)} puncte de adevăr în zonele lipsă, {100*vis.mean():.0f}% vizibile din exterior "
        f"({time.time()-t0:.0f} s)")
    res = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_rank_one, c, str(case_dir / "ctx")) for c in pool if c != cid]
        for fu in as_completed(futs):
            try:
                r = fu.result(); r["rank_score"] = rank_score(r); res[r["id"]] = r
            except Exception as e:
                log(f"  eroare clasare: {e}")
    top = sorted(res.values(), key=lambda r: r["rank_score"])[:K]
    log(f"[{cid}] clasare pe {len(res)} candidați: {[r['id'] for r in top]} ({time.time()-t0:.0f} s)")
    full, unc, st = complete(cctx, top, spacing=0.5, mode="medoid", roi_kw=roi_kw, log=lambda *a: None)
    centre = braincase_centre(np.asarray(ctx.cranium.vertices), Plane([1.0, 0.0, 0.0], 0.0))
    ev = evaluate(full, unc, partial, T, truth_pts, vis, centre, ctx_for_zyg=ctx)
    ev["templates"] = [r["id"] for r in top]; ev["geometry_from"] = st["geometry_from"]; ev["seconds"] = round(time.time() - t0)
    o3d.io.write_triangle_mesh(str(case_dir / "partial.ply"), partial)
    o3d.io.write_triangle_mesh(str(case_dir / "completat.ply"), full)
    o3d.io.write_triangle_mesh(str(case_dir / "adevar.ply"), T)
    np.save(case_dir / "incertitudine.npy", unc)
    json.dump({k: v for k, v in ev.items() if not k.startswith("_")}, open(case_dir / "rezultat.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    g = ev["global"]
    bz = ev.get("bizigomatic", {})
    log(f"[{cid}] acuratețe mediană {g['acc_median']:.2f} mm (p95 {g['acc_p95']:.2f}); completitudine mediană "
        f"{g['comp_median']:.2f} mm, {100*g['comp_within_2mm']:.0f}% din adevăr la ≤2 mm; bizigomatic "
        f"{bz.get('adevar_mm', float('nan')):.1f} -> {bz.get('reconstruit_mm', float('nan')):.1f} mm ({ev['seconds']} s)")
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="results/05_completare/sesiune", help="clasarea specimenului")
    ap.add_argument("--out", default="results/07_validare")
    ap.add_argument("--n", type=int, default=10, help="câte cranii de test")
    ap.add_argument("--pool", type=int, default=80, help="câți candidați se clasează pentru fiecare caz")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ramus", type=float, default=None, help="excluderea sub condil (mm); implicit cea din make_roi")
    ap.add_argument("--tests", default=None, help="ID-uri de test separate prin virgulă (altfel alese aleator)")
    a = ap.parse_args()
    roi_kw = None if a.ramus is None else dict(ramus_clear=a.ramus)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ctx = SpecimenContext.load(Path(a.work) / "ctx")
    regs = load_registrations(a.work)
    order = list(regs)                                   # sorted by the specimen ranking
    rng = np.random.default_rng(a.seed)
    # test skulls: similar population as the specimen (ranks 9..200), never the specimen's own top-8
    tests = a.tests.split(",") if a.tests else [str(c) for c in rng.choice(order[8:200], size=a.n, replace=False)]
    pool_base = order[:a.pool + a.n]
    json.dump(dict(tests=tests, pool=a.pool, K=a.K, seed=a.seed), open(out / "config.json", "w"), indent=1)
    allres = {}
    for cid in tests:
        pool = [c for c in pool_base if c not in tests][:a.pool]          # tests never used as templates
        try:
            allres[cid] = run_case(cid, ctx, regs, pool, out, K=a.K, roi_kw=roi_kw)
        except Exception as e:
            import traceback; print(f"[{cid}] EROARE: {traceback.format_exc()}")
    np.save(out / "toate.npy", allres, allow_pickle=True)
    summarize(allres, out)


def summarize(allres: dict, out: Path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows, lines = [], ["| Regiune | Acuratețe mediană (mm) | Acuratețe p95 (mm) | Completitudine mediană (mm) | Adevăr la ≤ 2 mm | Cazuri |",
                       "|---|---|---|---|---|---|"]
    for name in ["global"] + REGIONS:
        vals = [r[name] for r in allres.values() if name in r]
        if not vals:
            continue
        f = lambda k: [v[k] for v in vals if v.get(k) is not None]
        row = dict(regiune=name, acc_median=float(np.median(f("acc_median"))), acc_p95=float(np.median(f("acc_p95"))),
                   comp_median=float(np.median(f("comp_median"))), within2=float(np.median(f("comp_within_2mm"))), n=len(vals))
        rows.append(row)
        lines.append(f"| {name} | {row['acc_median']:.2f} | {row['acc_p95']:.2f} | {row['comp_median']:.2f} | "
                     f"{100*row['within2']:.0f}% | {row['n']} |")
    sp = [r["calibrare"]["spearman"] for r in allres.values() if "calibrare" in r]
    bz = np.array([r["bizigomatic"]["eroare_mm"] for r in allres.values() if "bizigomatic" in r])
    bz = bz[np.isfinite(bz)]
    zyg_line = (f"\n\nLățime bizigomatică (reconstruit − adevăr): medie {bz.mean():+.1f} mm, mediană absolută "
                f"{np.median(np.abs(bz)):.1f} mm, maxim absolut {np.abs(bz).max():.1f} mm ({len(bz)} cazuri)") if len(bz) else ""
    (out / "rezumat.md").write_text("\n".join(lines) + f"\n\nCalibrarea incertitudinii (Spearman, mediană pe cazuri): "
                                    f"{np.median(sp):.2f}" + zyg_line + "\n", encoding="utf-8")
    json.dump(rows, open(out / "rezumat.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    # plots
    acc = np.concatenate([r["_acc"] for r in allres.values() if "_acc" in r])
    unc = np.concatenate([r["_unc"] for r in allres.values() if "_unc" in r])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    reg = [r for r in rows if r["regiune"] != "global"]
    ax[0].bar([r["regiune"] for r in reg], [r["acc_median"] for r in reg], label="acuratețe mediană")
    ax[0].bar([r["regiune"] for r in reg], [r["acc_p95"] for r in reg], alpha=0.3, label="acuratețe p95")
    ax[0].set_ylabel("mm"); ax[0].set_title("Eroarea reconstrucției pe regiuni (cranii de test)"); ax[0].legend()
    ax[0].tick_params(axis="x", rotation=20)
    bins = [0, 1, 2, 3, 4, 5, 6, 8, 12]
    idx = np.digitize(unc, bins)
    med = [np.median(acc[idx == i]) if (idx == i).sum() > 50 else np.nan for i in range(1, len(bins))]
    ax[1].plot([(bins[i] + bins[i + 1]) / 2 for i in range(len(bins) - 1)], med, "o-")
    ax[1].plot([0, 10], [0, 10], "k--", lw=0.6, label="ideal")
    ax[1].set_xlabel("incertitudine prezisă (mm)"); ax[1].set_ylabel("eroare reală mediană (mm)")
    ax[1].set_title(f"Calibrarea hărții de incertitudine (Spearman {np.median(sp):.2f})"); ax[1].legend()
    plt.tight_layout(); plt.savefig(out / "grafice_validare.png", dpi=80)
    print((out / "rezumat.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
