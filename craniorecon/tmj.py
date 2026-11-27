"""Etapa 3.5b: reverificarea articulării pe regiunea temporo-mandibulară reconstruită.

Fosele glenoide lipsesc bilateral pe specimen, deci în etapa 2 poziția mandibulei a rezultat doar din ocluzie și
din retragerea limitată a condilului. Aici se verifică independent: capul condilian față de osul prezis de modelul
statistic de formă (suprafața completă a modelului potrivit pe osul existent, NU rezultatul fuzionat, unde zona
permisă ține osul nou la ≥ 3 mm de mandibulă și ar ascunde un conflict).

Măsurători (cadrul cranian: x = dreapta, y = anterior, z = superior):
  - cât din capul condilian (12 mm în jurul vârfului) ar fi în interiorul osului prezis și cât de adânc
    (număr de înfășurare; o articulație corectă pe craniu uscat are 0% și un spațiu de ~2-3 mm)
  - precizia modelului în regiunea articulației (15 mm în jurul fiecărui condil): pe cele 10 cranii de test ale
    validării leave-one-out (aceleași zone lipsă), distanța dintre suprafața prezisă și cea reală. Dă pragul
    peste care un conflict nu se mai explică prin eroarea modelului.

Ce NU se măsoară: tavanul fosei (os de ~1 mm, des lipsă în segmentările CT, deci și în model) nu e destul de sigur
pentru spațiul articular superior. Detectarea automată a vârfului fosei și extragerea condililor din CT-urile
MUG500+ brute au fost încercate și respinse (rezultate instabile: suporturi de cap, mandibule fragmentate).

Rulare:  .venv\\Scripts\\python -m craniorecon.tmj
"""
from __future__ import annotations

import json

import numpy as np
import open3d as o3d

from .complete import ROOT, SpecimenContext
from .ssm import SPEC_WORK, TESTS_DEFAULT, ref_dir

SIDES = (("stânga", -1), ("dreapta", 1))
OUT = ROOT / "results/09_articulare_fose"


def ramus_peaks(P: np.ndarray, sgn: int):
    """Condyle top (POSTERIOR peak of the ramus profile) and coronoid top (anterior peak) of one side,
    cranial frame. The coronoid process can be higher than the condyle; the sigmoid notch lies between."""
    lat = sgn * P[:, 0] > 25
    y0 = P[lat, 1].min()
    bins = np.arange(y0, y0 + 60, 2.0)
    prof = np.array([P[lat & (P[:, 1] >= b) & (P[:, 1] < b + 2), 2].max(initial=-np.inf) for b in bins])
    fin = np.where(np.isfinite(prof), prof, np.nan)
    peaks = [i for i in range(1, len(bins) - 1) if np.isfinite(prof[i]) and prof[i] >= prof[i - 1] and prof[i] >= prof[i + 1]
             and prof[i] - np.nanmin(fin[i:i + 8]) > 4]
    yc = bins[peaks[0]] + 1.0 if peaks else y0 + 10
    cand = lat & (np.abs(P[:, 1] - yc) < 8)
    cond = P[cand][np.argmax(P[cand, 2])]
    cor = None
    later = [i for i in peaks[1:] if bins[i] > yc + 10]
    if later:
        j = max(later, key=lambda i: prof[i])
        cc = lat & (np.abs(P[:, 1] - (bins[j] + 1.0)) < 6)
        cor = P[cc][np.argmax(P[cc, 2])]
    return cond, cor


def condyle_heads(mand: o3d.geometry.TriangleMesh, n=300000) -> dict:
    """Condylar head surface samples (within 12 mm of the top, ≤ 8 mm below it) and top, per side."""
    P = np.asarray(mand.sample_points_uniformly(n).points)
    out = {}
    for name, sgn in SIDES:
        top, cor = ramus_peaks(P, sgn)
        lat = sgn * P[:, 0] > 25
        head = lat & (np.linalg.norm(P - top, axis=1) < 12) & (P[:, 2] > top[2] - 8)
        out[name] = dict(top=top, P=P[head], coronoid=cor)
    return out


# conflict classes on the mandible surface (colours: mandible base, contact, conflict within / beyond the margin)
CONFLICT_COLORS = np.array([[0.80, 0.74, 0.90], [0.98, 0.85, 0.20], [0.97, 0.55, 0.15], [0.86, 0.12, 0.12]])


def mandible_conflicts(mand: o3d.geometry.TriangleMesh, cranium: o3d.geometry.TriangleMesh, cranium_unc=None,
                       existing_margin=0.5, contact_mm=1.0, max_faces=400000) -> dict:
    """Where the mandible collides with or touches the (completed) cranium; both meshes in the cranial frame.
    Signed distance per mandible vertex (negative = inside the cranium's bone). The tolerated depth is the
    expected error of the cranium there: cranium_unc of the nearest cranium vertex for reconstructed bone,
    existing_margin for original / mirrored bone (cranium_unc == 0).
    Classes: 0 free, 1 contact (< contact_mm), 2 inside but within the margin, 3 inside beyond the margin.
    Returns dict(cls, sd, colors, zones summary)."""
    import igl
    cr = cranium if len(cranium.triangles) <= max_faces else cranium.simplify_quadric_decimation(max_faces)
    Vc, Fc = np.asarray(cr.vertices, float), np.asarray(cr.triangles, np.int64)
    Vm = np.asarray(mand.vertices, float)
    inside = igl.fast_winding_number(Vc, Fc, Vm) > 0.5
    scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(cr))
    d = scene.compute_distance(o3d.core.Tensor(Vm.astype(np.float32))).numpy().astype(float)
    sd = np.where(inside, -d, d)
    margin = np.full(len(Vm), existing_margin)
    if cranium_unc is not None:
        from scipy.spatial import cKDTree
        _, idx = cKDTree(np.asarray(cranium.vertices)).query(Vm)
        u = np.asarray(cranium_unc)[idx]
        margin = np.where(u > 0, u, existing_margin)
    cls = np.zeros(len(Vm), int)
    cls[sd < contact_mm] = 1
    cls[sd < -0.3] = 2
    cls[sd < -margin] = 3
    # zones: condylar heads, coronoid processes, rest (body, teeth)
    zones = {}
    zone_of = np.full(len(Vm), "restul mandibulei (ram, corp, dinți)", dtype=object)
    for name, sgn in SIDES:
        cond, cor = ramus_peaks(Vm, sgn)
        zone_of[(np.linalg.norm(Vm - cond, axis=1) < 12) & (Vm[:, 2] > cond[2] - 8)] = f"condil {name}"
        if cor is not None:
            zone_of[(np.linalg.norm(Vm - cor, axis=1) < 10) & (Vm[:, 2] > cor[2] - 10)] = f"coronoid {name}"
    for z in [f"condil {n}" for n, _ in SIDES] + [f"coronoid {n}" for n, _ in SIDES] + ["restul mandibulei (ram, corp, dinți)"]:
        m = zone_of == z
        if not m.any():
            continue
        zones[z] = dict(penetrare_max_mm=float(max(0.0, -sd[m].min())), distanta_min_mm=float(sd[m].min()),
                        peste_marja_procent=float(100 * np.mean(cls[m] == 3)), in_marja_procent=float(100 * np.mean(cls[m] == 2)),
                        contact_procent=float(100 * np.mean(cls[m] == 1)), marja_mm=float(np.median(margin[m])))
    return dict(cls=cls, sd=sd, colors=CONFLICT_COLORS[cls], zones=zones)


def penetration(head_pts: np.ndarray, mesh: o3d.geometry.TriangleMesh) -> dict:
    """Share of the condylar head inside the bone of `mesh` (generalized winding number) and its depth."""
    import igl
    from .voxel import unsigned_distance_to_mesh
    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.triangles, np.int64)
    inside = igl.fast_winding_number(V, F, head_pts) > 0.5
    d = unsigned_distance_to_mesh(mesh, head_pts[inside]) if inside.any() else np.zeros(1)
    return dict(procent_in_os=float(100 * inside.mean()), adancime_max_mm=float(d.max()),
                adancime_mediana_mm=float(np.median(d)))


def region_accuracy(tops: dict, spec_fit: np.ndarray, radius=15.0, tests=TESTS_DEFAULT.split(","),
                    vdir=None) -> dict:
    """Leave-one-out accuracy of the predicted surface around each joint (same topology: the reference vertices
    within `radius` of the specimen's condyle top)."""
    from .ssm import active_ref
    from .validate import cranial_surface
    from .voxel import unsigned_distance_to_mesh
    vdir = vdir or ROOT / f"results/07_validare_ssm_{active_ref()}"
    idx = {n: np.where(np.linalg.norm(spec_fit - t, axis=1) < radius)[0] for n, t in tops.items()}
    acc = {n: [] for n in idx}
    for cid in tests:
        f = vdir / cid / "model_potrivit.ply"; cs = cranial_surface(cid)
        if not f.exists() or cs is None:
            continue
        Vp = np.asarray(o3d.io.read_triangle_mesh(str(f)).vertices)
        for n, ii in idx.items():
            acc[n].append(unsigned_distance_to_mesh(cs, Vp[ii]))
    out = {}
    for n, a in acc.items():
        a = np.concatenate(a)
        out[n] = dict(mediana_mm=float(np.median(a)), p90_mm=float(np.percentile(a, 90)), p95_mm=float(np.percentile(a, 95)),
                      cazuri=len(acc[n]))
    return out


def section_plots(ctx: SpecimenContext, model, heads: dict, out_png: str):
    """Frontal sections through the condyles (behind, at, in front of the condyle top) and sagittal sections."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    layers = [(ctx.cranium, "#9a968c", "os existent (original + oglindit)"), (model, "#2a78d6", "os prezis de model"),
              (ctx.mandible, "#eb6834", "mandibula articulată")]
    pts = [(np.asarray(m.sample_points_uniformly(1_500_000).points), c, l) for m, c, l in layers]
    yc = np.mean([h["top"][1] for h in heads.values()]); zc = np.mean([h["top"][2] for h in heads.values()])
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.5), facecolor="#fcfcfb")
    for ax, dy in zip(axs[0], (-5, 0, 5)):
        for P, c, l in pts:
            Q = P[(np.abs(P[:, 1] - (yc + dy)) < 0.6) & (np.abs(P[:, 2] - zc) < 28)]
            ax.scatter(Q[:, 0], Q[:, 2], s=0.8, color=c, label=l, linewidths=0)
        ax.set_title(f"secțiune frontală la {dy:+d} mm de vârful condililor (y = {yc + dy:.0f})", fontsize=9, loc="left")
        ax.set_xlabel("← stânga    dreapta →  (mm)", fontsize=8)
    for ax, (name, sgn) in zip(axs[1], SIDES):
        top = heads[name]["top"]
        for P, c, l in pts:
            Q = P[(np.abs(P[:, 0] - top[0]) < 0.6) & (np.abs(P[:, 1] - top[1]) < 28) & (np.abs(P[:, 2] - top[2]) < 22)]
            ax.scatter(Q[:, 1], Q[:, 2], s=0.8, color=c, linewidths=0)
        ax.set_title(f"secțiune sagitală prin condilul {name} (x = {top[0]:.0f})", fontsize=9, loc="left")
        ax.set_xlabel("← posterior    anterior →  (mm)", fontsize=8)
    axs[1, 2].axis("off")
    for ax in list(axs[0]) + list(axs[1, :2]):
        ax.set_aspect("equal"); ax.set_facecolor("#fcfcfb")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axs[0, 0].legend(markerscale=8, frameon=False, fontsize=8, loc="lower center")
    plt.tight_layout(); plt.savefig(out_png, dpi=90, facecolor="#fcfcfb"); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = SpecimenContext.load(SPEC_WORK / "ctx")
    model = o3d.io.read_triangle_mesh(str(ref_dir() / "specimen_model_potrivit.ply"))
    heads = condyle_heads(ctx.mandible)
    acc = region_accuracy({n: h["top"] for n, h in heads.items()}, np.asarray(model.vertices))
    res = {}
    for name, _ in SIDES:
        res[name] = dict(varf_condil=heads[name]["top"].round(2).tolist(),
                         in_osul_prezis=penetration(heads[name]["P"], model),
                         in_osul_existent=penetration(heads[name]["P"], ctx.cranium),
                         precizia_modelului_in_regiune=acc[name])
        p, a = res[name]["in_osul_prezis"], acc[name]
        res[name]["verdict"] = ("fără conflict" if p["adancime_max_mm"] <= 0.5 else
                                "conflict în marja de eroare a modelului" if p["adancime_max_mm"] <= a["p95_mm"] else
                                "conflict peste marja de eroare a modelului")
    section_plots(ctx, model, heads, str(OUT / "sectiuni_articulatie.png"))
    json.dump(res, open(OUT / "articulare_fose.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
