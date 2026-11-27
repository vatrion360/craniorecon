"""Etapa 1: craniu -> cadru anatomic, plan mediosagital, completare prin simetrie.

Rulare:
  .venv\\Scripts\\python -m craniorecon.pipeline_cranium --cranium SKULL-SCAN/craniu_fara_manibula.obj --out results/01_craniu
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from .frame import Plane, axes_matrix, best_offset, fit_midsagittal_plane, msp_frame
from .meshio import load_mesh, save_mesh, transformed
from .mirror import asymmetry_map, mirror_complete, provenance_colors
from .render import actor, render_views
from .voxel import to_mesh


def run(cranium_path, out_dir, anterior="-y", superior="+z", spacing=0.4, decimate=None, max_tilt=5.0):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[1] încărcare", cranium_path)
    mesh_sc = load_mesh(cranium_path, decimate_to=decimate)
    Rsr = axes_matrix(anterior, superior)                 # scanner -> RAS (rotation only)
    mesh = transformed(mesh_sc, Rsr)
    print(f"    {len(mesh.vertices):,} vertecși, {len(mesh.triangles):,} triunghiuri")

    print("[2] plan mediosagital (ICP pe imaginea în oglindă, multi-start)")
    small = mesh.simplify_quadric_decimation(300000)
    P = np.asarray(small.sample_points_uniformly(120000).points)
    n0 = np.array([1.0, 0.0, 0.0])
    d0 = best_offset(P, n0, float(np.median(P[:, 0])))
    init = Plane(n0.tolist(), d0)
    print(f"    planul din alinierea fișierului: x = {d0:.2f} (RAS)")
    plane, st = fit_midsagittal_plane(P, init, max_tilt_deg=max_tilt, start_spread_deg=min(3.0, max_tilt),
                                      verbose=False)
    plane.save(out / "plan_mediosagital_RAS.json")
    print(f"    rafinat: overlap {st['fitness']:.3f}, rmse {st['rmse']:.2f} mm, corecție de înclinare {st['tilt_deg']:.1f}°, "
          f"deplasare {plane.d - d0:+.2f} mm")

    print("[3] completare prin simetrie")
    res = mirror_complete(mesh, plane, spacing=spacing)
    print("   ", json.dumps(res.stats))

    print("[4] extragere suprafețe")
    full = to_mesh(res.result, res.grid, sigma_vox=0.6)
    added = to_mesh(res.added, res.grid, sigma_vox=0.6)
    lab, col = provenance_colors(full, mesh)
    full.vertex_colors = o3d.utility.Vector3dVector(col)
    # anatomical (MSP-aligned) frame: rows R,A,S ; origin on the plane
    F = msp_frame(plane)
    T_ras_to_anat = np.eye(4); T_ras_to_anat[:3, :3] = F; T_ras_to_anat[:3, 3] = -F @ (plane.d * plane.n)
    T_sc_to_ras = np.eye(4); T_sc_to_ras[:3, :3] = Rsr
    T_sc_to_anat = T_ras_to_anat @ T_sc_to_ras
    json.dump({"scanner_to_anatomic_4x4": T_sc_to_anat.tolist(),
               "nota": "Cadru anatomic: x=dreapta (normala planului mediosagital), y=anterior, z=superior; origine pe planul mediosagital. Unități mm."},
              open(out / "transformari.json", "w"), indent=2)
    # save: anatomical frame (for downstream steps) + original scanner frame (for the user's other files)
    Rinv = Rsr.T
    for name, m in (("craniu_simetrie", full), ("adaugat_simetrie", added)):
        save_mesh(transformed(m, T_ras_to_anat[:3, :3], T_ras_to_anat[:3, 3]), out / f"{name}_anatomic.ply")
        save_mesh(transformed(m, Rinv), out / f"{name}_cadru_intrare.ply")   # same frame as the input file
    save_mesh(transformed(mesh, T_ras_to_anat[:3, :3], T_ras_to_anat[:3, 3]), out / "craniu_original_anatomic.ply")
    stats = dict(res.stats, plane=dict(normal=plane.normal, d=plane.d, **st),
                 reconstructed_vertex_fraction=float(lab.mean()), seconds=round(time.time() - t0, 1))
    json.dump(stats, open(out / "statistici.json", "w"), indent=2)

    print("[5] randări + hartă de asimetrie")
    fa = transformed(full, T_ras_to_anat[:3, :3], T_ras_to_anat[:3, 3])
    small_o = mesh.simplify_quadric_decimation(400000)
    oa = transformed(small_o, T_ras_to_anat[:3, :3], T_ras_to_anat[:3, 3])
    render_views([actor(oa)], str(out / "00_original.png"), "Original (cadru anatomic)")
    asym = asymmetry_map(small_o, plane)
    np.save(out / "asimetrie_mm.npy", asym)
    import matplotlib.cm as cm
    a = np.nan_to_num(np.clip(asym / 4.0, -1, 1), nan=0.0)
    colA = cm.coolwarm((a + 1) / 2)[:, :3]
    colA[np.isnan(asym)] = [0.75, 0.75, 0.75]
    render_views([actor(oa, vertex_colors=colA)], str(out / "02_asimetrie.png"),
                 "Asimetrie față de imaginea în oglindă: albastru = os mai jos/lipsă pe această parte (-4 mm), "
                 "roșu = mai proeminent (+4 mm), gri = fără corespondent")
    stats["asymmetry_abs_median_mm"] = float(np.nanmedian(np.abs(asym)))
    stats["asymmetry_p95_mm"] = float(np.nanpercentile(np.abs(asym), 95))
    json.dump(stats, open(out / "statistici.json", "w"), indent=2)
    render_views([actor(fa, vertex_colors=np.asarray(fa.vertex_colors))], str(out / "01_simetrie.png"),
                 "După oglindire: bej = os original, albastru = os adăugat prin simetrie")
    print(f"gata în {time.time()-t0:.0f} s -> {out}")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cranium", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--anterior", default="-y", help="axa fișierului care arată anterior (cadru aliniat: -y)")
    ap.add_argument("--superior", default="+z", help="axa fișierului care arată superior (cadru aliniat: +z)")
    ap.add_argument("--spacing", type=float, default=0.4)
    ap.add_argument("--decimate", type=int, default=None)
    ap.add_argument("--max-tilt", type=float, default=5.0, help="corecția maximă (grade) a planului din aliniere")
    a = ap.parse_args()
    run(a.cranium, a.out, a.anterior, a.superior, a.spacing, a.decimate, a.max_tilt)
