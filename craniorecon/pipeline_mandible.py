"""Etapa 2: mandibula -> evaluarea articulării existente, articulare optimizată, oglindire.

Rulare (după etapa 1):
  .venv\\Scripts\\python -m craniorecon.pipeline_mandible --stage1 results/01_craniu --mandible results/00_aliniat/mandibula_aliniata.ply --out results/02_mandibula
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from .articulate import Articulator
from .frame import Plane
from .mandible import condyle_top, evaluate_articulation, keypoints
from .meshio import load_mesh, save_mesh, transformed
from .mirror import mirror_complete, provenance_colors
from .render import actor, sphere, render_views
from .voxel import to_mesh


def run(stage1, mandible_path, out_dir, spacing=0.3):
    s1, out = Path(stage1), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    T_in_anat = np.array(json.load(open(s1 / "transformari.json"))["scanner_to_anatomic_4x4"])
    cr = o3d.io.read_triangle_mesh(str(s1 / "craniu_simetrie_anatomic.ply")); cr.compute_vertex_normals()
    md = load_mesh(mandible_path); md.transform(T_in_anat); md.compute_vertex_normals()

    print("[1] articularea existentă (din fișierul aliniat)")
    ev0, _ = evaluate_articulation(md, cr)
    print("   ", json.dumps({k: ev0[k] for k in ("side", "condyle_lateral_from_msp_mm", "teeth_to_cranium_median_mm",
                                               "teeth_to_cranium_p10_mm", "collision_fraction")}, ensure_ascii=False),
          "simfiză:", ev0["symphysis"])

    print("[2] închiderea constrânsă a mandibulei (inversul deschiderii gurii)")
    print("    rotație în jurul condilului + deplasarea condilului înapoi/în sus; obiectiv: ocluzie bilaterală fără penetrare")
    A = Articulator(md, cr)
    ct = condyle_top(A.P, keypoints(A.P))
    t0 = A.terms(np.zeros(6))
    cj = A.close_jaw(ct)
    T = cj.pop("T")
    print(f"    (ocluzie, penetrare, simetrie) {np.round(t0, 2).tolist()} -> {np.round(cj['terms'], 2).tolist()}")
    print(f"    închidere {cj['hinge_deg']:.1f}°, ruliu {cj['roll_deg']:.1f}°, girație {cj['yaw_deg']:.1f}°, "
          f"condil deplasat {json.dumps({k: round(v, 1) for k, v in cj['condyle_shift_mm'].items()})} mm "
          f"(x=dreapta, y=anterior, z=superior)")
    md_opt = o3d.geometry.TriangleMesh(md); md_opt.transform(T); md_opt.compute_vertex_normals()
    ev1, _ = evaluate_articulation(md_opt, cr)
    print("   ", json.dumps({k: ev1[k] for k in ("condyle_lateral_from_msp_mm", "teeth_to_cranium_median_mm",
                                               "teeth_to_cranium_p10_mm", "collision_fraction",
                                               "collision_max_depth_mm")}, ensure_ascii=False),
          "simfiză:", ev1["symphysis"])

    print("[3] oglindire mandibulă față de planul mediosagital (x = 0)")
    plane = Plane([1.0, 0.0, 0.0], 0.0)
    res = mirror_complete(md_opt, plane, spacing=spacing, radial_tol=0.0, t_core=2.5, grow=3.5, min_core_mm3=20.0)
    full = to_mesh(res.result, res.grid, sigma_vox=0.6)
    lab, col = provenance_colors(full, md_opt)
    full.vertex_colors = o3d.utility.Vector3dVector(col)

    # outputs: anatomic frame + input (aligned) frame
    Tinv = np.linalg.inv(T_in_anat)
    for name, m in (("mandibula_articulata_inchisa", md_opt), ("mandibula_completa", full)):
        save_mesh(m, out / f"{name}_anatomic.ply")
        mi = o3d.geometry.TriangleMesh(m); mi.transform(Tinv); save_mesh(mi, out / f"{name}_cadru_intrare.ply")
    json.dump({"existent": ev0, "inchis": ev1, "T_inchidere_anatomic_4x4": T.tolist(),
               "inchidere": cj, "oglindire": res.stats},
              open(out / "articulare.json", "w"), indent=1, ensure_ascii=False)

    print("[4] randări")
    cs = cr.simplify_quadric_decimation(500000); cs.compute_vertex_normals()
    ca = actor(cs, vertex_colors=np.asarray(cs.vertex_colors))
    render_views([ca, actor(md, (0.75, 0.62, 0.95))], str(out / "01_articulare_existenta.png"),
                 "Articularea existentă (mov = mandibula)")
    render_views([ca, actor(md_opt, (0.75, 0.62, 0.95))], str(out / "02_articulare_inchisa.png"),
                 "Mandibula închisă (rotație în jurul condilului + retropoziționare), ocluzie bilaterală")
    render_views([ca, actor(full, vertex_colors=np.asarray(full.vertex_colors))], str(out / "03_craniu_mandibula_simetrie.png"),
                 "Craniu + mandibulă după oglindire (bej = original, albastru = simetrie)")
    print("gata ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", default="results/01_craniu")
    ap.add_argument("--mandible", default="results/00_aliniat/mandibula_aliniata.ply")
    ap.add_argument("--out", default="results/02_mandibula")
    ap.add_argument("--spacing", type=float, default=0.3)
    a = ap.parse_args()
    run(a.stage1, a.mandible, a.out, a.spacing)
