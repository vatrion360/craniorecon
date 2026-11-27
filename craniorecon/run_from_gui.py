"""Rulează oglindirea + articularea pornind de la starea salvată din interfață (results/03_gui).

  .venv\\Scripts\\python -m craniorecon.run_from_gui --gui-dir results/03_gui --out results/04_oglindire_markeri

Folosește: markerii, planurile (exact cum au fost calculate în interfață) și zonele de excludere.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from .frame import Plane
from .landmarks import MarkerSet
from .render import actor, render_views
from .session import Session, apply_T


def load_state(S: Session, gui_dir: Path):
    for part in ("craniu", "mandibula"):
        P = S.parts[part]
        P.markers = MarkerSet.load(gui_dir / f"markeri_{part}.json")
        d = json.load(open(gui_dir / f"plan_{part}.json", encoding="utf-8"))
        P.plane = Plane(d["plane_RAS"]["normal"], d["plane_RAS"]["d"])
        P.plane_report = d.get("report", {})
        P.exclude = [tuple(e) for e in d.get("exclude", [])]
        print(f"[{part}] {len(P.markers.placed())} markeri, plan n={np.round(P.plane.n, 4).tolist()} d={P.plane.d:.2f}, "
              f"{len(P.exclude)} zone de excludere")


def renders(S: Session, out: Path):
    F = S.cranial_frame()
    cr = o3d.geometry.TriangleMesh(S.parts["craniu"].result); cr.transform(F)
    md = o3d.geometry.TriangleMesh(S.parts["mandibula"].result); md.transform(F @ S.T_mand)
    crd = cr.simplify_quadric_decimation(600000); mdd = md.simplify_quadric_decimation(250000)
    acts = [actor(crd, vertex_colors=np.asarray(crd.vertex_colors)), actor(mdd, vertex_colors=np.asarray(mdd.vertex_colors))]
    render_views(acts, str(out / "01_craniu_mandibula.png"), "Oglindire cu markerii tăi (bej = original, albastru = adăugat)")
    V = np.asarray(crd.vertices)
    f = np.array([0, V[:, 1].max() - 25, np.percentile(V[V[:, 1] > V[:, 1].max() - 45][:, 2], 3) + 8])
    render_views([acts[0]], str(out / "02_dentitie_maxilara.png"), "Dentiția maxilară după oglindire",
                 views=[("Anterior", (0, 1, -0.2), (0, 0, 1)), ("Ocluzal (inferior)", (0, 0.15, -1), (0, 1, 0)),
                        ("Antero-lateral dreapta", (0.7, 1, -0.3), (0, 0, 1))], focus=f, distance=150)
    M = np.asarray(mdd.vertices)
    f2 = np.array([0, M[:, 1].max() - 20, M[:, 2].mean()])
    render_views([acts[1]], str(out / "03_simfiza.png"), "Mandibula după oglindire – zona simfizei",
                 views=[("Anterior", (0, 1, 0), (0, 0, 1)), ("Superior", (0, 0.2, 1), (0, 1, 0)), ("Inferior", (0, 0.2, -1), (0, 1, 0))],
                 focus=f2, distance=150)
    render_views(acts, str(out / "04_ocluzie.png"), "Ocluzie (craniu + mandibulă)",
                 views=[("Anterior", (0, 1, 0), (0, 0, 1)), ("Lateral dreapta", (1, 0, 0), (0, 0, 1)), ("Lateral stânga", (-1, 0, 0), (0, 0, 1))],
                 focus=f + np.array([0, -10, -10]), distance=230)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gui-dir", default="results/03_gui")
    ap.add_argument("--out", default="results/04_oglindire_markeri")
    ap.add_argument("--no-close", action="store_true", help="nu rula închiderea automată")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    S = Session()
    load_state(S, Path(a.gui_dir))
    for part in ("mandibula", "craniu"):
        print(f"== oglindire {part}")
        st = S.run_mirror(part)
        print(f"   original {st['original_cm3']:.1f} cm³, adăugat {st['added_cm3']:.1f} cm³")
    print("== articulare")
    r = S.align_planes(); print("   aliniere plane:", {k: round(v, 2) for k, v in r.items()})
    print("   înainte de închidere:", {k: round(v, 2) for k, v in S.occlusion_report().items()})
    if not a.no_close:
        rc = S.auto_close()
        print(f"   închidere {rc['hinge_deg']:.1f}°, condil {json.dumps({k: round(v, 1) for k, v in rc['condyle_shift_mm'].items()})} mm")
    rep = S.occlusion_report(); print("   după:", {k: round(v, 2) for k, v in rep.items()})
    S.save(out)
    json.dump(rep, open(out / "ocluzie.json", "w"), indent=1)
    print("== randări"); renders(S, out)
    print(f"gata în {time.time()-t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
