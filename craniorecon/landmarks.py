"""Markeri anatomici pentru planul de simetrie: definiții, sugestii automate, potrivirea planului.

Cadru intern: RAS (x = dreapta, y = anterior, z = superior), mm.
Un marker are: cod, nume, tip ('median' sau 'bilateral' cu partea 'st'/'dr'), poziție, sursă
('auto' / 'manual'), activ (folosit sau nu la calculul planului).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import open3d as o3d

from .frame import Plane

# (cod, nume afișat, tip, descriere scurtă)
CRANIUM_MARKERS = [
    ("g", "Glabella", "median", "cel mai proeminent punct median al frunții, deasupra suturii frontonazale"),
    ("n", "Nasion", "median", "intersecția suturii frontonazale cu planul median"),
    ("b", "Bregma", "median", "intersecția suturilor coronală și sagitală"),
    ("l", "Lambda", "median", "intersecția suturilor sagitală și lambdoidă"),
    ("op", "Opisthocranion", "median", "punctul median cel mai posterior al calotei"),
    ("i", "Inion", "median", "protuberanța occipitală externă"),
    ("ans", "Spina nazală anterioară", "median", "vârful spinei nazale anterioare"),
    ("pr", "Prosthion", "median", "punctul alveolar median între incisivii centrali superiori"),
    ("ifo", "Foramen incisiv", "median", "foramenul incisiv (palatal), pe linia mediană"),
    ("sta", "Staphylion / spina nazală post.", "median", "punctul median posterior al palatului dur"),
    ("or", "Orbitale", "bilateral", "cel mai jos punct al marginii infraorbitare"),
    ("fmt", "Frontomalare temporale", "bilateral", "cel mai lateral punct al suturii frontozigomatice"),
    ("ecm", "Ectomalare", "bilateral", "punctul cel mai lateral al crestei alveolare (la M2)"),
    ("m1", "Cuspid mezio-vestibular M1 sup.", "bilateral", "vârful cuspidului mezio-vestibular al primului molar superior"),
]
MANDIBLE_MARKERS = [
    ("id", "Infradentale", "median", "creasta alveolară mediană între incisivii centrali inferiori"),
    ("pg", "Pogonion", "median", "punctul cel mai anterior al bărbiei pe linia mediană"),
    ("gn", "Gnathion", "median", "punctul median antero-inferior al simfizei"),
    ("me", "Menton", "median", "cel mai jos punct al simfizei"),
    ("gt", "Spina mentalis (tuberculi genieni)", "median", "pe fața linguală a simfizei, pe linia mediană"),
    ("mf", "Foramen mentonier", "bilateral", "centrul foramenului mentonier"),
    ("m1i", "Cuspid mezio-vestibular M1 inf.", "bilateral", "vârful cuspidului mezio-vestibular al primului molar inferior"),
    ("go", "Gonion", "bilateral", "punctul cel mai lateral-inferior-posterior al unghiului mandibulei"),
]


@dataclass
class Marker:
    code: str
    name: str
    kind: str                 # 'median' | 'bilateral'
    side: str = ""            # '' | 'st' | 'dr'
    pos: list | None = None   # RAS mm
    source: str = ""          # 'auto' | 'manual'
    active: bool = True

    @property
    def key(self) -> str:
        return f"{self.code}_{self.side}" if self.side else self.code

    @property
    def label(self) -> str:
        return f"{self.name} ({'stânga' if self.side == 'st' else 'dreapta'})" if self.side else self.name


@dataclass
class MarkerSet:
    structure: str                      # 'craniu' | 'mandibula'
    markers: list = field(default_factory=list)

    @staticmethod
    def empty(structure: str) -> "MarkerSet":
        defs = CRANIUM_MARKERS if structure == "craniu" else MANDIBLE_MARKERS
        ms = []
        for code, name, kind, _ in defs:
            if kind == "median":
                ms.append(Marker(code, name, kind))
            else:
                ms += [Marker(code, name, kind, "st"), Marker(code, name, kind, "dr")]
        return MarkerSet(structure, ms)

    def get(self, key: str) -> Marker | None:
        return next((m for m in self.markers if m.key == key), None)

    def placed(self, active_only=True):
        return [m for m in self.markers if m.pos is not None and (m.active or not active_only)]

    def save(self, path, frame_note="RAS (x=dreapta, y=anterior, z=superior), mm, cadrul CRANIU-ALINIAT convertit"):
        json.dump({"structure": self.structure, "frame": frame_note,
                   "markers": [asdict(m) for m in self.markers]}, open(path, "w", encoding="utf-8"),
                  indent=1, ensure_ascii=False)

    @staticmethod
    def load(path) -> "MarkerSet":
        d = json.load(open(path, encoding="utf-8"))
        return MarkerSet(d["structure"], [Marker(**m) for m in d["markers"]])

    def to_fcsv(self, path, M_ras_to_out: np.ndarray | None = None):
        """3D Slicer markups (.fcsv). By default coordinates are written in RAS."""
        lines = ["# Markups fiducial file version = 4.11", "# CoordinateSystem = RAS",
                 "# columns = id,x,y,z,ow,ox,oy,oz,vis,sel,lock,label,desc,associatedNodeID"]
        for i, m in enumerate(self.placed(active_only=False)):
            p = np.asarray(m.pos, float)
            if M_ras_to_out is not None:
                p = M_ras_to_out[:3, :3] @ p + M_ras_to_out[:3, 3]
            lines.append(f"{i},{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},0,0,0,1,1,1,0,{m.key},{m.label},")
        Path(path).write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- plane from markers
def fit_plane(ms: MarkerSet, prior: Plane | None = None, w_prior: float = 0.05, w_pair_dir: float = 20.0):
    """Least-squares symmetry plane from active markers.

    median markers: on the plane; bilateral pairs: midpoint on the plane and the L-R direction
    parallel to the normal. A weak prior (previous plane) regularises under-determined cases.
    Returns (plane, report) with the per-marker residuals (mm).
    """
    from scipy.optimize import least_squares
    med = np.array([m.pos for m in ms.placed() if m.kind == "median"], float).reshape(-1, 3)
    pairs = []
    for m in ms.placed():
        if m.kind == "bilateral" and m.side == "st":
            r = ms.get(f"{m.code}_dr")
            if r is not None and r.pos is not None and r.active:
                pairs.append((np.asarray(m.pos, float), np.asarray(r.pos, float)))
    mids = np.array([(a + b) / 2 for a, b in pairs]).reshape(-1, 3)
    dirs = np.array([(b - a) / np.linalg.norm(b - a) for a, b in pairs]).reshape(-1, 3)
    pts = np.vstack([med, mids])
    if prior is None and len(pts) < 3:
        raise ValueError("Sunt necesare cel puțin 3 puncte mediane (sau 2 + o pereche) fără plan anterior")
    n0 = prior.n if prior is not None else np.linalg.svd(pts - pts.mean(0))[2][2]
    if n0[0] < 0:
        n0 = -n0
    d0 = prior.d if prior is not None else float(pts.mean(0) @ n0)

    def unpack(p):
        th, ph, d = p
        n = np.array([np.cos(th) * np.cos(ph), np.sin(th) * np.cos(ph), np.sin(ph)])
        return n, d

    def res(p):
        n, d = unpack(p)
        r = [pts @ n - d]
        if len(dirs):
            r.append(np.sqrt(w_pair_dir) * np.linalg.norm(dirs - np.outer(dirs @ n, n), axis=1))
        if prior is not None:
            r.append(np.sqrt(w_prior) * 50.0 * (n - prior.n))     # ~ mm at 50 mm lever
            r.append(np.sqrt(w_prior) * np.array([d - prior.d]))
        return np.concatenate(r)

    p0 = [np.arctan2(n0[1], n0[0]), np.arcsin(np.clip(n0[2], -1, 1)), d0]
    sol = least_squares(res, p0, loss="soft_l1", f_scale=2.0)
    n, d = unpack(sol.x)
    plane = Plane(n.tolist(), float(d))
    rep = {"n_median": int(len(med)), "n_pairs": int(len(pairs)), "residuals_mm": {}}
    for m in ms.placed():
        if m.kind == "median":
            rep["residuals_mm"][m.key] = float(np.asarray(m.pos) @ n - d)
    for (a, b), mm in zip(pairs, [m for m in ms.placed() if m.kind == "bilateral" and m.side == "st"
                                   and ms.get(f"{m.code}_dr") and ms.get(f"{m.code}_dr").pos is not None]):
        rep["residuals_mm"][mm.code + " (mijloc)"] = float(((a + b) / 2) @ n - d)
        rep["residuals_mm"][mm.code + " (unghi °)"] = float(np.degrees(np.arccos(abs((b - a) @ n / np.linalg.norm(b - a)))))
    if prior is not None:
        rep["tilt_vs_prior_deg"] = float(np.degrees(np.arccos(np.clip(abs(n @ prior.n), -1, 1))))
        rep["shift_vs_prior_mm"] = float(d - prior.d)
    vals = [v for k, v in rep["residuals_mm"].items() if "unghi" not in k]
    rep["rms_mm"] = float(np.sqrt(np.mean(np.square(vals)))) if vals else 0.0
    return plane, rep


# ---------------------------------------------------------------- automatic suggestions
def midline_profile(mesh: o3d.geometry.TriangleMesh, plane: Plane, half_width: float = 0.35, n: int = 1_500_000):
    """Points of the surface within ±half_width mm of the plane, in 2-D plane coords (a, s) + 3-D."""
    from .frame import msp_frame
    P = np.asarray(mesh.sample_points_uniformly(n).points)
    s = plane.signed(P)
    Q = P[np.abs(s) < half_width]
    R, A, S = msp_frame(plane)
    return Q, Q @ A, Q @ S


def suggest_cranium(mesh, plane: Plane, ms: MarkerSet) -> list:
    """Heuristic proposals on the midsagittal profile (user must verify). Returns updated keys."""
    Q, a, s = midline_profile(mesh, plane)
    out = []
    def put(code, i):
        m = ms.get(code)
        if m is not None and m.source != "manual":
            m.pos = Q[i].tolist(); m.source = "auto"; out.append(code)
    if len(Q) < 100:
        return out
    front = a > np.percentile(a, 80)
    # prosthion: most anterior point of the lowest anterior region
    low = front & (s < np.percentile(s[front], 15))
    if low.any():
        i_pr = np.where(low)[0][np.argmax(a[low])]; put("pr", i_pr); s_pr = s[i_pr]
    else:
        s_pr = s.min()
    # glabella: most anterior point at least 45 mm above prosthion
    up = s > s_pr + 45
    if up.any():
        i_g = np.where(up)[0][np.argmax(a[up])]; put("g", i_g)
        # nasion: deepest (least anterior) point of the anterior profile 8-30 mm below glabella
        band = (s < s[i_g] - 8) & (s > s[i_g] - 30) & (a > a[i_g] - 18)
        if band.any():
            put("n", np.where(band)[0][np.argmin(a[band])])
        # opisthocranion: most posterior point not lower than 30 mm under glabella
        post = s > s[i_g] - 30
        put("op", np.where(post)[0][np.argmin(a[post])])
    # anterior nasal spine: most anterior point 10-30 mm above prosthion
    ansb = (s > s_pr + 10) & (s < s_pr + 30)
    if ansb.any():
        put("ans", np.where(ansb)[0][np.argmax(a[ansb])])
    return out


def suggest_mandible(mesh, plane: Plane, ms: MarkerSet) -> list:
    Q, a, s = midline_profile(mesh, plane, half_width=0.4)
    out = []
    def put(code, i):
        m = ms.get(code)
        if m is not None and m.source != "manual":
            m.pos = Q[i].tolist(); m.source = "auto"; out.append(code)
    if len(Q) < 50:
        return out
    put("me", np.argmin(s))
    lower = s < np.percentile(s, 60)
    put("pg", np.where(lower)[0][np.argmax(a[lower])])
    top = s > np.percentile(s, 85)
    put("id", np.where(top)[0][np.argmax(a[top])])
    # gnathion: between pogonion and menton on the anterior-inferior contour (max of a - s bisector)
    put("gn", np.argmax(a - s))
    # genial spine: most posterior point at mid-height of the symphysis (lingual surface)
    mid = (s > np.percentile(s, 20)) & (s < np.percentile(s, 60))
    if mid.any():
        put("gt", np.where(mid)[0][np.argmin(a[mid])])
    return out
