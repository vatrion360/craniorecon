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
    ("fg", "Fosa mandibulară – centru", "referinta",
     "centrul fosei glenoide (mijlocul concavității, între marginea medială și cea laterală); nu intră în planul "
     "craniului, dă lățimea dintre condili pentru planul mandibulei"),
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
    ("cc", "Capul condilian – centru", "referinta",
     "centrul capului condilian (mijlocul între polul medial și cel lateral, sub vârf); pereche cu centrul fosei; "
     "nu intră direct în plan"),
]
REFERENCE_KIND = "referinta"      # markers that never enter the plane fit as median points or pairs


@dataclass
class Marker:
    code: str
    name: str
    kind: str                 # 'median' | 'bilateral'
    side: str = ""            # '' | 'st' | 'dr'
    pos: list | None = None   # RAS mm
    source: str = ""          # 'auto' | 'manual'
    active: bool = True
    samples: list = field(default_factory=list)   # positions of closed blind rounds; pos = their mean

    @property
    def n(self) -> int:
        """Number of independent placements behind pos (1 for a single placement)."""
        return max(1, len(self.samples))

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
    pending: dict | None = None         # blind round in progress: key -> position (not saved)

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

    # ------------------------------------------------ repeated (blind) placement
    @property
    def in_round(self) -> bool:
        return self.pending is not None

    @property
    def round_number(self) -> int:
        """Number of the round being placed (or the next one): 1 + the most manual placements of any marker."""
        return 1 + max([len(m.samples) or (1 if m.pos is not None and m.source == "manual" else 0)
                        for m in self.markers] + [0])

    def start_round(self):
        """Blind round: earlier placements stay in pos/samples but are hidden; new clicks go to `pending`.
        A marker placed by hand only once so far keeps that placement as its first sample. Automatic positions
        are never samples: they sit on the current plane by construction and would shrink the spread."""
        for m in self.markers:
            if m.pos is not None and not m.samples and m.source == "manual":
                m.samples = [list(map(float, m.pos))]
        self.pending = {}

    def place(self, key: str, pos):
        m = self.get(key)
        p = list(map(float, pos))
        if self.in_round:                       # nothing changes on the marker until the round is closed
            self.pending[key] = p
        else:
            m.pos, m.samples = p, []
            m.source, m.active = "manual", True

    def close_round(self) -> int:
        """Append the round's placements to the samples; pos becomes the mean. Returns how many were placed."""
        k = 0
        for key, p in (self.pending or {}).items():
            m = self.get(key)
            if m.source != "manual":            # an automatic position is replaced, not averaged
                m.samples = []
            m.samples.append(p); m.pos = np.mean(np.asarray(m.samples, float), axis=0).tolist(); k += 1
            m.source, m.active = "manual", True
        self.pending = None
        return k

    def cancel_round(self):
        self.pending = None

    def spread(self, floor_mm: float = 0.3) -> dict:
        """Repeatability of the placements: per marker (n, SD per axis in mm) and the pooled SD per axis over all
        markers with >= 2 placements (None if there are none); sigma_mm = the pooled SD with a floor, the noise
        used for the plane's uncertainty."""
        per, ss, dof = {}, 0.0, 0
        for m in self.markers:
            if len(m.samples) >= 2:
                X = np.asarray(m.samples, float)
                s2 = float(np.sum((X - X.mean(0)) ** 2))
                per[m.key] = (len(X), float(np.sqrt(s2 / (3 * (len(X) - 1)))))
                ss += s2; dof += 3 * (len(X) - 1)
        pooled = float(np.sqrt(ss / dof)) if dof else None
        return dict(per_marker=per, pooled_sd_mm=pooled, sigma_mm=max(pooled, floor_mm) if pooled else None)

    def save(self, path, frame_note="RAS (x=dreapta, y=anterior, z=superior), mm, cadrul CRANIU-ALINIAT convertit"):
        json.dump({"structure": self.structure, "frame": frame_note,
                   "markers": [asdict(m) for m in self.markers]}, open(path, "w", encoding="utf-8"),
                  indent=1, ensure_ascii=False)

    @staticmethod
    def load(path) -> "MarkerSet":
        """Saved markers; markers defined since the file was written are added (unplaced) at the end."""
        d = json.load(open(path, encoding="utf-8"))
        ms = MarkerSet(d["structure"], [Marker(**m) for m in d["markers"]])
        have = {m.key for m in ms.markers}
        ms.markers += [m for m in MarkerSet.empty(d["structure"]).markers if m.key not in have]
        return ms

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
@dataclass
class Lever:
    """A long-lever constraint: `point` (same coordinates as the markers) lies at distance `h` from the plane on the
    side `side` (+1 = right, the normal's side; -1 = left), with uncertainty `sigma` (mm). Used for the condylar head
    centre against the fossa width: the condyle is ~100 mm behind the symphysis, a lever the markers lack."""
    point: np.ndarray
    side: float
    h: float
    sigma: float
    label: str = "condil–fosă"


def fit_plane(ms: MarkerSet, prior: Plane | None = None, w_prior: float = 0.05, w_pair_dir: float = 20.0,
              levers: list | None = None, sigma_m: float = 0.5):
    """Least-squares symmetry plane from active markers.

    median markers: on the plane; bilateral pairs: midpoint on the plane and the L-R direction
    parallel to the normal. A weak prior (previous plane) regularises under-determined cases.
    A marker placed n times (blind rounds, pos = mean) weighs sqrt(n). Levers (see Lever) add a measured
    anchor; with levers the prior only starts the search and does not pull the plane (it is arbitrary, and on
    a symphysis-only marker set it decides the yaw). Residuals of levers are weighted sigma_m / sigma.
    Returns (plane, report) with the per-marker residuals (mm).
    """
    from scipy.optimize import least_squares
    levers = list(levers or [])
    med_m = [m for m in ms.placed() if m.kind == "median"]
    med = np.array([m.pos for m in med_m], float).reshape(-1, 3)
    w_med = np.sqrt(np.array([m.n for m in med_m], float))
    pairs, w_pairs = [], []
    for m in ms.placed():
        if m.kind == "bilateral" and m.side == "st":
            r = ms.get(f"{m.code}_dr")
            if r is not None and r.pos is not None and r.active:
                pairs.append((np.asarray(m.pos, float), np.asarray(r.pos, float)))
                w_pairs.append(np.sqrt(min(m.n, r.n)))
    w_pairs = np.asarray(w_pairs, float)
    mids = np.array([(a + b) / 2 for a, b in pairs]).reshape(-1, 3)
    dirs = np.array([(b - a) / np.linalg.norm(b - a) for a, b in pairs]).reshape(-1, 3)
    pts = np.vstack([med, mids])
    w_pts = np.concatenate([w_med, w_pairs])
    if prior is None and len(pts) < 3:
        raise ValueError("Sunt necesare cel puțin 3 puncte mediane (sau 2 + o pereche) fără plan anterior")
    use_prior = prior is not None and not levers
    if not use_prior and len(pts) + len(levers) < 3:
        raise ValueError("Prea puține puncte pentru plan fără regularizare")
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
        r = [(pts @ n - d) * w_pts]
        if len(dirs):
            r.append(np.sqrt(w_pair_dir) * np.linalg.norm(dirs - np.outer(dirs @ n, n), axis=1) * w_pairs)
        for lv in levers:
            r.append(np.array([(lv.side * (np.asarray(lv.point, float) @ n - d) - lv.h) * sigma_m / lv.sigma]))
        if use_prior:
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
    if levers:
        rep["prior_used"] = False
        rep["levers"] = []
        for lv in levers:
            r_mm = float(lv.side * (np.asarray(lv.point, float) @ n - d) - lv.h)
            rep["levers"].append(dict(label=lv.label, h_mm=float(lv.h), sigma_mm=float(lv.sigma), residual_mm=r_mm,
                                      residual_sigma=r_mm / lv.sigma, conflict=bool(abs(r_mm) > 2 * lv.sigma)))
    return plane, rep


def mirrored_point_spread(planes: list, base: Plane, point: np.ndarray) -> np.ndarray:
    """Distance (mm) between the mirror image of `point` about each plane and about `base`."""
    ref = base.reflect(np.asarray(point, float)[None])[0]
    return np.array([np.linalg.norm(p.reflect(np.asarray(point, float)[None])[0] - ref) for p in planes])


def plane_uncertainty(ms: MarkerSet, base: Plane, far_point, sigma_mm: float, prior: Plane | None = None,
                      levers: list | None = None, n: int = 200, seed: int = 0, **kw) -> dict:
    """Monte-Carlo uncertainty of the plane: every marker moved by N(0, sigma_mm / sqrt(n_placements)) per axis,
    every lever's h by N(0, its sigma), refit as fit_plane does. Returns the SD of yaw (about superior) and roll
    (about anterior) of the normal, in degrees, and how far the mirror image of `far_point` (e.g. the condyle)
    moves: p50 / p95 in mm. Random error only: a systematic error (a marker on the wrong feature, a wrong prior)
    does not show here."""
    import copy
    rng = np.random.default_rng(seed)
    ms2 = copy.deepcopy(ms); ms2.pending = None
    placed = ms2.placed()
    orig = [np.asarray(m.pos, float) for m in placed]
    planes, yaw, roll = [], [], []
    b = base.n
    for _ in range(n):
        for m, p in zip(placed, orig):
            m.pos = (p + rng.normal(0, sigma_mm / np.sqrt(m.n), 3)).tolist()
        lv2 = [Lever(lv.point, lv.side, lv.h + rng.normal(0, lv.sigma), lv.sigma, lv.label) for lv in (levers or [])]
        q, _ = fit_plane(ms2, prior=prior, levers=lv2, **kw)
        nq = q.n * np.sign(q.n @ b)
        planes.append(Plane(nq.tolist(), float(q.d * np.sign(q.n @ b))))
        yaw.append(np.degrees(np.arctan2(nq[1], nq[0]) - np.arctan2(b[1], b[0])))
        roll.append(np.degrees(np.arcsin(np.clip(nq[2], -1, 1)) - np.arcsin(np.clip(b[2], -1, 1))))
    disp = mirrored_point_spread(planes, base, far_point)
    return dict(sigma_mm=float(sigma_mm), n=int(n), yaw_sd_deg=float(np.std(yaw)), roll_sd_deg=float(np.std(roll)),
                far_p50_mm=float(np.median(disp)), far_p95_mm=float(np.percentile(disp, 95)))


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
