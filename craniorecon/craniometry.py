"""Craniometrie redusă: landmark-urile principale și măsurătorile de bază (nume de câmp Osteoware / Howells).

Măsurătorile se iau pe suprafața de lucru: craniul completat (dacă există) sau osul original. Fiecare landmark
știe dacă stă pe os original (≤ 1 mm de scanare) sau pe os reconstruit; o măsurătoare e „observată” doar dacă
toate punctele ei (și, la arcuri, tot drumul pe suprafață) sunt pe os original.
"""
from __future__ import annotations

import numpy as np
import open3d as o3d
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

# key, name, kind, description (Martin / Howells definitions)
LANDMARKS = [
    ("g", "Glabella", "median", "cel mai proeminent punct median al frunții, între arcadele sprâncenare"),
    ("n", "Nasion", "median", "intersecția suturii frontonazale cu planul median"),
    ("b", "Bregma", "median", "intersecția suturilor coronală și sagitală"),
    ("l", "Lambda", "median", "intersecția suturilor sagitală și lambdoidă"),
    ("op", "Opisthocranion", "median", "punctul median al calotei cel mai depărtat de glabella"),
    ("o", "Opisthion", "median", "punctul median al marginii posterioare a foramenului magnum"),
    ("ba", "Basion", "median", "punctul median al marginii anterioare a foramenului magnum"),
    ("ns", "Nasospinale", "median", "cel mai jos punct al marginii aperturii nazale, pe linia mediană"),
    ("pr", "Prosthion", "median", "punctul alveolar median cel mai anterior, între incisivii centrali superiori"),
    ("eu", "Euryon", "bilateral", "punctul cel mai lateral al neurocraniului (lățimea maximă)"),
    ("ft", "Frontotemporale", "bilateral", "punctul cel mai medial al liniei temporale pe frontal (lățimea frontală minimă)"),
    ("zy", "Zygion", "bilateral", "punctul cel mai lateral al arcadei zigomatice"),
    ("d", "Dacryon", "bilateral", "punctul de pe peretele medial al orbitei unde se întâlnesc frontalul, lacrimalul și maxilarul"),
    ("ec", "Ectoconchion", "bilateral", "punctul cel mai lateral al marginii orbitei, pe linia lățimii orbitale"),
    ("obs", "Orbită – margine superioară", "bilateral", "marginea superioară a orbitei, perpendicular pe lățimea orbitei"),
    ("obi", "Orbită – margine inferioară", "bilateral", "marginea inferioară a orbitei, opus punctului superior"),
    ("al", "Alare", "bilateral", "punctul cel mai lateral al marginii aperturii nazale"),
    ("ecm", "Ectomolare", "bilateral", "punctul cel mai lateral al crestei alveolare (de obicei la M2)"),
]
SIDES = ("st", "dr")
SIDE_RO = {"st": "stânga", "dr": "dreapta", "": ""}


def keys():
    out = []
    for k, name, kind, _ in LANDMARKS:
        out += [k] if kind == "median" else [f"{k}_{s}" for s in SIDES]
    return out


def info(key):
    k, _, s = key.partition("_")
    for kk, name, kind, descr in LANDMARKS:
        if kk == k:
            return name, s, descr
    return key, s, ""


# code, description, kind ('chord' | 'arc' | 'pair'), points
MEASUREMENTS = [
    ("GOL", "lungimea maximă a craniului (g–op)", "chord", ("g", "op")),
    ("XCB", "lățimea maximă a craniului (eu–eu)", "chord", ("eu_st", "eu_dr")),
    ("ZYB", "lățimea bizigomatică (zy–zy)", "chord", ("zy_st", "zy_dr")),
    ("WFB", "lățimea frontală minimă (ft–ft)", "chord", ("ft_st", "ft_dr")),
    ("BBH", "înălțimea basion–bregma", "chord", ("ba", "b")),
    ("BNL", "lungimea bazei craniului (ba–n)", "chord", ("ba", "n")),
    ("BPL", "lungimea basion–prosthion", "chord", ("ba", "pr")),
    ("NPH", "înălțimea feței superioare (n–pr)", "chord", ("n", "pr")),
    ("NLH", "înălțimea nazală (n–ns)", "chord", ("n", "ns")),
    ("NLB", "lățimea nazală (al–al)", "chord", ("al_st", "al_dr")),
    ("OBH", "înălțimea orbitei", "pair", ("obs", "obi")),
    ("OBB", "lățimea orbitei (d–ec)", "pair", ("d", "ec")),
    ("MAB", "lățimea maxilo-alveolară (ecm–ecm)", "chord", ("ecm_st", "ecm_dr")),
    ("FRC", "coarda frontală (n–b)", "chord", ("n", "b")),
    ("FARC", "arcul frontal (n–b, pe suprafață)", "arc", ("n", "b")),
    ("PAC", "coarda parietală (b–l)", "chord", ("b", "l")),
    ("PARC", "arcul parietal (b–l, pe suprafață)", "arc", ("b", "l")),
    ("OCC", "coarda occipitală (l–o)", "chord", ("l", "o")),
    ("OARC", "arcul occipital (l–o, pe suprafață)", "arc", ("l", "o")),
]
RANK = {"observat": 0, "oglindit": 1, "model": 2, "reconstruit": 2}
INDICES = [("cranian", "XCB", "GOL"), ("orbital", "OBH", "OBB"), ("nazal", "NLB", "NLH"), ("facial superior", "NPH", "ZYB")]


class MeasureSurface:
    """The surface landmarks are placed and arcs are measured on, plus the original bone to tell them apart."""

    def __init__(self, surface: o3d.geometry.TriangleMesh, original: o3d.geometry.TriangleMesh, max_faces=400000,
                 labels=None):
        """labels: per-vertex provenance of `surface` (0 observed, 1 mirrored, 2 model – provenance.py)."""
        m = surface.simplify_quadric_decimation(max_faces) if len(surface.triangles) > max_faces else surface
        self.V = np.asarray(m.vertices).copy(); self.F = np.asarray(m.triangles).copy()
        self.labels = None
        if labels is not None:                                    # carried over to the decimated surface
            Vs = np.asarray(surface.vertices)
            self.labels = np.asarray(labels)[cKDTree(Vs).query(self.V)[1]] if m is not surface else np.asarray(labels)
            self._full = cKDTree(Vs); self._full_lab = np.asarray(labels)
        tri, cnt, _ = m.cluster_connected_triangles()             # main piece (no floating crumbs) for suggestions
        tri = np.asarray(tri); main = np.zeros(len(self.V), bool)
        main[self.F[tri == int(np.argmax(np.asarray(cnt)))].ravel()] = True
        self.main = main
        sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(original))
        self._orig = sc
        self._tree = cKDTree(self.V); self._G = None

    def on_original(self, P) -> np.ndarray:
        return self._orig.compute_distance(o3d.core.Tensor(np.atleast_2d(P).astype(np.float32))).numpy() <= 1.0

    def status(self, P) -> np.ndarray:
        """Provenance of points on the surface: 'observat' | 'oglindit' | 'model' (from the explicit provenance mask of
        the completed skull), else – no mask – 'observat' within 1 mm of the scan, 'reconstruit' beyond."""
        P = np.atleast_2d(np.asarray(P, float))
        if self.labels is None:
            return np.where(self.on_original(P), "observat", "reconstruit")
        d, i = self._full.query(P)
        lab = self._full_lab[i]
        out = np.array(["observat", "oglindit", "model"])[np.minimum(lab, 2)]
        return np.where(d <= 2.0, out, np.where(self.on_original(P), "observat", "reconstruit"))

    def _graph(self):
        if self._G is None:
            E = np.vstack([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]])
            E = np.unique(np.sort(E, 1), axis=0)          # an inner edge belongs to 2 triangles: count it once
            w = np.linalg.norm(self.V[E[:, 0]] - self.V[E[:, 1]], axis=1); n = len(self.V)
            self._G = sp.coo_matrix((np.r_[w, w], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
        return self._G

    def arc(self, p, q):
        """Surface distance p -> q: shortest edge path, smoothed (edge paths zig-zag, ~5% too long). (mm, points)."""
        a, b = int(self._tree.query(p)[1]), int(self._tree.query(q)[1])
        d, pred = dijkstra(self._graph(), indices=a, return_predecessors=True, limit=4 * np.linalg.norm(p - q) + 30)
        if not np.isfinite(d[b]):
            return None, None
        path = [b]
        while path[-1] != a:
            path.append(int(pred[path[-1]]))
        P = np.vstack([p, self.V[path[::-1]][1:-1], q]) if len(path) > 2 else np.vstack([p, q])
        for _ in range(8):                                     # pull the zig-zag straight, back onto the surface
            P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
            P[1:-1] = self.V[self._tree.query(P[1:-1])[1]] * 0.5 + P[1:-1] * 0.5
        return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()), P


def suggest(V: np.ndarray, F_cran: np.ndarray, centre: np.ndarray, have: dict, main=None) -> dict:
    """Automatic proposals (to check) for g, op, eu, zy from the surface (world RAS). F_cran: RAS -> cranial.
    main: vertex mask of the main connected piece (floating fragments are ignored)."""
    if main is not None:
        V = V[main]
    C = V @ F_cran[:3, :3].T + F_cran[:3, 3]
    c = centre
    out = {}
    mid = np.abs(C[:, 0]) < 3.0
    up = mid & (C[:, 2] > c[2]) & (C[:, 2] < c[2] + 55)
    if up.any():
        g = np.flatnonzero(up)[np.argmax(C[up, 1])]; out.setdefault("g", g)
    gpos = (F_cran[:3, :3] @ np.asarray(have["g"]) + F_cran[:3, 3]) if "g" in have else (C[out["g"]] if "g" in out else None)
    if gpos is not None:
        back = mid & (C[:, 1] < c[1]) & (C[:, 2] > c[2] - 25)
        if back.any():
            out["op"] = np.flatnonzero(back)[np.argmax(np.linalg.norm(C[back] - gpos, axis=1))]
    vault = (C[:, 2] > c[2] - 15) & (C[:, 1] > c[1] - 45) & (C[:, 1] < c[1] + 25)     # parietal / upper temporal
    # zygomatic arch: in front of the braincase centre (the temporal squama behind is wider), below it
    arch = (C[:, 2] < c[2] - 5) & (C[:, 2] > c[2] - 40) & (C[:, 1] > c[1] + 45) & (C[:, 1] < c[1] + 95)
    for sd, sg in (("st", -1), ("dr", 1)):
        for key, m in (("eu", vault), ("zy", arch)):
            mm = m & (sg * C[:, 0] > 20)
            if mm.any():
                out[f"{key}_{sd}"] = np.flatnonzero(mm)[np.argmax(sg * C[mm, 0])]
    Finv = np.linalg.inv(F_cran)
    return {k: (Finv[:3, :3] @ C[i] + Finv[:3, 3]).tolist() for k, i in out.items() if k not in have}


def measure(lm: dict, surf: MeasureSurface | None) -> list:
    """lm: {key: {'pos': [x, y, z], 'status': 'observat' | 'reconstruit', ...}} -> rows of measurements."""
    rows = []
    for code, descr, kind, pts in MEASUREMENTS:
        keysets = [pts] if kind != "pair" else [tuple(f"{p}_{s}" for p in pts) for s in SIDES]
        val = None
        for ks in keysets:
            if all(k in lm for k in ks):
                P = [np.asarray(lm[k]["pos"], float) for k in ks]
                srcs = [lm[k].get("status", "reconstruit") for k in ks]
                if kind == "arc":
                    if surf is None:
                        break
                    v, path = surf.arc(P[0], P[1])
                    if v is None:
                        break
                    srcs += list(surf.status(path))
                else:
                    v = float(np.linalg.norm(P[0] - P[1]))
                side = ks[0].partition("_")[2] if kind == "pair" else ""
                src = str(max(srcs, key=lambda s: RANK.get(s, 3)))          # the least reliable part decides
                val = dict(value=round(v, 1), observed=src == "observat", source=src, side=side)
                break
        rows.append(dict(code=code, descr=descr, points="–".join(pts),
                         **(val or dict(value=None, observed=False, source=None, side=""))))
    return rows


def indices(rows: list) -> list:
    v = {r["code"]: r for r in rows if r["value"] is not None}
    out = []
    for name, a, b in INDICES:
        if a in v and b in v and v[b]["value"]:
            src = max((v[a].get("source", "reconstruit"), v[b].get("source", "reconstruit")), key=lambda s: RANK.get(s, 3))
            out.append(dict(name=name, formula=f"{a}/{b}×100", value=round(100 * v[a]["value"] / v[b]["value"], 1),
                            observed=src == "observat", source=src))
    return out
