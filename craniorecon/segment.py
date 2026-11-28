"""Segmentarea suprafeței în regiuni anatomice (oase) sau zone (leziuni, deteriorări).

Etichetele stau pe fețele mesh-ului afișat al piesei (`Part.disp`, local – mandibula fără poză): 0 = nesegmentat.
Unelte (geometrie pură, fără interfață):
- pensulă: fețele dintr-o sferă în jurul punctului, doar pe aceeași foaie (normală compatibilă);
- lasou: fețele ale căror centre, proiectate pe ecran, cad în poligon (opțional doar cele vizibile);
- linie pe sutură: drumul cel mai scurt pe suprafață între puncte succesive (Dijkstra pe muchii);
- umplere: regiunea conexă a fețelor cu aceeași etichetă ca sămânța, mărginită de liniile trasate.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

KINDS = {"os": "os", "leziune": "leziune / patologie", "deteriorare": "deteriorare tafonomică", "altul": "altă zonă"}
# (key, label, paired) – keys shared with paleo.BONES and osteoware.INV_FIELDS
BONES = {
    "craniu": [("frontal", "frontal", False), ("parietal", "parietal", True), ("occipital", "occipital", False),
               ("temporal", "temporal", True), ("tmj", "fosa mandibulară (ATM)", True), ("sfenoid", "sfenoid", False),
               ("zigomatic", "zigomatic", True), ("maxilar", "maxilar", True), ("palatin", "palatin", True),
               ("nazal", "nazal", True), ("lacrimal", "lacrimal", True), ("vomer", "vomer", False), ("etmoid", "etmoid", False)],
    "mandibula": [("mandibula", "mandibulă (corp + ramuri)", False), ("condil", "condil mandibular", True)],
}
SIDE_RO = {"st": "stâng", "dr": "drept", None: ""}
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
           "#7fb3ea", "#f3a27f", "#79d3b1", "#f5c86a", "#f0b3ca", "#5cb85c", "#a79ce8", "#ee9897"]
KIND_COL = {"leziune": "#d03b3b", "deteriorare": "#8a6d3b", "altul": "#6b6b67"}


def bone_label(part, bone):
    return next((lab for k, lab, _ in BONES.get(part, []) if k == bone), bone or "")


@dataclass
class Segment:
    id: int
    name: str
    kind: str = "os"            # KINDS
    bone: str | None = None     # BONES key (kind == 'os'; for lesions: the bone they lie on)
    side: str | None = None     # 'st' | 'dr' | None
    color: str = "#2a78d6"
    note: str = ""


class SegmentSet:
    def __init__(self, part: str, mesh: o3d.geometry.TriangleMesh):
        self.part = part
        self.V = np.asarray(mesh.vertices).copy(); self.F = np.asarray(mesh.triangles).copy()
        self.labels = np.zeros(len(self.F), np.int16)
        self.segs: dict[int, Segment] = {}
        A, B, C = self.V[self.F[:, 0]], self.V[self.F[:, 1]], self.V[self.F[:, 2]]
        self.C = (A + B + C) / 3
        n = np.cross(B - A, C - A); a = np.linalg.norm(n, axis=1)
        self.area = 0.5 * a; self.N = n / np.maximum(a[:, None], 1e-12)
        self._tree = self._adj = self._vg = None
        if mesh.has_vertex_colors():                       # e.g. a textured scan: keep its look under the labels
            vc = np.asarray(mesh.vertex_colors)
            self.base = (vc[self.F].mean(1) * 255).astype(np.uint8)
        else:
            self.base = np.tile(np.array([235, 225, 200], np.uint8), (len(self.F), 1))

    # ---------------------------------------------------------------- segments
    def add(self, name, kind="os", bone=None, side=None, color=None) -> int:
        sid = max(self.segs, default=0) + 1
        if color is None:
            color = PALETTE[(sid - 1) % len(PALETTE)] if kind == "os" else KIND_COL.get(kind, "#6b6b67")
        self.segs[sid] = Segment(sid, name, kind, bone, side, color)
        return sid

    def remove(self, sid):
        self.labels[self.labels == sid] = 0; self.segs.pop(sid, None)

    def clear(self, sid):
        self.labels[self.labels == sid] = 0

    def area_mm2(self, sid) -> float:
        return float(self.area[self.labels == sid].sum())

    def colors(self) -> np.ndarray:
        c = self.base.copy()
        for sid, s in self.segs.items():
            m = self.labels == sid
            if m.any():
                rgb = np.array([int(s.color[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
                c[m] = (0.25 * c[m] + 0.75 * rgb).astype(np.uint8)    # keep a hint of the surface (texture)
        return c

    # ---------------------------------------------------------------- tools
    @property
    def tree(self):
        if self._tree is None:
            self._tree = cKDTree(self.C)
        return self._tree

    def brush(self, centre, normal, radius) -> np.ndarray:
        ids = np.asarray(self.tree.query_ball_point(centre, radius), int)
        if len(ids) and normal is not None:
            ids = ids[self.N[ids] @ np.asarray(normal) > 0.2]           # same sheet only (not the inner table)
        return ids

    def lasso(self, world_to_display, poly_xy, zbuf=None, view_dir=None, T=None) -> np.ndarray:
        """world_to_display(P) -> (x, y, z_depth); poly_xy: screen polygon. zbuf(x, y) -> depth for visibility."""
        from matplotlib.path import Path as MPath
        C = self.C if T is None else self.C @ T[:3, :3].T + T[:3, 3]
        xy, z = world_to_display(C)
        poly = np.asarray(poly_xy, float)
        lo, hi = poly.min(0), poly.max(0)
        cand = np.flatnonzero((xy[:, 0] >= lo[0]) & (xy[:, 0] <= hi[0]) & (xy[:, 1] >= lo[1]) & (xy[:, 1] <= hi[1]))
        cand = cand[MPath(poly).contains_points(xy[cand])]
        if zbuf is not None and len(cand):
            N = self.N if T is None else self.N @ T[:3, :3].T
            front = (N[cand] @ np.asarray(view_dir)) < 0                 # facing the camera
            cand = cand[front]
            cand = cand[z[cand] <= zbuf(xy[cand]) + 2e-4]
        return cand

    def _vertex_graph(self):
        if self._vg is None:
            E = np.vstack([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]])
            E = np.unique(np.sort(E, 1), axis=0)          # an inner edge belongs to 2 triangles: count it once
            w = np.linalg.norm(self.V[E[:, 0]] - self.V[E[:, 1]], axis=1)
            n = len(self.V)
            self._vg = sp.coo_matrix((np.r_[w, w], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
        return self._vg

    def nearest_vertex(self, p) -> int:
        f = int(self.tree.query(p)[1])
        tri = self.F[f]
        return int(tri[np.argmin(np.linalg.norm(self.V[tri] - p, axis=1))])

    def path(self, va: int, vb: int) -> list:
        """Shortest path along mesh edges (geodesic approximation) from vertex va to vb."""
        d0 = np.linalg.norm(self.V[va] - self.V[vb])
        dist, pred = dijkstra(self._vertex_graph(), indices=va, return_predecessors=True, limit=3 * d0 + 25)
        if not np.isfinite(dist[vb]):
            return [va, vb]
        out = [vb]
        while out[-1] != va:
            out.append(int(pred[out[-1]]))
        return out[::-1]

    def _face_adjacency(self):
        if self._adj is None:
            E = np.vstack([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]])
            E.sort(1)
            key = E[:, 0].astype(np.int64) * len(self.V) + E[:, 1]
            face = np.tile(np.arange(len(self.F)), 3)
            o = np.argsort(key, kind="stable"); key, face = key[o], face[o]
            same = np.flatnonzero(key[1:] == key[:-1])
            self._adj = (face[same], face[same + 1], key[same])
        return self._adj

    def edge_keys(self, verts: list) -> np.ndarray:
        v = np.asarray(verts, np.int64)
        a, b = np.minimum(v[:-1], v[1:]), np.maximum(v[:-1], v[1:])
        return a * len(self.V) + b

    def fill(self, seed_face: int, cut_keys: np.ndarray) -> np.ndarray:
        """Faces connected to the seed, with the seed's current label, not crossing the drawn lines."""
        fa, fb, key = self._face_adjacency()
        lab = self.labels
        ok = (lab[fa] == lab[seed_face]) & (lab[fb] == lab[seed_face])
        if len(cut_keys):
            ok &= ~np.isin(key, cut_keys)
        n = len(self.F)
        G = sp.coo_matrix((np.ones(ok.sum()), (fa[ok], fb[ok])), shape=(n, n))
        _, comp = connected_components(G, directed=False)
        return np.flatnonzero((comp == comp[seed_face]) & (lab == lab[seed_face]))

    # ---------------------------------------------------------------- atlas start
    def from_bone_labels(self, bone_of_face: np.ndarray, x_of_face: np.ndarray, names: list):
        """Initial segmentation: one segment per bone (and side for paired bones). bone_of_face: index into
        names (-1 = none); x_of_face: cranial-frame x (right +) of each face."""
        paired = {k for k, _, p in BONES["craniu"] if p}
        self.labels[:] = 0; self.segs.clear()
        for i, b in enumerate(names):
            m = bone_of_face == i
            if not m.any():
                continue
            if b in paired:
                for sd, mm in (("st", m & (x_of_face < 0)), ("dr", m & (x_of_face >= 0))):
                    if mm.sum() > 50:
                        sid = self.add(f"{bone_label('craniu', b)} {SIDE_RO[sd]}", "os", b, sd)
                        self.labels[mm] = sid
            elif m.sum() > 50:
                sid = self.add(bone_label("craniu", b), "os", b, None); self.labels[m] = sid

    # ---------------------------------------------------------------- persistence
    def save(self, folder):
        folder = Path(folder)
        np.savez_compressed(folder / f"segmente_{self.part}.npz", labels=self.labels, centres=self.C.astype(np.float32))
        json.dump([asdict(s) for s in self.segs.values()], open(folder / f"segmente_{self.part}.json", "w", encoding="utf-8"),
                  indent=1, ensure_ascii=False)

    @classmethod
    def load(cls, folder, part, mesh):
        folder = Path(folder)
        fz, fj = folder / f"segmente_{part}.npz", folder / f"segmente_{part}.json"
        if not (fz.exists() and fj.exists()):
            return None
        S = cls(part, mesh)
        d = np.load(fz)
        if len(d["labels"]) == len(S.F):
            S.labels = d["labels"].astype(np.int16)
        else:                                               # another decimation: nearest saved face centre
            idx = cKDTree(d["centres"]).query(S.C)[1]
            S.labels = d["labels"][idx].astype(np.int16)
        for s in json.load(open(fj, encoding="utf-8")):
            S.segs[s["id"]] = Segment(**s)
        return S

    def table(self) -> list:
        return [dict(id=s.id, nume=s.name, tip=KINDS.get(s.kind, s.kind), os=bone_label(self.part, s.bone) if s.bone else "",
                     latura=SIDE_RO.get(s.side, ""), arie_cm2=round(self.area_mm2(s.id) / 100, 2)) for s in self.segs.values()]
