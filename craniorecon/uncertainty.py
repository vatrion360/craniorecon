"""Expected completion error, conditioned on the region AND on the distance to the preserved bone.

The leave-one-out validation (ssm.validate) completes MUG500+ skulls cut to the specimen's preservation pattern and
measures, for every added vertex, the true error (distance to the real skull). Here those errors become a table:

    p95 of the error  per  region (validate.REGIONS)  x  distance band to the preserved bone (mm)

Every validation case weighs the same, whatever its number of vertices. A cell with too few cases or vertices falls
back on the all-region value of its band. Between band centres the value is interpolated (no steps on the map);
beyond the farthest validated distance the largest value of the row is used and the vertex is flagged as
extrapolated (the validation says nothing there).

A whole skull the model fits badly might err more everywhere, so the median residual of the fit on the preserved bone
can scale the table. On 10 validation cases it seemed to rank the cases' p95 error (Spearman 0.77); on 30 it barely
does (0.27, p = 0.15) and leave-one-out keeps only a weak factor. Mechanism: each case's errors are divided by
s = (residual / median residual of the validation) ** gamma before the table is fitted, and a new skull's prediction is
multiplied by its own s (bounded to [S_MIN, S_MAX]); gamma is picked leave-one-out (`choose_gamma`).

`coverage_loo` checks the table honestly: fitted on all cases but one, what share of the left-out case's errors stays
under the prediction (target 95%), next to the region-only p95 used before.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BANDS = (0.6, 3.0, 6.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0)      # band edges (mm); the last band is open
FILE = "erori_distanta.json"
Q = 95.0
S_MIN, S_MAX = 0.6, 3.0
GAMMAS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


def scale(resid, ref, gamma) -> float:
    if resid is None or not gamma:
        return 1.0
    return float(np.clip((float(resid) / ref) ** gamma, S_MIN, S_MAX))


def _band(d: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(BANDS, d, side="right") - 1, 0, len(BANDS) - 1)


def _centres() -> np.ndarray:
    e = np.asarray(BANDS + (BANDS[-1] + 15.0,))
    return 0.5 * (e[:-1] + e[1:])


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float = Q) -> float:
    o = np.argsort(x); x, w = x[o], w[o]
    c = np.cumsum(w); c /= c[-1]
    return float(np.interp(q / 100.0, c, x))


def case_samples(case_dir: Path, centre: np.ndarray) -> dict:
    """Distance to the preserved bone, true error and region of every added vertex of one validation case."""
    from .meshio import load_mesh
    from .validate import region_of
    from .voxel import unsigned_distance_to_mesh
    full, part, truth = (load_mesh(Path(case_dir) / n) for n in ("completat.ply", "partial.ply", "adevar.ply"))
    V = np.asarray(full.vertices)
    d = unsigned_distance_to_mesh(part, V); new = d > 0.6
    res = json.load(open(Path(case_dir) / "rezultat.json", encoding="utf-8"))
    return dict(case=Path(case_dir).name, resid=float(res["model"]["resid_median"]), dist=d[new].astype(np.float32),
                err=unsigned_distance_to_mesh(truth, V[new]).astype(np.float32),
                reg=region_of(V[new], centre).astype(np.int8))


def fit(cases: list, q: float = Q, gamma: float = 0.0, min_cases: int = 3, min_n: int = 500) -> dict:
    from .validate import REGIONS
    ref = float(np.median([c["resid"] for c in cases]))
    D = np.concatenate([c["dist"] for c in cases])
    E = np.concatenate([c["err"] / scale(c["resid"], ref, gamma) for c in cases])
    R = np.concatenate([c["reg"] for c in cases]); C = np.concatenate([np.full(len(c["dist"]), i) for i, c in enumerate(cases)])
    W = np.concatenate([np.full(len(c["dist"]), 1.0 / max(len(c["dist"]), 1)) for c in cases])
    B = _band(D)

    def row(sel):
        out = []
        for b in range(len(BANDS)):
            m = sel & (B == b)
            ok = m.sum() >= min_n and len(np.unique(C[m])) >= min_cases
            out.append(round(weighted_quantile(E[m], W[m], q), 2) if ok else None)
        return out
    glob = row(np.ones(len(D), bool))
    regions = {name: row(R == k) for k, name in enumerate(REGIONS)}
    return dict(q=q, gamma=gamma, resid_ref_mm=round(ref, 4), bands_mm=list(BANDS),
                max_dist_mm=round(float(np.percentile(D, 99.5)), 1),
                resid_range_mm=[round(min(c["resid"] for c in cases), 3), round(max(c["resid"] for c in cases), 3)],
                n_cases=len(cases), cases=[c["case"] for c in cases], global_=glob, regions=regions,
                region_only={name: round(weighted_quantile(E[R == k], W[R == k], q), 2)
                             for k, name in enumerate(REGIONS) if (R == k).sum() >= min_n},
                global_only=round(weighted_quantile(E, W, q), 2))


def _row(table: dict, name: str) -> np.ndarray:
    g = np.array([np.nan if v is None else v for v in table["global_"]], float)
    r = np.array([np.nan if v is None else v for v in table["regions"].get(name, [None] * len(g))], float)
    r = np.where(np.isfinite(r), r, g)
    if not np.isfinite(r).any():
        return np.full(len(g), table.get("global_only", np.nan))
    return r


def predict(table: dict, reg: np.ndarray, dist: np.ndarray, resid=None):
    """(expected error p95 per vertex in mm, mask of vertices beyond the validated distances). resid: median
    residual of the model fit on the preserved bone (mm), scales the table (see the module doc)."""
    from .validate import REGIONS
    reg, dist = np.asarray(reg), np.asarray(dist, float)
    out = np.zeros(len(dist)); cen = _centres(); far = dist > table["max_dist_mm"]
    for k, name in enumerate(REGIONS):
        m = reg == k
        if not m.any():
            continue
        r = _row(table, name); ok = np.isfinite(r)
        out[m] = np.interp(dist[m], cen[ok], r[ok])
        out[m & far] = np.nanmax(r[ok])
    return out * scale(resid, table["resid_ref_mm"], table.get("gamma", 0.0)), far


def coverage_loo(cases: list, q: float = Q, gamma: float = 0.0) -> dict:
    """Leave one case out: share of its errors under the prediction (distance table vs region-only p95), and the
    mean predicted value (lower = sharper, at equal coverage)."""
    from scipy.stats import spearmanr
    from .validate import REGIONS
    per, base, rho, width, wbase = {}, {}, {}, {}, {}
    for i, c in enumerate(cases):
        t = fit([x for j, x in enumerate(cases) if j != i], q, gamma)
        p, _ = predict(t, c["reg"], c["dist"], c["resid"])
        pb = np.array([t["region_only"].get(REGIONS[r], t["global_only"]) for r in c["reg"]])
        per[c["case"]] = round(float(np.mean(c["err"] <= p)) * 100, 1)
        base[c["case"]] = round(float(np.mean(c["err"] <= pb)) * 100, 1)
        rho[c["case"]] = round(float(spearmanr(p, c["err"]).correlation), 3)
        width[c["case"]] = float(p.mean()); wbase[c["case"]] = float(pb.mean())
    return dict(target_procent=q, gamma=gamma, latime_medie_mm=round(float(np.mean(list(width.values()))), 2),
                latime_medie_doar_regiune_mm=round(float(np.mean(list(wbase.values()))), 2), distanta=per, distanta_medie=round(float(np.mean(list(per.values()))), 1),
                distanta_minima=min(per.values()), doar_regiune=base,
                doar_regiune_medie=round(float(np.mean(list(base.values()))), 1), doar_regiune_minima=min(base.values()),
                spearman_predictie_eroare=rho)


def choose_gamma(cases: list, q: float = Q, log=print) -> tuple:
    """gamma whose leave-one-out coverage is closest to q on average, the worst case breaking ties (higher is
    better); returns (gamma, {gamma: coverage report})."""
    rep = {g: coverage_loo(cases, q, g) for g in GAMMAS}
    for g, r in rep.items():
        log(f"gamma {g}: acoperire medie {r['distanta_medie']}%, minimă {r['distanta_minima']}%, "
            f"lățime medie {r['latime_medie_mm']} mm")
    best = min(rep, key=lambda g: (abs(rep[g]["distanta_medie"] - q) + max(0.0, q - 5 - rep[g]["distanta_minima"]),
                                   rep[g]["latime_medie_mm"]))
    return best, rep


def build(case_dirs: list, out_file: Path, log=print) -> dict:
    """Fit the table on all validation cases, check it leave-one-out and save it next to the model."""
    from .complete import SpecimenContext
    from .frame import Plane
    from .mirror import braincase_centre
    from .ssm import SPEC_WORK
    ctx = SpecimenContext.load(SPEC_WORK / "ctx")
    centre = braincase_centre(np.asarray(ctx.cranium.vertices), Plane([1.0, 0.0, 0.0], 0.0))
    cases = []
    for d in case_dirs:
        cases.append(case_samples(d, centre)); log(f"{Path(d).name}: {len(cases[-1]['dist'])} vârfuri adăugate")
    g, rep = choose_gamma(cases, log=log)
    t = fit(cases, gamma=g); t["acoperire_loo"] = rep[g]
    t["alegere_gamma"] = {str(k): {x: v[x] for x in ("distanta_medie", "distanta_minima", "latime_medie_mm")}
                          for k, v in rep.items()}
    json.dump(t, open(out_file, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return t


def load(path=None) -> dict | None:
    from .ssm import ref_dir
    p = Path(path) if path else ref_dir() / FILE
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


if __name__ == "__main__":
    import argparse
    from .ssm import ref_dir
    ap = argparse.ArgumentParser(description="tabelul erorii așteptate pe regiune x distanța față de osul păstrat")
    ap.add_argument("dirs", nargs="+", help="foldere de validare (results/07_validare_ssm_*)")
    a = ap.parse_args()
    dirs = sorted(p for d in a.dirs for p in Path(d).iterdir() if (p / "completat.ply").exists())
    t = build(dirs, ref_dir() / FILE)
    print(json.dumps({k: t[k] for k in ("n_cases", "max_dist_mm", "global_", "acoperire_loo")}, indent=1, ensure_ascii=False))
