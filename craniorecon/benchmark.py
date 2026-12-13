"""Hold-out benchmark at the maxilla–zygoma junction, as a local command.

Real bone of one specimen is hidden (bands A, A2, B), predicted from the rest of the skull with the GUI's model
completion, and compared with the hidden bone. This is the test of results/23 and the benchmark that analyses 24–28
used; this module runs it from a frozen data set, so any later change (another model, another fit) is measured on
the same points with the same rule.

    python -m craniorecon.benchmark --set <set folder> --out <new folder> [--compara <earlier output folder>]

What it measures, stated plainly:
  - the predicted surfaces on the cut skull: the fitted model, + racordare (seam.attach_to_observed) and
    + morph + racordare (seam.attach_sources with morph, the GUI option), as results/23 did, NOT the voxel fusion
    of ssm.complete_ssm;
  - the input is the set's frozen mirrored skull, not the context the GUI builds from a session;
  - the model fit is the mean of N fits on different point draws (N = 5 as in the GUI). Test seed s uses draws
    s, s + step, s + 2 step, ... (step = 3 by default, also when only some seeds are run), so the seeds do not share draws;
    seed 0 is therefore not the GUI's own draw set (0..4).

The set folder (made once from the hold-out test of one specimen; there is no command yet that builds one):
  craniu.ply            the specimen (the mesh the masks index)
  masti.npz             A, A2, B: bool per vertex, the hidden band
  puncte_<band>.npz     evaluation points: idx (vertex), original, ordinary, dist (to the remaining bone), region
  set.json              description; optional prag_stabilitate (the stability threshold of the rule)
Outputs, only in --out: benchmark.json, puncte_<band>[_pe_A].npz (per-point errors of the first seed run), log*.txt,
comparatie.json with --compara. Nothing is written into models/ssm; the model is read from model.npz directly."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from .ssm import SSM, fit_partial, observed_points, ref_dir, active_ref, to_mesh, with_kernel, kernel_file, kernel_status

BANDS = ("A", "A2", "B")
METHODS = ("model", "racordare", "morph_racordare")
NAMES = {"model": "model statistic", "racordare": "+ racordare", "morph_racordare": "+ morph + racordare"}
SUBSETS = ("toate", "doar os original", "os original, suprafață obișnuită")
BINS = ((0, 3), (3, 6), (6, 10), (10, 1e9))
SEEDS, N_DRAWS, N_POINTS, SIGMA = (0, 1, 2), 5, 40000, 2.0
RULE_METHOD, RULE_SUBSET, RULE_Q = NAMES["morph_racordare"], "doar os original", ("mediana_mm", "peste_3mm_procent")
r2 = lambda x: round(float(x), 2)


# ---------------------------------------------------------------------------- inputs
def load_model_file(path, kernel_dir=None) -> SSM:
    """A model.npz read as it is (ssm.load_model may rebuild the model and write into models/ssm). kernel_dir: a
    reference folder whose kernel modes are applied as ssm.load_model does (its own moduri_nucleu.json, else the
    shared one: ssm.kernel_file); None for a candidate file given with --model, or with --fara-nucleu."""
    z = np.load(path, allow_pickle=True)
    m = SSM(z["mean"], z["U"], z["F"], list(z["ids"]), z["var_ratio"])
    return with_kernel(m, kernel_dir) if kernel_dir is not None else m


def load_set(folder) -> dict:
    folder = Path(folder)
    need = ["craniu.ply", "masti.npz"] + [f"puncte_{b}.npz" for b in BANDS]
    missing = [f for f in need if not (folder / f).exists()]
    if missing:
        raise FileNotFoundError(f"setul {folder} nu are: {', '.join(missing)}")
    mesh = o3d.io.read_triangle_mesh(str(folder / "craniu.ply"))
    masks = np.load(folder / "masti.npz")
    meta = json.load(open(folder / "set.json", encoding="utf-8")) if (folder / "set.json").exists() else {}
    pts = {}
    for b in BANDS:
        z = np.load(folder / f"puncte_{b}.npz")
        pts[b] = dict(idx=z["idx"], original=z["original"].astype(bool), ordinary=z["ordinary"].astype(bool),
                      dist=z["dist"], region=z["region"])
    return dict(folder=folder, V=np.asarray(mesh.vertices), F=np.asarray(mesh.triangles),
                masks={b: masks[b].astype(bool) for b in BANDS}, points=pts, meta=meta)


def cut(V, F, mask) -> o3d.geometry.TriangleMesh:
    """The skull without the band: every triangle touching a hidden vertex is removed (results/23)."""
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(V, float).copy()),
                                  o3d.utility.Vector3iVector(np.asarray(F)[~mask[np.asarray(F)].any(1)]))
    m.remove_unreferenced_vertices(); m.compute_vertex_normals()
    return m


# ---------------------------------------------------------------------------- method
def default_fit(ssm, P, N):
    return fit_partial(ssm, P, N, sigma=SIGMA, log=lambda *a: None)


def draws_of(seed, n_draws=N_DRAWS, step=len(SEEDS)):
    return [seed + step * i for i in range(n_draws)]


def fit_mean(ssm, mesh, draws, n_points=N_POINTS, fit=None):
    """Per-vertex mean of one fit per draw (each with its own pose and scale), the residual = median of the fits'
    residuals (as ssm.fit_draws, which uses consecutive seeds). fit(ssm, P, N) -> (Xw, std, info)."""
    fit = fit or default_fit
    X, infos = [], []
    for d in draws:
        P, N = observed_points(mesh, n_points, seed=d)
        Xw, _, info = fit(ssm, P, N)
        X.append(Xw); infos.append(info)
    X = np.stack(X)
    Xm = X.mean(0)
    spread = np.linalg.norm(X - Xm[None], axis=2).max(0)
    return Xm, infos, float(np.median([i["resid_median"] for i in infos])), spread


def predictions(ssm, observed, X, seed):
    """The three GUI variants from a fitted model X on the observed bone."""
    from .seam import attach_to_observed, attach_sources
    src = to_mesh(X, ssm.F)
    att, _ = attach_to_observed(src, observed)
    (mor,), _ = attach_sources([src], observed, dict(morph=dict(seed=seed)))
    return {"model": src, "racordare": att, "morph_racordare": mor}


def dist_to(mesh, Q):
    sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return sc.compute_distance(o3d.core.Tensor(np.asarray(Q, np.float32))).numpy()


# ---------------------------------------------------------------------------- statistics
def stats(e) -> dict:
    e = np.asarray(e, float)
    if len(e) < 20:
        return dict(n=int(len(e)))
    return dict(n=int(len(e)), mediana_mm=r2(np.median(e)), p90_mm=r2(np.percentile(e, 90)), p95_mm=r2(np.percentile(e, 95)),
                peste_2mm_procent=round(100 * float((e > 2).mean()), 1), peste_3mm_procent=round(100 * float((e > 3).mean()), 1))


def subsets(S):
    return {"toate": np.ones(len(S["idx"]), bool), "doar os original": S["original"],
            "os original, suprafață obișnuită": S["original"] & S["ordinary"]}


def table(E, S):
    sub = subsets(S)
    return {NAMES[k]: {sn: stats(E[k][sub[sn]]) for sn in SUBSETS} for k in METHODS}


def by_dist(E, S):
    k0 = S["original"]
    name = lambda lo, hi: f"{lo:g}–{hi:g} mm" if hi < 1e8 else f"peste {lo:g} mm"
    return {NAMES[k]: {name(lo, hi): stats(E[k][k0 & (S["dist"] >= lo) & (S["dist"] < hi)]) for lo, hi in BINS} for k in METHODS}


def coverage(E, S, resid, tab):
    from . import uncertainty as unc_mod
    inc, far = unc_mod.predict(tab, S["region"], S["dist"], resid)
    k0 = S["original"]; near = k0 & (S["dist"] < 3)
    return dict(reziduu_mm=round(float(resid), 4), incertitudine_gui_mediana_mm=r2(np.median(inc[k0])),
                incertitudine_0_3mm_mediana_mm=r2(np.median(inc[near])),
                dincolo_de_distantele_validate_procent=round(100 * float(far[k0].mean()), 1),
                **{NAMES[k]: dict(sub_incertitudine_os_original_procent=round(100 * float((E[k][k0] <= inc[k0]).mean()), 1),
                                  sub_incertitudine_0_3mm_procent=round(100 * float((E[k][near] <= inc[near]).mean()), 1))
                   for k in METHODS})


# ---------------------------------------------------------------------------- one band
def run_band(data, band, ssm, seeds=SEEDS, n_draws=N_DRAWS, step=None, n_points=N_POINTS, tab=None, fit=None,
             out=None, log=print):
    """All seeds of one band. Returns the band's result; with out, writes the first seed's per-point errors there.
    step: distance between the draws of one seed; default len(SEEDS) = 3 whatever seeds are run, so seed 0 alone
    uses the same draws (0, 3, 6, ...) as in a full run."""
    step = step or len(SEEDS)
    V = data["V"]
    cutm = cut(V, data["F"], data["masks"][band])
    sets = {"banda": data["points"][band]}
    if band == "A2":
        sets["punctele benzii A"] = data["points"]["A"]
    res = {}
    for s in seeds:
        t0 = time.time()
        draws = draws_of(s, n_draws, step)
        Xm, infos, resid, spread = fit_mean(ssm, cutm, draws, n_points, fit)
        pred = predictions(ssm, cutm, Xm, s)
        o = dict(trageri=draws, reziduu_median_mm=round(resid, 4),
                 potriviri=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in i.items() if not isinstance(v, (list, dict))}
                            for i in infos],
                 variatia_potrivirilor_in_jurul_mediei_mm=dict(mediana=r2(np.median(spread)), p95=r2(np.percentile(spread, 95))),
                 statistici={})
        for sn, S in sets.items():
            E = {k: dist_to(mesh, V[S["idx"]]) for k, mesh in pred.items()}
            o["statistici"][sn] = table(E, S)
            if s == seeds[0]:
                if out is not None:
                    suf = "" if sn == "banda" else "_pe_A"
                    np.savez_compressed(Path(out) / f"puncte_{band}{suf}.npz", idx=S["idx"], samanta=s,
                                        **{f"err_{k}": E[k] for k in METHODS})
                if sn == "banda":
                    o["pe_distanta_de_osul_ramas_os_original"] = by_dist(E, S)
                    if tab is not None:
                        o["acoperire_incertitudine_gui"] = coverage(E, S, resid, tab)
        res[str(s)] = o
        a = o["statistici"]["banda"][RULE_METHOD][RULE_SUBSET]
        log(f"{band} sămânța {s} (trageri {draws}): morph + racordare, os original: mediana {a.get('mediana_mm')} mm, "
            f"peste 3 mm {a.get('peste_3mm_procent')} % | reziduu {resid:.3f} mm | {time.time() - t0:.0f} s")
    return res


def _band_worker(args):
    """One band in its own process (--procese): loads the set and the model itself."""
    set_dir, band, model_path, kernel_dir, tab_path, seeds, n_draws, step, n_points, out = args
    data = load_set(set_dir)
    ssm = load_model_file(model_path, kernel_dir)
    tab = json.load(open(tab_path, encoding="utf-8")) if tab_path else None
    log = make_log(Path(out) / f"log_{band}.txt")
    return band, run_band(data, band, ssm, seeds, n_draws, step, n_points, tab, None, out, log)


def make_log(path):
    t0 = time.time(); f = open(path, "w", encoding="utf-8")

    def log(*a):
        s = f"[{time.time() - t0:5.0f} s] " + " ".join(str(x) for x in a)
        print(s, flush=True); f.write(s + "\n"); f.flush()
    return log


# ---------------------------------------------------------------------------- the rule
def compare(base: dict, new: dict, base_pts_A=None, new_pts_A=None, original_A=None, stability=None) -> dict:
    """The results/23 rule (section 8, criteria 1-4) and the stability criterion (5) of a new result against a
    baseline (both benchmark.json dicts), on + morph + racordare, original bone; rounded values as stored.
      1. band A: every seed smaller median and % over 3 mm than the baseline with the same seed; mean gain larger
         than the baseline's seed range (both measures);
      2. per point, same seed in both (npz key 'samanta', 0 when absent), band A original bone: more points improved
         by > 0.5 mm than worsened by > 0.5 mm;
      3. A2 hidden, band A's points: mean median and mean % over 3 mm smaller than the baseline's;
      4. band B: mean median and mean % over 3 mm not higher than the baseline's by more than its seed range;
      5. band A seed range of the new result not larger than `stability` ({measure: threshold}; default the
         baseline's own range).
    A criterion whose bands or seeds are missing is reported as not evaluated (trece = None)."""
    rd = lambda x: round(float(x), 6)
    mean = lambda x: rd(np.mean(x))
    rng = lambda c: {q: rd(max(c[q]) - min(c[q])) for q in RULE_Q}

    def vals(r, band, sn):
        t = r.get("teste", {}).get(band)
        if not t:
            return None, []
        seeds = sorted(t, key=int)
        return {q: [t[s]["statistici"][sn][RULE_METHOD][RULE_SUBSET][q] for s in seeds] for q in RULE_Q}, seeds

    out = {}
    bA, sA = vals(base, "A", "banda"); nA, sA2 = vals(new, "A", "banda")
    if bA and nA and sA == sA2 and len(sA) >= 2:
        per_seed = {q: [nA[q][i] < bA[q][i] for i in range(len(sA))] for q in RULE_Q}
        gain = {q: rd(mean(bA[q]) - mean(nA[q])) for q in RULE_Q}
        out["_1_banda_A"] = dict(trece=bool(all(all(x) for x in per_seed.values()) and all(gain[q] > rng(bA)[q] for q in RULE_Q)),
                                 nou_pe_seminte=nA, referinta_pe_seminte=bA, mai_mic_cu_fiecare_samanta=per_seed,
                                 castig_mediu=gain, prag=rng(bA), seminte=sA)
    else:
        out["_1_banda_A"] = dict(trece=None, motiv="banda A lipsește, semințele diferă sau e o singură sămânță")
    seed_of = lambda z: int(z["samanta"]) if "samanta" in getattr(z, "files", z) else 0
    if base_pts_A is None or new_pts_A is None or original_A is None:
        out["_2_punct_cu_punct"] = dict(trece=None, motiv="lipsesc erorile punct cu punct ale benzii A")
    elif not np.array_equal(base_pts_A["idx"], new_pts_A["idx"]):
        out["_2_punct_cu_punct"] = dict(trece=None, motiv="punctele benzii A diferă")
    elif seed_of(base_pts_A) != seed_of(new_pts_A):
        out["_2_punct_cu_punct"] = dict(trece=None, motiv=f"semințe diferite ({seed_of(base_pts_A)} și {seed_of(new_pts_A)})")
    else:
        o = np.asarray(original_A, bool)
        dlt = base_pts_A["err_morph_racordare"][o] - new_pts_A["err_morph_racordare"][o]
        better, worse = int((dlt > 0.5).sum()), int((dlt < -0.5).sum())
        out["_2_punct_cu_punct"] = dict(trece=better > worse, imbunatatite_peste_0_5mm=better, inrautatite_peste_0_5mm=worse,
                                        diferenta_mediana_mm=round(float(np.median(dlt)), 3), samanta=seed_of(new_pts_A))
    b2, _ = vals(base, "A2", "punctele benzii A"); n2, _ = vals(new, "A2", "punctele benzii A")
    if b2 and n2:
        out["_3_A2_pe_punctele_benzii_A"] = dict(trece=bool(all(mean(n2[q]) < mean(b2[q]) for q in RULE_Q)),
                                                 nou_media={q: mean(n2[q]) for q in RULE_Q}, referinta_media={q: mean(b2[q]) for q in RULE_Q})
    else:
        out["_3_A2_pe_punctele_benzii_A"] = dict(trece=None, motiv="banda A2 lipsește")
    bB, sB = vals(base, "B", "banda"); nB, _ = vals(new, "B", "banda")
    if bB and nB and len(sB) >= 2:
        rise = {q: rd(mean(nB[q]) - mean(bB[q])) for q in RULE_Q}
        out["_4_banda_B"] = dict(trece=bool(all(rise[q] <= rng(bB)[q] for q in RULE_Q)), nou_media={q: mean(nB[q]) for q in RULE_Q},
                                 referinta_media={q: mean(bB[q]) for q in RULE_Q}, crestere=rise, prag=rng(bB))
    else:
        out["_4_banda_B"] = dict(trece=None, motiv="banda B lipsește sau e o singură sămânță")
    if nA and len(sA2) >= 2:
        thr = stability or (rng(bA) if bA else None)
        out["_5_stabilitate_banda_A"] = dict(trece=bool(thr and all(rng(nA)[q] <= thr[q] for q in RULE_Q)) if thr else None,
                                             variatia_dintre_seminte=rng(nA), prag=thr)
    else:
        out["_5_stabilitate_banda_A"] = dict(trece=None, motiv="banda A lipsește sau e o singură sămânță")
    v = [c["trece"] for c in out.values()]
    out["trece"] = None if any(x is None for x in v) else bool(all(v))
    return out


# ---------------------------------------------------------------------------- command
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m craniorecon.benchmark",
                                 description="testul de ascundere la joncțiunea maxilar–zigomatic (results/23), pe un set înghețat")
    ap.add_argument("--set", required=True, help="folderul setului (craniu.ply, masti.npz, puncte_*.npz)")
    ap.add_argument("--out", required=True, help="folder nou pentru rezultate")
    ap.add_argument("--ref", default=None, help="referința modelului (implicit cea activă)")
    ap.add_argument("--model", default=None, help="alt model.npz (în loc de cel al referinței)")
    ap.add_argument("--tabel", default=None, help="alt erori_distanta.json pentru acoperirea incertitudinii")
    ap.add_argument("--benzi", nargs="+", default=list(BANDS), choices=BANDS)
    ap.add_argument("--seminte", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--trageri", type=int, default=N_DRAWS, help="potriviri mediate pe sămânță (GUI: 5)")
    ap.add_argument("--pas-trageri", type=int, default=None, help="distanța dintre tragerile unei semințe (implicit 3, ca în rularea completă)")
    ap.add_argument("--puncte", type=int, default=N_POINTS)
    ap.add_argument("--rapid", action="store_true", help="doar banda A, sămânța 0 (~2,5 min)")
    ap.add_argument("--procese", type=int, default=1, help="benzile în procese separate")
    ap.add_argument("--fara-nucleu", action="store_true", help="fără modurile de nucleu K30 (pentru comparația cu / fără pe o referință)")
    ap.add_argument("--compara", default=None, help="folderul unei rulări anterioare (benchmark.json, puncte_A.npz)")
    a = ap.parse_args(argv)
    if a.rapid:
        a.benzi, a.seminte = ["A"], [0]
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        ap.error(f"folderul {out} există și nu e gol")
    out.mkdir(parents=True, exist_ok=True)
    ref = a.ref or active_ref()
    model_path = Path(a.model) if a.model else ref_dir(ref) / "model.npz"
    kf = None if a.model or a.fara_nucleu else kernel_file(ref_dir(ref))
    kernel_dir = str(ref_dir(ref)) if kf is not None else None
    tab_path = Path(a.tabel) if a.tabel else ref_dir(ref) / "erori_distanta.json"
    tab_path = tab_path if tab_path.exists() else None
    step = a.pas_trageri or len(SEEDS)
    log = make_log(out / "log.txt")
    data = load_set(a.set)
    log(f"set {a.set} | model {model_path} | moduri de nucleu {kf or 'nu'} | tabel {tab_path} | benzi {a.benzi} | semințe {a.seminte} | "
        f"{a.trageri} trageri la pas {step} | {a.puncte} puncte")
    res = dict(parametri=dict(set=str(Path(a.set).resolve()), model=str(model_path), tabel_incertitudine=str(tab_path) if tab_path else None,
                              referinta=ref, moduri_nucleu=(json.load(open(kf, encoding="utf-8")) if kf else None),
                              moduri_nucleu_sursa=kernel_status(ref) if kf else None,
                              benzi=a.benzi, seminte=a.seminte, trageri=a.trageri, pas_trageri=step, puncte=a.puncte,
                              sigma_mm=SIGMA, schema_trageri="sămânța s: trageri s, s+pas, s+2·pas, …",
                              evaluat="suprafețele racordate pe craniul tăiat (ca results/23), nu fuziunea voxel a complete_ssm"),
               teste={})
    t0 = time.time()
    if a.procese > 1 and len(a.benzi) > 1:
        from concurrent.futures import ProcessPoolExecutor
        jobs = [(str(a.set), b, str(model_path), kernel_dir, str(tab_path) if tab_path else None, a.seminte, a.trageri, step, a.puncte, str(out))
                for b in a.benzi]
        with ProcessPoolExecutor(max_workers=min(a.procese, len(jobs))) as ex:
            for band, r in ex.map(_band_worker, jobs):
                res["teste"][band] = r
    else:
        ssm = load_model_file(model_path, kernel_dir)
        tab = json.load(open(tab_path, encoding="utf-8")) if tab_path else None
        for b in a.benzi:
            res["teste"][b] = run_band(data, b, ssm, a.seminte, a.trageri, step, a.puncte, tab, None, out, log)
    res["durata_s"] = round(time.time() - t0)
    json.dump(res, open(out / "benchmark.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for b, r in res["teste"].items():
        for s, o in r.items():
            x = o["statistici"]["banda"][RULE_METHOD][RULE_SUBSET]
            log(f"{b} {s}: mediana {x.get('mediana_mm')} mm, peste 3 mm {x.get('peste_3mm_procent')} %"
                + (f" | sub incertitudine {o['acoperire_incertitudine_gui'][RULE_METHOD]}" if "acoperire_incertitudine_gui" in o else ""))
    if a.compara:
        cdir = Path(a.compara)
        base = json.load(open(cdir / "benchmark.json", encoding="utf-8"))
        bp = np.load(cdir / "puncte_A.npz") if (cdir / "puncte_A.npz").exists() else None
        npA = np.load(out / "puncte_A.npz") if (out / "puncte_A.npz").exists() else None
        cmp = compare(base, res, bp, npA, data["points"]["A"]["original"], data["meta"].get("prag_stabilitate"))
        json.dump(cmp, open(out / "comparatie.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        for k, c in cmp.items():
            if k != "trece":
                log(k, "trece" if c["trece"] else ("NU trece" if c["trece"] is False else "neevaluat"))
        log("regula:", {True: "TRECE", False: "NU TRECE", None: "neevaluată complet"}[cmp["trece"]])
    log("gata")
    return res


if __name__ == "__main__":
    main()
