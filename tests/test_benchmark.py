"""The hold-out benchmark (craniorecon.benchmark): the averaged fit, the band cut, the statistics and the rule.
The slow test runs the quick benchmark on the real frozen set only when CRANIO_BENCHMARK_SET points to it."""
import json
import os
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

from craniorecon import benchmark as bm
from craniorecon.ssm import fit_draws
from test_ssm_sampling import observed_part, tiny_model


def test_mean_of_draws_equals_fit_draws_for_consecutive_seeds():
    ssm, obs = tiny_model(), observed_part()
    Xm, infos, resid, spread = bm.fit_mean(ssm, obs, [2, 3, 4], n_points=3000)
    X, _, info = fit_draws(ssm, obs, 3000, seed=2, n_draws=3)
    assert np.array_equal(Xm, X)
    assert resid == info["resid_median"]
    assert len(infos) == 3 and spread.shape == (len(X),) and spread.max() > 0


def test_draws_do_not_overlap_between_seeds():
    assert bm.draws_of(1, 5, 3) == [1, 4, 7, 10, 13]
    assert not set(bm.draws_of(0)) & set(bm.draws_of(1)) and not set(bm.draws_of(1)) & set(bm.draws_of(2))


def test_cut_removes_exactly_the_touched_triangles():
    m = o3d.geometry.TriangleMesh.create_sphere(radius=10.0, resolution=12)
    V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    mask = V[:, 2] > 5
    c = bm.cut(V, F, mask)
    assert len(c.triangles) == int((~mask[F].any(1)).sum())
    assert np.asarray(c.vertices)[:, 2].max() <= 5


def test_stats():
    e = np.arange(100) / 10.0
    s = bm.stats(e)
    assert s["n"] == 100 and s["mediana_mm"] == 4.95 and s["peste_3mm_procent"] == 69.0 and s["peste_2mm_procent"] == 79.0
    assert bm.stats(e[:10]) == dict(n=10)


def result(a_med, a_pct, a2_med=(1.0,) * 3, a2_pct=(14.0,) * 3, b_med=(0.6,) * 3, b_pct=(0.7,) * 3):
    """a benchmark.json-like dict: per band and seed, + morph + racordare, original bone"""
    def band(med, pct):
        return {str(s): {"statistici": {sn: {bm.RULE_METHOD: {bm.RULE_SUBSET: dict(mediana_mm=med[s], peste_3mm_procent=pct[s])}}
                                        for sn in ("banda", "punctele benzii A")}} for s in range(3)}
    return {"teste": {"A": band(a_med, a_pct), "A2": band(a2_med, a2_pct), "B": band(b_med, b_pct)}}


BASE = result((0.95, 0.96, 1.02), (14.8, 14.8, 15.3))


def test_rule_passes_a_clear_gain():
    new = result((0.70, 0.71, 0.72), (8.0, 8.2, 8.4), a2_med=(0.8,) * 3, a2_pct=(9.0,) * 3)
    c = bm.compare(BASE, new, stability=dict(mediana_mm=0.16, peste_3mm_procent=2.4))
    assert c["_1_banda_A"]["trece"] and c["_3_A2_pe_punctele_benzii_A"]["trece"] and c["_4_banda_B"]["trece"]
    assert c["_5_stabilitate_banda_A"]["trece"]
    assert c["_2_punct_cu_punct"]["trece"] is None and c["trece"] is None          # no per-point errors given


@pytest.mark.parametrize("change, failing", [
    (dict(a_med=(0.70, 0.71, 1.05)), "_1_banda_A"),                     # one seed not better
    (dict(a_med=(0.93, 0.94, 1.00)), "_1_banda_A"),                     # gain smaller than the seed range
    (dict(a2_med=(1.2,) * 3), "_3_A2_pe_punctele_benzii_A"),
    (dict(b_pct=(1.5,) * 3), "_4_banda_B"),
    (dict(a_pct=(5.0, 8.0, 9.0)), "_5_stabilitate_banda_A"),             # range 4.0 pp > 2.4
])
def test_rule_fails_each_criterion(change, failing):
    kw = dict(a_med=(0.70, 0.71, 0.72), a_pct=(8.0, 8.2, 8.4), a2_med=(0.8,) * 3, a2_pct=(9.0,) * 3)
    kw.update(change)
    c = bm.compare(BASE, result(**kw), stability=dict(mediana_mm=0.16, peste_3mm_procent=2.4))
    assert c[failing]["trece"] is False


def test_rule_per_point():
    idx = np.arange(10)
    base = dict(idx=idx, err_morph_racordare=np.full(10, 2.0))
    new = dict(idx=idx, err_morph_racordare=np.array([1.0] * 6 + [3.0] * 4))
    c = bm.compare(BASE, BASE, base, new, np.ones(10, bool))
    assert c["_2_punct_cu_punct"]["trece"] and c["_2_punct_cu_punct"]["imbunatatite_peste_0_5mm"] == 6


def test_rule_per_point_needs_the_same_seed():
    idx = np.arange(10)
    base = dict(idx=idx, err_morph_racordare=np.full(10, 2.0))                  # no seed key: seed 0 (the saved reference)
    new = dict(idx=idx, samanta=1, err_morph_racordare=np.full(10, 1.0))
    c = bm.compare(BASE, BASE, base, new, np.ones(10, bool))
    assert c["_2_punct_cu_punct"]["trece"] is None and "semințe" in c["_2_punct_cu_punct"]["motiv"]


def test_missing_set_files_are_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="craniu.ply"):
        bm.load_set(tmp_path)


SET = os.environ.get("CRANIO_BENCHMARK_SET")


@pytest.mark.skipif(not SET, reason="CRANIO_BENCHMARK_SET nu e setat (setul real al specimenului, ~2,5 min)")
def test_quick_benchmark_reproduces_the_saved_reference(tmp_path):
    """Band A, seed 0, as the GUI fits (5 draws): rounded statistics equal to the reference saved in the set, and
    per-point errors within 0.05 mm (fits are not always bit-identical across sessions, results/28 section 2)."""
    data = bm.load_set(SET)
    ref = Path(SET) / "referinta_gui_acum"
    own = os.environ.get("CRANIO_BENCHMARK_MODEL")             # a candidate file, used as stored
    model = own or str(bm.ref_dir("A0225") / "model.npz")      # the installed model, with its kernel modes
    ssm = bm.load_model_file(model, None if own else str(bm.ref_dir("A0225")))
    r = bm.run_band(data, "A", ssm, seeds=(0,), log=lambda *a: None, out=tmp_path)
    base = json.load(open(ref / "benchmark.json", encoding="utf-8"))["teste"]["A"]["0"]["statistici"]["banda"]
    assert r["0"]["statistici"]["banda"] == base
    new, old = np.load(tmp_path / "puncte_A.npz"), np.load(ref / "puncte_A.npz")
    assert np.array_equal(new["idx"], old["idx"])
    assert max(float(np.abs(new[f"err_{k}"] - old[f"err_{k}"]).max()) for k in bm.METHODS) < 0.05
