from craniorecon.session import relocate


# ---------------------------------------------------------------- relocate (moved project folder)
def test_relocate_reroots_missing_path(tmp_path):
    f = tmp_path / "results" / "00_aliniat" / "craniu_aliniat.ply"
    f.parent.mkdir(parents=True); f.write_text("x")
    old = "D:/CRANIAL-ANALYSIS/results/00_aliniat/craniu_aliniat.ply"
    assert relocate(old, root=tmp_path) == str(f)


def test_relocate_keeps_existing_none_and_unknown(tmp_path):
    f = tmp_path / "a.ply"; f.write_text("x")
    assert relocate(str(f), root=tmp_path) == str(f)
    assert relocate(None, root=tmp_path) is None
    gone = "Z:/nowhere/results/missing.ply"
    assert relocate(gone, root=tmp_path) == gone


def test_load_saved_restores_the_initial_plane(tmp_path):
    """plane0 is the prior of every refit: it must come back from plan_*.json, not be recomputed (for non-'aliniat'
    sessions it is estimated from a random sample, so a reload would otherwise change every prior-regularised fit)."""
    import json
    from types import SimpleNamespace
    import numpy as np
    from craniorecon.frame import Plane
    from craniorecon.landmarks import MarkerSet
    from craniorecon.session import Session
    n0 = (np.array([1.0, 0.08, -0.02]) / np.linalg.norm([1.0, 0.08, -0.02])).tolist()
    json.dump({"plane_RAS": {"normal": [1, 0, 0], "d": 0.5}, "plane_initial_RAS": {"normal": n0, "d": -3.0},
               "report": {"rms_mm": 0.2}, "exclude": [], "mirror_stats": {}},
              open(tmp_path / "plan_mandibula.json", "w", encoding="utf-8"))
    S = Session.__new__(Session)
    S.T_in, S.T_mand, S.segments = np.eye(4), np.eye(4), {}
    S.parts = {"mandibula": SimpleNamespace(markers=MarkerSet.empty("mandibula"), plane=Plane([1, 0, 0], 0.0),
                                            plane0=Plane([1, 0, 0], 9.0), plane_report={}, exclude=[],
                                            mirror_stats={}, result=None, disp=None)}
    S.load_saved(tmp_path)
    p = S.parts["mandibula"]
    assert np.allclose(p.plane0.n, n0) and p.plane0.d == -3.0 and p.plane.d == 0.5
