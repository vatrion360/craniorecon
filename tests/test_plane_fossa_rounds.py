import json
from pathlib import Path

import numpy as np
import pytest

from craniorecon.frame import Plane
from craniorecon.landmarks import Lever, Marker, MarkerSet, fit_plane, plane_uncertainty

ROOT = Path(__file__).resolve().parents[1]


def mandible_set(points: dict) -> MarkerSet:
    ms = MarkerSet.empty("mandibula")
    for k, p in points.items():
        ms.get(k).pos = list(map(float, p)); ms.get(k).source = "manual"
    return ms


# symphysis-like set on the plane x = 0: ~14 mm front-to-back, ~30 mm high (as on the specimen)
SYMPH = {"id": (0, 100, -40), "pg": (0, 107, -63), "gn": (0, 106, -68), "me": (0, 102, -72), "gt": (0, 93, -60)}
CONDYLE = np.array([50.0, 10.0, -20.0])          # right condylar head centre, ~95 mm behind, 50 mm lateral


# ---------------------------------------------------------------- defaults reproduce the saved planes
@pytest.mark.parametrize("folder", ["results/04_oglindire_markeri", "New folder"])
def test_refit_matches_saved_plane(folder):
    f = ROOT / folder
    if not (f / "plan_mandibula.json").exists():
        pytest.skip("project results not present")
    for part in ("craniu", "mandibula"):
        d = json.load(open(f / f"plan_{part}.json", encoding="utf-8"))
        ms = MarkerSet.load(f / f"markeri_{part}.json")
        prior = Plane(d["plane_initial_RAS"]["normal"], d["plane_initial_RAS"]["d"])
        pl, _ = fit_plane(ms, prior=prior)
        assert np.allclose(pl.n, d["plane_RAS"]["normal"], atol=1e-6)
        assert pl.d == pytest.approx(d["plane_RAS"]["d"], abs=1e-5)


def test_single_sample_equals_plain_placement():
    a = mandible_set(SYMPH); b = mandible_set(SYMPH)
    for m in b.placed():
        m.samples = [list(m.pos)]
    prior = Plane([1, 0.05, 0], 0.5)
    pa, _ = fit_plane(a, prior=prior); pb, _ = fit_plane(b, prior=prior)
    assert np.allclose(pa.n, pb.n) and pa.d == pytest.approx(pb.d)


def test_marker_placed_more_times_pulls_harder():
    pts = dict(SYMPH); pts["gt"] = (1.0, 93, -60)          # one marker 1 mm off the plane
    a = mandible_set(pts); b = mandible_set(pts)
    b.get("gt").samples = [list(pts["gt"])] * 4
    ra = fit_plane(a)[1]["residuals_mm"]["gt"]; rb = fit_plane(b)[1]["residuals_mm"]["gt"]
    assert abs(rb) < abs(ra)


# ---------------------------------------------------------------- levers (condyle - fossa)
def test_lever_recovers_plane_and_switches_prior_off():
    ms = mandible_set(SYMPH)
    wrong_prior = Plane(list(np.array([1, np.tan(np.radians(5)), 0]) / np.hypot(1, np.tan(np.radians(5)))), 0.0)
    pl0, rep0 = fit_plane(ms, prior=wrong_prior)
    pl, rep = fit_plane(ms, prior=wrong_prior, levers=[Lever(CONDYLE, +1, 50.0, 1.0)])
    yaw = lambda p: np.degrees(np.arctan2(p.n[1], p.n[0]))
    assert abs(yaw(pl)) < 0.2                        # the lever undoes the wrong prior's yaw
    assert abs(yaw(pl0)) > abs(yaw(pl))
    assert rep["prior_used"] is False
    assert rep["levers"][0]["residual_mm"] == pytest.approx(0.0, abs=0.05)
    assert rep["levers"][0]["conflict"] is False


def test_wrong_fossa_width_shows_in_the_markers_not_in_the_lever():
    """Symphysis markers barely constrain yaw, so a 10 mm wider fossa is absorbed by rotating the plane: the
    lever residual stays ~0. On these EXACT synthetic markers the RMS rises a little; with real placement noise
    (~0.2 mm RMS) the rise is far too small to detect (New folder: h 41.4 -> 45.4 mm changed the RMS by 0.08 mm),
    so it is reported but is not a check of the fossa."""
    ms = mandible_set(SYMPH)
    pl50, r50 = fit_plane(ms, levers=[Lever(CONDYLE, +1, 50.0, 1.0)])
    pl60, r60 = fit_plane(ms, levers=[Lever(CONDYLE, +1, 60.0, 1.0)])
    assert abs(r60["levers"][0]["residual_mm"]) < 1.0 and r60["levers"][0]["conflict"] is False
    assert r60["rms_mm"] > r50["rms_mm"] + 0.3
    assert np.degrees(np.arccos(abs(pl50.n @ pl60.n))) > 3.0


def test_lever_conflict_flag_when_markers_hold_the_plane():
    ms = mandible_set(SYMPH)
    ms.get("go_st").pos = [-48.0, 30.0, -70.0]; ms.get("go_dr").pos = [48.0, 30.0, -70.0]   # a bilateral pair
    _, rep = fit_plane(ms, levers=[Lever(CONDYLE, +1, 60.0, 1.0)])
    assert rep["levers"][0]["conflict"] is True and abs(rep["levers"][0]["residual_sigma"]) > 2


def test_left_side_lever():
    ms = mandible_set(SYMPH)
    left = CONDYLE * np.array([-1, 1, 1])
    pl, rep = fit_plane(ms, levers=[Lever(left, -1, 50.0, 1.0)])
    assert abs(np.degrees(np.arctan2(pl.n[1], pl.n[0]))) < 0.2 and rep["levers"][0]["residual_mm"] == pytest.approx(0, abs=0.05)


# ---------------------------------------------------------------- blind rounds
def test_blind_round_keeps_old_positions_hidden_until_closed():
    ms = mandible_set({"pg": (0, 107, -63)})
    ms.start_round()
    assert ms.in_round and ms.get("pg").samples == [[0.0, 107.0, -63.0]]
    ms.place("pg", (1, 107, -63))
    assert ms.get("pg").pos == [0.0, 107.0, -63.0]          # unchanged while the round is open
    assert ms.close_round() == 1
    assert ms.get("pg").pos == pytest.approx([0.5, 107.0, -63.0]) and ms.get("pg").n == 2
    assert not ms.in_round and ms.round_number == 3


def test_cancel_round_and_place_outside_round_resets_samples():
    ms = mandible_set({"pg": (0, 107, -63)})
    ms.start_round(); ms.place("pg", (5, 107, -63)); ms.cancel_round()
    assert ms.get("pg").pos == [0.0, 107.0, -63.0] and ms.get("pg").n == 1
    ms.get("pg").samples = [[0, 107, -63], [1, 107, -63]]
    ms.place("pg", (2, 107, -63))                            # a plain placement replaces the averaged one
    assert ms.get("pg").samples == [] and ms.get("pg").pos == [2.0, 107.0, -63.0]


def test_automatic_positions_never_become_samples():
    ms = mandible_set({"pg": (0, 107, -63)})
    ms.get("me").pos = [0.0, 102.0, -72.0]; ms.get("me").source = "auto"      # on the current plane by construction
    ms.start_round()
    assert ms.get("me").samples == [] and ms.round_number == 2
    ms.place("me", (1.0, 102, -72)); ms.place("pg", (1.0, 107, -63))
    assert ms.get("me").source == "auto"                                       # nothing changes until closed
    ms.close_round()
    assert ms.get("me").samples == [[1.0, 102.0, -72.0]] and ms.get("me").pos == [1.0, 102.0, -72.0]
    assert ms.get("me").source == "manual" and ms.get("pg").n == 2
    assert ms.spread()["per_marker"].keys() == {"pg"}


def test_cancelled_round_leaves_source_and_active_unchanged():
    ms = mandible_set({"pg": (0, 107, -63)})
    ms.get("me").pos = [0.0, 102.0, -72.0]; ms.get("me").source = "auto"; ms.get("me").active = False
    ms.start_round(); ms.place("me", (3.0, 102, -72)); ms.cancel_round()
    m = ms.get("me")
    assert m.source == "auto" and m.active is False and m.pos == [0.0, 102.0, -72.0] and m.samples == []


def test_spread_is_per_axis_sd_with_floor():
    ms = mandible_set({"pg": (0, 0, 0)})
    ms.get("pg").samples = [[-1, 0, 0], [1, 0, 0]]          # 3-D SS = 2, dof = 3 -> 0.816 mm per axis
    sp = ms.spread()
    assert sp["pooled_sd_mm"] == pytest.approx(np.sqrt(2 / 3)) and sp["per_marker"]["pg"][0] == 2
    ms.get("pg").samples = [[0, 0, 0], [0.1, 0, 0]]
    assert ms.spread()["sigma_mm"] == pytest.approx(0.3)     # floor
    assert MarkerSet.empty("mandibula").spread()["pooled_sd_mm"] is None


def test_old_json_loads_and_gets_new_markers(tmp_path):
    f = tmp_path / "m.json"
    json.dump({"structure": "mandibula", "markers": [
        {"code": "pg", "name": "Pogonion", "kind": "median", "side": "", "pos": [0, 1, 2], "source": "manual",
         "active": True}]}, open(f, "w"))
    ms = MarkerSet.load(f)
    assert ms.get("pg").samples == [] and ms.get("pg").n == 1
    assert ms.get("cc_dr") is not None and ms.get("cc_dr").kind == "referinta"
    assert ms.pending is None


def test_reference_markers_never_enter_the_plane():
    ms = mandible_set(SYMPH)
    p0, _ = fit_plane(ms)
    ms.get("cc_dr").pos = [50.0, 10.0, -20.0]; ms.get("cc_st").pos = [-30.0, 10.0, -20.0]   # asymmetric on purpose
    p1, rep = fit_plane(ms)
    assert np.allclose(p0.n, p1.n) and rep["n_pairs"] == 0


# ---------------------------------------------------------------- uncertainty readout
def test_uncertainty_shrinks_with_repeated_placements():
    ms = mandible_set(SYMPH)
    base, _ = fit_plane(ms)
    u1 = plane_uncertainty(ms, base, CONDYLE, 0.5, n=150)
    for m in ms.placed():
        m.samples = [list(m.pos)] * 4
    u4 = plane_uncertainty(ms, base, CONDYLE, 0.5, n=150)
    assert u4["far_p50_mm"] < 0.7 * u1["far_p50_mm"]
    assert u1["yaw_sd_deg"] > 0 and u1["far_p95_mm"] >= u1["far_p50_mm"]


# ---------------------------------------------------------------- Session: fossae -> mandible plane
def fake_session(cranium_fossae: dict, symph=SYMPH, cc=CONDYLE):
    """A Session without meshes: cranial plane x = 0, the mandible's condylar centre given as a 'cc_dr' marker."""
    from types import SimpleNamespace
    from craniorecon.session import Session
    S = Session.__new__(Session)
    S._cc_auto = None
    cr = MarkerSet.empty("craniu")
    for k, p in cranium_fossae.items():
        cr.get(k).pos = list(map(float, p)); cr.get(k).source = "manual"
    md = mandible_set(symph)
    if cc is not None:
        md.get("cc_dr").pos = list(map(float, cc)); md.get("cc_dr").source = "manual"
    x0 = Plane([1, 0, 0], 0.0)
    S.parts = {"craniu": SimpleNamespace(markers=cr, plane=x0, plane0=x0),
               "mandibula": SimpleNamespace(markers=md, plane=Plane([1, 0, 0], 0.0),
                                            plane0=Plane(list(np.array([1, np.tan(np.radians(5)), 0])
                                                              / np.hypot(1, np.tan(np.radians(5)))), 0.0))}
    return S


def test_fossa_info_mean_and_asymmetry():
    S = fake_session({"fg_st": (-44, 0, 0), "fg_dr": (47, 5, 3)})
    fi = S.fossa_info()
    assert fi["h_mm"] == pytest.approx(45.5) and fi["asym_mm"] == pytest.approx(3.0) and fi["n"] == 2
    one = fake_session({"fg_dr": (47, 0, 0)}).fossa_info()
    assert one["h_mm"] == pytest.approx(47) and one["asym_mm"] is None
    assert fake_session({}).fossa_info() is None


def test_session_fit_with_fossae_reports_and_removes_prior_bias():
    S = fake_session({"fg_st": (-50, 0, 0), "fg_dr": (50, 0, 0)})       # true plane x = 0, condyle at x = 50
    rep0 = S.fit("mandibula", unc_n=40)                                  # markers + the 5° wrong prior
    pl0 = S.parts["mandibula"].plane
    rep = S.fit("mandibula", use_fossae=True, sigma_h=1.8, unc_n=40)
    pl = S.parts["mandibula"].plane
    assert abs(pl.n @ [1, 0, 0]) > abs(pl0.n @ [1, 0, 0])               # the lever pulls toward the truth
    assert np.degrees(np.arccos(abs(pl.n[0]))) < 1.0
    assert rep["prior_used"] is False and rep["fose"]["latime_condili_mm"] == pytest.approx(100)
    assert rep["latime_condili_mm"] == pytest.approx(100, abs=1.0)
    # the angle is measured against the same fit without fossae (here: with the prior)
    assert rep["fata_de_markeri"]["unghi_deg"] == pytest.approx(np.degrees(np.arccos(abs(pl.n @ pl0.n))), abs=1e-6)
    assert rep["fata_de_markeri"]["rms_crestere_mm"] == pytest.approx(0, abs=0.05)   # the right h costs nothing
    # prior sensitivity = how far the mirrored condyle moves between the prior fit and the markers-only fit
    # (exact markers on x = 0, so markers-only is the true plane)
    from craniorecon.landmarks import mirrored_point_spread
    assert rep0["sensibilitate_prior_mm"] == pytest.approx(
        mirrored_point_spread([Plane([1, 0, 0], 0.0)], pl0, CONDYLE)[0], abs=1e-3)
    assert rep0["sensibilitate_prior_mm"] > 2
    u = rep["incertitudine"]
    assert u["sigma_sursa"].startswith("presupus") and u["far_p95_mm"] > 0 and u["punct"].startswith("condil")


def test_session_fit_with_fossae_needs_fossa_markers_and_no_open_round():
    S = fake_session({})
    with pytest.raises(ValueError, match="fosei"):
        S.fit("mandibula", use_fossae=True, unc_n=10)
    S = fake_session({"fg_dr": (50, 0, 0)})
    S.parts["mandibula"].markers.start_round()
    with pytest.raises(ValueError, match="Rundă"):
        S.fit("mandibula", unc_n=10)
    S.parts["mandibula"].markers.cancel_round()
    assert S.fit("mandibula", use_fossae=True, unc_n=10)["fose"]["condil_sursa"] == "manual"


def test_session_uncertainty_uses_repeated_placements():
    S = fake_session({})
    ms = S.parts["mandibula"].markers
    for m in ms.placed():
        if m.kind == "median":
            m.samples = [list(m.pos), list(np.add(m.pos, [0.4, 0, 0])), list(np.add(m.pos, [-0.4, 0, 0]))]
    u = S.fit("mandibula", unc_n=20)["incertitudine"]
    assert u["sigma_sursa"] == "plasări repetate" and u["pooled_sd_mm"] == pytest.approx(np.sqrt(0.32 / 6))
    assert u["sigma_mm"] == pytest.approx(0.3)                             # pooled 0.23 mm -> floor 0.3
