import numpy as np
import pytest

from craniorecon import uncertainty as u


def case(name, resid, rng, n=4000):
    """Synthetic validation case: error grows with distance on the face (region 1), flat elsewhere, times resid²."""
    dist = rng.uniform(0.7, 28, n).astype(np.float32)
    reg = rng.integers(1, 5, n).astype(np.int8)
    base = np.where(reg == 1, 1.0 + 0.3 * dist, 1.5)
    err = (np.abs(rng.normal(0, 1, n)) * base * (resid / 0.4) ** 2).astype(np.float32)
    return dict(case=name, resid=float(resid), dist=dist, err=err, reg=reg)


@pytest.fixture(scope="module")
def cases():
    rng = np.random.default_rng(0)
    return [case(f"C{i}", r, rng) for i, r in enumerate(np.linspace(0.33, 0.48, 8))]


def test_fit_rises_with_distance_on_face(cases):
    t = u.fit(cases)
    face = [v for v in t["regions"]["față / orbite"] if v is not None]
    side = [v for v in t["regions"]["lateral stânga"] if v is not None]
    assert face[-1] > 2 * face[0]
    assert max(side) < 1.5 * min(side)


def test_predict_interpolates_scales_and_flags(cases):
    t = u.fit(cases, gamma=2.0)
    p, far = u.predict(t, np.array([1, 1, 1]), np.array([2.0, 12.0, 80.0]), resid=t["resid_ref_mm"])
    assert p[0] < p[1] and far.tolist() == [False, False, True]
    hi, _ = u.predict(t, np.array([1]), np.array([12.0]), resid=t["resid_ref_mm"] * 1.5)
    assert hi[0] == pytest.approx(p[1] * 1.5 ** 2, rel=1e-6)
    cap, _ = u.predict(t, np.array([1]), np.array([12.0]), resid=t["resid_ref_mm"] * 10)
    assert cap[0] == pytest.approx(p[1] * u.S_MAX, rel=1e-6)


def test_loo_coverage_and_gamma(cases):
    r = u.coverage_loo(cases, gamma=2.0)
    assert 90 <= r["distanta_medie"] <= 99
    g, rep = u.choose_gamma(cases, log=lambda *a: None)
    assert g in u.GAMMAS and rep[g]["distanta_minima"] >= rep[0.0]["distanta_minima"] - 1


def test_weighted_quantile():
    x = np.arange(100.0)
    assert u.weighted_quantile(x, np.ones(100), 50) == pytest.approx(49.5, abs=1)
