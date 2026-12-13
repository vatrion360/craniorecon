"""The point draw on the observed bone (ssm.observed_points): repeatable with a seed, unchanged without one; and
the fit averaged over several draws (ssm.fit_draws): one draw is exactly the single fit, several are their mean."""
import numpy as np
import open3d as o3d
import pytest

from craniorecon.ssm import SSM, fit_draws, fit_partial, observed_points


def sphere():
    m = o3d.geometry.TriangleMesh.create_sphere(radius=40.0, resolution=30)
    m.compute_triangle_normals()
    return m


def test_same_seed_same_points():
    P1, N1 = observed_points(sphere(), 2000, seed=3)
    P2, N2 = observed_points(sphere(), 2000, seed=3)
    assert np.array_equal(P1, P2) and np.array_equal(N1, N2)


def test_different_seeds_differ():
    P3, _ = observed_points(sphere(), 2000, seed=3)
    P4, _ = observed_points(sphere(), 2000, seed=4)
    assert not np.allclose(P3, P4)


def test_seeded_draw_ignores_earlier_state():
    m = sphere()
    P1, _ = observed_points(m, 2000, seed=5)
    m.sample_points_uniformly(777)                       # consume the global generator in between
    P2, _ = observed_points(m, 2000, seed=5)
    assert np.array_equal(P1, P2)


def test_no_seed_keeps_the_callers_seed():
    """Scripts (results/23, results/24) seed Open3D themselves and then call observed_points without a seed."""
    m = sphere()
    o3d.utility.random.seed(7)
    P_old = np.asarray(m.sample_points_uniformly(2000, use_triangle_normal=True).points)
    o3d.utility.random.seed(7)
    P_none, _ = observed_points(m, 2000)
    P_seed, _ = observed_points(m, 2000, seed=7)
    assert np.array_equal(P_old, P_none) and np.array_equal(P_old, P_seed)


def tiny_model():
    """a sphere with three modes that stretch it along x, y, z (b = 1 -> 5 %, 2 mm)"""
    m = o3d.geometry.TriangleMesh.create_sphere(radius=40.0, resolution=16)
    V, F = np.asarray(m.vertices).copy(), np.asarray(m.triangles).copy()
    U = np.stack([(V * e).ravel() * 0.05 for e in np.eye(3)], 1)
    return SSM(V, U, F, ["a", "b", "c"], np.array([0.4, 0.7, 1.0]))


def observed_part():
    """an ellipsoid with its lower part missing"""
    m = o3d.geometry.TriangleMesh.create_sphere(radius=40.0, resolution=30)
    m.vertices = o3d.utility.Vector3dVector(np.asarray(m.vertices) * [1.05, 1.0, 0.97])
    m.remove_vertices_by_mask(np.asarray(m.vertices)[:, 2] < -10)
    m.compute_triangle_normals()
    return m


def test_one_draw_is_the_single_fit():
    ssm, obs = tiny_model(), observed_part()
    X1, s1, i1 = fit_draws(ssm, obs, 3000, seed=2, n_draws=1)
    P, N = observed_points(obs, 3000, seed=2)
    X2, s2, i2 = fit_partial(ssm, P, N)
    assert np.array_equal(X1, X2) and np.array_equal(s1, s2) and i1 == i2


def test_several_draws_are_the_mean_of_single_fits():
    ssm, obs = tiny_model(), observed_part()
    X, std, info = fit_draws(ssm, obs, 3000, seed=2, n_draws=3)
    singles = [fit_partial(ssm, *observed_points(obs, 3000, seed=s)) for s in (2, 3, 4)]
    assert not np.allclose(singles[0][0], singles[1][0])            # the draws do differ
    assert np.array_equal(X, np.mean([f[0] for f in singles], axis=0))
    assert np.array_equal(std, np.mean([f[1] for f in singles], axis=0))
    assert [t["samanta"] for t in info["trageri"]] == [2, 3, 4]
    assert info["resid_median"] == float(np.median([f[2]["resid_median"] for f in singles]))
    assert {"scale", "n_obs", "resid_median", "b_norm", "k"} <= set(info)


def test_n_draws_must_be_positive():
    with pytest.raises(ValueError):
        fit_draws(tiny_model(), observed_part(), 1000, n_draws=0)
