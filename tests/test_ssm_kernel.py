"""The kernel deformation modes appended to the model (ssm.kernel_modes, ssm.with_kernel; results/30, 31): their
structure, that they are rebuilt identically, that a reference without moduri_nucleu.json is unchanged, and that the
installed A0225 parameters still give the block that was validated (md5 recorded at installation)."""
import hashlib
import json

import numpy as np
import open3d as o3d
import pytest

from craniorecon.paths import SSM_ROOT
from craniorecon.ssm import KERNEL_FILE, SSM, kernel_modes, with_kernel


def _real_npz(f) -> bool:
    """False for a missing file or a Git LFS pointer (the CI checkout does not fetch LFS); an .npz is a zip."""
    return f.exists() and open(f, "rb").read(2) == b"PK"


def small_model(k=4, seed=0):
    m = o3d.geometry.TriangleMesh.create_sphere(radius=60.0, resolution=20)
    V = np.asarray(m.vertices); n = len(V)
    U = np.random.default_rng(seed).normal(size=(3 * n, k)).astype(np.float32)
    return SSM(V.copy(), U, np.asarray(m.triangles), ["a", "b"], np.linspace(0.5, 0.98, k))


PARAMS = dict(lungime_corelatie_mm=30.0, amplitudine_mm=2.0, puncte_sprijin=200, prag_urma=0.99)


def test_kernel_block_structure_and_variance():
    m = small_model()
    Uk, r = kernel_modes(m.mean, 30.0, 2.0, n_support=200)
    n = len(m.mean)
    assert Uk.shape == (3 * n, 3 * r) and r > 3
    B = Uk.reshape(n, 3, 3 * r)
    for j in range(3):                                   # mode 3i + j moves only axis j
        other = [a for a in range(3) if a != j]
        assert np.all(B[:, other, j::3] == 0)
    var = (B[:, 0, 0::3] ** 2).sum(1)                    # marginal variance per vertex and axis ~ a^2
    assert 0.9 * 4.0 < np.median(var) <= 4.0 * 1.01


def test_kernel_block_is_deterministic():
    m = small_model()
    a, ra = kernel_modes(m.mean, 30.0, 2.0, n_support=200)
    b, rb = kernel_modes(m.mean, 30.0, 2.0, n_support=200)
    assert ra == rb and np.array_equal(a, b)


def test_without_parameter_file_the_model_is_unchanged(tmp_path):
    m = small_model()
    assert with_kernel(m, tmp_path) is m


def test_with_parameter_file_modes_are_appended(tmp_path):
    m = small_model()
    json.dump(PARAMS, open(tmp_path / KERNEL_FILE, "w", encoding="utf-8"))
    a = with_kernel(m, tmp_path)
    Uk, r = kernel_modes(m.mean, 30.0, 2.0, n_support=200)
    assert a.U.dtype == m.U.dtype and a.U.shape == (m.U.shape[0], m.U.shape[1] + 3 * r)
    assert np.array_equal(a.U[:, :m.U.shape[1]], m.U)                 # the PCA modes untouched
    assert np.array_equal(a.U[:, m.U.shape[1]:], Uk.astype(np.float32))
    assert a.mean is m.mean and a.ids == m.ids


def test_benchmark_applies_the_kernel_only_for_the_installed_model(tmp_path):
    from craniorecon.benchmark import load_model_file
    m = small_model()
    np.savez(tmp_path / "model.npz", mean=m.mean, U=m.U, F=m.F, ids=np.array(m.ids), var_ratio=m.var_ratio)
    json.dump(PARAMS, open(tmp_path / KERNEL_FILE, "w", encoding="utf-8"))
    plain = load_model_file(tmp_path / "model.npz")                    # a --model candidate: as stored
    inst = load_model_file(tmp_path / "model.npz", kernel_dir=tmp_path)
    assert plain.U.shape == m.U.shape and inst.U.shape[1] > m.U.shape[1]


@pytest.mark.skipif(not (SSM_ROOT / "ref_A0225" / KERNEL_FILE).exists() or not _real_npz(SSM_ROOT / "ref_A0225" / "model.npz"),
                    reason="A0225 kernel modes or model not installed (a checkout without Git LFS has pointer files)")
def test_installed_a0225_block_matches_the_validated_one():
    d = SSM_ROOT / "ref_A0225"
    p = json.load(open(d / KERNEL_FILE, encoding="utf-8"))
    mean = np.load(d / "model.npz", allow_pickle=True)["mean"]
    Uk, r = kernel_modes(mean, p["lungime_corelatie_mm"], p["amplitudine_mm"], p["puncte_sprijin"], p["prag_urma"])
    assert r == p["functii_proprii"] and Uk.shape[1] == p["moduri_nucleu"]
    assert hashlib.md5(Uk.astype(np.float32).tobytes()).hexdigest() == p["md5_bloc_nucleu_float32"]


def test_only_the_completion_uses_the_kernel_modes():
    """The kernel modes were validated for completion only; the other users of the model keep the PCA model."""
    import inspect
    from craniorecon import paleo, session, validate
    for fn in (paleo.fitted_model, paleo.bone_labels, session.auto_align, validate.specimen_observed_vertices):
        src = inspect.getsource(fn)
        assert "load_model(kernel=False)" in src and "load_model()" not in src, fn.__name__


@pytest.mark.skipif(not (SSM_ROOT / "ref_A0225" / KERNEL_FILE).exists() or not _real_npz(SSM_ROOT / "ref_A0225" / "model.npz"),
                    reason="A0225 kernel modes or model not installed (a checkout without Git LFS has pointer files)")
def test_load_model_kernel_switch():
    from craniorecon.ssm import load_model
    d = SSM_ROOT / "ref_A0225"
    k = np.load(d / "model.npz", allow_pickle=True)["U"].shape[1]
    p = json.load(open(d / KERNEL_FILE, encoding="utf-8"))
    assert load_model(d, kernel=False).U.shape[1] == k
    assert load_model(d).U.shape[1] == k + p["moduri_nucleu"]


# ---- shared K30 parameters for references without their own file (models/ssm/moduri_nucleu.json)
def _models_root(tmp_path, monkeypatch, shared=True):
    from craniorecon import ssm
    monkeypatch.setattr(ssm, "SSM_ROOT", tmp_path)
    if shared:
        json.dump(PARAMS, open(tmp_path / KERNEL_FILE, "w", encoding="utf-8"))
    return ssm


def test_reference_without_own_file_uses_the_shared_parameters(tmp_path, monkeypatch):
    ssm = _models_root(tmp_path, monkeypatch)
    d = tmp_path / "ref_X"; d.mkdir()
    assert ssm.kernel_file(d) == tmp_path / KERNEL_FILE and ssm.kernel_status("X") == "comun"
    m = small_model()
    a = ssm.with_kernel(m, d)
    Uk, r = kernel_modes(m.mean, 30.0, 2.0, n_support=200)
    assert np.array_equal(a.U[:, m.U.shape[1]:], Uk.astype(np.float32))   # the same modes, on this model's mean


def test_own_file_wins_over_the_shared_one(tmp_path, monkeypatch):
    ssm = _models_root(tmp_path, monkeypatch)
    d = tmp_path / "ref_Y"; d.mkdir()
    json.dump(dict(PARAMS, amplitudine_mm=1.0), open(d / KERNEL_FILE, "w", encoding="utf-8"))
    assert ssm.kernel_file(d) == d / KERNEL_FILE and ssm.kernel_status("Y") == "propriu"
    m = small_model()
    Uk, _ = kernel_modes(m.mean, 30.0, 1.0, n_support=200)
    assert np.array_equal(ssm.with_kernel(m, d).U[:, m.U.shape[1]:], Uk.astype(np.float32))


def test_other_folders_ignore_the_shared_parameters(tmp_path, monkeypatch):
    ssm = _models_root(tmp_path, monkeypatch)
    for d in (tmp_path / "candidat", tmp_path / "altundeva" / "ref_Z"):       # not a reference folder of models/ssm
        d.mkdir(parents=True)
        assert ssm.kernel_file(d) is None
        m = small_model()
        assert ssm.with_kernel(m, d) is m


def test_without_shared_file_a_reference_has_no_kernel_modes(tmp_path, monkeypatch):
    ssm = _models_root(tmp_path, monkeypatch, shared=False)
    (tmp_path / "ref_W").mkdir()
    assert ssm.kernel_status("W") is None


@pytest.mark.skipif(not (SSM_ROOT / KERNEL_FILE).exists() or not (SSM_ROOT / "ref_A0225" / KERNEL_FILE).exists(),
                    reason="shared or A0225 kernel parameters not installed")
def test_installed_shared_parameters_are_the_a0225_ones():
    keys = ("lungime_corelatie_mm", "amplitudine_mm", "puncte_sprijin", "prag_urma")
    a = json.load(open(SSM_ROOT / KERNEL_FILE, encoding="utf-8"))
    b = json.load(open(SSM_ROOT / "ref_A0225" / KERNEL_FILE, encoding="utf-8"))
    assert {k: a[k] for k in keys} == {k: b[k] for k in keys}
