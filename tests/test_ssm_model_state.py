"""ssm.model_state: a reference's model is usable only when enough library skulls pass the correspondence QC
(results/34: A0471 has 464 correspondences but 1 passes, so its model has no PCA modes)."""
import json

import pytest

from craniorecon.paths import SSM_ROOT


def _root(tmp_path, monkeypatch):
    from craniorecon import ssm
    monkeypatch.setattr(ssm, "SSM_ROOT", tmp_path)
    return ssm


def _write(tmp_path, ref, n_rows, n_pass, tail=""):
    d = tmp_path / f"ref_{ref}"; d.mkdir()
    with open(d / "corespondente.jsonl", "w", encoding="utf-8") as fo:
        for i in range(n_rows):
            good = i < n_pass
            fo.write(json.dumps(dict(id=f"A{i:04d}", fit_median=0.4 if good else 20.0, cov_within2=0.8)) + "\n")
        fo.write(tail)


def test_no_folder_is_not_built(tmp_path, monkeypatch):
    ssm = _root(tmp_path, monkeypatch)
    st = ssm.model_state("NONE")
    assert st == dict(corespondente=0, trec_qc=0, construit=False, utilizabil=False)


def test_build_in_progress_is_not_built(tmp_path, monkeypatch):
    ssm = _root(tmp_path, monkeypatch)
    _write(tmp_path, "P", 150, 150)
    st = ssm.model_state("P")
    assert not st["construit"] and not st["utilizabil"]


def test_library_not_fitting_the_reference_is_built_but_unusable(tmp_path, monkeypatch):
    ssm = _root(tmp_path, monkeypatch)
    _write(tmp_path, "BAD", 464, 1)
    st = ssm.model_state("BAD")
    assert st["construit"] and not st["utilizabil"] and st["trec_qc"] == 1 and st["corespondente"] == 464


def test_good_reference_is_usable(tmp_path, monkeypatch):
    ssm = _root(tmp_path, monkeypatch)
    _write(tmp_path, "OK", 464, 440)
    assert ssm.model_state("OK")["utilizabil"]


def test_threshold_counts_skulls_passing_qc(tmp_path, monkeypatch):
    ssm = _root(tmp_path, monkeypatch)
    _write(tmp_path, "EDGE", 464, ssm.MIN_MODEL_SKULLS - 1)
    assert not ssm.model_state("EDGE")["utilizabil"]


def test_same_rule_as_the_model(tmp_path, monkeypatch):
    """The count is the one load_model builds the model from (correspondence_qc)."""
    ssm = _root(tmp_path, monkeypatch)
    _write(tmp_path, "Q", 464, 437)
    ok, rows = ssm.correspondence_qc(ssm.ref_dir("Q"))
    st = ssm.model_state("Q")
    assert st["trec_qc"] == len(ok) and st["corespondente"] == len(rows)


def test_line_being_written_is_skipped(tmp_path, monkeypatch):
    """A running build appends to the file; a half-written last line must not break the dialog."""
    ssm = _root(tmp_path, monkeypatch)
    _write(tmp_path, "W", 464, 450, tail='{"id": "A9999", "fit_med')
    st = ssm.model_state("W")
    assert st["corespondente"] == 464 and st["utilizabil"]


@pytest.mark.skipif(not all((SSM_ROOT / f"ref_{r}" / "corespondente.jsonl").exists()
                            for r in ("A0064", "A0205", "A0225", "A0471")), reason="reference models not installed")
def test_installed_references():
    from craniorecon.ssm import model_state
    assert all(model_state(r)["utilizabil"] for r in ("A0064", "A0205", "A0225"))
    st = model_state("A0471")
    assert st["construit"] and not st["utilizabil"]


# ---------------------------------------------------------------------------- the guard before a model is used
def _active_bad(tmp_path, monkeypatch):
    """A degenerate reference made active through CRANIO_REF, under a temporary models root (nothing real is read)."""
    ssm = _root(tmp_path, monkeypatch)
    _write(tmp_path, "BAD", 464, 1)
    monkeypatch.setenv("CRANIO_REF", "BAD")
    monkeypatch.setattr(ssm, "load_model", lambda *a, **k: pytest.fail("load_model reached"))
    return ssm


def test_guard_passes_a_usable_reference(tmp_path, monkeypatch):
    ssm = _root(tmp_path, monkeypatch)
    _write(tmp_path, "OK", 464, 440)
    assert ssm.model_problem("OK") is None
    ssm.require_usable_model("OK")


def test_guard_names_the_reason(tmp_path, monkeypatch):
    ssm = _active_bad(tmp_path, monkeypatch)
    with pytest.raises(ssm.UnusableModel, match="doar 1 din 464"):
        ssm.require_usable_model()
    with pytest.raises(ssm.UnusableModel, match="nu e construit"):
        ssm.require_usable_model("NONE")


def test_bone_labels_stop_on_an_unusable_reference(tmp_path, monkeypatch):
    ssm = _active_bad(tmp_path, monkeypatch)
    np = pytest.importorskip("numpy")
    np.savez(tmp_path / "ref_BAD" / "etichete_oase.npz", labels=np.zeros(3))      # cached labels are refused too
    from craniorecon import paleo
    with pytest.raises(ssm.UnusableModel):
        paleo.bone_labels()


def test_report_fit_stops_on_an_unusable_reference(tmp_path, monkeypatch):
    ssm = _active_bad(tmp_path, monkeypatch)
    from craniorecon import paleo
    with pytest.raises(ssm.UnusableModel):
        paleo.fitted_model(None, None)


def test_auto_align_stops_on_an_unusable_reference(tmp_path, monkeypatch):
    ssm = _active_bad(tmp_path, monkeypatch)
    from craniorecon import session
    with pytest.raises(ssm.UnusableModel):
        session.auto_align(None)


def test_observed_vertices_check_comes_first():
    """specimen_observed_vertices is not called in tests (it fits the model and writes a cache in models/ssm);
    the guard must come before the cache lookup and the model load."""
    import inspect
    from craniorecon import validate
    src = inspect.getsource(validate.specimen_observed_vertices)
    assert src.index("require_usable_model()") < src.index("specimen_observat.npz") < src.index("load_model(")
