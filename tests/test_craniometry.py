import numpy as np
import open3d as o3d

from craniorecon.craniometry import MeasureSurface, indices, measure


def surface():
    s = o3d.geometry.TriangleMesh.create_sphere(80.0, 60)
    V = np.asarray(s.vertices)
    lab = np.select([V[:, 0] > 20, V[:, 0] < -20], [1, 2], 0).astype(np.uint8)   # right mirrored, left model
    return s, lab


def test_status_three_classes():
    s, lab = surface()
    ms = MeasureSurface(s, o3d.geometry.TriangleMesh(s), labels=lab)
    st = ms.status(np.array([[0.0, 0.0, 80.0], [80.0, 0.0, 0.0], [-80.0, 0.0, 0.0]]))
    assert list(st) == ["observat", "oglindit", "model"]


def test_status_without_mask_uses_original():
    s, _ = surface()
    ms = MeasureSurface(s, o3d.geometry.TriangleMesh.create_sphere(80.0, 60))
    assert ms.status(np.array([[0.0, 0.0, 80.0]]))[0] == "observat"
    assert ms.status(np.array([[0.0, 0.0, 95.0]]))[0] == "reconstruit"


def test_measure_source_is_least_reliable():
    lm = {"g": dict(pos=[0, 80, 0], status="observat"), "op": dict(pos=[0, -80, 0], status="oglindit"),
          "eu_st": dict(pos=[-70, 0, 0], status="model"), "eu_dr": dict(pos=[70, 0, 0], status="observat")}
    rows = {r["code"]: r for r in measure(lm, None)}
    assert rows["GOL"]["value"] == 160.0 and rows["GOL"]["source"] == "oglindit" and not rows["GOL"]["observed"]
    assert rows["XCB"]["source"] == "model" and type(rows["XCB"]["source"]) is str
    cr = [d for d in indices(list(rows.values())) if d["name"] == "cranian"][0]
    assert abs(cr["value"] - 87.5) < 0.1 and cr["source"] == "model"
