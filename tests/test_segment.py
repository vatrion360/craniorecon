import numpy as np
import open3d as o3d

from craniorecon.segment import SegmentSet

N = 30


def grid(n=N):
    xs = np.arange(n, dtype=float)
    V = np.array([[x, y, 0.0] for y in xs for x in xs])
    F = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            F += [[a, a + 1, a + n], [a + 1, a + n + 1, a + n]]
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(np.array(F)))


def test_line_splits_fill():
    ss = SegmentSet("craniu", grid())
    top, bottom = ss.nearest_vertex([15, 0, 0]), ss.nearest_vertex([15, N - 1, 0])
    line = ss.path(top, bottom)
    assert line[0] == top and line[-1] == bottom
    left_face = int(np.argmin(np.linalg.norm(ss.C - [3, 15, 0], axis=1)))
    ids = ss.fill(left_face, ss.edge_keys(line))
    assert 0 < len(ids) < len(ss.F)
    assert (ss.C[ids, 0] < 16).all()                       # the fill stops at the drawn line
    sid = ss.add("test", "os"); ss.labels[ids] = sid
    assert np.isclose(ss.area_mm2(sid), ss.area[ids].sum())


def test_brush_radius():
    ss = SegmentSet("craniu", grid())
    ids = ss.brush(np.array([10.0, 10.0, 0.0]), np.array([0, 0, 1.0]), 3.0)
    assert len(ids) and (np.linalg.norm(ss.C[ids] - [10, 10, 0], axis=1) <= 3.0).all()
