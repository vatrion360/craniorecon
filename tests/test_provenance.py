import numpy as np
import open3d as o3d

from craniorecon import provenance as pvn


def coloured_sphere():
    """Rebuilt skull stand-in: a sphere, top half 'observed' beige, bottom half 'model' green."""
    s = o3d.geometry.TriangleMesh.create_sphere(50.0, 40)
    V = np.asarray(s.vertices)
    lab = np.where(V[:, 2] >= 0, 0, 2)
    s.vertex_colors = o3d.utility.Vector3dVector(np.array([pvn.COLORS[k] for k in range(3)])[lab])
    return s, lab


def top_half(mesh):
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    keep = (V[F][:, :, 2] >= 0).all(1)
    m = o3d.geometry.TriangleMesh(mesh.vertices, o3d.utility.Vector3iVector(F[keep]))
    m.remove_unreferenced_vertices()
    return m


def test_labels_from_colors_roundtrip():
    s, lab = coloured_sphere()
    assert (pvn.labels_from_colors(s) == lab).all()
    assert (pvn.labels_from_colors(o3d.geometry.TriangleMesh.create_sphere(1.0)) == 0).all()   # no colours


def test_hybrid_keeps_original_exactly():
    rebuilt, _ = coloured_sphere()
    original = top_half(o3d.geometry.TriangleMesh.create_sphere(50.0, 80))     # finer scan of the preserved half
    hyb, lab = pvn.hybrid(original, rebuilt)
    Vo = np.asarray(original.vertices); n = len(Vo)
    assert np.array_equal(np.asarray(hyb.vertices)[:n], Vo)
    assert np.array_equal(np.asarray(hyb.triangles)[:len(original.triangles)], np.asarray(original.triangles))
    assert (lab[:n] == 0).all() and (lab[n:] >= 1).all()                       # added bone is never 'observed'
    assert (np.asarray(hyb.vertices)[n:, 2] < 0.5).all()                         # only the missing half was added
    areas = pvn.summary(lab, hyb)
    assert areas["observat"] > 0 and areas["model"] > 0 and areas["oglindit"] == 0


def test_deviation():
    s = o3d.geometry.TriangleMesh.create_sphere(50.0, 60)
    d = pvn.deviation(s, s, n=5000)
    assert d["max_mm"] < 1e-3 and d["peste_1_mm_procent"] == 0
    bigger = o3d.geometry.TriangleMesh.create_sphere(52.0, 60)
    assert pvn.deviation(s, bigger, n=5000)["mediana_mm"] > 1.5


def test_hybrid_index_carries_values():
    rebuilt, _ = coloured_sphere()
    original = top_half(o3d.geometry.TriangleMesh.create_sphere(50.0, 80))
    hyb, lab, idx = pvn.hybrid(original, rebuilt, return_index=True)
    assert len(idx) == len(hyb.vertices) and (idx[:len(original.vertices)] == -1).all()
    added = idx >= 0
    assert np.allclose(np.asarray(hyb.vertices)[added], np.asarray(rebuilt.vertices)[idx[added]])
