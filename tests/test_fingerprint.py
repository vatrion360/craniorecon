import types

import numpy as np
import open3d as o3d

from craniorecon.validate import specimen_fingerprint


def ctx(F=None, r=90.0):
    return types.SimpleNamespace(F=np.eye(4) if F is None else F, cranium=o3d.geometry.TriangleMesh.create_sphere(r, 30))


def test_fingerprint_tracks_specimen_frame_and_tol():
    a = specimen_fingerprint(ctx())
    assert a == specimen_fingerprint(ctx())
    assert a != specimen_fingerprint(ctx(r=91.0))
    T = np.eye(4); T[0, 3] = 1.0
    assert a != specimen_fingerprint(ctx(F=T))
    assert a != specimen_fingerprint(ctx(), tol=3.0)
