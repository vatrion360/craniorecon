"""The midline bridge closes the slit between the two halves of the vault and builds nothing above the bone."""
from types import SimpleNamespace

import numpy as np
import open3d as o3d
import pytest

from craniorecon import mirror
from craniorecon.complete import fuse_sources
from craniorecon.frame import Plane
from craniorecon.voxel import Grid, occupancy_rayparity, to_mesh

MIDPLANE = Plane([1.0, 0.0, 0.0], 0.0)


@pytest.fixture(autouse=True)
def closed_shapes(monkeypatch):
    """The shapes below are closed: ray parity finds the same inside as the winding numbers of igl, and there is no
    hole to close with pymeshlab (neither package is installed for the tests run on GitHub)."""
    monkeypatch.setattr(mirror, "occupancy", lambda mesh, grid, verbose=False: occupancy_rayparity(mesh, grid))
    monkeypatch.setattr(mirror, "close_holes", lambda mesh: mesh)


def half_vault(side, r_out=40.0, wall=6.0):
    """Half of a round vault (hollow sphere, x = lateral, y = anterior, z = superior), ending 3 mm from the midline."""
    g = Grid.around(np.array([[-r_out] * 3, [r_out] * 3]), 1.0, margin=2.0)
    X = g.to_world(np.indices(g.shape).reshape(3, -1).T)
    r = np.linalg.norm(X, axis=1)
    inside = np.minimum.reduce([r_out - r, r - (r_out - wall), side * X[:, 0] - 3.0])     # > 0 in the bone
    return to_mesh(inside.reshape(g.shape) + 0.5, g)


def height_along_the_midline(mesh, x):
    """Distance from the centre to the first surface met from outside, from the forehead (0 deg) over the crown (90) to
    the occiput (180); a ray that meets no bone on its way in stops at the centre (0)."""
    a = np.radians(np.arange(0, 181, 10))
    u = np.c_[np.zeros_like(a), np.cos(a), np.sin(a)]
    start = 100.0 * u + [x, 0.0, 0.0]
    scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    t = scene.cast_rays(o3d.core.Tensor(np.c_[start, -u].astype(np.float32)))["t_hit"].numpy()
    return np.linalg.norm(start - np.minimum(t, 100.0)[:, None] * u, axis=1)


def completed():
    """What the button of the completion step runs, with its own bridge (6 mm)."""
    ctx = SimpleNamespace(cranium=half_vault(-1), mandible=None, z_cut=-1e9)
    return fuse_sources(ctx, [half_vault(+1)], spacing=1.0)[0]


def mirrored():
    """The mirroring step with the widest bridge its panel offers."""
    res = mirror.mirror_complete(half_vault(-1), MIDPLANE, spacing=1.0, midline_bridge=8.0, verbose=False)
    return to_mesh(res.result, res.grid)


@pytest.mark.parametrize("step", [completed, mirrored])
def test_bridge_closes_the_slit_and_builds_nothing_above_the_bone(step):
    mesh = step()
    for x in (-6.0, -3.0, 0.0, 3.0, 6.0):                   # the outer surface of the bone is at 40 mm, its inner one at 34
        h = height_along_the_midline(mesh, x)
        assert h.max() < 41.0, f"block above the bone, x = {x}: {np.round(h, 1)}"
        assert h.min() > 37.0, f"open slit, x = {x}: {np.round(h, 1)}"     # a closing leaves a shallow groove (1-2 mm here)


@pytest.mark.parametrize("spacing", [0.4, 0.5, 0.6])          # the voxel sizes offered for the completion
def test_bridge_does_not_move_the_voxels_of_the_bone(spacing):
    bone = []
    for bridge in (0.0, 6.0):
        res = mirror.mirror_complete(half_vault(-1, r_out=12.0, wall=4.0), MIDPLANE, spacing=spacing,
                                     midline_bridge=bridge, verbose=False)
        bone.append(res.grid.to_world(np.argwhere(res.original)))
    assert bone[0].shape == bone[1].shape and np.allclose(*bone, atol=1e-6)
