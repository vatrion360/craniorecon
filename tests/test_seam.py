import json

import numpy as np
import open3d as o3d

from craniorecon.seam import attach_sources, attach_to_observed, morph_to_observed, smooth_seam


def grid_mesh(x0, x1, y0, y1, z, step=1.0, flip=False):
    xs, ys = np.arange(x0, x1 + 1e-9, step), np.arange(y0, y1 + 1e-9, step)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    V = np.c_[X.ravel(), Y.ravel(), np.full(X.size, z)]
    nx, ny = len(xs), len(ys)
    F = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
            F += [[a, b, c], [a, c, d]]                         # normals +z
    F = np.array(F)
    if flip:
        F = F[:, ::-1]
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    m.compute_vertex_normals()
    return m


def z_at(mesh, x):
    V = np.asarray(mesh.vertices)
    k = np.abs(V[:, 0] - x) < 0.5
    return float(np.median(V[k, 2]))


def test_step_removed_at_edge_and_fades_in_the_defect():
    observed = grid_mesh(-40, 0, -20, 20, 0.0)                  # preserved bone ends at x = 0
    source = grid_mesh(-40, 70, -20, 20, 1.5)                   # model 1.5 mm off, continues into the defect
    out, st = attach_to_observed(source, observed, decay_mm=10.0)
    assert z_at(out, -20) < 0.05                                # on the preserved bone: no offset left
    assert z_at(out, 2) < 0.6                                   # just past the edge: no step
    assert z_at(out, 65) > 1.3                                  # deep in the defect: the source's own shape
    zs = [z_at(out, x) for x in range(2, 66, 4)]
    assert all(b >= a - 1e-6 for a, b in zip(zs, zs[1:]))       # smooth, monotonic recovery
    assert st["ancorate_procent"] > 20 and not st["normale_sursa_inversate"]
    json.dumps(st)                                              # saved as is in completare.json


def test_inward_wound_source_is_detected():
    observed = grid_mesh(-40, 0, -20, 20, 0.0)
    source = grid_mesh(-40, 70, -20, 20, 1.5, flip=True)
    out, st = attach_to_observed(source, observed, decay_mm=10.0)
    assert st["normale_sursa_inversate"]
    assert z_at(out, 2) < 0.6


def test_far_or_unrelated_source_left_unchanged():
    observed = grid_mesh(-40, 0, -20, 20, 0.0)
    source = grid_mesh(-40, 70, -20, 20, 12.0)                  # beyond tau: nothing anchors
    out, st = attach_to_observed(source, observed)
    assert st["ancorate_procent"] == 0.0
    assert np.allclose(np.asarray(out.vertices), np.asarray(source.vertices))


def test_morph_snaps_a_coherent_offset_beyond_the_cap():
    observed = grid_mesh(-40, 0, -20, 20, 0.0)
    source = grid_mesh(-40, 70, -20, 20, 4.0)                   # whole block 4 mm off: above the 2 mm cap
    plain, st0 = attach_to_observed(source, observed)
    assert st0["ancorate_procent"] == 0.0 and z_at(plain, -20) > 3.9
    (out,), (st,) = attach_sources([source], observed, attach=dict(morph=True))
    assert z_at(out, -20) < 0.3                                 # on the preserved bone
    assert z_at(out, 2) < 1.0                                   # no gap at the edge
    assert z_at(out, 65) > 3.0                                  # far in the defect: the source's own position
    zs = [z_at(out, x) for x in range(2, 66, 4)]
    assert all(b >= a - 1e-6 for a, b in zip(zs, zs[1:]))
    assert st["morph"]["ancorate_procent"] > 20
    json.dumps(st)


def test_morph_ignores_an_isolated_mismatch():
    observed = grid_mesh(-40, 0, -20, 20, 0.0)
    V = np.asarray(observed.vertices).copy()
    pit = np.linalg.norm(V[:, :2] - [-20, 0], axis=1) < 2.5     # a small pit: isolated 3 mm pairs (above the cap)
    V[pit, 2] = -3.0
    observed.vertices = o3d.utility.Vector3dVector(V); observed.compute_vertex_normals()
    source = grid_mesh(-40, 40, -20, 20, 0.0)
    (out,), (st,) = attach_sources([source], observed, attach=dict(morph=True))
    W = np.asarray(out.vertices)
    centre = np.argmin(np.linalg.norm(W[:, :2] - [-20, 0], axis=1))
    assert W[centre, 2] > -1.0                                  # not pulled into the pit
    assert st["morph"]["perechi_incoerente_procent"] > 0


def test_morph_free_part_moves_no_more_than_its_anchors():
    observed = grid_mesh(-40, 0, -20, 20, 0.0)
    source = grid_mesh(-40, 40, -20, 20, 5.0)                   # block 5 mm off, a free flap beyond the edge
    (out,), (st,) = attach_sources([source], observed, attach=dict(morph=True))
    W = np.asarray(out.vertices); U = W - np.asarray(source.vertices)
    flap = W[:, 0] > 2
    assert np.abs(U[flap, 2]).max() <= 5.0 + 1e-6              # harmonic extension: no overshoot
    assert np.abs(U[:, :2]).max() < 0.5                         # moved along the bone normal only
    assert z_at(out, -20) < 0.3 and z_at(out, 2) < 1.0


def slab_mesh(x0, x1, y0, y1, z0, z1, iters=5):
    m = o3d.geometry.TriangleMesh.create_box(x1 - x0, y1 - y0, z1 - z0).translate((x0, y0, z0))
    m = m.subdivide_midpoint(number_of_iterations=iters)
    m.compute_vertex_normals()
    return m


def test_morph_moves_both_walls_of_a_thin_bone_together(coupling=None):
    # a closed 3 mm plate whose top wall is 1 mm above the preserved bone: only the top wall pairs with it (the bottom
    # wall faces the other way); the two walls are far apart ALONG the surface, so the bottom wall must be coupled
    # across the thickness or the plate gets thinner (and breaks in the voxel fusion)
    observed = grid_mesh(-40, 0, -20, 20, 2.0)
    source = slab_mesh(-40, 40, -20, 20, 0.0, 3.0)
    kw = {} if coupling is None else dict(wall_coupling=coupling)
    out, st = morph_to_observed(source, observed, **kw)
    V = np.asarray(source.vertices); U = np.asarray(out.vertices) - V
    inner = (np.abs(V[:, 1]) < 15) & (V[:, 0] > -35) & (V[:, 0] < -5)
    top, bot = inner & (V[:, 2] > 2.9), inner & (V[:, 2] < 0.1)
    assert np.median(U[top, 2]) < -0.7                          # the top wall reaches the preserved bone
    assert abs(np.median(U[top, 2]) - np.median(U[bot, 2])) < 0.2   # the bottom wall follows
    assert 3.0 + np.median(U[top, 2]) - np.median(U[bot, 2]) >= 0.9 * 3.0
    assert st["cuplaj_pereti"]["varfuri_cuplate_procent"] > 20      # the box's 3 mm sides have no partner


def test_smooth_seam_moves_only_reconstructed_vertices_near_the_bone():
    observed = grid_mesh(-40, 0, -20, 20, 0.0)
    m = grid_mesh(-40, 40, -20, 20, 0.0)
    V = np.asarray(m.vertices).copy()
    V[V[:, 0] > 0, 2] += 1.0                                    # a step at the seam
    m.vertices = o3d.utility.Vector3dVector(V)
    movable = V[:, 0] > 0
    n = smooth_seam(m, movable, observed, band_mm=3.0, iters=10)
    W = np.asarray(m.vertices)
    assert n > 0
    assert np.allclose(W[~movable], V[~movable])                # preserved bone never moves
    far = V[:, 0] > 10
    assert np.allclose(W[far], V[far])                          # outside the band: untouched
