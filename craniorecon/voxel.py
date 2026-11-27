"""Mesh <-> voxel occupancy utilities."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d
from scipy import ndimage
from skimage import measure


@dataclass
class Grid:
    origin: np.ndarray   # world coord of voxel (0,0,0) centre
    spacing: float
    shape: tuple

    @staticmethod
    def around(points: np.ndarray, spacing: float, margin: float = 4.0) -> "Grid":
        lo = points.min(0) - margin
        hi = points.max(0) + margin
        shape = tuple(int(np.ceil(x)) + 1 for x in (hi - lo) / spacing)
        return Grid(lo, spacing, shape)

    def centres_slab(self, k0: int, k1: int) -> np.ndarray:
        i, j, k = np.meshgrid(np.arange(self.shape[0]), np.arange(self.shape[1]), np.arange(k0, k1), indexing="ij")
        return (np.stack([i, j, k], -1) * self.spacing + self.origin).astype(np.float32)

    def to_world(self, ijk: np.ndarray) -> np.ndarray:
        return ijk * self.spacing + self.origin


def occupancy(mesh: o3d.geometry.TriangleMesh, grid: Grid, verbose: bool = False,
              leak_depth: float = 8.0, max_faces: int = 1_200_000) -> np.ndarray:
    """Inside/outside via generalized winding number (robust to holes / imperfect meshes).

    Exact WN only in a 1-voxel band around the surface; every other connected
    region of voxels gets the majority WN sign of a few of its voxels.
    """
    import igl
    if len(mesh.triangles) > max_faces:   # 0.2 mm triangles are not needed on a 0.3-0.5 mm grid
        mesh = mesh.simplify_quadric_decimation(max_faces)
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.triangles, dtype=np.int64)
    # 1) surface band
    area = mesh.get_surface_area()
    n = int(min(4e7, max(1e6, 4.0 * area / grid.spacing ** 2)))
    P = np.asarray(mesh.sample_points_uniformly(n).points)
    ijk = np.round((P - grid.origin) / grid.spacing).astype(np.int64)
    ok = np.all((ijk >= 0) & (ijk < np.array(grid.shape)), axis=1)
    band = np.zeros(grid.shape, bool)
    band[tuple(ijk[ok].T)] = True
    band = ndimage.binary_dilation(band, structure=np.ones((3, 3, 3), bool))
    occ = np.zeros(grid.shape, bool)
    bi = np.argwhere(band)
    w = np.empty(len(bi))
    for s in range(0, len(bi), 4_000_000):
        q = grid.to_world(bi[s:s + 4_000_000].astype(np.float64))
        w[s:s + len(q)] = igl.fast_winding_number(V, F, q)
    occ[tuple(bi.T)] = w > 0.5
    # 2) regions away from the surface: majority vote per connected region.
    #    If the surface has an unclosed hole, inside and outside leak into one region;
    #    such "mixed" regions get exact WN for every voxel within `leak_depth` of the surface.
    lab, nlab = ndimage.label(~band)
    rng = np.random.default_rng(0)
    objs = ndimage.find_objects(lab)
    reps, owners = [], []
    for li, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        idx = np.argwhere(lab[sl] == li)
        k = min(len(idx), 400 if len(idx) > 1000 else 9)
        pick = idx[rng.choice(len(idx), size=k, replace=False)] + np.array([s.start for s in sl])
        reps.append(pick); owners.append(np.full(len(pick), li))
    reps = np.vstack(reps); owners = np.concatenate(owners)
    wr = igl.fast_winding_number(V, F, grid.to_world(reps.astype(np.float64)))
    inside_votes = np.bincount(owners, weights=(wr > 0.5).astype(float), minlength=nlab + 1)
    counts = np.bincount(owners, minlength=nlab + 1)
    frac = np.divide(inside_votes, counts, out=np.zeros(nlab + 1), where=counts > 0)
    inside_lab = frac > 0.5
    mixed = np.where((counts > 0) & (frac > 0.01) & (frac < 0.99))[0]
    occ |= inside_lab[lab] & ~band
    if len(mixed):
        near = ndimage.distance_transform_edt(~band) * grid.spacing <= leak_depth
        sel = np.isin(lab, mixed) & near
        si = np.argwhere(sel)
        ws = np.empty(len(si))
        for s in range(0, len(si), 4_000_000):
            ws[s:s + 4_000_000] = igl.fast_winding_number(V, F, grid.to_world(si[s:s + 4_000_000].astype(np.float64)))
        occ[tuple(si.T)] = ws > 0.5
    if verbose:
        print(f"    occupancy: band {len(bi)/1e6:.1f} M voxeli, {nlab} regiuni ({len(mixed)} cu scurgere, "
              f"rezolvate exact), interior {occ.sum()/1e6:.2f} M = {occ.sum()*grid.spacing**3/1000:.1f} cm³")
    return occ


def occupancy_rayparity(mesh: o3d.geometry.TriangleMesh, grid: Grid, nsamples: int = 3, slab: int = 40) -> np.ndarray:
    """Inside/outside of a (closed) mesh on the grid, by ray parity voting (fast, needs watertight mesh)."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    occ = np.zeros(grid.shape, dtype=bool)
    for k0 in range(0, grid.shape[2], slab):
        k1 = min(grid.shape[2], k0 + slab)
        q = grid.centres_slab(k0, k1)
        o = scene.compute_occupancy(o3d.core.Tensor(q.reshape(-1, 3)), nsamples=nsamples).numpy()
        occ[:, :, k0:k1] = o.reshape(q.shape[:3]) > 0.5
    return occ


def unsigned_distance_to_mesh(mesh: o3d.geometry.TriangleMesh, X: np.ndarray) -> np.ndarray:
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene.compute_distance(o3d.core.Tensor(X.astype(np.float32))).numpy()


def remove_small_components(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    if n == 0:
        return mask
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = sizes >= min_voxels
    return keep[lab]


def ball(radius_vox: float) -> np.ndarray:
    r = int(np.ceil(radius_vox))
    z, y, x = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
    return (x * x + y * y + z * z) <= radius_vox ** 2 + 1e-6


def to_mesh(mask_or_field: np.ndarray, grid: Grid, level: float = 0.5, sigma_vox: float = 0.0) -> o3d.geometry.TriangleMesh:
    f = mask_or_field.astype(np.float32)
    if sigma_vox > 0:
        f = ndimage.gaussian_filter(f, sigma_vox)
    f = np.pad(f, 1)
    v, faces, _, _ = measure.marching_cubes(f, level)
    v = (v - 1) * grid.spacing + grid.origin
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(faces[:, ::-1].copy()))
    m.remove_degenerate_triangles(); m.remove_unreferenced_vertices()
    m.compute_vertex_normals()
    return m
