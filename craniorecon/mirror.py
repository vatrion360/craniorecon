"""Symmetry-based completion: copy bone from the preserved side into regions that
are missing on the other side, without altering the preserved bone.

Algorithm (voxel space):
  O  = occupancy(original), M = occupancy(mirror image about the MSP)
  cand = M \\ O                       mirrored bone where there is no original bone
  core = cand with distance-to-O > t_core   (true gaps, not asymmetry slivers)
  add  = core grown (geodesically, inside cand) by `grow` mm  -> reaches the fracture edge
  seam = small closing in the contact band add/O, light smoothing of the added part only
  result = O ∪ add ∪ seam
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import open3d as o3d
from scipy import ndimage

from .frame import Plane
from .meshio import close_holes, transformed
from .voxel import Grid, occupancy, remove_small_components, ball, to_mesh, unsigned_distance_to_mesh


@dataclass
class MirrorResult:
    grid: Grid
    original: np.ndarray
    added: np.ndarray
    result: np.ndarray
    stats: dict = field(default_factory=dict)
    source_prob: np.ndarray | None = None     # templates: fraction of sources with bone per voxel


def braincase_centre(V: np.ndarray, plane: Plane) -> np.ndarray:
    """Centre of the neurocranium (posterior 75 % of the bone along the anterior axis), on the MSP."""
    from .frame import msp_frame
    R, A, S = msp_frame(plane)
    a = V @ A
    vault = V[a < np.percentile(a, 75)]
    c = (vault.min(0) + vault.max(0)) / 2
    return c - (c @ plane.n - plane.d) * plane.n


def mirror_mesh(mesh: o3d.geometry.TriangleMesh, plane: Plane) -> o3d.geometry.TriangleMesh:
    H, h = plane.reflection_matrix()
    return transformed(mesh, H, h, flip_faces=True)


def mirror_complete(mesh: o3d.geometry.TriangleMesh, plane: Plane, spacing: float = 0.4,  # noqa: C901
                    t_core: float = 3.0, grow: float = 4.0, min_core_mm3: float = 40.0,
                    seam_band: float = 2.0, seam_close: float = 1.2, max_contact_ratio: float = 0.22,
                    radial_tol: float = 7.0, centre=None, exclude=None, midline_bridge: float = 0.0,
                    midline_band: float = 8.0, source_meshes=None, vote: float = 0.5, roi=None,
                    grid_margin: float = 3.0, bridge_vault_z: float | None = None, verbose: bool = True) -> MirrorResult:
    """Fill missing bone of `mesh` from a source: its mirror image about `plane` (default), or the
    majority vote of `source_meshes` (registered templates) restricted to `roi(grid) -> bool mask`.
    grid_margin: free space around the bone and the sources (mm), more when the midline bridge needs it."""
    log = print if verbose else (lambda *a, **k: None)
    closed = close_holes(mesh)
    src_prob = None
    # The bridge is a closing: where the grid ends before it does, it fills everything up to the limit of the grid (a flat
    # block over the bone of the crown). The margin grows by whole voxels, so the voxels of the bone stay in place.
    extra = np.ceil((midline_bridge + 2 * spacing - grid_margin) / spacing - 1e-6)
    margin = grid_margin + spacing * max(0, int(extra))
    if source_meshes is None:                       # symmetry: the source is the mirror image
        mir = mirror_mesh(closed, plane)
        pts = np.vstack([np.asarray(closed.vertices), np.asarray(mir.vertices)])
        grid = Grid.around(pts, spacing, margin=margin)
        log(f"  grilă {grid.shape} @ {spacing} mm ({np.prod(grid.shape)/1e6:.0f} M voxeli)")
        O = occupancy(closed, grid, verbose=verbose)
        M = occupancy(mir, grid, verbose=verbose)
    else:                                           # templates: majority vote of the source meshes
        # the grid must hold the sources too: a specimen without its vault would otherwise get the
        # transplanted vault cut flat at the specimen's own extent
        pts = np.vstack([np.asarray(closed.vertices)] + [np.asarray(sm.vertices) for sm in source_meshes])
        grid = Grid.around(pts, spacing, margin=margin)
        log(f"  grilă {grid.shape} @ {spacing} mm ({np.prod(grid.shape)/1e6:.0f} M voxeli), {len(source_meshes)} surse")
        O = occupancy(closed, grid, verbose=verbose)
        acc = np.zeros(grid.shape, np.float32)
        for k, sm in enumerate(source_meshes):
            acc += occupancy(sm, grid)
            log(f"    sursa {k + 1}/{len(source_meshes)} voxelizată")
        src_prob = acc / len(source_meshes)
        M = src_prob >= vote
        if roi is not None:
            M &= roi(grid)
    vox_mm3 = spacing ** 3
    log(f"  volum os original {O.sum()*vox_mm3/1000:.1f} cm³, sursă {M.sum()*vox_mm3/1000:.1f} cm³")

    cand = M & ~O
    D_O = ndimage.distance_transform_edt(~O) * spacing
    core = cand & (D_O > t_core)
    core = remove_small_components(core, int(min_core_mm3 / vox_mm3))
    # geodesic growth of the cores inside the candidate region
    add = core.copy()
    st = ndimage.generate_binary_structure(3, 1)
    add = ndimage.binary_dilation(add, structure=st, iterations=int(round(grow / spacing)), mask=cand)
    log(f"  candidați după creștere: {add.sum()*vox_mm3/1000:.1f} cm³ "
        f"(M\\O {cand.sum()*vox_mm3/1000:.1f} cm³, nuclee {core.sum()*vox_mm3/1000:.1f} cm³)")
    # Reject voxels that have preserved bone along the radial direction (from the braincase
    # centre) within `radial_tol` mm: there the bone exists, it is only asymmetric/displaced.
    if radial_tol > 0:
        ai = np.argwhere(add)
        X = grid.to_world(ai.astype(np.float64))
        c = braincase_centre(np.asarray(closed.vertices), plane) if centre is None else np.asarray(centre)
        u = X - c; u /= np.linalg.norm(u, axis=1, keepdims=True)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(closed))
        hits = np.full(len(X), np.inf)
        for sgn in (1.0, -1.0):
            for s in range(0, len(X), 2_000_000):
                r = np.hstack([X[s:s + 2_000_000], sgn * u[s:s + 2_000_000]]).astype(np.float32)
                t = scene.cast_rays(o3d.core.Tensor(r))["t_hit"].numpy()
                hits[s:s + len(t)] = np.minimum(hits[s:s + len(t)], t)
        layer = hits < radial_tol
        add[tuple(ai[layer].T)] = False
        add = remove_small_components(add, int(min_core_mm3 / vox_mm3))
        log(f"  filtru radial: eliminat {layer.sum()*vox_mm3/1000:.1f} cm³ (os prezent pe aceeași rază, ±{radial_tol} mm)")
    # Reject "layers": mirrored bone lying flat against a face of the preserved bone
    # (asymmetry, displaced fragment, lesion) instead of bridging a real gap.
    lab, nl = ndimage.label(add, structure=np.ones((3, 3, 3)))
    O_touch = ndimage.binary_dilation(O, structure=st)
    boundary = add & ~ndimage.binary_erosion(add, structure=st)
    b_cnt = np.bincount(lab[boundary], minlength=nl + 1)
    c_cnt = np.bincount(lab[boundary & O_touch], minlength=nl + 1)
    v_cnt = np.bincount(lab.ravel(), minlength=nl + 1)
    ratio = np.divide(c_cnt, b_cnt, out=np.zeros(nl + 1), where=b_cnt > 0)
    keep = (ratio < max_contact_ratio) & (np.arange(nl + 1) > 0)
    self_report = []
    for i in np.argsort(-v_cnt)[:12]:
        if i == 0:
            continue
        self_report.append(dict(volume_cm3=round(float(v_cnt[i] * vox_mm3 / 1000), 2),
                                contact_ratio=round(float(ratio[i]), 3), kept=bool(keep[i])))
    log("  componente (volum cm³, raport contact, păstrat):",
        [(r["volume_cm3"], r["contact_ratio"], r["kept"]) for r in self_report])
    add = keep[lab]
    log(f"  os adăugat: {add.sum()*vox_mm3/1000:.1f} cm³ (respinse ca 'strat': "
        f"{(v_cnt[1:][~keep[1:]]).sum()*vox_mm3/1000:.1f} cm³)")
    # user exclusion zones (spheres): no mirrored bone is added inside them
    if exclude:
        before = add.sum()
        for centre_, radius_ in exclude:
            ijk0 = np.floor((np.asarray(centre_) - radius_ - grid.origin) / spacing).astype(int).clip(0)
            ijk1 = np.ceil((np.asarray(centre_) + radius_ - grid.origin) / spacing).astype(int) + 1
            ijk1 = np.minimum(ijk1, np.array(grid.shape))
            if np.any(ijk1 <= ijk0):
                continue
            sl = tuple(slice(a_, b_) for a_, b_ in zip(ijk0, ijk1))
            ii = np.stack(np.meshgrid(*[np.arange(a_, b_) for a_, b_ in zip(ijk0, ijk1)], indexing="ij"), -1)
            inside_s = np.linalg.norm(grid.to_world(ii) - np.asarray(centre_), axis=-1) <= radius_
            add[sl] &= ~inside_s
        add = remove_small_components(add, int(min_core_mm3 / vox_mm3))
        log(f"  zone de excludere ({len(exclude)}): eliminat {(before - add.sum())*vox_mm3/1000:.2f} cm³")

    # seam: close small gaps/steps where added bone meets original bone
    band_r = int(round(seam_band / spacing))
    near_add = ndimage.binary_dilation(add, structure=st, iterations=band_r)
    near_O = ndimage.binary_dilation(O, structure=st, iterations=band_r)
    seam_zone = near_add & near_O
    union = O | add
    closed_u = ndimage.binary_closing(union, structure=ball(seam_close / spacing), iterations=1)
    seam = closed_u & seam_zone & ~union
    # light smoothing restricted to the added part (preserved bone is never changed)
    newpart = add | seam
    sm = ndimage.gaussian_filter((union | seam).astype(np.float32), 0.7) > 0.5
    newpart = (newpart | (sm & ndimage.binary_dilation(newpart, iterations=1))) & ~O
    # midline bridge: close narrow slits (<= 2*midline_bridge mm) between ORIGINAL and ADDED bone
    # near the symmetry plane (the preserved bone often ends exactly at the midline; a plane a
    # few mm off leaves a slit). Natural foramina inside original bone are not touched.
    bridge_cm3 = 0.0
    if midline_bridge > 0:
        r = midline_bridge
        ax = int(np.argmax(np.abs(plane.n)))            # slab along the axis closest to the normal
        coords = grid.origin[ax] + np.arange(grid.shape[ax]) * spacing
        # plane position along that axis varies across the grid; take the full range of the band
        corners = np.array([[grid.origin[i] + (grid.shape[i] - 1) * spacing * b for i, b in enumerate(bits)]
                            for bits in np.ndindex(2, 2, 2)])
        span = (plane.d - corners @ plane.n + corners[:, ax] * plane.n[ax]) / plane.n[ax]
        lo, hi = span.min() - midline_band - r, span.max() + midline_band + r
        i0, i1 = np.searchsorted(coords, lo), np.searchsorted(coords, hi)
        sl = [slice(None)] * 3; sl[ax] = slice(max(i0, 0), min(i1, grid.shape[ax])); sl = tuple(sl)
        Os, As = O[sl], newpart[sl]
        U = Os | As
        dil = ndimage.distance_transform_edt(~U) * spacing <= r
        clo = ndimage.distance_transform_edt(dil) * spacing > r
        idx = np.indices(Os.shape).reshape(3, -1).T
        idx[:, ax] += sl[ax].start
        sd = (grid.to_world(idx) @ plane.n - plane.d).reshape(Os.shape)
        near_O = ndimage.distance_transform_edt(~Os) * spacing <= r + spacing
        near_A = ndimage.distance_transform_edt(~As) * spacing <= r + spacing
        if bridge_vault_z is None:
            bridge = clo & ~U & (np.abs(sd) <= midline_band) & near_O & near_A
        else:
            # template stage: both edges may be existing bone (original | mirrored); allowed only on
            # the vault (z above bridge_vault_z) so midline foramina of the face/base stay open
            zz = grid.to_world(idx)[:, 2].reshape(Os.shape)
            bridge = clo & ~U & (np.abs(sd) <= midline_band) & near_O & ((zz > bridge_vault_z) | near_A)
        newpart[sl] |= bridge
        bridge_cm3 = float(bridge.sum() * vox_mm3 / 1000)
        log(f"  punte la linia mediană (≤{2*r:.0f} mm, bandă ±{midline_band:.0f} mm): +{bridge_cm3:.2f} cm³")
    result = O | newpart
    stats = dict(midline_bridge_cm3=bridge_cm3,spacing_mm=spacing, components=self_report, original_cm3=float(O.sum() * vox_mm3 / 1000),
                 added_cm3=float(newpart.sum() * vox_mm3 / 1000),
                 seam_cm3=float(seam.sum() * vox_mm3 / 1000),
                 mirror_overlap_fraction=float((M & O).sum() / max(M.sum(), 1)))
    return MirrorResult(grid, O, newpart, result, stats, src_prob)


def asymmetry_map(mesh: o3d.geometry.TriangleMesh, plane: Plane, max_mm: float = 6.0) -> np.ndarray:
    """Signed distance (mm) from each original vertex to the mirror-image surface.

    > 0: original surface lies OUTSIDE the mirrored bone (bulge on this side),
    < 0: original surface lies INSIDE the mirrored bone (depression / loss on this side).
    NaN where the mirror image has no bone nearby (other side missing).
    """
    import igl
    mir = mirror_mesh(mesh, plane)
    X = np.asarray(mesh.vertices)
    d = unsigned_distance_to_mesh(mir, X)
    wn = igl.fast_winding_number(np.asarray(mir.vertices, np.float64), np.asarray(mir.triangles, np.int64), X.astype(np.float64))
    s = np.where(wn > 0.5, -d, d)
    s[d > max_mm] = np.nan
    return s


def provenance_colors(mesh: o3d.geometry.TriangleMesh, original: o3d.geometry.TriangleMesh,
                      tol: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    """Per-vertex label: 0 = original bone, 1 = reconstructed. Colours beige / blue."""
    d = unsigned_distance_to_mesh(original, np.asarray(mesh.vertices))
    lab = (d > tol).astype(np.uint8)
    col = np.where(lab[:, None] == 0, np.array([[0.92, 0.88, 0.78]]), np.array([[0.35, 0.6, 0.95]]))
    return lab, col
