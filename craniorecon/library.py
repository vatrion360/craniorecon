"""Etapa 3.1: biblioteca de cranii de referință (MUG500+).

Pentru fiecare mască NRRD (os = 1, cadru LPS = același ca CRANIU-ALINIAT.PLY):
  - reeșantionare la 1 mm izotrop
  - componente conexe (craniu / mandibulă separată / fragmente), volume, cutii
  - mesh 1 mm (decimat) pentru triere și înregistrare
  - metadate în biblioteca.jsonl

Rulare:  .venv\\Scripts\\python -m craniorecon.library --src mug500 --out results/05_completare/biblioteca
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np


def read_mask(nrrd_path):
    """Binary mask + index->world affine (LPS, mm). Handles oblique / permuted space directions."""
    import nrrd
    data, hdr = nrrd.read(str(nrrd_path))
    D = np.asarray(hdr["space directions"], float)          # row i = world step of index axis i
    origin = np.asarray(hdr.get("space origin", [0, 0, 0]), float)
    return data > 0, D, origin


def clean_cranium(f: np.ndarray, erode_mm: float = 2.0, min_remove_cm3: float = 3.0):
    """Separate the cranium from structures fused by thin contacts (head holder, cervical spine,
    mandible in occlusion) on a 1 mm grid. Thin facial bones that vanish under erosion are kept
    by assigning every voxel to its nearest eroded component (Voronoi on the eroded labels).
    Returns (cleaned mask, info)."""
    from scipy import ndimage
    st = np.ones((3, 3, 3), bool)
    lab0, n0 = ndimage.label(f, structure=st)
    if n0 == 0:
        return f, {}
    v0 = np.bincount(lab0.ravel()); v0[0] = 0
    f = lab0 == np.argmax(v0)                                # drop detached holder / fragments
    r = int(round(erode_mm))
    zz, yy, xx = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
    ball = (xx ** 2 + yy ** 2 + zz ** 2) <= r * r
    e = ndimage.binary_erosion(f, structure=ball)
    lab, n = ndimage.label(e, structure=st)
    if n <= 1:
        return f, dict(removed=[])
    vols = np.bincount(lab.ravel()); vols[0] = 0
    main = int(np.argmax(vols))
    remove = [i for i in range(1, n + 1) if i != main and vols[i] >= min_remove_cm3 * 1000]
    if not remove:
        return f, dict(removed=[])
    _, idx = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    nearest = lab[tuple(idx)]
    out = f & ~np.isin(nearest, remove)
    lab2, _ = ndimage.label(out, structure=st)                # keep what stays attached to the cranium
    v2 = np.bincount(lab2.ravel()); v2[0] = 0
    out = lab2 == np.argmax(v2)
    objs = ndimage.find_objects(lab)
    info = dict(removed=[dict(volume_cm3=round(float(vols[i]) / 1000, 1),
                              idx_lo=[s.start for s in objs[i - 1]], idx_hi=[s.stop for s in objs[i - 1]]) for i in remove])
    return out, info


def process_case(nrrd_path: str, out_dir: str, target_faces: int = 80000) -> dict:
    import open3d as o3d
    from scipy import ndimage
    from skimage import measure
    t0 = time.time()
    p = Path(nrrd_path); cid = p.name.split(".")[0]
    m, D, origin = read_mask(p)
    sp = np.linalg.norm(D, axis=1)                           # mm per index step, per axis
    Dn = D / sp[:, None]                                     # unit world direction of each index axis
    f = ndimage.zoom(m.astype(np.float32), sp / 1.0, order=1) > 0.5    # 1 mm grid in index space
    raw_cm3 = float(f.sum()) / 1000
    clean, info = clean_cranium(f)
    v, faces, _, _ = measure.marching_cubes(np.pad(ndimage.gaussian_filter(clean.astype(np.float32), 0.6), 1), 0.5)
    v = origin + (v - 1) @ Dn                                # 1 mm index -> world LPS
    if np.linalg.det(Dn) < 0:
        faces = faces[:, ::-1]
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(faces[:, ::-1].copy()))
    mesh = mesh.simplify_quadric_decimation(target_faces); mesh.compute_vertex_normals()
    out = Path(out_dir); (out / "mesh_1mm").mkdir(parents=True, exist_ok=True); (out / "mask_1mm").mkdir(exist_ok=True)
    o3d.io.write_triangle_mesh(str(out / "mesh_1mm" / f"{cid}.ply"), mesh)
    np.savez_compressed(out / "mask_1mm" / f"{cid}.npz", mask=np.packbits(clean), shape=clean.shape,
                        origin=origin, directions=Dn)
    V = np.asarray(mesh.vertices)
    ext = (V.max(0) - V.min(0))
    return dict(id=cid, src=str(p), native_shape=list(map(int, m.shape)), native_spacing_mm=sp.round(4).tolist(),
                oblique=bool(np.abs(Dn - np.diag(np.diag(Dn))).max() > 1e-3), frame="LPS",
                raw_bone_cm3=round(raw_cm3, 1), clean_bone_cm3=round(float(clean.sum()) / 1000, 1),
                removed=info.get("removed", []), extent_mm=ext.round(1).tolist(),
                bbox_lo=V.min(0).round(1).tolist(), bbox_hi=V.max(0).round(1).tolist(), seconds=round(time.time() - t0, 1))


def mesh_from_mask(npz_path, faces=250000, sigma=0.5):
    """High-quality mesh (LPS) from a stored cleaned 1 mm mask. 80k-face decimation collapsed the
    double vault surface and the thin facial bones (zygomatic arches); 250k keeps them."""
    import open3d as o3d
    from scipy import ndimage
    from skimage import measure
    z = np.load(npz_path)
    m = np.unpackbits(z["mask"])[:int(np.prod(z["shape"]))].reshape(z["shape"]).astype(bool)
    v, f, _, _ = measure.marching_cubes(np.pad(ndimage.gaussian_filter(m.astype(np.float32), sigma), 1), 0.5)
    v = z["origin"] + (v - 1) @ z["directions"]
    if np.linalg.det(z["directions"]) < 0:
        f = f[:, ::-1]
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f[:, ::-1].copy()))
    if faces and len(mesh.triangles) > faces:
        mesh = mesh.simplify_quadric_decimation(faces)
    mesh.compute_vertex_normals()
    return mesh


def _regen_one(npz, out_dir, faces):
    import open3d as o3d
    cid = Path(npz).stem
    o3d.io.write_triangle_mesh(str(Path(out_dir) / f"{cid}.ply"), mesh_from_mask(npz, faces))
    return cid


def regen_meshes(lib="results/05_completare/biblioteca", faces=250000, workers=16):
    out = Path(lib) / "mesh_hq"; out.mkdir(exist_ok=True)
    todo = [p for p in sorted((Path(lib) / "mask_1mm").glob("*.npz")) if not (out / f"{p.stem}.ply").exists()]
    print(f"regenerare {len(todo)} mesh-uri la {faces} fețe")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, _ in enumerate(as_completed([ex.submit(_regen_one, str(p), str(out), faces) for p in todo]), 1):
            if k % 50 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} ({(time.time()-t0)/60:.1f} min)", flush=True)


def build(src="mug500", out="results/05_completare/biblioteca", workers=16, limit=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(src).glob("A*.nrrd"))[:limit]
    meta_path = out / "biblioteca.jsonl"
    done = set()
    if meta_path.exists():
        done = {json.loads(l)["id"] for l in open(meta_path, encoding="utf-8") if l.strip()}
    todo = [f for f in files if f.name.split(".")[0] not in done]
    print(f"{len(files)} cranii, {len(done)} deja procesate, {len(todo)} de procesat, {workers} procese")
    t0 = time.time(); ok = err = 0
    with ProcessPoolExecutor(max_workers=workers) as ex, open(meta_path, "a", encoding="utf-8") as fo:
        futs = {ex.submit(process_case, str(f), str(out)): f for f in todo}
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                r = fu.result(); fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush(); ok += 1
            except Exception:
                err += 1; print("EROARE", futs[fu].name, traceback.format_exc().splitlines()[-1])
            if k % 25 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"  {k}/{len(todo)}  ({el/60:.1f} min, ~{el/k*(len(todo)-k)/60:.1f} min rămase)", flush=True)
    print(f"gata: {ok} ok, {err} erori, {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="mug500")
    ap.add_argument("--out", default="results/05_completare/biblioteca")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--regen-hq", action="store_true", help="regenerează mesh-urile de calitate (250k fețe) din măști")
    a = ap.parse_args()
    if a.regen_hq:
        regen_meshes(a.out, workers=a.workers)
    else:
        build(a.src, a.out, a.workers, a.limit)
