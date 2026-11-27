"""Off-screen renders of meshes in standard anatomical views (RAS frame)."""
from __future__ import annotations

import numpy as np
import open3d as o3d
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VIEWS6 = [("Anterior", (0, 1, 0), (0, 0, 1)), ("Stânga", (-1, 0, 0), (0, 0, 1)), ("Dreapta", (1, 0, 0), (0, 0, 1)),
          ("Superior", (0, 0, 1), (0, 1, 0)), ("Inferior", (0, 0, -1), (0, 1, 0)), ("Posterior", (0, -1, 0), (0, 0, 1))]


def actor(mesh: o3d.geometry.TriangleMesh, color=(0.92, 0.88, 0.78), vertex_colors: np.ndarray | None = None,
          opacity: float = 1.0) -> vtk.vtkActor:
    V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles)
    pts = vtk.vtkPoints(); pts.SetData(numpy_to_vtk(V.astype(np.float32), deep=True))
    cells = vtk.vtkCellArray()
    cells.SetCells(len(F), numpy_to_vtkIdTypeArray(np.hstack([np.full((len(F), 1), 3), F]).astype(np.int64).ravel(), deep=True))
    pd = vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetPolys(cells)
    if vertex_colors is not None:
        ca = numpy_to_vtk((np.clip(vertex_colors, 0, 1) * 255).astype(np.uint8), deep=True); ca.SetName("c")
        pd.GetPointData().SetScalars(ca)
    nr = vtk.vtkPolyDataNormals(); nr.SetInputData(pd); nr.SetFeatureAngle(90); nr.Update()
    mp = vtk.vtkPolyDataMapper(); mp.SetInputConnection(nr.GetOutputPort())
    if vertex_colors is not None:
        mp.SetColorModeToDirectScalars()
    else:
        mp.ScalarVisibilityOff()
    a = vtk.vtkActor(); a.SetMapper(mp)
    if vertex_colors is None:
        a.GetProperty().SetColor(*color)
    a.GetProperty().SetOpacity(opacity)
    return a


def sphere(p, color=(1, 0, 0), r=2.5) -> vtk.vtkActor:
    s = o3d.geometry.TriangleMesh.create_sphere(r); s.translate(np.asarray(p, float)); s.compute_vertex_normals()
    return actor(s, color)


def render_views(actors, out_png: str, title: str = "", views=VIEWS6, size: int = 800, zoom: float = 1.3,
                 focus=None, distance=None):
    ren = vtk.vtkRenderer(); ren.SetBackground(1, 1, 1)
    for a in actors:
        ren.AddActor(a)
    rw = vtk.vtkRenderWindow(); rw.SetOffScreenRendering(1); rw.AddRenderer(ren); rw.SetSize(size, size)
    b = np.array(actors[0].GetBounds()).reshape(3, 2)
    c = b.mean(1) if focus is None else np.asarray(focus, float)
    imgs = []
    for name, dv, up in views:
        cam = ren.GetActiveCamera()
        dv = np.asarray(dv, float) / np.linalg.norm(dv)
        cam.SetFocalPoint(*c); cam.SetPosition(*(c + dv * (distance or 700))); cam.SetViewUp(*up)
        if distance is None:
            ren.ResetCamera(); cam.Zoom(zoom)
        else:
            cam.SetViewAngle(30); ren.ResetCameraClippingRange()
        rw.Render()
        w = vtk.vtkWindowToImageFilter(); w.SetInput(rw); w.Update()
        im = w.GetOutput(); di = im.GetDimensions()
        imgs.append((name, vtk_to_numpy(im.GetPointData().GetScalars()).reshape(di[1], di[0], -1)[::-1]))
    cols = 3; rows = int(np.ceil(len(imgs) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows + 0.5))
    for ax in np.atleast_1d(axs).ravel():
        ax.axis("off")
    for ax, (t, i) in zip(np.atleast_1d(axs).ravel(), imgs):
        ax.imshow(i); ax.set_title(t, fontsize=13)
    plt.suptitle(title, fontsize=14); plt.tight_layout()
    _save_fig(fig, out_png)
    plt.close(fig)
    return out_png


def _save_fig(fig, out_png, dpi=70, tries=5):
    """Save via a temp file + atomic replace; retry if a viewer holds the file briefly."""
    import os, time
    tmp = str(out_png) + ".tmp.png"
    fig.savefig(tmp, dpi=dpi)
    for i in range(tries):
        try:
            os.replace(tmp, out_png)
            return
        except OSError:
            time.sleep(1.0 + i)
    alt = str(out_png).replace(".png", f"_{int(time.time())}.png")
    os.replace(tmp, alt)
    print(f"  atenție: {out_png} era blocat; salvat ca {alt}")
