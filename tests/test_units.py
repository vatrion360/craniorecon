import numpy as np
import open3d as o3d
import pytest

from craniorecon.session import detect_units, mesh_diagonal, unit_scale


def box(size):
    return o3d.geometry.TriangleMesh.create_box(size, size, size)


@pytest.mark.parametrize("diag,factor", [(220.0, 1.0), (0.22, 1000.0)])
def test_unambiguous(diag, factor):
    f, cands = detect_units(diag)
    assert f == factor and cands == [factor]


def test_ambiguous_asks():
    f, cands = detect_units(30.0)          # a 30 mm fragment, or a 300 mm skull in cm
    assert f is None and cands == [1.0, 10.0]


def test_nothing_plausible():
    f, cands = detect_units(5000.0)
    assert f is None and cands == []


def test_mesh_diagonal_and_scale():
    m = box(0.12)                           # a skull-sized box written in metres
    assert mesh_diagonal(m) == pytest.approx(0.12 * np.sqrt(3))
    assert unit_scale(m) == 1000.0
    assert unit_scale(box(30.0 / np.sqrt(3))) == 10.0   # ambiguous: the reading closest to a ~220 mm skull
