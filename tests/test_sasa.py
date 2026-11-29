"""Shrake-Rupley sanity checks.

The single-atom case has a closed-form answer, so it pins the implementation
without needing a reference structure: a lone carbon (vdW 1.70 A) with a
1.4 A probe has SASA = 4*pi*(1.70+1.4)^2 = 120.76 A^2.
This is the check that was run before trusting any of the KRAS G12D numbers.
"""
import sys
import pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from hotspots_pmhc import shrake_rupley, sphere_points


def test_single_atom_matches_closed_form():
    area = shrake_rupley(np.array([[0.0, 0.0, 0.0]]), np.array([1.70]),
                         probe=1.4, n_points=960)[0]
    assert abs(area - 120.76) < 0.01


def test_fully_buried_atom_has_no_area():
    # one atom at the origin, six large neighbours packed around it
    coords = [[0.0, 0.0, 0.0]]
    radii = [1.70]
    for axis in range(3):
        for sign in (+1, -1):
            v = [0.0, 0.0, 0.0]
            v[axis] = sign * 1.0
            coords.append(v)
            radii.append(5.0)
    areas = shrake_rupley(np.array(coords), np.array(radii), probe=1.4, n_points=960)
    assert areas[0] == 0.0


def test_sphere_points_are_unit_vectors():
    pts = sphere_points(500)
    assert pts.shape == (500, 3)
    assert np.allclose(np.linalg.norm(pts, axis=1), 1.0)
