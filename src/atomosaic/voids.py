"""Find empty places in a structure, for use as interstitial sites."""
from __future__ import annotations

import numpy as np
from scipy.spatial import Voronoi, cKDTree

EMPTY = "X"  # ASE's symbol for a place without an atom


def find_voids(parent, min_distance: float, merge: float = 0.3) -> np.ndarray:
    """Points that are farthest from all atoms around them, at least ``min_distance`` from any atom.

    They are corners of the Voronoi cells, so in fcc they are the octahedral and tetrahedral sites.
    This is geometry only; it does not say where an atom is stable. In a slab only points between
    the lowest and the highest atom are used.
    """
    atoms = parent.atoms
    cell, inverse = atoms.cell.array, np.linalg.inv(atoms.cell.array)
    height = 1 / np.linalg.norm(inverse, axis=0)  # distance between opposite faces of the cell
    margin = 8.0 / height
    reach = [range(-int(np.ceil(m)), int(np.ceil(m)) + 1) if periodic else (0,) for m, periodic in zip(margin, atoms.pbc)]
    shifts = np.array([(i, j, k) for i in reach[0] for j in reach[1] for k in reach[2]])
    frac = (atoms.positions @ inverse)[None] + shifts[:, None]
    frac = frac.reshape(-1, 3)
    inside = (~atoms.pbc | ((frac > -margin) & (frac < 1 + margin))).all(axis=1)
    cloud = frac[inside] @ cell
    if len(cloud) < 5 or np.linalg.matrix_rank(cloud - cloud[0], tol=1e-3) < 3:
        return np.empty((0, 3))
    corners = Voronoi(cloud).vertices
    f = corners @ inverse
    near = (~atoms.pbc | ((f > -1e-6) & (f < 1 - 1e-6))).all(axis=1)
    if parent.surface:
        h = corners @ parent.normal
        near &= (h > parent.heights.min()) & (h < parent.heights.max())
    corners = corners[near]
    if len(corners) == 0:
        return corners
    gap = cKDTree(cloud).query(corners)[0]
    # Equal voids are numbered by their place, because rounding differs between machines.
    place = np.round(corners @ inverse, 4) + 0.0
    order = [int(k) for k in np.lexsort((*place.T[::-1], -np.round(gap, 4))) if gap[k] >= min_distance - 1e-6]
    kept: list[np.ndarray] = []
    for k in order:
        if kept:
            d = (np.array(kept) - corners[k]) @ inverse
            d -= np.where(atoms.pbc, np.round(d), 0)
            if np.linalg.norm(d @ cell, axis=1).min() < merge:
                continue
        kept.append(corners[k])
    return np.array(kept).reshape(-1, 3)
