"""Grain boundaries made by mirroring a crystal across a lattice plane (symmetric tilt boundaries).

The two grains are cut from the perfect crystal and put together with a gap and an in-plane shift chosen so that
no atoms come too close. Nothing is relaxed, so the result is a starting structure, not a ground-state boundary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations, product
from math import gcd

import numpy as np
from ase import Atoms
from ase.build import surface as ase_surface
from ase.geometry import find_mic


@dataclass(frozen=True)
class Bicrystal:
    atoms: Atoms = field(repr=False)
    plane: tuple  # Miller indices of the boundary plane
    sigma: int | None  # coincidence number, for cubic crystals only
    angle_deg: float | None  # misorientation of the grains, for cubic crystals only
    axis: tuple | None  # its rotation axis
    gap_A: float  # added between the grains
    shift_A: tuple  # in-plane shift of the upper grain
    contact: float  # shortest contact across a boundary, relative to the same pair in the crystal
    boundaries: tuple = (0.0, 0.5)  # positions along c; use Region.near_plane or Region.grain_boundaries

    def __str__(self) -> str:
        what = f"sigma {self.sigma}, {self.angle_deg:.2f} deg about {list(self.axis)}" if self.sigma else "not a cubic crystal"
        return (f"({' '.join(map(str, self.plane))}) mirror boundary, {what}; {len(self.atoms)} atoms; gap {self.gap_A:.2f} A, "
                f"shift ({self.shift_A[0]:.2f}, {self.shift_A[1]:.2f}) A, closest contact {self.contact:.0%} of the crystal value")


def _nearest(bulk: Atoms) -> dict[tuple[int, int], float]:
    """Shortest distance of every pair of elements in the perfect crystal."""
    big = bulk.repeat(2)
    d = big.get_all_distances(mic=True)
    out = {}
    for a, b in product(set(bulk.numbers.tolist()), repeat=2):
        block = d[np.ix_(big.numbers == a, big.numbers == b)]
        out[a, b] = float(block[block > 1e-3].min())
    return out


def _cubic(bulk: Atoms) -> bool:
    lengths, angles = bulk.cell.lengths(), bulk.cell.angles()
    return bool(np.allclose(lengths, lengths[0], atol=1e-3) and np.allclose(angles, 90, atol=1e-2))


def _cubic_rotations() -> list[np.ndarray]:
    out = []
    for order in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            for row, (col, s) in enumerate(zip(order, signs)):
                m[row, col] = s
            if np.linalg.det(m) > 0:
                out.append(m)
    return out


def misorientation(plane) -> tuple[int, float, tuple]:
    """Sigma, smallest misorientation angle and its axis of a mirror boundary on ``plane`` in a cubic crystal."""
    n = np.array(plane, float)
    sigma = int(round(n @ n))
    while sigma % 2 == 0:
        sigma //= 2
    n /= np.linalg.norm(n)
    turn = 2 * np.outer(n, n) - np.eye(3)  # 180 degrees about the normal relates the two grains
    best = None
    for s in _cubic_rotations():
        r = s @ turn
        angle = np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))
        if best is None or angle < best[0] - 1e-6:
            best = (angle, r)
    angle, r = best
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if np.linalg.norm(axis) < 1e-6:  # 180 degrees: the axis is the eigenvector with eigenvalue 1
        w, v = np.linalg.eigh((r + r.T) / 2)
        axis = v[:, np.argmax(w)]
    axis = axis / np.abs(axis[np.abs(axis) > 1e-6]).min()
    whole = np.round(axis).astype(int)
    if np.allclose(axis, whole, atol=1e-3):
        g = gcd(*map(abs, whole.tolist()))
        axis = whole // max(g, 1)
        if sum(axis) < 0 or (sum(axis) == 0 and (axis < 0).any()):
            axis = -axis
        axis = tuple(int(x) for x in axis)
    else:
        axis = tuple(round(float(x), 3) for x in axis)
    return sigma, float(angle), axis


def _scan(low: Atoms, high: Atoms, nearest, grid: int, gaps: np.ndarray, reach: float = 4.0) -> np.ndarray:
    """Closest contact relative to the crystal, for every shift on a grid and every gap; both boundaries count."""
    size = low.cell.array[:2, :2]
    top = low.positions[:, 2] > low.positions[:, 2].max() - reach
    bottom = high.positions[:, 2] < high.positions[:, 2].min() + reach
    a, b = low.positions[top], high.positions[bottom] - [0, 0, high.positions[:, 2].min()]
    a = a - [0, 0, low.positions[:, 2].max()]
    ideal = np.array([[nearest[p, q] for q in high.numbers[bottom]] for p in low.numbers[top]])
    # the second boundary: bottom of the lower grain under the top of the upper grain, with the opposite shift
    top2 = high.positions[:, 2] > high.positions[:, 2].max() - reach
    bottom2 = low.positions[:, 2] < low.positions[:, 2].min() + reach
    a2 = high.positions[top2] - [0, 0, high.positions[:, 2].max()]
    b2 = low.positions[bottom2] - [0, 0, low.positions[:, 2].min()]
    ideal2 = np.array([[nearest[p, q] for q in low.numbers[bottom2]] for p in high.numbers[top2]])
    cell = np.zeros((3, 3))
    cell[:2, :2] = size
    cell[2, 2] = 1.0
    out = np.zeros((grid, grid, len(gaps)))
    for i in range(grid):
        for j in range(grid):
            shift = np.array([i / grid, j / grid]) @ size
            for k, (x, y, ref, sign) in enumerate(((a, b, ideal, 1), (a2, b2, ideal2, -1))):
                step = y[None, :, :2] + sign * shift - x[:, None, :2]
                flat = find_mic(np.concatenate([step.reshape(-1, 2), np.zeros((step.size // 2, 1))], axis=1), cell, [True, True, False])[0]
                dxy2 = (flat[:, :2] ** 2).sum(axis=1).reshape(step.shape[:2])
                dz = y[None, :, 2] - x[:, None, 2]
                ratio = np.sqrt(dxy2[..., None] + (dz[..., None] + gaps) ** 2) / ref[..., None]
                worst = ratio.min(axis=(0, 1))
                out[i, j] = worst if k == 0 else np.minimum(out[i, j], worst)
    return out


def mirror_boundaries(bulk: Atoms, plane, layers: int, repeat_xy=(1, 1), n: int = 1, min_contact: float = 0.85, grid: int = 20,
                      gaps=None) -> list[Bicrystal]:
    """Periodic bicrystals with two mirror boundaries on ``plane``, at 0 and 0.5 along c.

    ``layers`` is the thickness of each grain in repeats of the ``plane``. For every in-plane shift on a ``grid`` x ``grid``
    mesh, the smallest gap is found at which no contact is shorter than ``min_contact`` times the same contact in the
    crystal. The ``n`` densest results with different shifts are returned, densest first.
    """
    if layers < 1 or n < 1:
        raise ValueError("layers and n must be at least 1.")
    plane = tuple(int(x) for x in plane)
    gaps = np.arange(0.2, 4.01, 0.05) if gaps is None else np.asarray(gaps, float)
    low = ase_surface(bulk, plane, layers, vacuum=None, periodic=True)
    if np.abs(low.cell.array[:2, 2]).max() > 1e-6:
        raise ValueError("The boundary plane does not lie in the a-b plane of the cut. Use the conventional cell.")
    low.positions[:, 2] -= low.positions[:, 2].min()
    high = low.copy()
    high.positions[:, 2] *= -1
    high.positions[:, 2] -= high.positions[:, 2].min()
    contact = _scan(low, high, _nearest(bulk), grid, gaps)
    ok = contact >= min_contact
    if not ok.any():
        raise ValueError(f"No shift and gap up to {gaps[-1]:g} A keeps all contacts above {min_contact:.0%}. Lower min_contact.")
    first = np.where(ok.any(axis=2), ok.argmax(axis=2), len(gaps))
    order = sorted((first[i, j], -contact[i, j, first[i, j]], i, j) for i in range(grid) for j in range(grid) if first[i, j] < len(gaps))
    sigma, angle, axis = misorientation(plane) if _cubic(bulk) else (None, None, None)
    size, thick, out, seen = low.cell.array[:2, :2], np.ptp(low.positions[:, 2]), [], set()
    for g, _, i, j in order:
        shift = np.array([i / grid, j / grid]) @ size
        gap = float(gaps[g])
        top = high.copy()
        top.positions += [*shift, thick + gap]
        both = low + top
        both.set_cell([[*size[0], 0], [*size[1], 0], [0, 0, 2 * (thick + gap)]])
        both.pbc = True
        both.positions[:, 2] += gap / 2
        both.set_array("part", np.array(["lower"] * len(low) + ["upper"] * len(top)))
        both.wrap()
        key = _look(both)
        if key in seen:  # the same boundary, shifted by a translation of the crystal
            continue
        seen.add(key)
        both = both.repeat((*repeat_xy, 1))
        out.append(Bicrystal(both, plane, sigma, None if angle is None else round(angle, 4), axis, gap, tuple(float(x) for x in shift),
                             float(contact[i, j, g])))
        if len(out) == n:
            break
    return out


def _look(both: Atoms, reach: float = 3.5) -> tuple:
    """Distances across the boundaries, which are equal for boundaries that differ only by a crystal translation."""
    from ase.neighborlist import neighbor_list
    i, j, d = neighbor_list("ijd", both, reach)
    part = both.arrays["part"]
    cross = (part[i] != part[j]) & (i < j)
    return tuple(sorted(zip(both.numbers[i[cross]].tolist(), both.numbers[j[cross]].tolist(), np.round(d[cross] / 0.05).astype(int).tolist())))
