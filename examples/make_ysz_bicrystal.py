"""Write an ideal ZrO2 bicrystal with two sigma-5 (310)[001] tilt boundaries.

It only supplies an input file for the grain-boundary tutorial. The lower grain
is cut along (310) and mirrored. The gap and in-plane shift are chosen so that
no atoms are too close. Nothing is relaxed, so this is not a ground-state boundary.
"""
import sys

import numpy as np
from ase.build import surface
from ase.geometry import get_distances
from ase.io import write
from ase.spacegroup import crystal

NEAREST = {(8, 8): 2.55, (8, 40): 2.21, (40, 40): 3.61}  # distances in the perfect crystal


def closeness(a, b, gap, shift):
    """Smallest distance across the boundary, relative to the perfect crystal."""
    upper = b.positions + [*shift, a.positions[:, 2].max() + gap - b.positions[:, 2].min()]
    d = get_distances(a.positions, upper, cell=a.cell, pbc=[True, True, False])[1]
    ideal = np.array([[NEAREST[tuple(sorted((p, q)))] for q in b.numbers] for p in a.numbers])
    return (d / ideal).min()


def bicrystal(layers=8, repeat=(1, 2), a=5.1):
    bulk = crystal(["Zr", "O"], [(0, 0, 0), (0.25, 0.25, 0.25)], spacegroup=225, cellpar=[a] * 3 + [90] * 3)
    low = surface(bulk, (3, 1, 0), layers, vacuum=None)
    low.positions[:, 2] -= low.positions[:, 2].min()
    assert np.allclose(low.cell[:2, :2], np.diag(low.cell.lengths()[:2]))  # rectangular boundary plane
    high = low.copy()
    high.positions[:, 2] *= -1
    high.positions[:, 2] -= high.positions[:, 2].min()
    size = low.cell.lengths()
    # The second boundary sees the opposite shift, so both must be acceptable.
    for gap in np.arange(0.4, 4.0, 0.1):
        best = max(((min(closeness(low, high, gap, s), closeness(high, low, gap, -s)), tuple(s))
                    for s in (np.array([x, y]) * size[:2] for x in np.arange(0, 1, 0.05) for y in np.arange(0, 1, 0.05))))
        if best[0] >= 0.85:
            break
    thick = np.ptp(low.positions[:, 2])
    high.positions += [*best[1], thick + gap]
    both = low + high
    both.set_cell([*size[:2], 2 * (thick + gap)])
    both.pbc = True
    both.positions[:, 2] += gap / 2
    both.wrap()
    both = both.repeat((*repeat, 1))
    return both, gap, best


if __name__ == "__main__":
    atoms, gap, (close, shift) = bicrystal()
    path = sys.argv[1] if len(sys.argv) > 1 else "ysz_bicrystal.extxyz"
    write(path, atoms[np.argsort(-atoms.numbers, kind="stable")])
    print(f"{path}: {atoms.get_chemical_formula()}, cell {atoms.cell.lengths().round(2)}, boundary planes at 0 and 0.5")
    print(f"gap {gap:.1f} A, shift ({shift[0]:.2f}, {shift[1]:.2f}) A, shortest contact {close:.0%} of the crystal value")
