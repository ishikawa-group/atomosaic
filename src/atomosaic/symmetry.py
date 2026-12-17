"""Remove symmetry copies, using only operations that respect every region."""
from __future__ import annotations

import numpy as np
import spglib
from scipy.spatial import cKDTree

from .parent import Parent
from .solver import Occupancy, Problem


class SiteSymmetry:
    """Site permutations that keep the cell, all regions and (for slabs) both sides."""

    def __init__(self, parent: Parent, problem: Problem, tolerance: float = 0.01, distinguish_sides: bool = True):
        areas = [area for rule in problem.counts for _, area, _, _ in rule.terms]
        tags: dict[tuple, int] = {}
        kinds = [tags.setdefault((parent.symbols[i], *(i in a for a in areas)), len(tags)) for i in range(len(parent))]
        cell = parent.atoms.cell.array
        scaled = parent.atoms.get_scaled_positions(wrap=False)
        found = spglib.get_symmetry((cell, scaled, kinds), symprec=tolerance)
        identity = np.arange(len(parent))
        rows = [identity]
        if found is not None:
            frac = scaled % 1.0
            frac[frac >= 1.0] = 0.0
            tree = cKDTree(frac, boxsize=1.0)
            reach = 5 * tolerance / np.linalg.norm(cell, axis=1).min()
            for rotation, shift in zip(found["rotations"], found["translations"]):
                # Rotations of a slab must not mix the surface plane with the vacuum direction.
                if parent.surface and (rotation[2, 0] or rotation[2, 1] or (distinguish_sides and rotation[2, 2] < 0)):
                    continue
                image = (scaled @ rotation.T + shift) % 1.0
                image[image >= 1.0] = 0.0
                gap, index = tree.query(image)
                if gap.max() < reach and len(np.unique(index)) == len(index):
                    rows.append(index)
        self.permutations = np.unique(np.array(rows), axis=0)
        self.species = sorted(problem.eligible)

    def __len__(self) -> int:
        return len(self.permutations)

    def images(self, occupancy: Occupancy) -> np.ndarray:
        """All distinct symmetry copies, as one row of species codes per copy."""
        labels = np.zeros(self.permutations.shape[1], dtype=np.uint8)
        for species, site in occupancy:
            labels[site] = self.species.index(species) + 1
        return np.unique(labels[self.permutations], axis=0)  # sorted, so row 0 is canonical

    def key(self, occupancy: Occupancy, adsorbates: list[tuple[str, tuple[int, ...]]]) -> tuple:
        """Same value for symmetry copies of the defects together with the sites of the adsorbates."""
        items = [((s,), (i,)) for s, i in occupancy] + [((name, "*"), sites) for name, sites in adsorbates]
        return min(tuple(sorted((name, tuple(sorted(int(p[i]) for i in sites))) for name, sites in items)) for p in self.permutations)

    def occupancies(self, rows: np.ndarray) -> list[Occupancy]:
        return [frozenset((self.species[row[i] - 1], int(i)) for i in np.flatnonzero(row)) for row in rows]


class SideSwap:
    """An operation that exchanges the two faces of a slab and is its own inverse."""

    def __init__(self, parent: Parent, areas: list, tolerance: float = 0.01):
        cell = parent.atoms.cell.array
        scaled = parent.atoms.get_scaled_positions(wrap=False)
        found = spglib.get_symmetry((cell, scaled, parent.atoms.numbers), symprec=tolerance)
        tree = cKDTree(_fold(scaled), boxsize=1.0)
        reach = 5 * tolerance / np.linalg.norm(cell, axis=1).min()
        best = None
        for rotation, shift in zip(found["rotations"], found["translations"]) if found is not None else ():
            if rotation[2, 2] != -1 or rotation[2, 0] or rotation[2, 1]:
                continue
            gap, image = tree.query(_fold(scaled @ rotation.T + shift))
            if gap.max() > reach or (image[image] != np.arange(len(image))).any():
                continue
            if any(frozenset(image[list(a)].tolist()) != frozenset(a) for a in areas if a):
                continue
            alone = sum(int(image[i] == i) for a in areas for i in a)  # prefer no site on the middle plane
            if best is None or alone < best[0]:
                best = (alone, image, rotation, shift)
        if best is None:
            raise ValueError("No operation exchanges the two faces and keeps all regions. Use a slab with equal faces "
                             "(see terminations()) and choose the same region on both sides.")
        _, self.image, self._rotation, self._shift = best
        self._cell, self._inverse, self._parent = cell, np.linalg.inv(cell), parent

    def move(self, position, site: int) -> np.ndarray:
        """Image of a point that belongs to ``site``, placed next to the image of that site."""
        own = np.asarray(position) - self._parent.atoms.positions[site]
        turned = (own @ self._inverse) @ self._rotation.T @ self._cell
        return self._parent.atoms.positions[self.image[site]] + turned


def _fold(frac: np.ndarray) -> np.ndarray:
    out = frac % 1.0
    out[out >= 1.0] = 0.0
    return out
