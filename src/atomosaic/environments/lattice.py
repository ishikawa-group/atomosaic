"""The repeat lattice of a host, and every smaller cell that fits it."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from scipy.spatial import cKDTree

from ..parent import Parent


def row_form(rows) -> np.ndarray:
    """Upper triangular basis of the lattice spanned by integer rows (Hermite form)."""
    rows = [[int(v) for v in row] for row in rows]
    out = []
    for column in range(len(rows[0])):
        while len(busy := [r for r in rows if r[column]]) > 1:
            least = min(busy, key=lambda r: abs(r[column]))
            for r in busy:
                if r is not least:
                    factor = r[column] // least[column]
                    r[:] = [a - factor * b for a, b in zip(r, least)]
        rows.remove(busy[0])
        out.append([v if busy[0][column] > 0 else -v for v in busy[0]])
    return np.array(out)


def cell_index(n: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Number of the place of every integer point ``n`` inside ``cell``. Points that differ by a cell vector get the same number."""
    n, index = np.array(n), 0
    for k, row in enumerate(cell):
        n -= (n[:, k] // row[k])[:, None] * row
        index = index * row[k] + n[:, k]
    return index


def all_cells(size: int, dimensions: int) -> Iterator[np.ndarray]:
    """Every different cell made of ``size`` smallest cells, each exactly once."""
    for a in range(1, size + 1):
        if size % a:
            continue
        if dimensions == 2:
            for b in range(size // a):
                yield np.array([[a, b], [0, size // a]])
            continue
        for d in range(1, size // a + 1):
            if (size // a) % d == 0:
                f = size // a // d
                for b in range(d):
                    for c in range(f):
                        for e in range(f):
                            yield np.array([[a, b, c], [0, d, e], [0, 0, f]])


class HostLattice:
    """Sites of a parent as (kind, whole-number position). A slab repeats in its plane only."""

    def __init__(self, parent: Parent, tolerance: float = 0.01):
        self.parent, self.dimensions = parent, 2 if parent.surface else 3
        cell, d = parent.atoms.cell.array, self.dimensions
        shifts, images = self._translations(tolerance)
        self.cells = len(shifts)
        if self.cells == 1:
            raise ValueError("The host has no repeat unit smaller than its cell, so no smaller cell can continue it. "
                             "Distorted and amorphous hosts cannot be reduced.")
        whole = np.round(shifts[:, :d] * self.cells).astype(int)  # a shift repeated ``cells`` times is a cell vector
        basis = row_form([*(np.eye(d, dtype=int) * self.cells), *whole])
        self.vectors = cell.copy()
        self.vectors[:d] = basis / self.cells @ cell[:d]
        self.inverse = np.linalg.inv(self.vectors)
        self.large = row_form(np.round(np.linalg.inv(basis) * self.cells).astype(int))

        self.kind = np.full(len(parent), -1)
        self.origins = []
        for i in range(len(parent)):
            if self.kind[i] < 0:
                self.kind[images[:, i]] = len(self.origins)
                self.origins.append(parent.atoms.positions[i])
        self.origins = np.array(self.origins)
        self.places = self.whole(parent.atoms.positions, self.kind)
        self.table = np.empty((len(self.origins), self.cells), int)
        self.table[self.kind, cell_index(self.places, self.large)] = np.arange(len(parent))

    def whole(self, positions, kind) -> np.ndarray:
        """Whole-number position of points that lie on sites of the given kinds."""
        return np.round((positions - self.origins[kind]) @ self.inverse)[:, :self.dimensions].astype(int)

    def _translations(self, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
        atoms = self.parent.atoms
        cell, scaled = atoms.cell.array, atoms.get_scaled_positions(wrap=False)
        symbols = self.parent.symbols
        parts = atoms.arrays.get("part", np.zeros(len(atoms)))
        _, label = np.unique([f"{s} {p}" for s, p in zip(symbols, parts)], return_inverse=True)
        rare = np.flatnonzero(label == np.argmin(np.bincount(label)))
        frac = scaled % 1.0
        frac[frac >= 1.0] = 0.0
        tree = cKDTree(frac, boxsize=1.0)
        reach = tolerance / np.linalg.norm(cell, axis=1).min()
        shifts, images = [], []
        for j in rare:
            shift = scaled[j] - scaled[rare[0]]
            if self.parent.surface:
                if abs(shift[2]) > reach:
                    continue
                shift[2] = 0.0
            moved = (scaled + shift) % 1.0
            moved[moved >= 1.0] = 0.0
            gap, index = tree.query(moved, distance_upper_bound=reach)
            if np.isfinite(gap).all() and (label[index] == label).all():
                shifts.append(shift)
                images.append(index)
        return np.array(shifts), np.array(images)
