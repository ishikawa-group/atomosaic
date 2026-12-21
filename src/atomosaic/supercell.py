"""Find supercells in which periodic images are as far apart as possible."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.geometry import minkowski_reduce


@dataclass(frozen=True)
class Supercell:
    cells: int  # number of starting cells
    atoms: int
    distance_A: float  # from an atom to its own nearest periodic image
    matrix: tuple  # pass this to repeat()

    def __str__(self) -> str:
        return f"{self.atoms} atoms ({self.cells} cells), images {self.distance_A:.2f} A apart: repeat({self.matrix})"


def find_supercells(atoms: Atoms, surface: bool, max_atoms: int, multiple: int = 1, every_size: bool = False) -> list[Supercell]:
    """For growing size, every supercell whose images are farther apart than in all smaller ones.

    All supercells of each size are searched. ``multiple`` keeps only sizes that are a multiple of this number.
    With ``every_size`` the best supercell of every size is kept, even when a smaller one is better.
    A slab is repeated in its plane only.
    """
    size = 2 if surface else 3
    most = max_atoms // len(atoms)
    if most < multiple:
        raise ValueError(f"max_atoms={max_atoms} is too small; the smallest possible supercell has {multiple * len(atoms)} atoms.")
    cell = atoms.cell.array[:size]
    content = np.sqrt(np.linalg.det(cell @ cell.T))
    reach = (2 / np.sqrt(3)) ** 0.5 * (most * content) ** 0.5 if surface else 2 ** (1 / 6) * (most * content) ** (1 / 3)  # densest lattice
    steps = np.floor((reach + 1e-6) * np.linalg.norm(np.linalg.pinv(cell), axis=0)).astype(int)
    grid = np.stack(np.meshgrid(*(np.arange(-n, n + 1) for n in steps), indexing="ij"), -1).reshape(-1, size)
    grid = grid[[tuple(v) > (0,) * size for v in grid.tolist()]]  # v and -v are the same translation
    length = np.linalg.norm(grid @ cell, axis=1)
    order = np.argsort(np.round(length, 6), kind="stable")
    order = order[length[order] <= reach + 1e-6]
    grid, length = grid[order], length[order]

    shells = np.split(grid, np.flatnonzero(np.diff(length) > 1e-6) + 1)
    shell_length = [length[k] for k in np.cumsum([0] + [len(s) for s in shells[:-1]])]
    found, best = [], 0.0
    for n in range(multiple, most + 1, multiple):
        left, distance = _sublattices(n, size), 0.0
        for shell, distance in zip(shells, shell_length):
            hit = np.zeros(len(left), bool)
            for v in shell:
                hit |= _contains(left, v)
            if hit.all():  # the last ones have the longest shortest translation
                break
            left = left[~hit]
        if distance > best + 1e-6 or every_size:
            best = max(best, distance)
            choices = [_reduce(h, cell, atoms, size) for h in left[np.argsort([np.triu(h, 1).sum() for h in left], kind="stable")[:40]]]
            matrix = min(choices, key=lambda m: (_skew(m @ cell), np.abs(m).sum()))
            found.append(Supercell(n, n * len(atoms), float(distance), tuple(tuple(int(x) for x in row) for row in _full(matrix))))
    return found


def _sublattices(n: int, size: int) -> np.ndarray:
    """All different supercells of ``n`` cells, as upper triangular matrices (Hermite normal form)."""
    out = []
    for a in (d for d in range(1, n + 1) if n % d == 0):
        if size == 2:
            d = n // a
            out += [((a, b), (0, d)) for b in range(d)]
            continue
        for d in (x for x in range(1, n // a + 1) if n // a % x == 0):
            f = n // a // d
            b, c, e = (g.ravel() for g in np.meshgrid(range(d), range(f), range(f), indexing="ij"))
            block = np.zeros((len(b), 3, 3), int)
            block[:, 0, 0], block[:, 1, 1], block[:, 2, 2] = a, d, f
            block[:, 0, 1], block[:, 0, 2], block[:, 1, 2] = b, c, e
            out.append(block)
    return np.array(out) if size == 2 else np.concatenate(out)


def _contains(h: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Which supercells have ``v`` as a lattice translation."""
    a = h[:, 0, 0]
    ok = np.flatnonzero(v[0] % a == 0)  # few pass each test, so the rest is cheap
    rest = v[None, 1:] - (v[0] // a[ok])[:, None] * h[ok, 0, 1:]
    for k in range(1, len(v)):
        d = h[ok, k, k]
        good = rest[:, 0] % d == 0
        ok, rest, d = ok[good], rest[good], d[good]
        rest = rest[:, 1:] - (rest[:, 0] // d)[:, None] * h[ok, k, k + 1:]
    out = np.zeros(len(h), bool)
    out[ok] = True
    return out


def _reduce(h: np.ndarray, cell: np.ndarray, atoms: Atoms, size: int) -> np.ndarray:
    """The same supercell with short, nearly perpendicular vectors."""
    whole = np.vstack([h @ cell, atoms.cell.array[2:]]) if size == 2 else h @ cell
    change = minkowski_reduce(whole, pbc=[True, True, size == 3])[1][:size, :size]
    m = change @ h
    if np.linalg.det(m) < 0:
        m = -m if size == 3 else m[::-1]
    for flip in ([1, 1], [-1, -1]) if size == 2 else ([1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]):  # prefer positive numbers
        turned = np.array(flip)[:, None] * m
        if np.trace(turned) > np.trace(m):
            m = turned
    return m


def _skew(cell: np.ndarray) -> float:
    unit = cell / np.linalg.norm(cell, axis=1)[:, None]
    return round(float(np.abs(unit @ unit.T - np.eye(len(unit))).sum()), 6)


def _full(m: np.ndarray) -> np.ndarray:
    if len(m) == 3:
        return m
    out = np.eye(3, dtype=int)
    out[:2, :2] = m
    return out
