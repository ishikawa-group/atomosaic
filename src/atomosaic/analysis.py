"""Simple structure analysis: radial distribution, coordination numbers and bond angles. Useful for amorphous layers."""
from __future__ import annotations

from collections import Counter

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list


def _pick(atoms: Atoms, element: str | None) -> np.ndarray:
    symbols = np.array(atoms.get_chemical_symbols())
    chosen = np.ones(len(atoms), bool) if element is None else symbols == element
    if not chosen.any():
        raise ValueError(f"The structure contains no {element}.")
    return chosen


def rdf(atoms: Atoms, a: str | None = None, b: str | None = None, r_max: float = 8.0, bins: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """Radial distribution function g(r) of ``b`` around ``a`` (all atoms if None): ``(r, g)``.

    For a periodic cell, ``r_max`` should be below half of the shortest cell height. Slabs count the vacuum as volume.
    """
    first, second = _pick(atoms, a), _pick(atoms, b)
    i, j, d = neighbor_list("ijd", atoms, r_max)
    keep = first[i] & second[j]
    edges = np.linspace(0, r_max, bins + 1)
    counts = np.histogram(d[keep], edges)[0]
    shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    volume = abs(atoms.cell.volume) if abs(atoms.cell.volume) > 1e-6 else 4 / 3 * np.pi * r_max ** 3
    density = second.sum() / volume
    g = counts / (first.sum() * density * shell)
    return (edges[1:] + edges[:-1]) / 2, g


def coordination_numbers(atoms: Atoms, center: str, neighbor: str, cutoff: float) -> dict[int, int]:
    """How many ``center`` atoms have 0, 1, 2 ... ``neighbor`` atoms within ``cutoff`` angstrom."""
    first, second = _pick(atoms, center), _pick(atoms, neighbor)
    i, j = neighbor_list("ij", atoms, cutoff)
    count = np.bincount(i[first[i] & second[j]], minlength=len(atoms))
    return dict(sorted(Counter(count[first].tolist()).items()))


def bond_angles(atoms: Atoms, center: str, neighbor: str, cutoff: float) -> np.ndarray:
    """All ``neighbor``-``center``-``neighbor`` angles in degrees, for neighbours within ``cutoff``."""
    first, second = _pick(atoms, center), _pick(atoms, neighbor)
    i, j, vec = neighbor_list("ijD", atoms, cutoff)
    keep = first[i] & second[j]
    out = []
    for k in np.flatnonzero(first):
        v = vec[keep & (i == k)]
        if len(v) < 2:
            continue
        unit = v / np.linalg.norm(v, axis=1)[:, None]
        cos = unit @ unit.T
        out.append(np.degrees(np.arccos(np.clip(cos[np.triu_indices(len(v), 1)], -1, 1))))
    return np.concatenate(out) if out else np.array([])


def nanoparticle(bulk: Atoms, radius_A: float, vacuum_A: float = 10.0, stoichiometric: bool = True, center: int = 0) -> Atoms:
    """A roughly spherical particle cut from a crystal, in a box with ``vacuum_A`` on every side.

    It is centred on atom ``center`` of ``bulk``. With ``stoichiometric=True`` atoms of elements in excess are removed,
    the least coordinated and outermost first, until the particle has the composition of the crystal. The shape is not
    a Wulff shape and nothing is relaxed.
    """
    if radius_A <= 0 or vacuum_A < 0:
        raise ValueError("radius_A must be positive and vacuum_A must not be negative.")
    heights = abs(bulk.cell.volume) / np.linalg.norm(np.cross(bulk.cell[[1, 2, 0]], bulk.cell[[2, 0, 1]]), axis=1)
    n = np.ceil(radius_A / heights).astype(int) + 1
    big = bulk.repeat(2 * n + 1)
    middle = bulk.positions[center] + n @ bulk.cell.array
    keep = np.linalg.norm(big.positions - middle, axis=1) <= radius_A + 1e-6
    ball = big[keep]
    if len(ball) == 0:
        raise ValueError("The radius is too small to hold an atom.")
    ball.positions -= middle
    if stoichiometric:
        ball = _balance(ball, bulk)
    ball.positions -= ball.positions.min(axis=0)
    ball.set_cell(np.ptp(ball.positions, axis=0) + 2 * vacuum_A + 1e-3)
    ball.positions += vacuum_A
    ball.pbc = True
    return ball


def _balance(ball: Atoms, bulk: Atoms) -> Atoms:
    from math import gcd
    from functools import reduce
    unit = Counter(bulk.get_chemical_symbols())
    g = reduce(gcd, unit.values())
    unit = {s: n // g for s, n in unit.items()}
    have = Counter(ball.get_chemical_symbols())
    units = min(have.get(s, 0) // n for s, n in unit.items())
    if units == 0:
        raise ValueError("The particle is too small to hold one formula unit.")
    symbols = np.array(ball.get_chemical_symbols())
    i = neighbor_list("i", ball, 3.2)
    count = np.bincount(i, minlength=len(ball))
    distance = np.linalg.norm(ball.positions, axis=1)
    drop = []
    for s, n in unit.items():
        extra = have[s] - units * n
        mine = np.flatnonzero(symbols == s)
        drop += mine[np.lexsort((-distance[mine], count[mine]))][:extra].tolist()
    return ball[[k for k in range(len(ball)) if k not in set(drop)]]
