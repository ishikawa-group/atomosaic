"""Recognise the defects of a finished structure by comparing it with its perfect host."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from ase.io import read
from ase.neighborlist import neighbor_list
from scipy.optimize import linear_sum_assignment

from ..configuration import PROTON, Configuration, vacancy
from ..protons import BOND, overlap
from .reduce import _charge
from .transfer import _target


@dataclass(frozen=True)
class Identified:
    """``configuration`` has the same defects on the ideal sites of the host."""
    configuration: Configuration
    site_ids: tuple[int, ...] = field(repr=False)  # host site of every atom; a proton has that of its oxygen, a left-out atom -1
    left_out: tuple[int, ...]  # atoms that are not on a host site, such as adsorbed water
    largest_shift_A: float  # how far the atoms are from their ideal sites
    strain: float  # largest change of a cell vector between file and host
    close_protons: dict[int, float]  # site of a proton that is too near to another atom: by how much, in angstrom


def identify(structure, host, tolerance_A: float = 1.2, leave_out: bool = False, oxidation_states: dict[str, int] | None = None) -> Identified:
    """Find dopants, vacancies and protons in a structure from a file or another program, relaxed or not.

    - ``structure`` is a file or ASE atoms. ``host`` is a builder or parent of the perfect crystal or slab in the same supercell.
      Order, origin and a small strain do not matter; an exchange of the cell vectors does.
    - Every atom must lie within ``tolerance_A`` of a host site. A hydrogen belongs to the nearest oxygen.
    - Other atoms, such as adsorbed water, are an error. With ``leave_out=True`` they are dropped and listed.
    - ``close_protons`` lists protons that are much nearer to another atom than in a new structure. Look at them before a simulation.
    - Relaxed shifts are not kept. Only the kind and place of each defect and the direction of O-H bonds are.
    """
    atoms = structure.copy() if isinstance(structure, Atoms) else read(structure)
    parent, _, _ = _target(host)
    cell, periodic = parent.atoms.cell.array, parent.atoms.pbc
    sides = 2 if parent.surface else 3
    strain = float(np.abs(np.linalg.norm(atoms.cell.array[:sides] - cell[:sides], axis=1) / np.linalg.norm(cell[:sides], axis=1)).max())
    if strain > 0.1:
        raise ValueError(f"The cell of the structure {atoms.cell.lengths().round(2).tolist()} is not that of the host "
                         f"{parent.atoms.cell.lengths().round(2).tolist()}. Repeat the host to the same supercell first.")
    new = np.vstack([cell[:sides], atoms.cell.array[sides:]])
    atoms.set_cell(new, scale_atoms=True)

    symbols = np.array(atoms.get_chemical_symbols())
    heavy = np.flatnonzero(symbols != PROTON)
    shift = _origin(atoms.positions[heavy], symbols[heavy], parent)
    site, gaps, vectors = _assign(atoms.positions[heavy] + shift, symbols[heavy], parent, tolerance_A)
    if (site >= 0).any():  # improve the common shift once
        shift = shift - vectors[site >= 0].mean(axis=0)
        site, gaps, vectors = _assign(atoms.positions[heavy] + shift, symbols[heavy], parent, tolerance_A)

    site_ids = np.full(len(atoms), -1)
    site_ids[heavy] = site
    occupancy = {(str(symbols[a]), int(s)) for a, s in zip(heavy, site) if s >= 0 and symbols[a] != parent.symbols[s]}
    occupancy |= {(vacancy(str(parent.symbols[s])), int(s)) for s in set(np.flatnonzero(parent.symbols != "X").tolist()) - set(site.tolist())}
    protons = {}
    oxygen = np.flatnonzero(symbols == "O")
    for h in np.flatnonzero(symbols == PROTON):
        bonds, lengths = find_mic(atoms.positions[h] - atoms.positions[oxygen], cell if sides == 3 else new, periodic) if len(oxygen) else ([], [np.inf])
        k = int(np.argmin(lengths))
        s = int(site_ids[oxygen[k]]) if lengths[k] < 1.35 else -1
        if s >= 0 and s not in protons:
            protons[s] = tuple((parent.atoms.positions[s] + bonds[k] * BOND / lengths[k]).tolist())
            site_ids[h] = s
    occupancy |= {(PROTON, s) for s in protons}
    outside = np.flatnonzero(site_ids < 0)
    if len(outside) and not leave_out:
        names = ", ".join(f"{symbols[i]} {i}" for i in outside[:10])
        raise ValueError(f"{len(outside)} atoms are not on a host site: {names}. Check the host, or drop them with leave_out=True.")
    try:
        charge = sum(_charge(s, str(parent.symbols[i]), {**parent.oxidation_states, **(oxidation_states or {})}) for s, i in occupancy)
    except ValueError:
        charge = None
    found = Configuration(parent, frozenset(occupancy), tuple(sorted(protons.items())), charge)
    return Identified(found, tuple(site_ids.tolist()), tuple(outside.tolist()), float(gaps[site >= 0].max(initial=0)), strain,
                      {o: round(v, 3) for o, v in overlap(parent, found.occupancy, found.protons).items() if v > 0.2})


def _near(positions, parent, reach: float):
    """Atom, host site, distance and vector (site to atom) of every pair within ``reach``."""
    n = len(positions)
    both = Atoms("X" * (n + len(parent)), positions=np.vstack([positions, parent.atoms.positions]), cell=parent.atoms.cell, pbc=parent.atoms.pbc)
    i, j, gap, vector = neighbor_list("ijdD", both, reach, self_interaction=False)
    use = (i < n) & (j >= n)
    return i[use], j[use] - n, gap[use], -vector[use]


def _assign(positions, symbols, parent, tolerance):
    """Best one-to-one assignment of atoms to host sites: site (or -1), distance and vector of every atom."""
    n = len(positions)
    cost, gaps, vectors = np.full((n, len(parent)), 1e3), {}, {}
    for a, s, gap, vector in zip(*_near(positions, parent, tolerance)):
        value = gap**2 + 0.3 * (symbols[a] != parent.symbols[s])
        if value < cost[a, s]:
            cost[a, s], gaps[a, s], vectors[a, s] = value, gap, vector
    site, gap, vector = np.full(n, -1), np.zeros(n), np.zeros((n, 3))
    for a, s in zip(*linear_sum_assignment(cost)):
        if (a, s) in gaps:
            site[a], gap[a], vector[a] = s, gaps[a, s], vectors[a, s]
    return site, gap, vector


def _origin(positions, symbols, parent) -> np.ndarray:
    """Shift that brings the atoms onto the host, found from the rarest element that both have."""
    both = sorted(set(symbols.tolist()) & set(parent.symbols.tolist()))
    if not both:
        raise ValueError("The structure and the host have no element in common.")
    rare = min(both, key=lambda s: (symbols == s).sum())
    first = positions[symbols == rare][0]
    sample = np.random.default_rng(0).permutation(len(positions))[:60]  # enough to compare the shifts
    best = (np.inf, np.zeros(3))
    for start in [np.zeros(3), *(parent.atoms.positions[parent.symbols == rare] - first)]:
        cost = np.full(len(sample), 1.5)
        for a, s, gap, _ in zip(*_near(positions[sample] + start, parent, 1.5)):
            if symbols[sample[a]] == parent.symbols[s] or symbols[sample[a]] not in both:
                cost[a] = min(cost[a], gap)
        if cost.mean() < best[0] - 1e-6:
            best = (cost.mean(), start)
        if cost.mean() < 0.15:
            break
    return best[1]
