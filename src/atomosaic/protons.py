"""Directions of the O-H bonds of lattice protons."""
from __future__ import annotations

import numpy as np
from ase.geometry import get_distances
from ortools.sat.python import cp_model

from .configuration import PROTON, heavy_atoms, is_vacancy
from .parent import Parent
from .solver import Occupancy, Problem
from .voids import EMPTY

_AXES = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)], float)
DIRECTIONS = _AXES / np.linalg.norm(_AXES, axis=1)[:, None]
BOND, TO_CATION, TO_OXYGEN, TO_PROTON = 0.98, 1.7, 1.35, 1.5  # angstrom


def place_protons(parent: Parent, occupancy: Occupancy, rng: np.random.Generator, attempts: int = 20,
                  fixed: dict | None = None, closer: dict | None = None, keep_out: tuple | None = None):
    """Give each chosen oxygen one O-H bond without close contacts, or return None when there is no way.

    Directions are first picked at random. If this fails, the solver decides. ``fixed`` holds the proton
    positions of oxygens whose direction is already known. ``closer`` says by how much such a proton may come
    nearer to other atoms than the usual limits, because it already did so before; see ``overlap``.
    ``keep_out`` = (points, radius) is where no proton with a new direction may go.

    The result is a starting geometry. It is not an optimised proton site.
    """
    oxygens = sorted(i for s, i in occupancy if s == PROTON and parent.symbols[i] != EMPTY)
    if not oxygens:
        return ()
    atoms, keep = heavy_atoms(parent, occupancy)
    limit = np.where(np.array(atoms.get_chemical_symbols()) == "O", TO_OXYGEN, TO_CATION)
    closer = closer or {}
    slack = 1e-3 if fixed else 0.0  # known positions may be rounded
    options = {}
    for oxygen in oxygens:
        trial = np.array([fixed[oxygen]]) if fixed and oxygen in fixed else parent.atoms.positions[oxygen] + BOND * DIRECTIONS
        gaps = get_distances(trial, atoms.positions, cell=atoms.cell, pbc=atoms.pbc)[1]
        gaps[:, keep.index(oxygen)] = np.inf
        good = (gaps >= limit - slack - closer.get(oxygen, 0.0)).all(axis=1)
        if keep_out and not (fixed and oxygen in fixed):
            good &= (get_distances(trial, keep_out[0], cell=atoms.cell, pbc=atoms.pbc)[1] > keep_out[1] + 1e-6).all(axis=1)
        options[oxygen] = trial[good]
        if len(options[oxygen]) == 0:
            return None
    for _ in range(attempts):
        chosen: dict[int, np.ndarray] = {}
        for oxygen in rng.permutation(oxygens):
            free = options[int(oxygen)]
            if chosen:
                gaps = get_distances(free, np.array(list(chosen.values())), cell=atoms.cell, pbc=atoms.pbc)[1]
                allowed = np.array([max(closer.get(int(oxygen), 0.0), closer.get(o, 0.0)) for o in chosen])
                free = free[(gaps >= TO_PROTON - slack - allowed).all(axis=1)]
            if len(free) == 0:
                break
            chosen[int(oxygen)] = free[rng.integers(len(free))]
        else:
            return tuple((o, tuple(float(v) for v in chosen[o])) for o in oxygens)
    model = cp_model.CpModel()
    pick = [(o, p, model.new_bool_var("")) for o in oxygens for p in options[o]]
    for o in oxygens:
        model.add_exactly_one([v for other, _, v in pick if other == o])
    _keep_apart(model, pick, parent, closer)
    solver = _solver(rng)
    if solver.solve(model) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    return tuple((o, tuple(float(x) for x in p)) for o, p, v in pick if solver.boolean_value(v))


def overlap(parent: Parent, occupancy: Occupancy, protons) -> dict[int, float]:
    """By how much each proton of a finished structure is closer to another atom than the usual limits (0 if it is not)."""
    if not protons:
        return {}
    atoms, keep = heavy_atoms(parent, occupancy)
    limit = np.where(np.array(atoms.get_chemical_symbols()) == "O", TO_OXYGEN, TO_CATION)
    where = np.array([p for _, p in protons])
    solid = get_distances(where, atoms.positions, cell=atoms.cell, pbc=atoms.pbc)[1]
    other = get_distances(where, where, cell=atoms.cell, pbc=atoms.pbc)[1]
    np.fill_diagonal(other, np.inf)
    out = {}
    for k, (oxygen, _) in enumerate(protons):
        solid[k, keep.index(oxygen)] = np.inf
        out[oxygen] = float(max(0.0, (limit - solid[k]).max(), TO_PROTON - other[k].min()))
    return out


def _solver(rng) -> cp_model.CpSolver:
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = int(rng.integers(2**31 - 1))
    solver.parameters.max_time_in_seconds = 10.0
    return solver


def _keep_apart(model, pick: list, parent: Parent, closer: dict | None = None) -> None:
    """Forbid two O-H bonds whose protons would be too close. ``pick`` holds (oxygen, position, variable)."""
    groups: dict[int, list] = {}
    for oxygen, position, variable in pick:
        groups.setdefault(oxygen, []).append((position, variable))
    for i in groups:
        for j in groups:
            if i < j and parent.distances[i, j] < TO_PROTON + 2 * BOND:
                gaps = get_distances([p for p, _ in groups[i]], [p for p, _ in groups[j]], cell=parent.atoms.cell, pbc=parent.atoms.pbc)[1]
                allowed = max((closer or {}).get(i, 0.0), (closer or {}).get(j, 0.0)) + (1e-3 if closer else 0.0)
                for k, m in zip(*np.where(gaps < TO_PROTON - allowed)):
                    model.add_bool_or(~groups[i][k][1], ~groups[j][m][1])


def _reach(species: str, host: str) -> float:
    """How close a proton may come to a site that holds ``species``."""
    if is_vacancy(species) or species == EMPTY:
        return 0.0
    return TO_OXYGEN if species == "O" or (species == PROTON and host == "O") else TO_CATION


class BondRule:
    """O-H directions as part of the exact search, so that it finds only arrangements with room for every proton.

    Each oxygen that may carry a proton gets one variable per direction. A direction is allowed only
    while the sites around it hold species that are far enough away.
    """

    def __init__(self, parent: Parent, problem: Problem):
        self.parent, symbols = parent, parent.symbols
        kinds: dict[int, list[str]] = {}
        for species, sites in problem.eligible.items():
            for i in sites:
                kinds.setdefault(i, []).append(species)
        self.sites = [i for i in sorted(problem.eligible.get(PROTON, ())) if symbols[i] != EMPTY]
        self.options = []  # (oxygen, position, [(site, allowed as it is, species that are too close, species that are not)])
        for oxygen in self.sites:
            trial = parent.atoms.positions[oxygen] + BOND * DIRECTIONS
            gaps = get_distances(trial, parent.atoms.positions, cell=parent.atoms.cell, pbc=parent.atoms.pbc)[1]
            gaps[:, oxygen] = np.inf
            for position, gap in zip(trial, gaps):
                around = []
                for j in np.flatnonzero(gap < TO_CATION).tolist():
                    host = str(symbols[j])
                    near = [s for s in kinds.get(j, []) if gap[j] < _reach(s, host)]
                    far = [s for s in kinds.get(j, []) if s not in near]
                    around.append((j, gap[j] >= _reach(host, host), near, far))
                if all(free or far for _, free, _, far in around):
                    self.options.append((oxygen, position, around))

    def add(self, model, x: dict) -> None:
        pick = [(oxygen, position, model.new_bool_var("")) for oxygen, position, _ in self.options]
        own: dict[int, list] = {i: [] for i in self.sites}
        for (oxygen, _, around), (_, _, variable) in zip(self.options, pick):
            own[oxygen].append(variable)
            for j, free, near, far in around:
                if free:
                    for s in near:
                        model.add_implication(variable, ~x[s, j])
                else:
                    model.add_bool_or(~variable, *(x[s, j] for s in far))
        for i in self.sites:
            model.add(sum(own[i]) == x[PROTON, i])
        _keep_apart(model, pick, self.parent)
