"""Draw different structures one after another, and stop with a reason when no new one is found."""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
from ase.geometry import get_distances

from .adsorbates import Adsorbate, place
from .configuration import PROTON, Configuration
from .protons import TO_PROTON, BondRule, place_protons
from .solver import Occupancy, Problem
from .symmetry import SiteSymmetry
from .voids import EMPTY


class Draw:
    """A stream of different configurations: random first, exact when random stalls."""

    def __init__(self, builder, problem: Problem, seed: int, unique: bool, distinguish_sides: bool, time_limit: float):
        self.parent, self.problem, self.rng = builder.parent, problem, np.random.default_rng(seed)
        self.symmetry = SiteSymmetry(self.parent, problem, distinguish_sides=distinguish_sides) if unique else None
        self.seed, self.deadline = seed, time.monotonic() + time_limit
        self.seen: dict = {}
        self.search, self.bonds = None, None
        self.streak = self.duplicates = self.proton_failures = self.adsorbate_failures = 0
        self.rules, self.swap = builder._adsorbates, getattr(problem, "swap", None)
        self.stopped = "time limit"

    def _copies(self, occupancy: Occupancy):
        if self.symmetry is None:
            return occupancy, [occupancy], None
        rows = self.symmetry.images(occupancy)
        return rows[0].tobytes(), rows, len(rows)

    def _forbid(self, copies) -> None:
        for occupancy in copies if self.symmetry is None else self.symmetry.occupancies(copies):
            self.search.forbid(occupancy)

    def _protons(self, occupancy):
        """O-H directions; with equal faces one half is placed and the other half is its image."""
        if self.swap is None:
            return place_protons(self.parent, occupancy, self.rng)
        protons = {i for s, i in occupancy if s == PROTON and self.parent.symbols[i] != EMPTY}
        half = {i for i in protons if i <= self.swap.image[i]}
        placed = place_protons(self.parent, frozenset(o for o in occupancy if o[0] != PROTON) | {(PROTON, i) for i in half}, self.rng)
        if placed is None:
            return None
        placed += tuple((int(self.swap.image[i]), tuple(map(float, self.swap.move(p, i)))) for i, p in placed if self.swap.image[i] != i)
        if len(placed) > 1:  # near the middle of a thin slab the two halves can meet
            where = [p for _, p in placed]
            gaps = get_distances(where, where, cell=self.parent.atoms.cell, pbc=self.parent.atoms.pbc)[1]
            if gaps[np.triu_indices(len(where), 1)].min() < TO_PROTON:
                return None
        return placed

    def _cover(self, config: Configuration) -> tuple[Adsorbate, ...] | None:
        atoms, rules = config.atoms(), self.rules
        if self.swap is not None:
            rules = [replace(r, count=r.count // 2) for r in rules]
        placed = place(self.parent, atoms, atoms.arrays["site_id"].tolist(), rules, self.rng)
        if placed is None or self.swap is None:
            return placed
        other = [Adsorbate(a.name, tuple(sorted(int(self.swap.image[i]) for i in a.sites)), a.symbols,
                           tuple(tuple(map(float, self.swap.move(p, a.sites[0]))) for p in a.positions),
                           tuple(int(self.swap.image[i]) for i in a.hosts)) for a in placed]
        return placed + tuple(other)

    def _next_covered(self, charge) -> Configuration | None:
        """With adsorbates one occupancy can return with the molecules elsewhere."""
        while (left := self.deadline - time.monotonic()) > 0:
            occupancy = self.problem.place_randomly(self.rng)
            if occupancy is None:
                self.search = self.search or self.problem.exact(self.seed)
                status, occupancy = self.search.next(min(left, 10.0), randomize=True)
                if occupancy is None:
                    self.stopped = "no arrangement of the defects was found"
                    return None
            protons = self._protons(occupancy)
            config = None if protons is None else Configuration(self.parent, occupancy, protons, charge)
            cover = None if config is None else self._cover(config)
            if cover is None:
                self.adsorbate_failures += 1
                if self.adsorbate_failures >= 200 and not self.seen:
                    self.stopped = "no room for the adsorbates or O-H bonds in 200 tries; this does not prove that it is impossible"
                    return None
                continue
            # In a small cell two different hollows can touch the same sites, so the surroundings are compared too.
            where = []
            for a in cover:
                gap = get_distances([a.positions[0]], self.parent.atoms.positions, cell=self.parent.atoms.cell, pbc=self.parent.atoms.pbc)[1]
                where.append((f"{a.name} {np.exp(-gap).sum():.4f}", a.sites))
            key = self.symmetry.key(occupancy, where) if self.symmetry else (occupancy, tuple(sorted(where)))
            if key in self.seen:
                self.duplicates += 1
                self.streak += 1
                if self.streak >= 200:
                    self.stopped = "no new arrangement in 200 tries; this does not prove that all were found"
                    return None
                continue
            self.streak, self.seen[key] = 0, True
            return replace(config, adsorbates=cover)
        return None

    def next(self, charge) -> Configuration | None:
        if self.rules:
            return self._next_covered(charge)
        while (left := self.deadline - time.monotonic()) > 0:
            if self.search is None:
                occupancy = self.problem.place_randomly(self.rng)
                if occupancy is None or self.streak >= 50:
                    self.search = self.problem.exact(self.seed, self.bonds)
                    for copies in self.seen.values():
                        self._forbid(copies)
                    continue
            else:
                status, occupancy = self.search.next(min(left, 10.0), randomize=True)
                if status == "infeasible":
                    self.stopped = "all solutions found"
                    return None
                if status == "unknown":
                    continue
            key, copies, degeneracy = self._copies(occupancy)
            if key in self.seen:
                self.duplicates += 1
                self.streak += 1
                continue
            self.streak = 0
            self.seen[key] = copies
            if self.search is not None:
                self._forbid(copies)
            protons = self._protons(occupancy)
            if protons is None:
                self.proton_failures += 1
                if self.proton_failures >= 20 and self.bonds is None:  # from now on, search only for arrangements with room
                    self.bonds, self.search = BondRule(self.parent, self.problem), None
                    self.streak = 50
                if self.proton_failures >= 500 and self.proton_failures == len(self.seen):
                    self.stopped = "no room for O-H bonds in 500 tries; this does not prove that it is impossible"
                    return None
                continue
            return Configuration(self.parent, occupancy, protons, charge, degeneracy)
        return None
