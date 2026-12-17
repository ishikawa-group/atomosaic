"""Move dopants until their pairs are as frequent as in a random alloy (special quasirandom structures)."""
from __future__ import annotations

import time
from itertools import combinations_with_replacement

import numpy as np


class PairOrder:
    """Sum of the absolute Warren-Cowley parameters of all pairs of ``species`` in the first ``shells`` shells."""

    def __init__(self, parent, problem, species: list[str], shells: int, host):
        self.species = species
        area = {s: np.array(sorted(problem.eligible[s])) for s in species}
        self.sites = np.unique(np.concatenate(list(area.values())))
        self.row = {int(i): k for k, i in enumerate(self.sites)}
        self.terms = []  # (a, b, neighbour matrix, lattice of a, lattice of b)
        for a, b in combinations_with_replacement(species, 2):
            lattice, inner = (parent.sites(host(a)), parent.sites(host(b))), 0.0
            block = parent.distances[np.ix_(self.sites, self.sites)]
            mine = [np.isin(self.sites, area[s]) for s in (a, b)]
            for k in range(1, shells + 1):
                cutoff = parent.shell_cutoff(*lattice, k)
                near = (block > max(inner, 1e-3)) & (block <= cutoff)
                inner = cutoff
                near &= mine[0][:, None] & mine[1][None] | mine[1][:, None] & mine[0][None]
                if near.any() and block[near].max() > parent.shortest_translation / 2 - 1e-3:
                    raise ValueError(f"The cell is too small for neighbour shell {k}: some sites are neighbours through two sides of the cell. "
                                     "Use a larger cell or fewer shells.")
                self.terms.append((a, b, near.astype(np.float32), mine[0], mine[1]))

    def start(self, occupancy) -> None:
        self.x = {s: np.zeros(len(self.sites), np.float32) for s in self.species}
        for s, i in occupancy:
            if s in self.x:
                self.x[s][self.row[i]] = 1
        self.fields = [near @ self.x[b] for _, b, near, _, _ in self.terms]
        self.expected = []
        for a, b, near, A, B in self.terms:
            n, m, size = self.x[a].sum(), self.x[b].sum(), B.sum()
            # Two atoms cannot share a site, so one site fewer is left for the second atom on the same lattice.
            chance = n / A.sum() * ((m - (a == b)) / max(size - 1, 1) if (A == B).all() else m / size)
            self.expected.append(float(near[np.ix_(A, B)].sum() * chance))
        # The closest that whole numbers of pairs can come to a random arrangement. Equal species count every pair twice.
        self.best = sum(min(abs(1 - step * r / e) for r in (np.floor(e / step), np.ceil(e / step)))
                        for (a, b, *_), e in zip(self.terms, self.expected) if e for step in (1 + (a == b),))
        self.unit = max((1 / e for e in self.expected if e), default=1.0)

    def move(self, s: str, i: int, j: int) -> None:
        i, j = self.row[i], self.row[j]
        self.x[s][i] -= 1
        self.x[s][j] += 1
        for field, (_, b, near, _, _) in zip(self.fields, self.terms):
            if b == s:
                field += near[j] - near[i]

    def value(self) -> float:
        return sum(abs(1 - float(self.x[a] @ field) / e) for (a, *_), field, e in zip(self.terms, self.fields, self.expected) if e)


def optimise(problem, order: PairOrder, occupancy, rng, steps: int, deadline: float):
    """Simulated annealing that never breaks a rule. Returns the best occupancy and its value."""
    order.start(occupancy)
    items = {i: s for s, i in occupancy}
    places = {s: sorted(problem.eligible[s]) for s in order.species}
    movable = [i for i, s in items.items() if s in places]
    movable.sort()
    now = order.value()
    best, lowest = occupancy, now
    for k in range(steps):
        if lowest <= order.best + 1e-5 or not movable or (k % 64 == 0 and time.monotonic() > deadline):
            break
        heat = order.unit * 2 * 0.02 ** (k / steps)
        at = int(rng.integers(len(movable)))
        i = movable[at]
        s = items[i]
        j = places[s][rng.integers(len(places[s]))]
        other = items.get(j)
        if i == j or other == s or (other is not None and (other not in places or i not in problem.eligible[other])):
            continue
        order.move(s, i, j)
        if other:
            order.move(other, j, i)
        then = order.value()
        if then <= now or rng.random() < np.exp((now - then) / heat):
            trial = {**items, j: s}
            if other:
                trial[i] = other
            else:
                del trial[i]
            whole = frozenset((x, n) for n, x in trial.items())
            if not problem.violations(whole):
                items, now = trial, then
                if not other:
                    movable[at] = j
                if now < lowest - 1e-9:
                    best, lowest = whole, now
                continue
        order.move(s, j, i)
        if other:
            order.move(other, i, j)
    return best, lowest
