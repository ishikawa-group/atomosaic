"""Place species on sites so that every count and exclusion rule holds.

A quick random placement is tried first. CP-SAT is used when that fails, to
prove that no solution exists, and to list every solution of a small cell.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from ortools.sat.python import cp_model

#: A solution: the set of (species, site) pairs that differ from the parent.
Occupancy = frozenset


@dataclass(frozen=True)
class CountRule:
    """``low <= number of species on sites <= high``. A rule may hold several such terms."""
    label: str
    terms: tuple[tuple[str, frozenset, int, int], ...]
    placement: bool = False  # True when the rule introduces atoms or vacancies


@dataclass(frozen=True)
class ExclusionRule:
    """Two species may not sit on neighbouring sites."""
    label: str
    a: str
    b: str
    near: dict = field(hash=False)  # site -> set of sites that are too close


@dataclass(frozen=True)
class PairRule:
    """``low <= number of neighbouring a-b site pairs <= high``. Each pair of sites counts once."""
    label: str
    a: str
    b: str
    near: dict = field(hash=False)  # site of a -> set of neighbouring sites for b
    low: int
    high: int

    def count(self, where: dict[str, set[int]]) -> int:
        others = where.get(self.b, set())
        total = sum(len(self.near.get(i, set()) & others) for i in where.get(self.a, set()))
        return total // 2 if self.a == self.b else total

    def miss(self, where: dict[str, set[int]]) -> int:
        """How far the number is from the allowed range."""
        n = self.count(where)
        return max(self.low - n, n - self.high, 0)


@dataclass(frozen=True)
class NeighborRule(PairRule):
    """``low <= number of b around a <= high`` for every single a."""

    def miss(self, where: dict[str, set[int]]) -> int:
        others = where.get(self.b, set())
        return sum(max(self.low - n, n - self.high, 0) for n in (len(self.near.get(i, set()) & others) for i in where.get(self.a, set())))


@dataclass(frozen=True)
class BoundRule(PairRule):
    """``low <= number of a with at least one b among their neighbours <= high``. The other a have none."""

    def count(self, where: dict[str, set[int]]) -> int:
        others = where.get(self.b, set())
        return sum(1 for i in where.get(self.a, set()) if self.near.get(i, set()) & others)


class Problem:
    def __init__(self, counts: list[CountRule], exclusions: list[ExclusionRule], pairs: list[PairRule] | None = None):
        self.counts, self.exclusions, self.pairs = counts, exclusions, pairs or []
        self.image = None  # site -> partner site that must hold the same species
        self.eligible: dict[str, set[int]] = {}
        for rule in counts:
            if rule.placement:
                for species, sites, _, _ in rule.terms:
                    self.eligible.setdefault(species, set()).update(sites)

    # -- checking -----------------------------------------------------------
    def violations(self, occupancy: Occupancy) -> list[str]:
        """Labels of all broken rules. Independent of how the solution was found."""
        where: dict[str, set[int]] = {}
        for species, site in occupancy:
            where.setdefault(species, set()).add(site)
        broken = []
        sites = [site for _, site in occupancy]
        if len(sites) != len(set(sites)):
            broken.append("one species per site")
        for species, used in where.items():
            if not used <= self.eligible.get(species, set()):
                broken.append(f"{species} outside its region")
        for rule in self.counts:
            if any(not low <= len(where.get(s, set()) & area) <= high for s, area, low, high in rule.terms):
                broken.append(rule.label)
        for rule in self.exclusions:
            others = where.get(rule.b, set())
            if any(rule.near.get(i, set()) & others for i in where.get(rule.a, set())):
                broken.append(rule.label)
        if self.image is not None and any((s, int(self.image[i])) not in occupancy for s, i in occupancy):
            broken.append("both faces alike")
        broken += [rule.label for rule in self.pairs if rule.miss(where)]
        return broken

    # -- fast random placement ----------------------------------------------
    def place_randomly(self, rng: np.random.Generator, attempts: int = 30) -> Occupancy | None:
        jobs = [(s, tuple(sorted(area)), low) for r in self.counts if r.placement for s, area, low, _ in r.terms if low]
        for _ in range(min(attempts, 5) if self.pairs else attempts):
            found = self._one_pass(jobs, rng)
            if found is not None and self.pairs:
                found = self._move_until_paired(found, rng)
            if found is not None and not self.violations(found):
                return found
        return None

    def _move_until_paired(self, found: Occupancy, rng, steps: int = 1000) -> Occupancy:
        """Move single defects at random until the numbers of neighbouring pairs fit."""
        soft = {rule.label for rule in self.pairs}
        if set(self.violations(found)) - soft:
            return found

        def miss(occupancy) -> int:
            where: dict[str, set[int]] = {}
            for species, site in occupancy:
                where.setdefault(species, set()).add(site)
            return sum(rule.miss(where) for rule in self.pairs)

        items, now = sorted(found), miss(found)
        areas = {s: sorted(sites) for s, sites in self.eligible.items()}
        for _ in range(steps):
            if now == 0:
                break
            k = int(rng.integers(len(items)))
            species, _ = items[k]
            site = areas[species][rng.integers(len(areas[species]))]
            if any(site == i for _, i in items):
                continue
            trial = [*items[:k], (species, site), *items[k + 1:]]
            then = miss(trial)
            if (then <= now or rng.random() < 0.05) and not set(self.violations(frozenset(trial))) - soft:
                items, now = trial, then
        return frozenset(items)

    def _one_pass(self, jobs, rng) -> Occupancy | None:
        placed: dict[int, str] = {}
        blocked: dict[str, set[int]] = {s: set() for s in self.eligible}
        limits = [[s, area, high] for r in self.counts for s, area, _, high in r.terms]

        for j in rng.permutation(len(jobs)):
            species, area, amount = jobs[j]
            order = iter(rng.permutation(len(area)))
            while amount:
                site = next((area[k] for k in order if area[k] not in placed and area[k] not in blocked[species]), None)
                if site is None:
                    return None
                group = {site} if self.image is None else {site, int(self.image[site])}
                if len(group) > amount or any(i in placed or i in blocked[species] for i in group):
                    continue
                for site in group:
                    placed[site] = species
                    amount -= 1
                    for rule in self.exclusions:
                        if rule.a == species and rule.b in blocked:
                            blocked[rule.b] |= rule.near.get(site, set())
                        if rule.b == species and rule.a in blocked:
                            blocked[rule.a] |= rule.near.get(site, set())
                    for limit in limits:
                        if limit[0] == species and site in limit[1]:
                            limit[2] -= 1
                            if limit[2] == 0:
                                blocked[species] |= limit[1]
        return frozenset((s, i) for i, s in placed.items())

    # -- exact solver ---------------------------------------------------------
    def exact(self, seed: int = 0, extra=None) -> ExactSearch:
        return ExactSearch(self, seed, extra=extra)

    def conflict(self, time_limit: float = 10.0) -> list[str]:
        """A smallest-by-removal set of rules that cannot hold together."""
        rules = [*self.counts, *self.exclusions, *self.pairs]
        kept = list(rules)
        for rule in rules:
            trial = [r for r in kept if r is not rule]
            status, _ = ExactSearch(self, 0, trial).next(time_limit)
            if status == "infeasible":
                kept = trial
        return [r.label for r in kept]


class ExactSearch:
    """Repeated exact solving. Solutions passed to ``forbid`` are never returned again."""

    def __init__(self, problem: Problem, seed: int = 0, rules=None, extra=None):
        """``extra`` may add further conditions to the model with ``extra.add(model, x)``."""
        self.problem, self.rng = problem, np.random.default_rng(seed)
        self.model = m = cp_model.CpModel()
        self.x = {(s, i): m.new_bool_var(f"{s}@{i}") for s in sorted(problem.eligible) for i in sorted(problem.eligible[s])}
        per_site: dict[int, list] = {}
        for (_, i), var in self.x.items():
            per_site.setdefault(i, []).append(var)
        for group in per_site.values():
            if len(group) > 1:
                m.add_at_most_one(group)
        if problem.image is not None:
            for (s, i), var in self.x.items():
                if i < problem.image[i]:
                    m.add(var == self.x[s, int(problem.image[i])])
        for rule in ([*problem.counts, *problem.exclusions, *problem.pairs] if rules is None else rules):
            if isinstance(rule, CountRule):
                for s, area, low, high in rule.terms:
                    m.add_linear_constraint(sum(self.x[s, i] for i in sorted(area) if (s, i) in self.x), low, high)
            elif isinstance(rule, NeighborRule):
                for i, close in rule.near.items():
                    near = [self.x[rule.b, j] for j in sorted(close) if (rule.b, j) in self.x]
                    if (rule.a, i) not in self.x or (rule.low == 0 and len(near) <= rule.high):
                        continue
                    if len(near) < rule.low:
                        m.add(self.x[rule.a, i] == 0)
                    else:
                        m.add_linear_constraint(sum(near), rule.low, rule.high).only_enforce_if(self.x[rule.a, i])
            elif isinstance(rule, BoundRule):
                flags = []
                for i, close in rule.near.items():
                    if (rule.a, i) not in self.x:
                        continue
                    own, near = self.x[rule.a, i], [self.x[rule.b, j] for j in sorted(close) if (rule.b, j) in self.x]
                    flag = m.new_bool_var("")
                    m.add_implication(flag, own)
                    if near:
                        m.add_bool_or(near).only_enforce_if(flag)
                        for v in near:
                            m.add_bool_or([~own, ~v, flag])
                    else:
                        m.add(flag == 0)
                    flags.append(flag)
                m.add_linear_constraint(sum(flags), rule.low, rule.high)
            elif isinstance(rule, PairRule):
                both = []
                for i, close in rule.near.items():
                    for j in close:
                        if (rule.a, i) in self.x and (rule.b, j) in self.x and (rule.a != rule.b or i < j):
                            u, v, p = self.x[rule.a, i], self.x[rule.b, j], m.new_bool_var("")
                            m.add_implication(p, u)
                            m.add_implication(p, v)
                            m.add_bool_or(~u, ~v, p)
                            both.append(p)
                m.add_linear_constraint(sum(both), rule.low, rule.high)
            else:
                for i, close in rule.near.items():
                    for j in close:
                        if (rule.a, i) in self.x and (rule.b, j) in self.x and (rule.a != rule.b or i < j):
                            m.add_bool_or(~self.x[rule.a, i], ~self.x[rule.b, j])
        if extra is not None:
            extra.add(m, self.x)

    def forbid(self, occupancy: Occupancy) -> None:
        self.model.add_bool_or([~self.x[key] for key in sorted(occupancy)])

    def next(self, time_limit: float, randomize: bool = False) -> tuple[str, Occupancy | None]:
        """Return ``(status, solution)``; status is 'found', 'infeasible' or 'unknown'."""
        solver = cp_model.CpSolver()
        solver.parameters.num_workers = 1
        solver.parameters.max_time_in_seconds = max(time_limit, 0.01)
        solver.parameters.random_seed = int(self.rng.integers(2**31 - 1))
        if randomize:  # a random goal spreads the solutions; stop early, the optimum is not needed
            self.model.maximize(sum(int(w) * v for w, v in zip(self.rng.integers(0, 100, len(self.x)), self.x.values())))
            solver.parameters.relative_gap_limit = 0.2
        status = solver.solve(self.model)
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return "found", frozenset(k for k, v in self.x.items() if solver.boolean_value(v))
        return ("infeasible" if status == cp_model.INFEASIBLE else "unknown"), None

    def all(self, limit: int, time_limit: float) -> tuple[list[Occupancy], bool]:
        """Every solution, and whether the list is complete."""
        found: list[Occupancy] = []
        x = self.x

        class Collect(cp_model.CpSolverSolutionCallback):
            def on_solution_callback(self):
                found.append(frozenset(k for k, v in x.items() if self.boolean_value(v)))
                if len(found) > limit:
                    self.stop_search()

        solver = cp_model.CpSolver()
        solver.parameters.num_workers = 1
        solver.parameters.enumerate_all_solutions = True
        solver.parameters.max_time_in_seconds = time_limit
        status = solver.solve(self.model, Collect())
        complete = status in (cp_model.OPTIMAL, cp_model.INFEASIBLE) and len(found) <= limit
        return found[:limit], complete
