"""Find the smallest periodic cell that keeps chosen local environments and chemical rules."""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil, floor, gcd, lcm
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.geometry import find_mic, get_distances, minkowski_reduce
from ase.neighborlist import neighbor_list
from ortools.sat.python import cp_model

from ..chemistry import exact, oxidation_state, whole
from ..configuration import PROTON, Configuration, is_vacancy
from ..pairs import Pair
from ..parent import Parent
from ..protons import BOND, overlap, place_protons
from ..voids import EMPTY
from .lattice import HostLattice, all_cells, cell_index


@dataclass(frozen=True)
class Reduced:
    """One smaller cell. ``structures`` are in the order of the input and share cell, sites and background."""
    structures: tuple[Configuration, ...]
    cells: int  # number of repeat units of the host
    source_ids: tuple[int, ...] = field(repr=False)  # original site behind every new site
    centers: tuple[int, ...]  # new site IDs of the kept centres, in the order of the input
    changed_sites: tuple[int, ...]  # new sites whose content was altered to meet the rules

    @property
    def parent(self) -> Parent:
        return self.structures[0].parent


@dataclass
class Reduction:
    """Result of ``reduce_cell``. ``candidates`` all have the smallest possible size; the most compact cell comes first."""
    status: str
    reason: str
    candidates: list[Reduced] = field(repr=False)
    originals: list[Configuration] = field(repr=False)
    original_cells: int
    largest_searched: int  # every cell up to this number of repeat units was decided
    rejected: dict[str, int]
    settings: dict = field(repr=False)

    def __bool__(self) -> bool:
        return bool(self.candidates)

    def __len__(self) -> int:
        return len(self.candidates)

    def __getitem__(self, k) -> Reduced:
        return self.candidates[k]

    def comparison(self, k: int = 0) -> list[dict]:
        """For every structure: atoms, charge, and each defect per 100 host sites of its kind, before and after."""
        rows = []
        for old, new in zip(self.originals, self.candidates[k].structures):
            rows.append({"atoms": (len(old.atoms()), len(new.atoms())), "charge": (old.charge, new.charge),
                         **{s: (_percent(old, s), _percent(new, s)) for s in sorted({*old.counts, *new.counts})}})
        return rows

    def __str__(self) -> str:
        lines = [f"status: {self.status}", self.reason]
        if self:
            for number, row in enumerate(self.comparison(), 1):
                text = ", ".join(f"{s} {a:g} -> {b:g} %" for s, (a, b) in row.items() if s not in ("atoms", "charge"))
                lines.append(f"structure {number}: {row['atoms'][0]} -> {row['atoms'][1]} atoms, charge {row['charge'][0]} -> {row['charge'][1]}; {text}")
            lines.append(f"background sites changed: {len(self[0].changed_sites)}")
        lines += [f"cells refused, {reason}: {n}" for reason, n in self.rejected.items()]
        return "\n".join(lines)

    def export(self, folder, format: str = "extxyz", type_order=None) -> Path:
        """Write every structure of every candidate, ``report.json`` and ``manifest.jsonl``, also when nothing was found."""
        from ..export import SUFFIX, _prepare, _types, _write
        if format not in SUFFIX:
            raise ValueError(f"format must be one of {sorted(SUFFIX)}.")
        order = _types([c for r in self.candidates for c in r.structures], format, type_order)
        folder, rows = _prepare(folder), []
        for k, found in enumerate(self.candidates, 1):
            for part, config in enumerate(found.structures, 1):
                name = f"cell_{k:04d}_{part}"
                row = _write(config, folder, name, format, type_order=order)
                rows.append({"name": name, "candidate": k, "structure": part, "source_ids": list(found.source_ids), "centers": list(found.centers),
                             "changed_sites": list(found.changed_sites), **row})
        report = {"status": self.status, "reason": self.reason, "original_cells": self.original_cells, "largest_searched": self.largest_searched,
                  "rejected": self.rejected, "settings": self.settings, "originals": [c.id for c in self.originals],
                  "comparison": [self.comparison(k) for k in range(len(self))], "structures": rows}
        (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        # ``read_run`` needs one line per structure, as in every other export.
        (folder / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return folder


def _percent(config: Configuration, species: str) -> float:
    sites = config.sites(species)
    if not sites:
        return 0.0
    hosts = {str(config.parent.symbols[i]) for i in sites}
    return round(100 * len(sites) / sum(len(config.parent.sites(h)) for h in hosts), 3)


def reduce_cell(structures, radius_A: float, centers=None, composition=None, keep_charge: bool = True, apart: dict | None = None,
                max_changes: int | None = 0, oxidation_states: dict[str, int] | None = None, n: int = 1, seed: int = 0,
                time_limit: float = 60.0) -> Reduction:
    """Find the smallest periodic cell in which the surroundings of chosen sites stay exactly the same.

    ``structures`` is a configuration, a ``Pair`` or a list of configurations on one parent. Several structures get
    one common cell and one common background, so they still differ only where they differed before.

    - ``centers`` are site IDs of the parent. By default they are the sites where the structures differ.
    - Within ``radius_A`` of every centre all atoms, vacancies and O-H directions are kept, periodic images included.
      A proton within the radius counts even when its oxygen is just outside.
    - ``composition``: None lets the concentrations change. 0 keeps every defect concentration exactly; 0.1 allows 10 %.
    - ``keep_charge`` keeps the formal charge of every structure. Oxidation states given to the builder are
      used; ``oxidation_states`` adds or replaces some. When one is still unknown, the result says that the charge was not checked.
    - ``apart`` sets shortest distances, such as ``{("V_O", "V_O"): 3.0}``.
    - ``max_changes`` is the number of sites outside the kept regions that may be altered to meet the rules. These sites are
      otherwise copies of the nearest original ones. None means any number; as few as possible are changed.
    - ``n`` is the number of cells of the smallest size to return.

    All cells that continue the host lattice are tried, from small to large, also oblique ones. A slab keeps its thickness.
    Geometry and formal charge are kept, not energies: check the size with your own calculation.
    """
    configs, centers = _read(structures, centers)
    radius_A = float(radius_A)
    if not radius_A > 0 or time_limit <= 0 or n < 1:
        raise ValueError("radius_A, time_limit and n must be positive.")
    if composition is not None:
        composition = exact(composition)
        if not 0 <= composition < 1:
            raise ValueError("composition is the allowed relative change, from 0 to below 1.")
    if max_changes is not None:
        max_changes = whole("max_changes", max_changes)
    problem = _Search(configs, centers, radius_A, composition, keep_charge, apart or {}, max_changes,
                      {**configs[0].parent.oxidation_states, **(oxidation_states or {})}, seed)
    settings = {"radius_A": radius_A, "centers": centers, "composition": None if composition is None else str(composition),
                "charge_checked": problem.charges is not None, "apart": [[*pair, d] for pair, d in (apart or {}).items()],
                "max_changes": max_changes, "n": n, "seed": seed, "time_limit": time_limit}
    return problem.run(n, time.monotonic() + time_limit, settings)


def _read(structures, centers) -> tuple[list[Configuration], list[int]]:
    if isinstance(structures, Pair):
        structures = [structures.start, structures.end]
    configs = [structures] if isinstance(structures, Configuration) else list(structures)
    if not configs or not all(isinstance(c, Configuration) for c in configs):
        raise ValueError("Give a configuration, a pair or a list of configurations.")
    parent = configs[0].parent
    if any(c.parent is not parent for c in configs):
        raise ValueError("The structures must share one parent. Make them with the same builder.")
    if any(c.adsorbates for c in configs):
        raise ValueError("Structures with adsorbates cannot be reduced yet.")
    if centers is None:
        centers = sorted(_different(configs))
        if not centers:
            raise ValueError("State the centers: the site IDs whose surroundings are to be kept.")
    centers = [whole("A center", int(c) if isinstance(c, np.integer) else c) for c in centers]
    if not centers or len(set(centers)) < len(centers) or max(centers) >= len(parent):
        raise ValueError("centers must be different site IDs of the parent.")
    return configs, centers


def _content(config: Configuration) -> list:
    """What sits on every site: None for the host atom, else (species, O-H vector)."""
    out: list = [None] * len(config.parent)
    for species, site in config.occupancy:
        out[site] = (species, None)
    for site, position in config.protons:
        out[site] = (PROTON, tuple(np.round(np.array(position) - config.parent.atoms.positions[site], 4).tolist()))
    return out


def _protons_inside(parent: Parent, protons, centers, radius: float) -> list[int]:
    """Number of protons within the radius of every centre, periodic images included."""
    n = len(centers)
    where = np.array([*parent.atoms.positions[centers], *(p for _, p in protons)])
    i, j = neighbor_list("ij", Atoms("X" * len(where), positions=where, cell=parent.atoms.cell, pbc=parent.atoms.pbc), radius + 1e-5)
    return np.bincount(i[(i < n) & (j >= n)], minlength=n)[:n].tolist()


def _different(configs) -> set[int]:
    rows = [_content(c) for c in configs]
    return {i for i, contents in enumerate(zip(*rows)) if len(set(contents)) > 1}


class _Search:
    def __init__(self, configs, centers, radius, composition, keep_charge, apart, max_changes, states, seed):
        self.configs, self.centers, self.radius, self.states = configs, centers, radius, states
        self.unchecked = ""
        self.composition, self.apart, self.max_changes = composition, apart, max_changes
        self.rng = np.random.default_rng(seed)
        self.parent = configs[0].parent
        self.lattice = HostLattice(self.parent)
        self.contents = [_content(c) for c in configs]
        self.closer: dict[int, float] = {}
        for c in configs:  # contacts that an original already has are no reason to refuse a copy
            for site, value in overlap(self.parent, c.occupancy, c.protons).items():
                self.closer[site] = max(value, self.closer.get(site, 0.0))
        self.hosts = [str(self.parent.symbols[i]) for i in self.lattice.table[:, 0]]
        present = {s for c in configs for s in c.counts}
        unknown = {s for pair in apart for s in pair} - present
        if unknown:
            raise ValueError(f"Unknown species {sorted(unknown)} in apart. Present: {sorted(present)}")
        numbers: dict = {}  # equal numbers mean equal content in every structure
        self.joint = np.array([numbers.setdefault(row, len(numbers)) for row in zip(*self.contents)])
        self.meaning = list(numbers)
        self.different = _different(configs)
        # Species may be added only to kinds of sites that carry them in an original, so that layers stay as they were.
        self.allowed = [sorted({c[i][0] for c in self.contents for i in self.lattice.table[k] if c[i]}) for k in range(len(self.hosts))]
        try:
            self.charges = {(s, h): _charge(s, h, states) for h, kinds in zip(self.hosts, self.allowed) for s in kinds} if keep_charge else None
        except ValueError as error:
            self.charges = None
            self.unchecked = f" The formal charge was NOT checked. {error}"
        self.goals = [None if self.charges is None else sum(self.charges[s, str(self.parent.symbols[i])] for s, i in c.occupancy) for c in configs]
        # A tiny offset decides between copies at equal distance, so that the cut is always one compact piece.
        nudge = np.array([0.013, 0.0071, 0.0037])[:self.lattice.dimensions] @ self.lattice.vectors[:self.lattice.dimensions]
        self.cut_places = self.parent.atoms.positions[self.lattice.table[0]] + nudge
        self._core()
        self.inside = [_protons_inside(c.parent, c.protons, centers, radius) for c in configs]

    def _core(self) -> None:
        """Every site within the radius of a centre, with periodic images as separate entries."""
        p, rows = self.parent.atoms, []
        i, j, d = neighbor_list("ijD", p, self.radius + BOND + 0.01)
        for c in self.centers:
            rows += [(c, c, np.zeros(3)), *((c, b, v) for b, v in zip(j[i == c], d[i == c]))]
        keep = []
        for c, site, v in rows:
            bonds = [content[site][1] for content in self.contents if content[site] and content[site][1]]
            if min(np.linalg.norm(v), *(np.linalg.norm(v + b) for b in bonds), np.inf) <= self.radius + 1e-6:
                keep.append((c, site, v))
        self.core_sites = np.array([site for _, site, _ in keep])
        outside = self.different - set(self.core_sites.tolist())
        if outside:
            raise ValueError(f"The structures also differ at sites {sorted(outside)[:10]}, outside the kept regions. Add them to centers.")
        kinds = self.lattice.kind[self.core_sites]
        self.core_kinds = kinds
        self.core_places = self.lattice.whole(np.array([p.positions[c] + v for c, _, v in keep]), kinds)
        self.core_joint = self.joint[self.core_sites]

    # -- the search --------------------------------------------------------
    def limits(self, cells: int) -> list[dict[str, tuple[int, int]]] | None:
        """Allowed number of every defect, or None when no whole number fits."""
        out = []
        for c in self.configs:
            wanted = {}
            for species, number in c.counts.items():
                goal = Fraction(number * cells, self.lattice.cells)
                t = self.composition
                wanted[species] = (0, cells * len(self.hosts)) if t is None else (ceil(goal * (1 - t)), floor(goal * (1 + t)))
                if wanted[species][0] > wanted[species][1]:
                    return None
            out.append(wanted)
        return out

    def run(self, n: int, deadline: float, settings: dict) -> Reduction:
        rejected: Counter = Counter()
        found, total, tried, undecided = [], self.lattice.cells, 0, False

        def result(status, reason, done):
            return Reduction(status, reason + self.unchecked, found, self.configs, total, done, dict(rejected), settings)
        sizes = [k for k in range(1, total) if self.limits(k) is not None]
        if not sizes:
            return result("impossible counts", self._explain(), total - 1)
        for cells in range(1, total):
            if cells not in sizes:
                continue
            fitting = []
            for shape in all_cells(cells, self.lattice.dimensions):
                tried += 1
                if tried % 200 == 0 and time.monotonic() > deadline:
                    return result("time limit", f"Stopped at {cells} of {total} repeat units. Larger cells may exist.", cells - 1)
                if self._core_fits(shape):
                    fitting.append((-round(_shortest(self._cell(shape), self.parent.atoms.pbc), 6), len(fitting), shape))
                else:
                    rejected["kept regions overlap"] += 1
            for _, _, shape in sorted(fitting, key=lambda item: item[:2]):
                if time.monotonic() > deadline:
                    break
                made = self._fill(shape, deadline)
                if isinstance(made, Reduced):
                    found.append(made)
                    if len(found) == n:
                        break
                else:
                    rejected[made] += 1
                    undecided |= made == UNDECIDED
            if found:
                proof = "Some smaller cells were not decided in time." if undecided else "No smaller cell meets the conditions."
                return result("ok", f"The cell has {cells} of {total} repeat units. {proof}", cells - undecided)
            if time.monotonic() > deadline:
                return result("time limit", f"Stopped at {cells} of {total} repeat units. Larger cells may exist.", cells - 1)
        if undecided:
            return result("time limit", "Some cells were not decided in time.", 0)
        advice = "" if self.max_changes is None else " Raise max_changes to let the background be adjusted."
        return result("no common cell", f"No cell smaller than the original meets all conditions.{advice}", total - 1)

    def _explain(self) -> str:
        total = self.lattice.cells
        counts = [c.counts for c in self.configs]
        if self.composition:
            return f"No cell with fewer than {total} repeat units has whole numbers of defects within the allowed change of composition."
        step = lcm(*(total // gcd(total, number) for c in counts for number in c.values()))
        text = ", ".join(f"{number} {s}" for s, number in counts[0].items())
        return (f"{text} in {total} repeat units give whole numbers only in multiples of {step} units, so no smaller cell keeps this composition. "
                "Allow a change of composition, or start from a larger structure.")

    def _cell(self, shape: np.ndarray) -> np.ndarray:
        cell = self.lattice.vectors.copy()
        d = self.lattice.dimensions
        cell[:d] = shape @ self.lattice.vectors[:d]
        return cell

    def _core_fits(self, shape: np.ndarray) -> bool:
        place = self.core_kinds * int(np.prod(np.diag(shape))) + cell_index(self.core_places, shape)
        seen = np.full(len(self.hosts) * int(np.prod(np.diag(shape))), -1)
        seen[place] = self.core_joint
        if (seen[place] != self.core_joint).any():
            return False
        # Two exchanged sites must not become one, nor one become two. Centres must stay apart as well.
        moved = np.isin(self.core_sites, sorted(self.different))
        if len(set(place[moved].tolist())) != len(self.different):
            return False
        return len({place[self._center_row(c)] for c in self.centers}) == len(self.centers)

    def _fill(self, shape: np.ndarray, deadline: float) -> Reduced | str:
        """Try to fill one cell. An unchanged background is cut out around the centres first, then at every other place."""
        made = self._cut(shape, None, deadline)
        if self.max_changes is None or isinstance(made, Reduced):
            return made
        for place in self.cut_places:
            if time.monotonic() > deadline:
                return UNDECIDED
            other = self._cut(shape, place, deadline)
            if isinstance(other, Reduced):
                return other
            made = UNDECIDED if UNDECIDED in (made, other) else made
        return made

    def _cut(self, shape: np.ndarray, middle: np.ndarray | None, deadline: float) -> Reduced | str:
        """Copy the original sites nearest to ``middle``, or to the centres, and keep the regions around the centres."""
        lattice, d = self.lattice, self.lattice.dimensions
        size = int(np.prod(np.diag(shape)))
        cell = np.array(minkowski_reduce(self._cell(shape), self.parent.atoms.pbc)[0])
        if np.linalg.det(cell) * np.linalg.det(self._cell(shape)) < 0:
            cell[0] *= -1
        inside = np.stack(np.meshgrid(*(np.arange(v) for v in np.diag(shape)), indexing="ij"), -1).reshape(-1, d)
        kind = np.repeat(np.arange(len(self.hosts)), size)
        places = np.tile(inside, (len(self.hosts), 1))
        positions = lattice.origins[kind] + places @ lattice.vectors[:d]
        nearest, where = np.full(len(kind), np.inf), positions.copy()
        for start in self.parent.atoms.positions[self.centers] if middle is None else [middle]:
            vectors, lengths = find_mic(positions - start, cell, self.parent.atoms.pbc)
            closer = lengths < nearest - 1e-6
            nearest[closer], where[closer] = lengths[closer], (start + vectors)[closer]
        source = lattice.table[kind, cell_index(lattice.whole(where, kind), lattice.large)]
        joint = self.joint[source].copy()
        site_of = self.core_kinds * size + cell_index(self.core_places, shape)
        fixed = np.zeros(len(kind), bool)
        fixed[site_of] = True
        joint[site_of], source[site_of] = self.core_joint, self.core_sites
        twice = np.isin(source, sorted(self.different)) & ~fixed  # a second copy of an exchanged site cannot be background
        if self.max_changes == 0 and (twice.any() or not self._numbers_fit(kind, joint, size)):
            return "copied background breaks a rule"

        atoms = Atoms([self.hosts[k] for k in kind], positions=where, cell=cell, pbc=self.parent.atoms.pbc)
        scaled = atoms.get_scaled_positions(wrap=False)
        scaled[:, :d] -= np.floor(scaled[:, :d] + 1e-9)
        atoms.set_scaled_positions(scaled)
        center_rows = [int(site_of[self._center_row(c)]) for c in self.centers]
        # A copied O-H bond that points into a kept region from outside cannot stay.
        for k in np.flatnonzero(~fixed & ~twice).tolist():
            bonds = [content[1] for content in self.meaning[joint[k]] if content and content[1]]
            if bonds:
                ends = atoms.positions[k] + np.array(bonds)
                twice[k] = (get_distances(ends, atoms.positions[center_rows], cell=cell, pbc=atoms.pbc)[1] <= self.radius + 1e-6).any()
        if self.max_changes == 0 and twice.any():
            return "copied background breaks a rule"
        order = np.argsort(source, kind="stable")
        back = np.argsort(order)
        parent = Parent(atoms[order], surface=self.parent.surface)
        parent.oxidation_states = self.states
        centers = [int(back[row]) for row in center_rows]
        copies = [[self.meaning[v][s] for v in joint[order]] for s in range(len(self.configs))]
        kind, fixed, twice = kind[order], fixed[order], twice[order]
        chosen = self._background(parent, kind, fixed, twice, copies, size, deadline)
        if isinstance(chosen, str):
            return chosen
        contents, changed = chosen

        closer = {i: self.closer[s] for i, s in enumerate(source[order].tolist()) if self.closer.get(s)}
        protons = None
        out = []
        for content, inside in zip(contents, self.inside):
            occupancy = frozenset((c[0], i) for i, c in enumerate(content) if c)
            known = {i: parent.atoms.positions[i] + c[1] for i, c in enumerate(content) if c and c[1]}
            if protons:  # new O-H bonds of the first structure are used in all
                known.update({i: np.array(p) for i, p in protons if i not in known and (PROTON, i) in occupancy})
            placed = place_protons(parent, occupancy, self.rng, fixed=known, closer=closer,
                                   keep_out=(parent.atoms.positions[centers], self.radius))
            if placed is None:
                return "no room for O-H bonds"
            if _protons_inside(parent, placed, centers, self.radius) != inside:
                return "kept regions overlap"
            protons = protons or placed
            charge = None if self.charges is None else sum(self.charges[s, str(parent.symbols[i])] for s, i in occupancy)
            out.append(Configuration(parent, occupancy, placed, charge))
        return Reduced(tuple(out), size, tuple(source[order].tolist()), tuple(centers), tuple(changed))

    def _numbers_fit(self, kind, joint, size: int) -> bool:
        """Quick check of counts and charge for an unchanged background."""
        for s, (config, wanted) in enumerate(zip(self.configs, self.limits(size))):
            found = Counter((self.meaning[v][s][0], self.hosts[k]) for k, v in zip(kind, joint) if self.meaning[v][s])
            totals: Counter = Counter()
            for (species, _), number in found.items():
                totals[species] += number
            if any(not low <= totals[species] <= high for species, (low, high) in wanted.items()):
                return False
            if self.charges is not None and sum(self.charges[key] * number for key, number in found.items()) != self.goals[s]:
                return False
        return True

    def _center_row(self, c: int) -> int:
        return int(np.flatnonzero((self.core_sites == c) & (self.core_places == self.lattice.places[c]).all(axis=1))[0])

    def _background(self, parent, kind, fixed, twice, copies, size, deadline):
        """Copy the background; where this breaks a rule, change as few sites as possible."""
        limits = self.limits(size)
        species = sorted({s for allowed in self.allowed for s in allowed})
        near = [(a, b, parent.distances < d - 1e-6) for (a, b), d in self.apart.items()]
        for a, b, _ in near:
            if a == b and parent.shortest_translation < self.apart[a, b] - 1e-6 and any(c and c[0] == a for row in copies for c in row):
                return "defects too close"
        model = cp_model.CpModel()
        x, same = {}, []
        for i in np.flatnonzero(~fixed).tolist():
            now = None if twice[i] else copies[0][i]
            options = self.allowed[kind[i]]
            for s in options:
                x[s, i] = model.new_bool_var("")
                model.add_hint(x[s, i], now is not None and now[0] == s)
            model.add_at_most_one(x[s, i] for s in options)
            if twice[i]:
                continue
            if now is not None:
                same.append(x[now[0], i])
            elif options:
                kept = model.new_bool_var("")
                model.add_exactly_one(kept, *(x[s, i] for s in options))
                same.append(kept)
        total = int((~fixed).sum())
        constant = sum(1 for i in np.flatnonzero(~fixed & ~twice) if copies[0][i] is None and not self.allowed[kind[i]])
        alike = constant + sum(same)
        if self.max_changes is not None:
            model.add(total - alike <= self.max_changes)
        for row, wanted, goal in zip(copies, limits, self.goals):
            inner = Counter((c[0], str(parent.symbols[i])) for i, c in enumerate(row) if c and fixed[i])
            for s in species:
                low, high = wanted.get(s, (0, len(parent) if self.composition is None else 0))
                here = sum(v for (a, _), v in inner.items() if a == s)
                model.add_linear_constraint(sum(v for (a, _), v in x.items() if a == s), low - here, high - here)
            if self.charges is not None:
                model.add(sum(self.charges[s, str(parent.symbols[i])] * v for (s, i), v in x.items())
                          + sum(self.charges[key] * v for key, v in inner.items()) == goal)
            held = {(c[0], i) for i, c in enumerate(row) if c and fixed[i]}
            for a, b, close in near:
                for i, j in np.argwhere(close).tolist():
                    if i == j or (a == b and i > j):
                        continue
                    one, two = (a, i) in held, (b, j) in held
                    if one and two:
                        return "defects too close"
                    terms = [x[key] for key in ((a, i), (b, j)) if key in x]
                    if len(terms) == 2:
                        model.add_bool_or(~terms[0], ~terms[1])
                    elif (one or two) and terms:
                        model.add(terms[0] == 0)
        model.maximize(alike)
        solver = cp_model.CpSolver()
        solver.parameters.num_workers = 1
        solver.parameters.random_seed = int(self.rng.integers(2**31 - 1))
        solver.parameters.max_time_in_seconds = max(0.1, min(10.0, deadline - time.monotonic()))
        status = solver.solve(model)
        if status == cp_model.INFEASIBLE:
            return "copied background breaks a rule" if self.max_changes == 0 else "no background meets the rules"
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return UNDECIDED
        contents, changed = [list(row) for row in copies], []
        for i in np.flatnonzero(~fixed).tolist():
            new = next((s for s in self.allowed[kind[i]] if solver.boolean_value(x[s, i])), None)
            old = copies[0][i]
            if twice[i] or (old[0] if old else None) != new:
                changed.append(i)
                for row in contents:
                    row[i] = (new, None) if new else None
        return contents, changed


UNDECIDED = "not decided in time"


def _charge(species: str, host: str, states: dict[str, int]) -> int:
    """Formal charge of a defect relative to the host atom."""
    if is_vacancy(species):
        return -oxidation_state(host, states)
    if species == PROTON and host != EMPTY:
        return oxidation_state(PROTON, states)
    return oxidation_state(species, states) - oxidation_state(host, states)


def _shortest(cell, pbc) -> float:
    reduced = minkowski_reduce(cell, pbc)[0]
    return float(np.linalg.norm(np.asarray(reduced)[np.asarray(pbc)], axis=1).min())
