"""Series of structures in which one thing changes and everything else stays the same."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np

from .chemistry import oxidation_state
from .configuration import PROTON, Configuration, is_vacancy
from .pairs import environment
from .regions import Region
from .sampling import Draw


@dataclass
class Series:
    """Every background holds one structure per region: the same defects, except that one dopant sits in another region."""
    builder: object = field(repr=False)
    plan: object = field(repr=False)
    labels: list[str]
    members: list[list[Configuration]] = field(repr=False)
    sites: list[list[int]] = field(repr=False)  # site of the moved dopant in every member
    neighbors: list[list[dict]] = field(repr=False)  # its neighbour counts in every member
    species: str
    requested: int
    seed: int
    stopped: str
    matched: list[str]
    rejected: dict[str, int]
    steps: list[dict] = field(default_factory=list, repr=False)
    calls: list[dict] = field(default_factory=list, repr=False)

    def __len__(self) -> int:
        return len(self.members)

    def __iter__(self):
        return iter(self.members)

    def __getitem__(self, k) -> list[Configuration]:
        return self.members[k]

    def named(self) -> list[tuple[str, Configuration]]:
        return [(f"series_{k:04d}_{label}", c) for k, row in enumerate(self.members, 1) for label, c in zip(self.labels, row)]

    def table(self) -> str:
        """One line per structure: background, region, site and neighbours of the moved dopant."""
        lines = []
        for k, (row, sites, near) in enumerate(zip(self.members, self.sites, self.neighbors), 1):
            for label, site, counts in zip(self.labels, sites, near):
                lines.append(f"{k:4d}  {label:12s} site {site:5d}  " + ", ".join(f"{s} {n}" for s, n in counts.items()))
        return "\n".join(lines)

    def methods(self, versions: bool = True) -> str:
        """A draft paragraph for the methods section of a paper; see ``methods_text``. Edit it before you use it."""
        from .methods_text import methods_text
        return methods_text(self, versions)

    def export(self, folder, format: str = "extxyz", fixed=None, rattle_A: float = 0.0, type_order=None):
        """Write every structure; see ``Pool.export``."""
        from .export import _check, _prepare, _records, _write
        order = _check(self, format, fixed, rattle_A, type_order)
        folder, rows = _prepare(folder), []
        for k, (row, sites, near) in enumerate(zip(self.members, self.sites, self.neighbors), 1):
            for label, config, site, counts in zip(self.labels, row, sites, near):
                name = f"series_{k:04d}_{label}"
                rows.append({"name": name, "background": k, "member": label, "moved_species": self.species, "site": site,
                             "neighbors_of_moved": counts, **_write(config, folder, name, format, fixed=fixed, rattle_A=rattle_A, type_order=order)})
        lines = [f"- Members: {', '.join(self.labels)}", f"- Requested backgrounds: {self.requested}", f"- Written backgrounds: {len(self)}",
                 f"- Stopped because: {self.stopped}", f"- Neighbours kept equal for: {', '.join(self.matched) or 'nothing'}"]
        lines += [f"- Backgrounds skipped, {reason}: {n}" for reason, n in self.rejected.items()]
        _records(self, folder, rows, lines)
        return folder


def make_series(builder, n: int, species: str, regions, seed: int = 0, match=True, shells: int = 1, time_limit: float = 120.0) -> Series:
    from .builder import _storable
    from .chemistry import whole
    n = whole("n", n, 1)
    if isinstance(regions, dict):
        labels, regions = list(regions), list(regions.values())
    else:
        regions = list(regions)
        labels = [f"{k:02d}" for k in range(1, len(regions) + 1)]
    regions = [Region.from_spec(r["region"], r["text"]) if isinstance(r, dict) else r for r in regions]
    if len(regions) < 2:
        raise ValueError("A series needs at least two regions.")
    plan, problem = builder._ready()
    if builder._both_faces:
        raise ValueError("A series moves a single dopant, so it cannot be combined with equal_faces().")
    if species == PROTON or is_vacancy(species):
        raise ValueError("Only dopants can be moved.")
    p = builder.parent
    for host in builder._hosts(species):
        areas = [p.sites(host) & r.sites(p) for r in regions]
        if all(areas):
            break
    if not all(areas):
        raise ValueError("Every region must contain sites of the element that the dopant replaces.")
    if sum(len(a) for a in areas) != len(frozenset().union(*areas)):
        raise ValueError("The regions must not overlap.")
    present = sorted(problem.eligible)
    matched = present if match is True else [] if match is False else list(match)
    if not set(matched) <= set(present):
        raise ValueError(f"match can contain {present}.")
    if shells < 1:
        raise ValueError("shells counts from 1.")
    near, gaps = {}, p.distances
    for other in present:
        inner = np.zeros(len(p))
        for k in range(1, shells + 1):
            outer = np.zeros(len(p))
            for h in builder._hosts(other):
                outer[p.symbols == h] = p.shell_cutoff(p.sites(host), p.sites(h), k)
            near[other if k == 1 else f"{other} (shell {k})"] = (other, (gaps >= inner) & (gaps < outer))
            inner = outer
    matched = [label for label, (other, _) in near.items() if other in matched]
    draw = Draw(builder, problem, seed, True, True, time_limit)
    found, rejected = [], Counter()
    while len(found) < n and (config := draw.next(plan.charge)) is not None:
        used = {i for _, i in config.occupancy}
        covered = {i for a in config.adsorbates for i in (*a.sites, *a.hosts)}
        here = [i for i in config.sites(species) if i in areas[0] and i not in covered]
        if not here:
            rejected[f"no {species} in the first region"] += 1
            continue
        i = here[int(draw.rng.integers(len(here)))]
        background = config.occupancy - {(species, i)}
        first = environment(background, near, i)
        row, sites, counts, reason = [config], [i], [first], ""
        for area in areas[1:]:
            free = sorted(area - used - covered)
            for k in draw.rng.permutation(len(free)):
                j = free[k]
                after = environment(background, near, j)
                if any(first[s] != after[s] for s in matched):
                    reason = reason or "no site keeps the same neighbours"
                    continue
                moved = background | {(species, j)}
                if problem.violations(moved):
                    reason = "every matching site breaks a rule"
                    continue
                row.append(Configuration(p, moved, config.protons, config.charge, adsorbates=config.adsorbates))
                sites.append(j)
                counts.append(after)
                break
            else:
                rejected[reason or "no free site in a region"] += 1
                break
        else:
            found.append((row, sites, counts))
    call = {"n": n, "species": species, "regions": dict(zip(labels, regions)), "seed": seed,
            "match": match if isinstance(match, bool) else list(match), "shells": shells, "time_limit": time_limit}
    stored = _storable(call)
    stored["regions"] = {k: {"region": r.spec, "text": r.text} for k, r in zip(labels, regions)}
    return Series(builder, plan, labels, [r for r, _, _ in found], [s for _, s, _ in found], [c for _, _, c in found], species, n, seed,
                  "complete" if len(found) == n else draw.stopped, matched, dict(rejected), list(builder.recipe),
                  [{"call": "series", **stored}])


def strain_series(config: Configuration, strains) -> dict[str, Configuration]:
    """The same defects in strained cells. Keys are like '-1%' or '+2%'.

    Each value is a strain as for ``Builder.strain``: one number or three. Sites keep their fractional positions,
    and every O-H bond and adsorbate keeps its shape and moves with its site. Nothing is relaxed.
    """
    from .builder import Builder
    p = config.parent
    out = {}
    for e in strains:
        made = Builder(p.atoms, surface=p.surface, oxidation_states=p.oxidation_states).strain(e)
        q = made.parent
        move = q.atoms.positions - p.atoms.positions
        protons = tuple((o, tuple(float(v) for v in np.add(x, move[o]))) for o, x in config.protons)
        adsorbates = tuple(replace(a, positions=a.positions + move[a.hosts]) for a in config.adsorbates)
        values = np.ravel(e)
        key = "/".join(f"{100 * float(v):+g}%" for v in values).replace("+0%", "0%")
        out[key] = Configuration(q, config.occupancy, protons, config.charge, config.degeneracy, adsorbates)
    return out


def swap_species(config: Configuration, old: str, new: str) -> Configuration:
    """The same structure with every ``old`` replaced by ``new``, such as Y by Sc, In or Gd on the same sites.

    Both must have the same oxidation state, so that the vacancies and protons still balance the charge.
    """
    if not config.sites(old):
        raise ValueError(f"The structure contains no {old}.")
    if old == PROTON or is_vacancy(old) or new == PROTON or is_vacancy(new):
        raise ValueError("Only dopants can be swapped.")
    states = config.parent.oxidation_states
    if oxidation_state(old, states) != oxidation_state(new, states):
        raise ValueError(f"{old} and {new} have different oxidation states, so the charge would change.")
    occupancy = frozenset((new if s == old else s, i) for s, i in config.occupancy)
    return Configuration(config.parent, occupancy, config.protons, config.charge, config.degeneracy, config.adsorbates)


def hydration_series(builder, config: Configuration, values, n: int = 1, seed: int = 0, time_limit: float = 60.0) -> dict[str, object]:
    """For every hydration, structures with exactly the dopants of ``config``. Keys are the hydrations as written.

    ``builder`` is the one that made ``config``; its compensation region and rules are used again, but the dopants
    stay on their sites. Each value is a ``Pool`` of up to ``n`` structures.
    """
    from .builder import Builder
    from .chemistry import exact
    if builder._compensation is None:
        raise ValueError("The builder has no compensate() rule, so there is no hydration to change.")
    rule, region = builder._compensation
    p = builder.parent
    out = {}
    for value in values:
        made = Builder(p.atoms, surface=p.surface, oxidation_states=builder.oxidation_states)
        made._mixed = builder._mixed
        for dopant, host in dict.fromkeys((s.dopant, s.host) for s in builder._substitutions):
            sites = [i for i in config.sites(dopant) if p.symbols[i] == host]
            if sites:
                made.substitute(host, dopant, count=len(sites), region=Region.ids(sites), antisite=dopant in p.symbols)
        for element, (count, where) in builder._vacancies.items():
            made.vacancies(count, region=where, element=element)
        made.compensate(hydration=exact(value), region=region, vacancy=rule.element, charge=rule.charge)
        made._separations, made._pair_counts = list(builder._separations), list(builder._pair_counts)
        made._quotas, made._bonds = list(builder._quotas), list(builder._bonds)
        out[str(value)] = made.generate(n, seed=seed, time_limit=time_limit)
    return out
