"""Copy a defect with its surroundings into another host, another orientation or another cell."""
from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from ase.neighborlist import neighbor_list
from scipy.optimize import linear_sum_assignment

from ..builder import Builder
from ..chemistry import whole
from ..configuration import PROTON, Configuration, is_vacancy, vacancy
from ..parent import Parent
from ..protons import BOND, overlap, place_protons
from .reduce import _charge, _content


@dataclass(frozen=True)
class Transferred:
    """One way to put the defects into the target."""
    configuration: Configuration
    site_map: dict[int, int] = field(repr=False)  # source site -> target site, for all matched sites within the radius
    matched: int  # source sites within the radius that have a partner
    total: int
    residual_A: float  # largest distance between a matched site and its partner, after the lattices were fitted
    strain: float  # largest change of length between the two lattices
    rotation: np.ndarray = field(repr=False)


def transfer(source: Configuration, target, center: int, at: int, radius_A: float, species_map: dict[str, str] | None = None,
             tolerance_A: float = 0.5, max_strain: float = 0.15, min_match: float = 1.0,
             oxidation_states: dict[str, int] | None = None) -> list[Transferred]:
    """Repeat the defects around one site of ``source`` at a site of ``target``.

    Dopants, vacancies and O-H bonds within ``radius_A`` of the site ``center`` are put on the matching sites around ``at``.

    - ``target`` is a builder, a parent or a configuration. Defects that a configuration already has are kept.
    - ``species_map`` translates elements of the source, hosts and dopants alike, such as ``{"Zr": "Sn", "Y": "Sc"}``.
    - The two lattices may be turned and strained against each other. Mirror images are not used.
    - ``min_match`` is the share of source sites that need a partner. Lower it for a target at a surface. Sites with a
      defect always need one.

    Oxidation states given to the builders are used; ``oxidation_states`` adds or replaces some.

    Returns all different results, the best fit first. They differ in orientation. An O-H bond is turned with
    its surroundings and keeps its length. Energies are not transferred: each result is a starting structure.
    """
    names = species_map or {}
    parent, occupied, protons = _target(target)
    center, at, radius_A = whole("center", center), whole("at", at), float(radius_A)
    if center >= len(source.parent) or at >= len(parent):
        raise ValueError("center and at must be site IDs of the source and the target.")
    if source.adsorbates:
        raise ValueError("Structures with adsorbates cannot be transferred yet.")
    if not (radius_A > 0 and tolerance_A > 0 and 0 <= max_strain < 1 and 0 < min_match <= 1):
        raise ValueError("Check radius_A, tolerance_A, max_strain and min_match.")
    if source.parent.shortest_translation <= 2 * radius_A:
        raise ValueError(f"radius_A must be below half the shortest period of the source ({source.parent.shortest_translation / 2:.2f} A), "
                         "or one site would be copied twice.")
    host = {s: names.get(s, s) for s in set(source.parent.symbols.tolist())}
    if host[str(source.parent.symbols[center])] != parent.symbols[at]:
        raise ValueError(f"Site {at} of the target is {parent.symbols[at]}, but {host[str(source.parent.symbols[center])]} is needed there.")

    ids, points = _around(source.parent, center, radius_A)
    roles = np.array([host[str(source.parent.symbols[i])] for i in ids])
    reach = radius_A * (1 + max_strain) + tolerance_A
    target_ids, target_points = _around(parent, at, reach)
    target_roles = parent.symbols[target_ids]
    content = _content(source)
    defects = [k for k, i in enumerate(ids) if content[i]]
    if not defects:
        raise ValueError("There is no defect within radius_A of the center.")

    before = overlap(source.parent, source.occupancy, source.protons)
    there = overlap(parent, occupied, protons)
    results, why = {}, Counter()
    for matrix in _orientations(points, roles, target_points, target_roles, max_strain):
        fit = _match(matrix, points, roles, target_points, target_roles, tolerance_A)
        if fit is None:
            why["the surroundings do not match"] += 1
            continue
        matrix, pairs, residual = fit
        u, stretch, v = np.linalg.svd(matrix)
        strain = float(np.abs(stretch - 1).max())
        if strain > max_strain + 1e-9 or np.linalg.det(matrix) <= 0:
            why["the lattices differ too much"] += 1
            continue
        if len(pairs) < min_match * len(ids) - 1e-9 or any(k not in pairs for k in defects):
            why["some sites have no partner"] += 1
            continue
        site_map = {int(ids[k]): int(target_ids[m]) for k, m in pairs.items()}
        if len(set(site_map.values())) < len(site_map):
            why["two sites fall on one, so the target cell is too small"] += 1
            continue
        # An O-H bond may stay as close to its neighbours as it was, and a little closer in a compressed host.
        closer = {**there, **{site_map[s]: v + 2 * strain for s, v in before.items() if s in site_map}}
        made = _place(content, [ids[k] for k in defects], site_map, u @ v, names, parent, occupied, protons, closer,
                      {**source.parent.oxidation_states, **parent.oxidation_states, **(oxidation_states or {})})
        if isinstance(made, str):
            why[made] += 1
            continue
        key = (made.occupancy, tuple((o, tuple(np.round(p, 2))) for o, p in sorted(made.protons)))
        item = Transferred(made, site_map, len(pairs), len(ids), residual, strain, u @ v)
        if key not in results or (residual, -len(pairs)) < (results[key].residual_A, -results[key].matched):
            results[key] = item
    if not results:
        text = "; ".join(f"{reason} ({n}x)" for reason, n in why.most_common()) or "no three neighbours fix the orientation; use a larger radius_A"
        raise ValueError(f"The defects cannot be placed at site {at}: {text}.")
    return sorted(results.values(), key=lambda r: (-r.matched, round(r.residual_A, 4), round(r.strain, 4), -round(float(np.trace(r.rotation)), 4)))


def _target(target) -> tuple[Parent, frozenset, tuple]:
    if isinstance(target, Configuration):
        if target.adsorbates:
            raise ValueError("A target with adsorbates is not supported yet.")
        return target.parent, target.occupancy, target.protons
    if isinstance(target, Builder):
        return target.parent, frozenset(), ()
    if isinstance(target, Parent):
        return target, frozenset(), ()
    raise ValueError("target must be a builder, a parent or a configuration.")


def _around(parent: Parent, center: int, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Sites within the radius and their vectors from the centre, which comes first."""
    i, j, d = neighbor_list("ijD", parent.atoms, radius + 1e-6)
    ids, vectors = np.append(center, j[i == center]), np.vstack([np.zeros(3), d[i == center]])
    order = np.argsort(np.linalg.norm(vectors, axis=1).round(6), kind="stable")
    return ids[order], vectors[order]


def _orientations(points, roles, others, other_roles, max_strain):
    """Linear maps that send three neighbours of the source onto three neighbours of the target with the same roles."""
    lengths = np.linalg.norm(points, axis=1)
    chosen: list[int] = []
    for k in range(1, len(points)):
        trial = points[[*chosen, k]] / lengths[[*chosen, k], None]
        if np.linalg.svd(trial, compute_uv=False)[-1] > 0.3:  # clearly not on one line or in one plane
            chosen.append(k)
        if len(chosen) == 3:
            break
    if len(chosen) < 3:
        return
    base = np.linalg.inv(points[chosen])
    far = np.linalg.norm(others, axis=1)
    options = [np.flatnonzero((other_roles == roles[k]) & (np.abs(far / lengths[k] - 1) <= max_strain + 0.05) & (far > 1e-6)) for k in chosen]
    for trio in itertools.product(*options):
        if len(set(trio)) == 3:
            matrix = base @ others[list(trio)]
            if np.linalg.det(matrix) > 0 and np.abs(np.linalg.svd(matrix, compute_uv=False) - 1).max() <= max_strain + 0.1:
                yield matrix


def _match(matrix, points, roles, others, other_roles, tolerance):
    """Pair the sites one to one, improve the fit, and repeat until the pairs no longer change."""
    pairs: dict[int, int] = {}
    for _ in range(10):
        gaps = np.linalg.norm((points @ matrix)[:, None] - others[None], axis=2)
        gaps[roles[:, None] != other_roles[None]] = 1e3
        rows, columns = linear_sum_assignment(np.where(gaps <= tolerance, gaps, 1e3))
        new = {int(r): int(c) for r, c in zip(rows, columns) if gaps[r, c] <= tolerance}
        if new.get(0) != 0 or np.linalg.matrix_rank(points[list(new)], tol=1e-3) < 3:
            return None
        if new == pairs:
            break
        pairs = new
        matrix = np.linalg.lstsq(points[list(pairs)], others[list(pairs.values())], rcond=None)[0]
    gaps = np.linalg.norm(points[list(pairs)] @ matrix - others[list(pairs.values())], axis=1)
    return matrix, pairs, float(gaps.max())


def _place(content, sites, site_map, rotation, names, parent, occupied, protons, closer, states) -> Configuration | str:
    used, occupancy = {i for _, i in occupied}, set(occupied)
    known = {o: np.array(p) for o, p in protons}
    for site in sites:
        species, bond = content[site]
        new = site_map[int(site)]
        if new in used:
            return "a needed site already holds a defect"
        if is_vacancy(species):
            species = vacancy(str(parent.symbols[new]))
        elif species != PROTON:
            species = names.get(species, species)
            if species == parent.symbols[new]:
                return f"{species} is already the host atom there"
        occupancy.add((species, new))
        if bond:
            known[new] = parent.atoms.positions[new] + np.array(bond) @ rotation * (BOND / np.linalg.norm(bond))
    placed = place_protons(parent, frozenset(occupancy), np.random.default_rng(0), fixed=known, closer=closer)
    if placed is None:
        return "an O-H bond is too close to another atom"
    try:
        total = sum(_charge(s, str(parent.symbols[i]), states) for s, i in occupancy)
    except ValueError:
        total = None
    return Configuration(parent, frozenset(occupancy), placed, total)
