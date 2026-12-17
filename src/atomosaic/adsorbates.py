"""Put molecules, atoms or split water on one side of a slab."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.build import molecule
from ase.data import atomic_numbers, covalent_radii
from ase.geometry import get_distances
from scipy.spatial import Delaunay


@dataclass(frozen=True)
class Adsorbate:
    name: str
    sites: tuple[int, ...]  # parent sites it was placed on: 1 for atop, 2 for bridge, 3 or 4 for hollow
    symbols: tuple[str, ...]
    positions: tuple[tuple[float, float, float], ...]
    hosts: tuple[int, ...]  # parent site that each atom belongs to


@dataclass(frozen=True)
class AdsorbateRule:
    name: str
    atoms: Atoms = field(hash=False)  # the binding atom is first, at the origin; the rest points to +z
    count: int
    on: str
    site: str
    side: str
    height_A: float | None
    split_water: bool
    depth_A: float

    @property
    def label(self) -> str:
        return f"{self.name}*"


def template(species, bind: str | None) -> tuple[str, Atoms]:
    """Molecule with its binding atom at the origin and the rest above it."""
    if isinstance(species, Atoms):
        name, atoms = species.get_chemical_formula(), Atoms(species.symbols, positions=species.positions)
    else:
        name = species
        atoms = Atoms(species) if species in atomic_numbers else molecule(species)
    symbols = atoms.get_chemical_symbols()
    if bind is None:
        bind = "C" if name == "CO" else next((s for s in symbols if s != "H"), symbols[0])
    if bind not in symbols:
        raise ValueError(f"{name} has no {bind} atom to bind with.")
    first = symbols.index(bind)
    atoms = atoms[[first, *(k for k in range(len(atoms)) if k != first)]]
    atoms.positions -= atoms.positions[0]
    if len(atoms) > 1:
        rest = atoms.positions[1:].mean(axis=0)
        if np.linalg.norm(rest) > 0.1:
            atoms.rotate(rest, (0, 0, 1), center=(0, 0, 0))
    return name, atoms


def anchors(parent, symbols: dict[int, str], rule: AdsorbateRule) -> list[tuple[tuple[int, ...], np.ndarray]]:
    """Possible places: the parent sites involved, and the point between them."""
    depth = parent.depth(rule.side)
    sites = [i for i, s in symbols.items() if s == rule.on and depth[i] <= rule.depth_A]
    if not sites:
        return []
    p = parent.atoms.positions
    if rule.site == "atop":
        return [((i,), p[i]) for i in sites]
    # Work with the periodic copies around the cell, seen along the normal.
    cell = parent.atoms.cell.array
    shifts = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    ids = np.array([i for _ in shifts for i in sites])
    points = np.concatenate([p[sites] + a * cell[0] + b * cell[1] for a, b in shifts])
    e1 = cell[0] / np.linalg.norm(cell[0])
    flat = points @ np.array([e1, np.cross(parent.normal, e1)]).T
    home = len(sites) * shifts.index((0, 0))
    found: list[tuple[tuple[int, ...], np.ndarray]] = []
    if rule.site == "bridge":
        gap = np.linalg.norm(points[home: home + len(sites), None] - points[None], axis=2)
        near = gap[gap > 1e-3].min()
        for k, m in zip(*np.where((gap > 1e-3) & (gap < near + 0.3))):
            found.append((tuple(sorted({int(ids[home + k]), int(ids[m])})), (points[home + k] + points[m]) / 2))
    else:
        for corner in Delaunay(flat).simplices:
            a, b, c = flat[corner]
            matrix = 2 * np.array([b - a, c - a])
            if abs(np.linalg.det(matrix)) < 1e-3:
                continue
            centre = np.linalg.solve(matrix, [b @ b - a @ a, c @ c - a @ a])
            reach = np.linalg.norm(centre - a)
            around = np.flatnonzero(np.linalg.norm(flat - centre, axis=1) < reach + 0.2)
            middle = points[around].mean(axis=0)
            if len(around) <= 6 and np.linalg.norm(flat[around].mean(axis=0) - centre) < 0.3:
                found.append((tuple(sorted({int(i) for i in ids[around]})), middle))
    # Keep one copy of each place.
    inverse, kept, seen = np.linalg.inv(cell), [], []
    for group, point in found:
        frac = (point @ inverse) % 1.0
        if not any(np.abs((frac - old + 0.5) % 1.0 - 0.5)[:2].max() < 1e-2 for old in seen):
            seen.append(frac)
            kept.append((group, point))
    return kept


def _bond(a: str, b: str) -> float:
    return float(covalent_radii[atomic_numbers[a]] + covalent_radii[atomic_numbers[b]])


def place(parent, solid: Atoms, ids: list[int], rules: list[AdsorbateRule], rng: np.random.Generator) -> tuple[Adsorbate, ...] | None:
    """Place all adsorbates in random places and directions without close contacts, or return None.

    ``solid`` is the finished slab and ``ids`` the parent site of each atom (-1 for protons).
    """
    symbols = {i: s for i, s in zip(ids, solid.get_chemical_symbols()) if i >= 0}
    all_symbols, all_positions, all_ids = solid.get_chemical_symbols(), solid.positions.copy(), list(ids)
    done: list[Adsorbate] = []
    used: set[tuple] = set()
    for rule in rules:
        places = anchors(parent, symbols, rule)
        out = parent.normal if rule.side == "top" else -parent.normal
        e1 = np.linalg.svd(out[None])[2][1]
        frame = np.array([e1, np.cross(out, e1), out])
        left = rule.count
        for k in rng.permutation(len(places)):
            if left == 0:
                break
            group, point = places[k]
            key = (rule.side, group, tuple(np.round(point, 2)))
            if key in used:
                continue
            bond = 1.05 * max(_bond(symbols[i], rule.atoms[0].symbol) for i in group)
            spread = 0.0 if rule.site == "atop" else _in_plane(parent, group[0], point, out)
            height = rule.height_A if rule.height_A is not None else float(np.sqrt(max(bond ** 2 - spread ** 2, 0.6 ** 2)))
            for _ in range(8):
                turn = rng.random() * 2 * np.pi
                spin = np.array([[np.cos(turn), np.sin(turn), 0], [-np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
                where = rule.atoms.positions @ spin @ frame + point + height * out
                names, hosts = rule.atoms.get_chemical_symbols(), [group[0]] * len(rule.atoms)
                if rule.split_water:
                    proton = _proton(parent, symbols, where[0], out, rule, all_positions, all_symbols, all_ids, solid)
                    if proton is None:
                        continue
                    where, names, hosts = np.vstack([where, proton[1]]), [*names, "H"], [*hosts, proton[0]]
                if _free(where, names, hosts, group, all_positions, all_symbols, all_ids, solid):
                    done.append(Adsorbate(rule.name, group, tuple(names), tuple(tuple(map(float, v)) for v in where), tuple(hosts)))
                    all_positions = np.vstack([all_positions, where])
                    all_symbols = [*all_symbols, *names]
                    all_ids += [-1] * len(names)
                    used.add(key)
                    left -= 1
                    break
        if left:
            return None
    return tuple(done)


def _in_plane(parent, site: int, point, out) -> float:
    gap = get_distances(parent.atoms.positions[[site]], [point], cell=parent.atoms.cell, pbc=parent.atoms.pbc)[0][0, 0]
    return float(np.linalg.norm(gap - (gap @ out) * out))


def _proton(parent, symbols, oxygen_position, out, rule, positions, all_symbols, ids, solid):
    """The H of split water goes on the nearest free surface oxygen, pointing outwards."""
    depth = parent.depth(rule.side)
    taken = [positions[k] for k, s in enumerate(all_symbols) if s == "H"]
    options = [i for i, s in symbols.items() if s == "O" and depth[i] <= rule.depth_A + 1.0]
    if not options:
        return None
    p = parent.atoms.positions
    gap = get_distances([oxygen_position], p[options], cell=solid.cell, pbc=solid.pbc)[1][0]
    for k in np.argsort(gap.round(6), kind="stable"):
        spot = p[options[k]] + 0.98 * out
        if not taken or get_distances([spot], taken, cell=solid.cell, pbc=solid.pbc)[1].min() > 1.5:
            return options[k], spot
    return None


def _free(where, names, hosts, group, positions, symbols, ids, solid) -> bool:
    gap = get_distances(where, positions, cell=solid.cell, pbc=solid.pbc)[1]
    for a, (name, host) in enumerate(zip(names, hosts)):
        for b in np.flatnonzero(gap[a] < 3.0):
            if ids[b] >= 0 and (ids[b] == host or (a == 0 and ids[b] in group)):
                continue  # the atom it is bonded to
            if gap[a, b] < max(1.5, 0.95 * _bond(name, symbols[b])):
                return False
    inner = get_distances(where, where, cell=solid.cell, pbc=solid.pbc)[1]
    return len(where) < 2 or inner[np.triu_indices(len(where), 1)].min() > 0.6
