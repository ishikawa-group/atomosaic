"""Random starting structures at a chosen density, as a box or as a layer on a slab.

Atoms are placed at random and then pushed apart until no pair is too close.
The result is an initial guess for later melting, annealing or relaxation. The
right density without close contacts does not make it a realistic glass.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.data import atomic_masses, atomic_numbers, covalent_radii
from ase.formula import Formula
from ase.neighborlist import neighbor_list

AVOGADRO = 0.602214076  # (g/cm3) / (amu/A3) conversion
ANIONS = {"O", "F", "N", "S", "Se", "Cl", "Br", "I"}


class PackingError(RuntimeError):
    """No placement without close contacts was found. This does not prove there is none."""


@dataclass
class Filling:
    atoms: Atoms = field(repr=False)
    placed: int  # number of atoms that were filled in
    density_g_cm3: float
    target_density_g_cm3: float
    nearest: dict[str, float]  # shortest distance found for each element pair
    allowed: dict[str, float]  # shortest distance allowed for each element pair
    coordination: dict[str, float]  # mean number of anions around each cation


def default_distance(a: str, b: str) -> float:
    """Shortest allowed distance: loose enough to pack, tight enough to avoid overlap."""
    bond = float(covalent_radii[atomic_numbers[a]] + covalent_radii[atomic_numbers[b]])
    if a in ANIONS and b in ANIONS:
        return 2.2
    if a in ANIONS or b in ANIONS:
        return round(0.85 * bond, 2)
    return round(max(2.6, 0.85 * bond), 2)


def _limits(elements, given: dict[str, float] | None) -> dict[tuple[str, str], float]:
    given = {tuple(sorted(k.split("-"))): float(v) for k, v in (given or {}).items()}
    names = sorted(set(elements))
    pairs = {(a, b): given.get((a, b), default_distance(a, b)) for a in names for b in names if a <= b}
    unknown = set(given) - set(pairs)
    if unknown:
        raise ValueError(f"min_distances names pairs that are not present: {sorted('-'.join(x) for x in unknown)}")
    return pairs


def _units(composition: str) -> tuple[dict[str, int], float]:
    count = Formula(composition).reduce()[0].count()
    return count, sum(atomic_masses[atomic_numbers[s]] * n for s, n in count.items())


def amorphous_box(composition: str, density_g_cm3: float, n_atoms: int, seed: int = 0,
                  min_distances: dict[str, float] | None = None) -> Filling:
    """A cubic periodic box of a random structure with exact stoichiometry."""
    unit, mass = _units(composition)
    size = sum(unit.values())
    if density_g_cm3 <= 0:
        raise ValueError("The density must be positive.")
    if n_atoms < size or n_atoms % size:
        low = max(1, n_atoms // size) * size
        raise ValueError(f"{n_atoms} atoms cannot give exact {composition}. Use {low} or {low + size}.")
    units = n_atoms // size
    volume = units * mass / (density_g_cm3 * AVOGADRO)
    side = volume ** (1 / 3)
    symbols = [s for s, n in unit.items() for _ in range(n * units)]
    box = Atoms(symbols, positions=np.zeros((n_atoms, 3)), cell=[side] * 3, pbc=True)
    rng = np.random.default_rng(seed)
    box.positions = rng.random((n_atoms, 3)) * side
    limits = _limits(symbols, min_distances)
    _push_apart(box, np.ones(n_atoms, bool), limits, rng)
    box.wrap()
    box.set_array("part", np.array(["amorphous"] * n_atoms))
    return _report(box, np.ones(n_atoms, bool), limits, density_g_cm3, density_g_cm3)


def coat(slab: Atoms, composition: str, thickness_A: float, density_g_cm3: float, side: str = "top", gap_A: float = 1.5,
         vacuum_total_A: float = 20.0, seed: int = 0, min_distances: dict[str, float] | None = None) -> Filling:
    """Fill a layer above (or below) a slab. The slab atoms do not move.

    The nominal layer volume is surface area x thickness and excludes the gap and
    the vacuum. Only whole formula units are used, so the real density is reported.
    """
    if side not in ("top", "bottom"):
        raise ValueError("side must be 'top' or 'bottom'.")
    if thickness_A <= 0 or density_g_cm3 <= 0:
        raise ValueError("Thickness and density must be positive.")
    unit, mass = _units(composition)
    cell = slab.cell.array.copy()
    normal = np.cross(cell[0], cell[1])
    area = np.linalg.norm(normal)
    normal /= area
    if normal @ cell[2] < 0:
        normal = -normal
    units = round(density_g_cm3 * AVOGADRO * area * thickness_A / mass)
    if units < 1:
        raise ValueError("The layer is too thin for one formula unit.")
    density = units * mass / (AVOGADRO * area * thickness_A)
    height = slab.positions @ normal
    total = np.ptp(height) + gap_A + thickness_A
    base = vacuum_total_A / 2 + (gap_A + thickness_A if side == "bottom" else 0)
    out = slab.copy()
    out.positions += (base - height.min()) * normal
    cell[2] = normal * (total + vacuum_total_A)
    out.set_cell(cell)
    out.pbc = [True, True, False]
    low = base + np.ptp(height) + gap_A if side == "top" else base - gap_A - thickness_A
    symbols = [s for s, n in unit.items() for _ in range(n * units)]
    rng = np.random.default_rng(seed)
    flat = rng.random((len(symbols), 2)) @ cell[:2]
    layer = Atoms(symbols, positions=flat + (low + rng.random(len(symbols)) * thickness_A)[:, None] * normal)
    part = list(slab.arrays["part"]) if "part" in slab.arrays else ["crystal"] * len(slab)
    for key in [k for k in out.arrays if k not in ("numbers", "positions")]:
        del out.arrays[key]
    out += layer
    out.set_array("part", np.array(part + ["amorphous"] * len(layer), dtype="U16"))
    free = np.arange(len(out)) >= len(slab)
    limits = _limits(out.get_chemical_symbols(), min_distances)
    _push_apart(out, free, limits, rng, walls=(normal, low, low + thickness_A))
    return _report(out, free, limits, density, density_g_cm3)


def _overlaps(atoms: Atoms, free: np.ndarray, limits):
    i, j, d, vector = neighbor_list("ijdD", atoms, {k: v for k, v in limits.items()})
    keep = free[i]
    return i[keep], j[keep], d[keep], vector[keep]


def _push_apart(atoms: Atoms, free, limits, rng, walls=None, steps: int = 3000, margin: float = 0.02) -> None:
    """Move free atoms away from anything that is closer than allowed."""
    wide = {k: v + margin for k, v in limits.items()}
    numbers = atoms.get_chemical_symbols()
    table = {**wide, **{(b, a): v for (a, b), v in wide.items()}}
    best, since = np.inf, 0
    for step in range(steps):
        i, j, d, vector = _overlaps(atoms, free, wide)
        want = np.array([table[numbers[a], numbers[b]] for a, b in zip(i, j)])
        if len(i) == 0 or (want - d).max() < margin:
            return
        overlap = float(np.maximum(want - d, 0).sum())
        best, since = (overlap, 0) if overlap < 0.99 * best else (best, since + 1)
        if since > 250:  # no progress, even after shaking
            break
        direction = vector / np.maximum(d, 1e-3)[:, None]
        share = np.where(free[j], 0.5, 1.0)  # a fixed partner does not give way
        move = np.zeros((len(atoms), 3))
        np.add.at(move, i, -((want - d) * share)[:, None] * direction)
        length = np.linalg.norm(move, axis=1, keepdims=True)
        move *= np.minimum(1.0, 0.4 / np.maximum(length, 1e-9))
        if step % 100 == 99:  # shake the atoms that are stuck
            stuck = np.unique(i)
            move[stuck] += rng.normal(0, 0.3, (len(stuck), 3))
        atoms.positions[free] += move[free]
        if walls:
            normal, low, high = walls
            h = atoms.positions @ normal
            atoms.positions[free] += (np.clip(h, low, high) - h)[free, None] * normal
    i, j, d, _ = _overlaps(atoms, free, limits)
    left = sorted({"-".join(sorted((numbers[a], numbers[b]))) for a, b in zip(i, j)})
    raise PackingError(f"{len(i)} contacts are still too close ({', '.join(left)}). Try another seed, a lower density "
                       "or smaller min_distances. This does not prove that no solution exists.")


def _report(atoms, free, limits, density, target) -> Filling:
    symbols = np.array(atoms.get_chemical_symbols())
    nearest = {}
    i, j, d = neighbor_list("ijd", atoms, {k: v + 1.5 for k, v in limits.items()})
    touching = free[i] | free[j]
    for a, b in limits:
        here = touching & (symbols[i] == a) & (symbols[j] == b)
        if here.any():
            nearest[f"{a}-{b}"] = round(float(d[here].min()), 3)
    coordination = {}
    for cation in sorted(set(symbols[free].tolist()) - ANIONS):
        close = free[i] & (symbols[i] == cation) & np.isin(symbols[j], list(ANIONS))
        reach = np.array([1.35 * limits[tuple(sorted((cation, s)))] for s in symbols[j[close]]])
        coordination[cation] = round(float((d[close] < reach).sum() / (free & (symbols == cation)).sum()), 2)
    return Filling(atoms, int(free.sum()), float(density), float(target), nearest,
                   {"-".join(k): v for k, v in limits.items()}, coordination)


@dataclass
class Refined:
    atoms: Atoms = field(repr=False)
    cost_before: float
    cost_after: float
    accepted: int  # moves kept
    coordination_before: dict[str, dict[int, int]]  # for every target, such as 'Si-O': {3: 10, 4: 90}
    coordination_after: dict[str, dict[int, int]]


def refine_coordination(atoms: Atoms, targets: dict[str, tuple[int, float]], bond_lengths: dict[str, float] | None = None,
                        steps: int = 30000, step_A: float = 0.25, temperature: float = 0.5, seed: int = 0,
                        min_distances: dict[str, float] | None = None) -> Refined:
    """Move atoms of a random structure until their coordination numbers come close to chosen values.

    ``targets`` maps a pair to (number, cutoff): ``{"Si-O": (4, 2.0), "O-Si": (2, 2.0)}`` asks for four O within 2.0 A of
    every Si and two Si around every O. ``bond_lengths`` such as ``{"Si-O": 1.62}`` also pulls bonded pairs towards that
    length. Single atoms are moved at random and a move is kept by the Metropolis rule while the temperature falls to zero;
    no move may bring a pair closer than ``min_distances`` (the defaults of ``amorphous_box``). Only atoms of the part
    'amorphous' move if the structure has parts. This is a geometric fit, not a simulation: anneal or relax the result.
    """
    rng = np.random.default_rng(seed)
    out = atoms.copy()
    symbols = np.array(out.get_chemical_symbols())
    free = out.arrays["part"] == "amorphous" if "part" in out.arrays else np.ones(len(out), bool)
    if not free.any():
        raise ValueError("No atom may move.")
    specs = []
    for key, (number, cutoff) in targets.items():
        a, b = key.split("-")
        if a not in symbols or b not in symbols:
            raise ValueError(f"{key}: the structure contains no {a if a not in symbols else b}.")
        specs.append((key, symbols == a, symbols == b, int(number), float(cutoff), (bond_lengths or {}).get(key)))
    limits = _limits(symbols, min_distances)
    floor = np.array([[limits[tuple(sorted((p, q)))] for q in symbols] for p in sorted(set(symbols))])
    row_of = {s: k for k, s in enumerate(sorted(set(symbols)))}
    cell, pbc = out.cell.array, out.pbc
    inverse = np.linalg.inv(cell)
    heights = out.positions[free] @ (np.cross(cell[0], cell[1]) / np.linalg.norm(np.cross(cell[0], cell[1])))
    window = (heights.min(), heights.max()) if not pbc[2] else None
    normal = np.cross(cell[0], cell[1]) / np.linalg.norm(np.cross(cell[0], cell[1]))

    def row(point):
        v = out.positions - point
        f = v @ inverse
        f[:, pbc] -= np.round(f[:, pbc])
        return np.linalg.norm(f @ cell, axis=1)

    distance = np.array([row(p) for p in out.positions])
    np.fill_diagonal(distance, np.inf)

    def counts(spec, d=distance):
        _, a, b, _, cutoff, _ = spec
        return (d[np.ix_(a, b)] < cutoff).sum(axis=1)

    def cost_of(d) -> float:
        total = 0.0
        for spec in specs:
            _, a, b, number, cutoff, length = spec
            block = d[np.ix_(a, b)]
            total += float(((block < cutoff).sum(axis=1) - number) ** 2 @ np.ones(a.sum()))
            if length is not None:
                near = block[block < cutoff]
                total += float((((near - length) / 0.1) ** 2).sum()) * 0.1
        return total

    def table(d) -> dict[str, dict[int, int]]:
        from collections import Counter
        return {spec[0]: dict(sorted(Counter(counts(spec, d).tolist()).items())) for spec in specs}

    before, start_table, now, kept = cost_of(distance), table(distance), None, 0
    now = before
    movable = np.flatnonzero(free)
    for step in range(steps):
        k = movable[rng.integers(len(movable))]
        trial = out.positions[k] + rng.normal(0, step_A, 3)
        if window is not None:
            h = trial @ normal
            trial += (np.clip(h, *window) - h) * normal
        new = row(trial)
        new[k] = np.inf
        if (new < floor[row_of[symbols[k]]]).any():
            continue
        old = distance[k].copy()
        distance[k], distance[:, k] = new, new
        then = cost_of(distance)
        heat = temperature * (1 - step / steps)
        if then <= now or (heat > 0 and rng.random() < np.exp(-(then - now) / heat)):
            out.positions[k], now, kept = trial, then, kept + 1
        else:
            distance[k], distance[:, k] = old, old
    out.wrap()
    return Refined(out, before, now, kept, start_table, table(distance))
