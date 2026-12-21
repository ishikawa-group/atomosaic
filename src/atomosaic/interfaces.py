"""Put one slab on another: search for supercells of both whose surface cells nearly match, then stack them.

The search follows Zur and McGill (J. Appl. Phys. 55, 378, 1984): supercells of the substrate surface cell are reduced,
and lattice vectors of the film with nearly the same lengths and angle are looked for. The film takes the strain.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.build import make_supercell


@dataclass(frozen=True)
class Match:
    substrate_matrix: tuple  # 2 x 2 whole numbers: the interface cell in substrate surface cells
    film_matrix: tuple  # the same cell in film surface cells, before the strain
    strain: float  # largest principal strain of the film
    strains: tuple  # both principal strains of the film
    angle_deg: float  # turn of the film about the normal
    area_A2: float
    atoms: int  # in the interface cell
    substrate: Atoms = field(repr=False)
    film: Atoms = field(repr=False)
    plan: object = field(default=None, repr=False, compare=False)  # set when rules are checked

    def __str__(self) -> str:
        checked = "" if self.plan is None else f", rules {self.plan.status}"
        return (f"{self.atoms} atoms, area {self.area_A2:.1f} A2, film strain {100 * self.strains[0]:+.2f} % / {100 * self.strains[1]:+.2f} %, "
                f"film turned by {self.angle_deg:.1f} deg{checked}")

    def build(self, gap_A: float = 2.5, vacuum_total_A: float | None = 20.0, oxidation_states=None):
        """A builder for the film on the substrate. The parts are 'substrate' and 'film'.

        The film is strained onto the substrate and placed ``gap_A`` above it. With ``vacuum_total_A=None`` the cell is
        periodic along the normal, so there is a second interface between the top of the film and the substrate below.
        Positions are a starting guess: relax the interface, and scan the in-plane shift if it matters.
        """
        from .builder import Builder
        atoms = _stack(self, gap_A, vacuum_total_A)
        made = Builder(atoms, surface=vacuum_total_A is not None, oxidation_states=oxidation_states)
        made.remarks.append(f"interface: {self}")
        return made

    def check(self, rules, **options):
        """Apply ``rules`` (a function that adds rules to a builder) to the built interface and validate it. Returns the plan."""
        return rules(self.build(**options)).validate()


class Matches(list):
    """A list of ``Match``, smallest cells first. Print it for a table."""

    def __str__(self) -> str:
        return "\n".join(f"{k:3d}: {m}" for k, m in enumerate(self)) or "no match"

    def workable(self) -> Matches:
        """The matches whose rules were checked and found feasible."""
        return Matches(m for m in self if m.plan is not None and m.plan.status == "feasible")


def _surface_cell(slab) -> tuple[Atoms, np.ndarray]:
    atoms = slab.parent.atoms if hasattr(slab, "parent") else slab
    if hasattr(slab, "parent") and not slab.parent.surface:
        raise ValueError("Give slabs: builders made with surface(), or slab atoms.")
    cell = atoms.cell.array
    if np.abs(cell[:2, 2]).max() > 1e-6 or np.abs(cell[2, :2]).max() > 1e-6:
        raise ValueError("The slab must have its first two cell vectors in the x-y plane and the third along z.")
    return atoms, cell[:2, :2]


def _cross(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _reduce(basis: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gauss reduction of two lattice vectors (rows), keeping track of the whole-number matrix."""
    b, m = basis.copy(), matrix.copy()
    while True:
        if b[0] @ b[0] > b[1] @ b[1]:
            b, m = b[::-1].copy(), m[::-1].copy()
        k = round(float(b[0] @ b[1] / (b[0] @ b[0])))
        if k == 0:
            break
        b[1] -= k * b[0]
        m[1] -= k * m[0]
    if _cross(b[0], b[1]) < 0:
        b[1], m[1] = -b[1], -m[1]
    return b, m


def _hnf(n: int):
    for a in range(1, n + 1):
        if n % a == 0:
            d = n // a
            for c in range(d):
                yield np.array([[a, c], [0, d]])


def match_interfaces(film, substrate, max_area_A2: float = 150.0, max_strain: float = 0.03, max_atoms: int | None = None,
                     rules=None, max_results: int = 20, **build) -> Matches:
    """Interface cells in which the film fits the substrate with at most ``max_strain`` (0.03 means 3 %).

    ``film`` and ``substrate`` are slabs: builders made with ``surface()`` or slab atoms, both with the surface in the x-y
    plane. Results are sorted by area, then strain, and only the first ``max_results`` are kept. With ``rules``, a
    function that adds defect rules to a builder, every match is built and checked, so that you can choose the smallest
    cell in which the wanted doping, charge balance and distances can be reached; options for ``Match.build`` can be passed.
    """
    sub_atoms, s = _surface_cell(substrate)
    film_atoms, f = _surface_cell(film)
    area_s, area_f = abs(np.linalg.det(s)), abs(np.linalg.det(f))
    found, seen = [], set()
    for n in range(1, int(max_area_A2 // area_s) + 1):
        for h in _hnf(n):
            basis, ms = _reduce(h @ s, h.copy())
            for match in sorted(_film_bases(basis, f, area_f, max_strain), key=lambda x: (round(abs(x[2]), 3), -x[2])):
                mf, strains, angle = match
                key = (n, round(float(np.linalg.det(mf))), round(strains[0], 4), round(strains[1], 4))  # turns by a symmetry of the lattices look alike
                if key in seen:
                    continue
                seen.add(key)
                atoms = n * len(sub_atoms) + round(abs(np.linalg.det(mf))) * len(film_atoms)
                if max_atoms is not None and atoms > max_atoms:
                    continue
                found.append(Match(tuple(map(tuple, ms.tolist())), tuple(map(tuple, mf.tolist())), max(abs(x) for x in strains), strains,
                                   angle, float(abs(np.linalg.det(basis))), atoms, sub_atoms, film_atoms))
    found.sort(key=lambda m: (round(m.area_A2, 3), m.strain, m.atoms))
    kept = []
    for m in found:  # a larger cell with the same strain and turn is only a repeat of a smaller match
        ratio = [m.area_A2 / k.area_A2 for k in kept if np.allclose(k.strains, m.strains, atol=1e-4) and abs(k.angle_deg - m.angle_deg) < 0.05]
        if not any(abs(r - round(r)) < 1e-6 for r in ratio):
            kept.append(m)
    out = Matches(kept[:max_results])
    if rules is not None:
        from dataclasses import replace
        out = Matches(replace(m, plan=m.check(rules, **build)) for m in out)
    return out


def _film_bases(target: np.ndarray, f: np.ndarray, area_f: float, max_strain: float):
    """Pairs of film lattice vectors that can be strained onto ``target`` (rows) by at most ``max_strain``."""
    lengths = np.linalg.norm(target, axis=1)
    reach = lengths.max() * (1 + max_strain) + 1e-6
    span = int(np.ceil(reach / np.linalg.norm(f, axis=1).min() * 2)) + 1
    grid = np.array([(i, j) for i in range(-span, span + 1) for j in range(-span, span + 1) if (i, j) != (0, 0)])
    vectors = grid @ f
    size = np.linalg.norm(vectors, axis=1)
    first = np.flatnonzero(np.abs(size / lengths[0] - 1) <= max_strain + 1e-9)
    second = np.flatnonzero(np.abs(size / lengths[1] - 1) <= max_strain + 1e-9)
    t = target.T
    for i in first:
        for j in second:
            p = np.array([vectors[i], vectors[j]])
            area = _cross(p[0], p[1])
            if area <= 1e-6:
                continue
            ratio = area / area_f
            if abs(ratio - round(ratio)) > 1e-6:
                continue
            deform = t @ np.linalg.inv(p.T)  # takes the film vectors onto the target
            u, sv, vt = np.linalg.svd(deform)
            strains = tuple(sorted((float(x - 1) for x in sv), key=abs, reverse=True))
            if max(abs(x) for x in strains) > max_strain + 1e-9:
                continue
            turn = u @ vt
            angle = float(np.degrees(np.arctan2(turn[1, 0], turn[0, 0])))
            if np.linalg.det(turn) < 0:
                continue
            yield np.array([grid[i], grid[j]]), (strains[0], strains[1]), angle


def _stack(match: Match, gap: float, vacuum: float | None) -> Atoms:
    def grow(atoms, m):
        big = make_supercell(atoms, np.array([[*m[0], 0], [*m[1], 0], [0, 0, 1]]))
        big.pbc = atoms.pbc
        return big

    sub, film = grow(match.substrate, match.substrate_matrix), grow(match.film, match.film_matrix)
    frac = np.linalg.solve(film.cell.array[:2, :2].T, film.positions[:, :2].T).T
    cell = sub.cell.array.copy()
    film.positions[:, :2] = frac @ cell[:2, :2]
    for a in (sub, film):
        a.positions[:, 2] -= a.positions[:, 2].min()
    top = sub.positions[:, 2].max()
    film.positions[:, 2] += top + gap
    both = sub + film
    both.set_array("part", np.array(["substrate"] * len(sub) + ["film"] * len(film)))
    height = both.positions[:, 2].max()
    cell[2] = [0, 0, height + (gap if vacuum is None else vacuum)]
    both.set_cell(cell)
    if vacuum is not None:
        both.positions[:, 2] += vacuum / 2
    both.pbc = True
    both.wrap()
    return both
