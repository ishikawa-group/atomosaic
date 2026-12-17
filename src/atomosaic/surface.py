"""Cut a slab with a chosen top plane from a bulk crystal."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import spglib
from ase import Atoms
from ase.build import make_supercell, surface as ase_surface
from ase.formula import Formula


@dataclass(frozen=True)
class Termination:
    number: int  # pass this as ``termination``
    top: str  # composition of the outermost plane
    below: tuple[str, ...]  # next planes down
    gap_A: float  # distance to the next plane
    stoichiometric: tuple[int, ...]  # plane counts with the bulk composition
    symmetric: tuple[int, ...]  # plane counts whose two faces look the same
    polar: bool | None  # None when an oxidation state is unknown

    def __str__(self) -> str:
        join = lambda v: ", ".join(map(str, v)) or "none found"
        return (f"{self.number}: {self.top} on top, {self.gap_A:.2f} A above {' / '.join(self.below)}; "
                f"bulk composition with {join(self.stoichiometric)} planes; "
                f"equal faces with {join(self.symmetric)} planes; "
                + {True: "polar", False: "not polar", None: "polarity unknown"}[self.polar])


@dataclass(frozen=True)
class FlatSlab:
    """A slab without a dipole along its normal. ``options`` can be passed to ``surface()``."""
    miller: tuple[int, int, int]
    top: str
    termination: int
    planes: int
    thickness_A: float
    equal_faces: bool
    bulk_composition: bool
    charged: bool | None  # formal charges do not add up to zero; None when an oxidation state is unknown

    @property
    def options(self) -> dict:
        return {"miller": self.miller, "top": self.top, "termination": self.termination, "planes": self.planes}

    def __str__(self) -> str:
        what = [w for w, true in (("equal faces", self.equal_faces), ("bulk composition", self.bulk_composition)) if true]
        return (f"({' '.join(map(str, self.miller))}) {self.top} on top, termination {self.termination}, {self.planes} planes, "
                f"{self.thickness_A:.1f} A: {' and '.join(what)}"
                + {True: ", but formally charged", None: "; charge not checked, an oxidation state is unknown", False: ""}[self.charged])


def conventional_cell(atoms: Atoms) -> Atoms:
    found = spglib.standardize_cell((atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers), to_primitive=False, symprec=1e-3)
    if found is None:
        raise ValueError("No symmetry was found, so there is no conventional cell.")
    cell, scaled, numbers = found
    return Atoms(numbers, cell=cell, scaled_positions=scaled, pbc=True)


def is_primitive(atoms: Atoms) -> bool:
    """True when the cell is smaller than the conventional cell."""
    try:
        return atoms.get_volume() < 0.99 * conventional_cell(atoms).get_volume()
    except ValueError:
        return False


class _Planes:
    """A thick slab split into atomic planes, from the bottom up."""

    def __init__(self, bulk: Atoms, miller, least: int, tolerance: float):
        repeats = 2
        while True:
            thick = ase_surface(bulk, tuple(miller), repeats, vacuum=10.0)
            height = thick.positions[:, 2]
            order = np.argsort(height, kind="stable")
            # Atoms of one plane have equal heights up to rounding, so the sort alone would number them differently on every machine.
            self.groups = [np.sort(g) for g in np.split(order, np.flatnonzero(np.diff(height[order]) > tolerance) + 1)]
            if (len(self.groups) >= 3 * least and repeats >= 8) or repeats > 400:
                break
            repeats *= 2
        self.thick = thick
        self.period = len(thick) and abs(np.linalg.det(bulk.cell.array)) * (len(thick) / len(bulk)) / repeats
        self.period /= np.linalg.norm(np.cross(thick.cell[0], thick.cell[1]))
        self.counts = [self._count(g) for g in self.groups]
        self.heights = np.array([height[g].mean() for g in self.groups])
        # Elements of one plane can lie slightly above or below it. Seen from the other side this is reversed.
        kinds = thick.symbols
        self.offsets = [{s: height[[i for i in g if kinds[i] == s]].mean() - h for s in c} for g, c, h in zip(self.groups, self.counts, self.heights)]
        # The cut ends of the thick slab may hold incomplete planes, so stay away from them.
        self.inner = len(self.groups) // 4

    def _count(self, group) -> dict[str, int]:
        symbols = [self.thick[int(i)].symbol for i in group]
        return {s: symbols.count(s) for s in sorted(set(symbols))}

    def look(self, k: int, step: int) -> tuple:
        """What one period looks like from plane ``k`` going down (step -1) or up (+1)."""
        out, j = [], k
        while 0 <= j < len(self.groups) and abs(self.heights[j] - self.heights[k]) < self.period - 0.05:
            rumple = tuple(round(step * float(self.offsets[j][s]), 3) for s in self.counts[j])
            out.append((round(abs(self.heights[j] - self.heights[k]), 3), tuple(self.counts[j].items()), rumple))
            j += step
        return tuple(out)

    def kinds(self) -> dict[tuple, int]:
        """Different top planes: appearance -> highest usable plane."""
        found: dict[tuple, int] = {}
        for k in range(len(self.groups) - 1 - self.inner, self.inner, -1):
            look = self.look(k, -1)
            if not any(_alike(look, old) for old in found):
                found[look] = k
            if self.heights[len(self.groups) - 1 - self.inner] - self.heights[k] > self.period:
                break
        return dict(sorted(found.items(), key=lambda item: [(str(plane[1]), plane[0]) for plane in item[0]]))  # stable numbering


def _alike(a: tuple, b: tuple) -> bool:
    return len(a) == len(b) and all(abs(p[0] - q[0]) < 0.15 and p[1] == q[1] and np.allclose(p[2], q[2], rtol=0, atol=0.05) for p, q in zip(a, b))


def list_terminations(bulk: Atoms, miller, tolerance: float = 0.3, longest: int = 40, charges: dict[str, int] | None = None) -> list[Termination]:
    planes, wanted = _Planes(bulk, miller, longest, tolerance), _reduced(bulk.symbols.formula.count())
    result = []
    for number, (look, top) in enumerate(planes.kinds().items(), 1):
        whole, equal, total = [], [], {}
        for n in range(1, min(longest, top) + 1):
            low = top - n + 1
            for s, c in planes.counts[low].items():
                total[s] = total.get(s, 0) + c
            if _reduced(total) == wanted:
                whole.append(n)
            if n > 1 and _alike(look, planes.look(low, +1)):
                equal.append(n)
        names = [_name(planes.counts[top - d]) for d in range(min(5, top + 1))]
        result.append(Termination(number, names[0], tuple(names[1:]), float(planes.heights[top] - planes.heights[top - 1]), tuple(whole[:4]), tuple(equal[:4]),
                                  _is_polar(planes, top, whole, charges)))
    return result


def different_planes(bulk: Atoms, max_index: int) -> list[tuple[int, int, int]]:
    """One Miller index for every set of planes that the symmetry of the crystal makes equal."""
    found = spglib.get_symmetry((bulk.cell.array, bulk.get_scaled_positions(), bulk.numbers), symprec=1e-3)
    turns = found["rotations"] if found is not None else [np.eye(3, dtype=int)]
    span, left, chosen = range(-max_index, max_index + 1), set(), []
    left = {(h, k, l) for h in span for k in span for l in span if np.gcd.reduce((h, k, l)) == 1}
    # Few minus signs first, then (0 0 1) before (1 0 0), but (1 1 0) before (0 1 1).
    nice = lambda m: (sum(x < 0 for x in m), sum(map(abs, m)), -m[2] if sum(map(bool, m)) == 1 else m[2], -m[0], -m[1])
    while left:
        plane = min(left, key=nice)
        chosen.append(plane)
        left -= {tuple(int(x) for x in np.array(plane) @ turn) for turn in turns}
    return sorted(chosen, key=lambda m: (sum(x * x for x in m), nice(m)))


def list_flat_slabs(bulk: Atoms, max_index: int, min_thickness_A: float, charges: dict[str, int] | None, tolerance: float = 0.3) -> list[FlatSlab]:
    wanted, result = _reduced(bulk.symbols.formula.count()), []
    for miller in different_planes(bulk, max_index):
        need = 40
        planes = _Planes(bulk, miller, need, tolerance)
        # Planes needed for the thickness and one more period, in which every kind of slab occurs.
        need = int(np.ceil((min_thickness_A / planes.period + 2) * (len(planes.look(len(planes.groups) // 2, -1)) + 1)))
        if need > 40:
            planes = _Planes(bulk, miller, need, tolerance)
        for number, (look, top) in enumerate(planes.kinds().items(), 1):
            total, equal, whole = {}, None, None
            for n in range(1, min(need, top) + 1):
                low = top - n + 1
                for s, c in planes.counts[low].items():
                    total[s] = total.get(s, 0) + c
                thick = float(planes.heights[top] - planes.heights[low])
                if n < 2 or thick < min_thickness_A - 1e-6:
                    continue
                same, bulk_like = _alike(look, planes.look(low, +1)), _reduced(total) == wanted
                slab = FlatSlab(miller, _name(planes.counts[top]), number, n, thick, same, bulk_like,
                                None if charges is None and not bulk_like else bool(charges and sum(charges[s] * c for s, c in total.items())))
                if same and (equal is None or bulk_like and not equal.bulk_composition and thick < equal.thickness_A + planes.period):
                    equal = slab
                if bulk_like and whole is None and (same or _is_polar(planes, top, [n], charges) is False):
                    whole = slab
            result += dict.fromkeys(x for x in (equal, whole) if x)
    return sorted(result, key=lambda s: (False, None, True).index(s.charged))  # the order is kept otherwise


def cut_slab(bulk: Atoms, miller, top: str, planes: int, repeat_xy=(1, 1), vacuum_total_A: float = 20.0,
             tolerance: float = 0.3, termination: int | None = None) -> Atoms:
    """Return a slab of ``planes`` atomic planes whose top plane has composition ``top``.

    ``top`` is compared as a reduced formula, so "BaO" also matches Ba4O4. When
    several different planes match, ``termination`` (see ``list_terminations``) is needed.
    """
    if planes < 1:
        raise ValueError("planes must be at least 1.")
    stack, wanted = _Planes(bulk, miller, planes, tolerance), _reduced(Formula(top).count())
    name = "".join(map(str, miller))
    kinds = list(stack.kinds().values())
    matching = {k: last for k, last in enumerate(kinds, 1) if _reduced(stack.counts[last]) == wanted}
    if not matching:
        raise ValueError(f"No ({name}) plane with composition {top}. Planes found: {sorted({_name(stack.counts[k]) for k in kinds})}")
    if termination is None and len(matching) > 1:
        options = "\n".join(str(t) for t in list_terminations(bulk, miller, tolerance) if t.number in matching)
        raise ValueError(f"({name}) has {len(matching)} different {top} planes. Choose one with termination=...\n{options}")
    if termination is not None and termination not in matching:
        raise ValueError(f"termination {termination} does not have {top} on top. Possible: {sorted(matching)}")
    last = matching[termination] if termination else next(iter(matching.values()))
    slab = stack.thick[np.concatenate(stack.groups[last - planes + 1: last + 1])]
    if np.ndim(repeat_xy) == 2:
        matrix = np.eye(3, dtype=int)
        matrix[:2, :2] = repeat_xy
        if round(np.linalg.det(matrix)) < 1:
            raise ValueError("The repeat_xy matrix must have a positive determinant.")
        slab = make_supercell(slab, matrix)
    else:
        slab = slab.repeat((*repeat_xy, 1))
    thickness = np.ptp(slab.positions[:, 2])
    cell = slab.cell.array.copy()
    cell[2] = [0, 0, thickness + vacuum_total_A]
    slab.set_cell(cell)
    slab.positions[:, 2] += vacuum_total_A / 2 - slab.positions[:, 2].min()
    slab.pbc = [True, True, False]
    slab.wrap()
    return slab


def _is_polar(planes: _Planes, top: int, whole: list[int], charges) -> bool | None:
    """Polar when the thinnest slab of bulk composition has a formal dipole along the normal."""
    if charges is None or not whole:
        return None
    chosen = np.concatenate(planes.groups[top - whole[0] + 1: top + 1])
    area = np.linalg.norm(np.cross(planes.thick.cell[0], planes.thick.cell[1]))
    q = np.array([charges[planes.thick[int(i)].symbol] for i in chosen])
    return bool(q.any() and q.sum() == 0 and abs(q @ planes.thick.positions[chosen, 2]) / area > 0.01)


def polarity_note(slab: Atoms, charges: dict[str, int] | None) -> str | None:
    """A remark when the slab has a formal charge or a dipole along its normal."""
    if charges is None:
        return None
    q = np.array([charges[s] for s in slab.get_chemical_symbols()])
    if q.sum():
        return f"the undoped slab has a formal charge of {q.sum():+d}"
    area = np.linalg.norm(np.cross(slab.cell[0], slab.cell[1]))
    dipole = q @ slab.positions[:, 2] / area
    if abs(dipole) > 0.01:
        return f"the undoped slab is polar: formal dipole {dipole:+.2f} e/A along the normal; consider a slab with equal faces or a dipole correction"
    return None


def composition_note(slab: Atoms, bulk: Atoms) -> str | None:
    """A remark when the slab does not have the bulk composition."""
    if _reduced(slab.symbols.formula.count()) == _reduced(bulk.symbols.formula.count()):
        return None
    return f"the undoped slab is {_name(slab.symbols.formula.count())}, not the bulk composition {_name(bulk.symbols.formula.count())}"


def _name(count: dict[str, int]) -> str:
    return Formula.from_dict(_reduced(count)).format("metal")


def _reduced(count: dict[str, int]) -> dict[str, int]:
    divisor = np.gcd.reduce(list(count.values()))
    return {k: int(v // divisor) for k, v in count.items()}
