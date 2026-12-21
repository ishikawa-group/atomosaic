"""Check any structure for mistakes before it is used: overlaps, charge, coordination, vacuum and more."""
from __future__ import annotations

import html
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.io import read
from ase.neighborlist import neighbor_list

from .chemistry import OXIDATION_STATES

LEVELS = ("error", "warning", "info", "passed")
TAGS = {"error": "ERROR", "warning": "WARN ", "info": "INFO ", "passed": "OK   "}


@dataclass(frozen=True)
class Check:
    level: str  # 'error', 'warning', 'info' or 'passed'
    topic: str  # such as 'geometry' or 'chemistry'
    message: str
    atoms: tuple[int, ...] = ()  # indices of the atoms concerned, from 0

    def __str__(self) -> str:
        where = "" if not self.atoms else f" (atoms {_short(self.atoms)})"
        return f"[{TAGS[self.level]}] {self.topic}: {self.message}{where}"


@dataclass
class Report:
    """The result of ``inspect_structure``. Print it, or save it with ``export``."""
    formula: str
    n_atoms: int
    checks: list[Check] = field(default_factory=list)
    coordination: dict[str, dict[int, int]] = field(default_factory=dict, repr=False)  # element -> {number of neighbours: atoms}

    def __str__(self) -> str:
        order = sorted(self.checks, key=lambda c: LEVELS.index(c.level))
        counts = Counter(c.level for c in self.checks)
        head = f"{self.formula}, {self.n_atoms} atoms: " + ", ".join(f"{counts[k]} {k}" for k in LEVELS[:3] if counts[k]) or "no problems"
        return "\n".join([head, *map(str, order)])

    def level(self, level: str) -> list[Check]:
        return [c for c in self.checks if c.level == level]

    @property
    def errors(self) -> list[Check]:
        return self.level("error")

    @property
    def warnings(self) -> list[Check]:
        return self.level("warning")

    @property
    def ok(self) -> bool:
        """True when there is no error. Warnings may still need a look."""
        return not self.errors

    def to_dict(self) -> dict:
        return {"formula": self.formula, "n_atoms": self.n_atoms, "checks": [asdict(c) for c in self.checks],
                "coordination": {e: {str(k): v for k, v in d.items()} for e, d in self.coordination.items()}}

    def export(self, path) -> Path:
        """Write the report as .json, .md or .html, chosen by the file ending."""
        path = Path(path)
        if path.suffix == ".json":
            path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        elif path.suffix == ".md":
            path.write_text(f"# Structure check\n\n```\n{self}\n```\n", encoding="utf-8")
        elif path.suffix in (".html", ".htm"):
            colour = {"error": "#f8d7da", "warning": "#fff3cd", "info": "#dbe9fb", "passed": "#d4edda"}
            rows = "".join(f"<tr style='background:{colour[c.level]}'><td>{c.level}</td><td>{html.escape(c.topic)}</td>"
                           f"<td>{html.escape(c.message)}</td><td>{_short(c.atoms)}</td></tr>"
                           for c in sorted(self.checks, key=lambda c: LEVELS.index(c.level)))
            path.write_text("<!DOCTYPE html><meta charset='utf-8'><title>Structure check</title>"
                            "<style>body{font-family:sans-serif;margin:2em}td,th{padding:4px 8px;text-align:left;vertical-align:top}</style>"
                            f"<h1>{html.escape(self.formula)}, {self.n_atoms} atoms</h1><table><tr><th>Level</th><th>Topic</th>"
                            f"<th>Finding</th><th>Atoms</th></tr>{rows}</table>", encoding="utf-8")
        else:
            raise ValueError("The file must end in .json, .md or .html.")
        return path


def inspect_structure(structure, surface: bool | None = None, oxidation_states: dict[str, int] | None = None,
                      coordination: dict[str, tuple[int, int]] | None = None, overlap: float = 0.6, bond: float = 1.25,
                      min_vacuum_A: float = 10.0, min_image_A: float = 8.0, end=None) -> Report:
    """Look for common mistakes in a structure. Nothing is changed and no energy is calculated.

    ``structure`` is a file or ASE atoms. ``surface`` says whether it is a slab; by default a gap of more than
    5 A along the third cell vector makes it one. Two atoms are too close when their distance is below
    ``overlap`` times the sum of their covalent radii, and bonded when it is below ``bond`` times that sum.
    ``coordination`` gives the allowed number of bonded neighbours, such as ``{"Zr": (6, 8)}``; without it an
    atom is reported when it differs by two or more from the usual number of its element. Surface atoms
    are left out of that test. ``end`` is the final structure of a migration, to check the two ends of a NEB.
    """
    atoms = read(structure) if isinstance(structure, (str, Path)) else structure.copy()
    report = Report(atoms.get_chemical_formula(), len(atoms))
    add = lambda level, topic, message, where=(): report.checks.append(Check(level, topic, message, tuple(int(i) for i in where)))
    if len(atoms) == 0:
        add("error", "geometry", "the structure has no atoms")
        return report
    periodic = abs(atoms.cell.volume) > 1e-6
    gap, bottom = _widest_gap(atoms) if periodic else (0.0, 0.0)
    if surface is None:
        surface = periodic and gap > 5.0
    atoms.pbc = [periodic, periodic, periodic and not surface]
    symbols = np.array(atoms.get_chemical_symbols())
    radii = covalent_radii[atoms.numbers]

    i, j, d = neighbor_list("ijd", atoms, bond * radii) if atoms.pbc.any() or len(atoms) > 1 else (np.array([], int),) * 2 + (np.array([]),)
    limit = overlap * (radii[i] + radii[j])
    close = (d < limit) & (i < j)
    if close.any():
        worst = np.argmin(d - limit)
        add("error", "geometry", f"{close.sum()} atom pairs are too close; the closest is {symbols[i[worst]]}-{symbols[j[worst]]} "
            f"at {d[worst]:.2f} A", sorted(set(i[close]) | set(j[close])))
    else:
        add("passed", "geometry", "no atoms overlap")
    count = np.bincount(i, minlength=len(atoms))
    lonely = np.flatnonzero(count == 0)
    if len(atoms) > 1 and len(lonely):
        add("warning", "geometry", f"{len(lonely)} atoms have no bonded neighbour", lonely)
    elif len(atoms) > 1:
        add("passed", "geometry", "every atom has a bonded neighbour")

    if periodic:
        _periodicity(atoms, surface, gap, min_vacuum_A, min_image_A, add)
    else:
        add("info", "periodicity", "no cell: treated as a molecule or cluster")
    _chemistry(atoms, symbols, i, j, oxidation_states or {}, surface, bottom, add)
    report.coordination = _coordination(atoms, symbols, i, j, surface, coordination, oxidation_states or {}, add)
    _protons(atoms, symbols, i, j, d, add)
    _order(atoms, symbols, add)
    if end is not None:
        _ends(atoms, read(end) if isinstance(end, (str, Path)) else end, add)
    return report


def _short(ids) -> str:
    ids = list(ids)
    return ", ".join(map(str, ids[:12])) + (f" and {len(ids) - 12} more" if len(ids) > 12 else "")


def _widest_gap(atoms: Atoms) -> tuple[float, float]:
    """The widest empty gap along the normal of the a-b plane, and the height where the solid starts above it."""
    normal = np.cross(atoms.cell[0], atoms.cell[1])
    normal /= np.linalg.norm(normal)
    period = abs(normal @ atoms.cell[2])
    height = np.sort((atoms.positions @ normal) % period)
    gaps = np.diff(np.append(height, height[0] + period))
    k = int(np.argmax(gaps))
    return float(gaps[k]), float(height[(k + 1) % len(height)])


def _periodicity(atoms, surface, gap, min_vacuum_A, min_image_A, add) -> None:
    from ase.geometry import minkowski_reduce
    cell = minkowski_reduce(atoms.cell, atoms.pbc)[0]
    reach = [range(-2, 3) if p else (0,) for p in atoms.pbc]
    shifts = np.array([(a, b, c) for a in reach[0] for b in reach[1] for c in reach[2] if (a, b, c) != (0, 0, 0)])
    image = float(np.linalg.norm(shifts @ np.asarray(cell), axis=1).min())
    level = "warning" if image < min_image_A else "info"
    add(level, "periodicity", f"periodic images are {image:.2f} A apart" + (f", less than {min_image_A:g} A, so defects meet their images"
                                                                           if level == "warning" else ""))
    if surface:
        thin = gap < min_vacuum_A
        add("warning" if thin else "info", "surface", f"vacuum of {gap:.1f} A" + (f", less than {min_vacuum_A:g} A" if thin else ""))
    elif gap > 3.0:
        add("warning", "periodicity", f"an empty gap of {gap:.1f} A along c; if this is a slab, say surface=True")


def _states(symbols, given) -> dict[str, int] | None:
    out = {}
    for s in set(symbols.tolist()):
        if s in given or s in OXIDATION_STATES:
            out[s] = given.get(s, OXIDATION_STATES.get(s))
        else:
            return None
    return out


def _chemistry(atoms, symbols, i, j, given, surface, bottom, add) -> None:
    states = _states(symbols, given)
    if states is None:
        missing = sorted(s for s in set(symbols.tolist()) if s not in given and s not in OXIDATION_STATES)
        add("info", "chemistry", f"formal charge not checked; give oxidation_states for {', '.join(missing)}")
        return
    if len({np.sign(q) for q in states.values() if q}) < 2:
        add("info", "chemistry", "not an ionic structure, so the formal charge is not checked")
        return
    q = np.array([states[s] for s in symbols], float)
    total = q.sum()
    add("warning" if total else "passed", "chemistry", f"formal charge {total:+g}" if total else "the formal charge is zero")
    if surface:
        normal = np.cross(atoms.cell[0], atoms.cell[1])
        normal /= np.linalg.norm(normal)
        period = abs(normal @ atoms.cell[2])
        z = ((atoms.positions @ normal) - bottom) % period
        dipole = float((q * (z - z.mean())).sum()) if not total else None
        area = float(np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1])))
        if dipole is not None and abs(dipole) / area > 0.01:
            add("warning", "surface", f"formal dipole of {dipole:.1f} e A across the slab ({dipole / area:.3f} e/A); the slab may be polar")
        faces = [Counter(symbols[np.abs(z - edge) < 1.0].tolist()) for edge in (z.max(), z.min())]
        if faces[0] != faces[1]:
            add("info", "surface", f"the faces differ: top {dict(sorted(faces[0].items()))}, bottom {dict(sorted(faces[1].items()))}")
        else:
            add("passed", "surface", "both faces have the same composition")


def _coordination(atoms, symbols, i, j, surface, limits, given, add) -> dict[str, dict[int, int]]:
    """Bonded neighbours of the opposite kind: anions around cations and cations around anions."""
    states = _states(symbols, given)
    sign = None if states is None else np.array([np.sign(states.get(s, 0)) for s in symbols])
    keep = np.ones(len(i), bool) if sign is None else sign[i] * sign[j] < 0
    count = np.bincount(i[keep], minlength=len(atoms))
    inner = np.ones(len(atoms), bool)
    if surface:
        normal = np.cross(atoms.cell[0], atoms.cell[1])
        z = atoms.positions @ (normal / np.linalg.norm(normal))
        inner = (z > z.min() + 2.5) & (z < z.max() - 2.5)
    out, odd = {}, []
    for element in sorted(set(symbols.tolist())):
        mine = symbols == element
        out[element] = dict(sorted(Counter(count[mine].tolist()).items()))
        if limits and element in limits:
            low, high = limits[element]
            bad = np.flatnonzero(mine & inner & ((count < low) | (count > high)))
        else:
            usual = Counter(count[mine & inner].tolist()).most_common(1)
            bad = np.flatnonzero(mine & inner & (np.abs(count - usual[0][0]) >= 2)) if usual else []
        if len(bad):
            odd.append((element, bad))
    text = "; ".join(f"{e}: " + ", ".join(f"{n} neighbours x{k}" for n, k in d.items()) for e, d in out.items())
    add("info", "coordination", text)
    for element, bad in odd:
        add("warning", "coordination", f"{len(bad)} {element} atoms inside the structure have an unusual number of neighbours", bad)
    return out


def _protons(atoms, symbols, i, j, d, add) -> None:
    h = np.flatnonzero(symbols == "H")
    if not len(h) or "O" not in symbols:
        return
    oh = {int(a): float(x) for a, b, x in zip(i, j, d) if symbols[a] == "H" and symbols[b] == "O" and x < 1.25}
    free = [k for k in h if k not in oh]
    if free:
        add("warning", "protons", f"{len(free)} H atoms are not bonded to an oxygen (O-H below 1.25 A)", free)
    else:
        add("passed", "protons", f"every H is bonded to an oxygen; O-H from {min(oh.values()):.2f} to {max(oh.values()):.2f} A")
    pair = [(a, b) for a, b, x in zip(i, j, d) if a < b and symbols[a] == symbols[b] == "H" and x < 1.5]
    if pair:
        add("warning", "protons", f"{len(pair)} H-H pairs are closer than 1.5 A", sorted({k for p in pair for k in p}))


def _order(atoms, symbols, add) -> None:
    runs = [s for k, s in enumerate(symbols) if k == 0 or s != symbols[k - 1]]
    if len(runs) != len(set(runs)):
        add("info", "export", "atoms of one element are not listed together; VASP files group them when written")
    fixed = sum(len(c.get_indices()) for c in atoms.constraints if hasattr(c, "get_indices"))
    if fixed:
        add("info", "export", f"{fixed} atoms are fixed")
    for name in ("site_id", "part"):
        if name in atoms.arrays:
            add("info", "export", f"per-atom array '{name}' is present")


def _ends(start: Atoms, end: Atoms, add) -> None:
    if len(start) != len(end) or (start.numbers != end.numbers).any():
        add("error", "NEB", "the two ends do not have the same atoms in the same order")
        return
    step = end.positions - start.positions
    if abs(start.cell.volume) > 1e-6:
        frac = step @ np.linalg.inv(start.cell.array)
        frac[:, start.pbc] -= np.round(frac[:, start.pbc])
        step = frac @ start.cell.array
    move = np.linalg.norm(step, axis=1)
    moved = np.flatnonzero(move > 0.3)
    add("info", "NEB", f"{len(moved)} atoms move more than 0.3 A; the largest move is {move.max():.2f} A")
    far = np.flatnonzero(move > 4.0)
    if len(far):
        add("warning", "NEB", f"{len(far)} atoms move more than 4 A; check that the atoms of both ends are matched", far)
