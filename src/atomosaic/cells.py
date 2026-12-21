"""Choose a supercell from the research question: the rules first, then the cell in which they work."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from ase.geometry import minkowski_reduce

from .supercell import Supercell, _skew, find_supercells


@dataclass(frozen=True)
class CellOption:
    cells: int  # number of starting cells
    atoms: int
    distance_A: float  # from an atom to its own nearest periodic image
    matrix: tuple  # pass this to repeat()
    skew: float  # 0 for perpendicular cell vectors
    status: str  # 'whole numbers', 'feasible', 'not whole', 'infeasible' or 'unknown'
    counts: dict[str, int] = field(default_factory=dict)  # defects, if the numbers are whole
    reason: str = ""
    best: bool = False  # farther images than every smaller workable option

    @property
    def workable(self) -> bool:
        return self.status in ("whole numbers", "feasible")

    @property
    def shape(self) -> str:
        """Such as 2x2x5 for a plain repeat, or 'oblique' for any other cell."""
        m = np.array(self.matrix)
        return "x".join(str(int(x)) for x in np.diag(m)) if not (m - np.diag(np.diag(m))).any() else "oblique"

    def __str__(self) -> str:
        what = ", ".join(f"{k} {v}" for k, v in self.counts.items()) if self.counts else self.reason
        mark = " (best so far)" if self.best else ""
        return f"{self.atoms:5d} atoms  {self.shape:8s} images {self.distance_A:5.2f} A  {self.status:13s}  {what}{mark}"


class CellOptions(list):
    """A list of ``CellOption``; printing it gives a table."""

    def __str__(self) -> str:
        shown = self.workable()
        rest = len(self) - len(shown)
        lines = [*map(str, shown)] or ["no workable cell up to this size"]
        if rest:
            lines.append(f"{rest} other cells do not give whole numbers or do not fit; see the full list")
        return "\n".join(lines)

    def workable(self) -> list[CellOption]:
        return [o for o in self if o.workable]

    def best(self) -> list[CellOption]:
        """The options worth considering: each has farther images than all smaller workable ones."""
        return [o for o in self if o.best]


def rule_steps(builder) -> list[dict]:
    steps = builder.recipe[builder._first_rule:]
    for step in steps:
        for value in step.values():
            if isinstance(value, dict) and "region" in value and value["region"] is None:
                raise ValueError(f"The region {value['text']!r} uses its own Python function, so it cannot be applied to other cells.")
    return steps


def replay(builder, start, steps: list[dict]):
    """Apply recorded rule steps to another builder."""
    from .recipe import _plain
    for step in steps:
        options = {k: _plain(v) for k, v in step.items() if k != "step"}
        if options.get("shell", 1) is None:
            del options["shell"]
        start = getattr(start, step["step"])(**options)
    return start


def _shortest(cell: np.ndarray, pbc) -> float:
    reduced = np.asarray(minkowski_reduce(cell, pbc)[0])
    reach = [range(-2, 3) if p else (0,) for p in pbc]
    shifts = np.array([(i, j, k) for i in reach[0] for j in reach[1] for k in reach[2] if (i, j, k) != (0, 0, 0)])
    return float(np.linalg.norm(shifts @ reduced, axis=1).min())


def diagonal_cells(atoms, surface: bool, max_atoms: int) -> list[Supercell]:
    """For every size, the repeats a x b x c (a x b x 1 for a slab) with the farthest periodic images."""
    most, pbc = max_atoms // len(atoms), [True, True, not surface]
    by_size: dict[int, list[Supercell]] = {}
    for i in range(1, most + 1):
        for j in range(1, most // i + 1):
            for k in ([1] if surface else range(1, most // (i * j) + 1)):
                distance = _shortest(atoms.cell.array * np.array([i, j, k])[:, None], pbc)
                by_size.setdefault(i * j * k, []).append(Supercell(i * j * k, i * j * k * len(atoms), distance, ((i, 0, 0), (0, j, 0), (0, 0, k))))
    out = []
    for n in sorted(by_size):
        far = max(c.distance_A for c in by_size[n])
        out += sorted((c for c in by_size[n] if c.distance_A > far - 1e-6), key=lambda c: c.matrix, reverse=True)
    return out


def cell_options(builder, max_atoms: int, min_image_A: float = 0.0, check: bool = False, time_limit: float = 10.0,
                 diagonal: bool = False) -> CellOptions:
    from .builder import Builder
    steps = rule_steps(builder)
    if not steps:
        raise ValueError("Give the rules first, such as substitute(..., fraction=...) and compensate(), then call cell_options().")
    p = builder.parent
    out, best = CellOptions(), 0.0
    cells = diagonal_cells(p.atoms, p.surface, max_atoms) if diagonal else find_supercells(p.atoms, p.surface, max_atoms, every_size=True)
    for cell in cells:
        if cell.distance_A < min_image_A - 1e-6:
            continue
        fresh = Builder(p.atoms, surface=p.surface, oxidation_states=builder.oxidation_states)
        fresh._mixed = builder._mixed
        matrix = np.array(cell.matrix)
        skew = _skew((matrix @ p.atoms.cell.array)[: 2 if p.surface else 3])
        try:
            made = replay(builder, fresh.repeat(cell.matrix if cell.cells > 1 else (1, 1, 1)), steps)
            dopants, native, problems = made._numbers()
        except ValueError as error:
            out.append(CellOption(cell.cells, cell.atoms, cell.distance_A, cell.matrix, skew, "not whole", reason=str(error)))
            continue
        if problems:
            out.append(CellOption(cell.cells, cell.atoms, cell.distance_A, cell.matrix, skew, "not whole", reason="; ".join(problems)))
            continue
        counts: dict[str, int] = {}
        for s, n in zip(made._substitutions, dopants):
            counts[s.dopant] = counts.get(s.dopant, 0) + n
        counts.update({k: v for k, v in native.items() if v})
        status, reason = "whole numbers", ""
        if check:
            plan = made.validate(time_limit=time_limit)
            status = "feasible" if plan.status == "feasible" else plan.status
            reason = "" if status == "feasible" else "; ".join(plan.reasons)
        good = status in ("whole numbers", "feasible") and cell.distance_A > best + 1e-6
        best = max(best, cell.distance_A) if good else best
        out.append(CellOption(cell.cells, cell.atoms, cell.distance_A, cell.matrix, skew, status, dict(sorted(counts.items())), reason, good))
    return out
