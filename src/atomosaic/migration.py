"""Start and end structures of single migration steps, for NEB calculations. No energy is calculated here."""
from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from ase.io import write

from .configuration import PROTON, Configuration, is_vacancy
from .protons import BOND, DIRECTIONS, TO_CATION, TO_OXYGEN, TO_PROTON
from .voids import EMPTY

KINDS = ("transfer", "rotation", "vacancy", "interstitial")


@dataclass(frozen=True)
class Hop:
    """One atom moves from ``start`` to ``end``. Both have the same atoms in the same order."""
    kind: str  # 'transfer' or 'rotation' of a proton, 'vacancy' or 'interstitial'
    species: str  # the moving element
    atom: int  # index of the moving atom
    start: Atoms = field(repr=False)
    end: Atoms = field(repr=False)
    distance_A: float
    start_site: int  # parent site where the move starts (the oxygen for a proton)
    end_site: int
    environment: str  # defects around both ends, such as 'Y1 -> Y0'
    key: tuple = field(repr=False, compare=False, default=())

    def __str__(self) -> str:
        return f"{self.kind} of {self.species}: site {self.start_site} -> {self.end_site}, {self.distance_A:.2f} A, {self.environment}"

    def images(self, n: int = 5, method: str = "linear") -> list[Atoms]:
        """``n`` intermediate structures plus both ends. ``method`` is 'linear' or 'idpp' (ASE's image-dependent pair potential)."""
        if n < 0:
            raise ValueError("n cannot be negative.")
        if method == "linear":
            return [_mix(self.start, self.end, t) for t in np.linspace(0, 1, n + 2)]
        if method == "idpp":
            from ase.mep import NEB
            frames = [self.start.copy()] + [self.start.copy() for _ in range(n)] + [self.end.copy()]
            NEB(frames, method="improvedtangent").interpolate("idpp", mic=True)
            return frames
        raise ValueError("method must be 'linear' or 'idpp'.")


def _mix(a: Atoms, b: Atoms, t: float) -> Atoms:
    out = a.copy()
    out.positions = (1 - t) * a.positions + t * b.positions
    return out


class Hops(list):
    """A list of ``Hop``. Print it for a summary by environment."""

    def __str__(self) -> str:
        if not self:
            return "no hops"
        groups = Counter((h.kind, h.environment) for h in self)
        return "\n".join([f"{len(self)} hops:"] + [f"  {n:3d} x {kind}, {where}" for (kind, where), n in sorted(groups.items())])

    def select(self, n: int) -> Hops:
        """Up to ``n`` hops that cover as many different environments as possible, the rarest environments last."""
        groups: dict[tuple, list[Hop]] = {}
        for h in self:
            groups.setdefault((h.kind, h.environment), []).append(h)
        order = sorted(groups.values(), key=lambda g: (-len(g), g[0].kind, g[0].environment))
        out = Hops()
        while len(out) < n and any(order):
            for g in order:
                if g and len(out) < n:
                    out.append(g.pop(0))
        return out

    def export(self, folder, images: int = 5, format: str = "vasp", method: str = "linear", type_order=None) -> Path:
        """Write every hop with ``images`` intermediate structures.

        With ``format="vasp"`` each hop gets folders 00, 01, ... with a POSCAR, as VASP NEB expects; all images list
        the atoms in the same order. With ``format="extxyz"`` each hop is one file with all images. ``hops.csv`` lists them.
        """
        folder = Path(folder)
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"{folder} is not empty. Choose a new folder so that no results are overwritten.")
        if format not in ("vasp", "extxyz"):
            raise ValueError("format must be 'vasp' or 'extxyz'.")
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for k, hop in enumerate(self, 1):
            frames, name = hop.images(images, method), f"hop_{k:04d}"
            if format == "vasp":
                symbols = frames[0].get_chemical_symbols()
                first = list(type_order or sorted(set(symbols)))
                order = sorted(range(len(symbols)), key=lambda i: first.index(symbols[i]))
                for j, frame in enumerate(frames):
                    (folder / name / f"{j:02d}").mkdir(parents=True)
                    write(folder / name / f"{j:02d}" / "POSCAR", frame[order], format="vasp")  # Cartesian, so no atom jumps across the cell
                moving = order.index(hop.atom)
            else:
                write(folder / f"{name}.extxyz", frames, format="extxyz")
                moving = hop.atom
            rows.append({"hop": name, "kind": hop.kind, "species": hop.species, "moving_atom": moving, "start_site": hop.start_site,
                         "end_site": hop.end_site, "distance_A": round(hop.distance_A, 4), "environment": hop.environment})
        with open(folder / "hops.csv", "w", newline="", encoding="utf-8") as out:
            table = csv.DictWriter(out, fieldnames=list(rows[0]) if rows else ["hop"])
            table.writeheader()
            table.writerows(rows)
        (folder / "README.md").write_text(
            "# Migration steps\n\nMade by AtoMosaic. Each hop moves one atom; the images in between are a "
            f"{method} interpolation and only a starting guess. No energy was calculated. Relax both ends before the NEB.\n",
            encoding="utf-8")
        (folder / "hops.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        return folder


def find_hops(config: Configuration, species: str, kinds=None, max_distance_A: float | None = None, unique: bool = True,
              environment_A: float = 2.6) -> Hops:
    """Every single migration step of ``species`` in a structure.

    ``species`` is "H" for protons, a vacancy such as "V_O" (a neighbouring atom moves into it), or an element put on empty
    sites with ``interstitials()``. Protons make 'transfer' steps to another oxygen within ``max_distance_A`` (default 3.2 A)
    and 'rotation' steps around their own oxygen. Vacancies take neighbours within ``max_distance_A`` (default: the first
    neighbour shell). ``unique`` keeps one of each set of steps that look the same, judged from all atoms near the path.
    ``environment` names the defects within ``environment_A`` of both ends, and ``Hops.select`` picks varied ones.
    """
    kinds = set(KINDS if kinds is None else kinds)
    unknown = kinds - set(KINDS)
    if unknown:
        raise ValueError(f"kinds can contain {list(KINDS)}.")
    start = config.atoms()
    if species == PROTON:
        found = _proton_hops(config, start, kinds, 3.2 if max_distance_A is None else max_distance_A)
    elif is_vacancy(species):
        found = _vacancy_hops(config, start, species, max_distance_A) if "vacancy" in kinds else []
    else:
        found = _interstitial_hops(config, start, species, 3.5 if max_distance_A is None else max_distance_A) if "interstitial" in kinds else []
    out, seen = Hops(), set()
    for kind, atom, end, a, b in found:
        step = end.positions[atom] - start.positions[atom]
        hop = Hop(kind, start[atom].symbol, atom, start, end, float(np.linalg.norm(step)), a, b,
                  _environment(config, a, b, environment_A, atom, start), _key(kind, start, end, atom, config.parent))
        if unique and hop.key in seen:
            continue
        seen.add(hop.key)
        out.append(hop)
    return out


def _moved(start: Atoms, atom: int, target) -> Atoms:
    """``start`` with one atom moved to the image of ``target`` nearest to where it was."""
    end = start.copy()
    step = find_mic(np.asarray(target) - start.positions[atom], start.cell, start.pbc)[0]
    end.positions[atom] = start.positions[atom] + step
    return end


def _room(atoms: Atoms, atom: int, point, oxygen: int | None) -> bool:
    """Whether a proton fits at ``point``: far enough from cations, other oxygens and other protons."""
    gaps = find_mic(atoms.positions - point, atoms.cell, atoms.pbc)[1]
    symbols = np.array(atoms.get_chemical_symbols())
    limit = np.where(symbols == "O", TO_OXYGEN, np.where(symbols == "H", TO_PROTON, TO_CATION))
    gaps[atom] = np.inf
    if oxygen is not None:
        gaps[oxygen] = np.inf
    return bool((gaps >= limit - 1e-6).all())


def _proton_hops(config, start, kinds, reach):
    p, out = config.parent, []
    site, host = start.arrays["site_id"], start.arrays["host_id"]
    oxygens = {int(s): k for k, s in enumerate(site) if s >= 0 and p.symbols[s] == "O" and start[k].symbol == "O"}
    carrying = {int(host[k]) for k in range(len(start)) if site[k] < 0 and start[k].symbol == PROTON}
    for atom in (k for k in range(len(start)) if site[k] < 0 and start[k].symbol == PROTON):
        o = int(host[atom])
        if o not in oxygens:
            continue
        bond = find_mic(start.positions[atom] - start.positions[oxygens[o]], start.cell, start.pbc)[0]
        if "transfer" in kinds:
            for j, k in oxygens.items():
                if j == o or j in carrying or p.distances[o, j] > reach + 1e-6:
                    continue
                towards = find_mic(start.positions[atom] - start.positions[k], start.cell, start.pbc)[0]
                point = start.positions[k] + BOND * towards / np.linalg.norm(towards)
                if _room(start, atom, point, k):
                    out.append(("transfer", atom, _moved(start, atom, point), o, j))
        if "rotation" in kinds:
            for d in DIRECTIONS:
                angle = np.degrees(np.arccos(np.clip(d @ bond / np.linalg.norm(bond), -1, 1)))
                point = start.positions[oxygens[o]] + BOND * d
                if 60 <= angle <= 120 and _room(start, atom, point, oxygens[o]):
                    out.append(("rotation", atom, _moved(start, atom, point), o, o))
    return out


def _vacancy_hops(config, start, species, reach):
    p, element = config.parent, species[2:]
    site = start.arrays["site_id"]
    index = {int(s): k for k, s in enumerate(site) if s >= 0}
    carrying = {int(h) for h, s, sym in zip(start.arrays["host_id"], site, start.get_chemical_symbols()) if s < 0}
    own = p.sites(element)
    out = []
    for v in config.sites(species):
        cut = reach if reach is not None else p.shell_cutoff(own, own, 1)
        for j in sorted(own):
            if j == v or j not in index or j in carrying or p.distances[v, j] > cut + 1e-6 or start[index[j]].symbol != element:
                continue
            out.append(("vacancy", index[j], _moved(start, index[j], p.atoms.positions[v]), j, v))
    return out


def _interstitial_hops(config, start, species, reach):
    p = config.parent
    site = start.arrays["site_id"]
    index = {int(s): k for k, s in enumerate(site) if s >= 0}
    empty = [i for i in np.flatnonzero(p.symbols == EMPTY) if i not in {j for _, j in config.occupancy}]
    out = []
    for i in config.sites(species):
        if p.symbols[i] != EMPTY:
            continue
        for j in empty:
            if p.distances[i, j] <= reach + 1e-6:
                out.append(("interstitial", index[i], _moved(start, index[i], p.atoms.positions[j]), i, int(j)))
    if not out and not any(p.symbols[i] == EMPTY for i in config.sites(species)):
        raise ValueError(f"{species} is not on empty sites. Use 'H' for protons or a vacancy such as 'V_O'.")
    return out


def _environment(config: Configuration, a: int, b: int, radius: float, atom: int, start: Atoms) -> str:
    """Defects within ``radius`` of both ends, without those on the two end sites, such as 'Y1 -> Y1 V_O1'."""
    p, parts = config.parent, []
    for end in (a, b):
        counts = Counter(s for s, i in config.occupancy if i not in (a, b) and p.distances[end, i] <= radius + 1e-6)
        parts.append(" ".join(f"{s}{n}" for s, n in sorted(counts.items())) or "none")
    return " -> ".join(parts)


def _key(kind, start: Atoms, end: Atoms, atom: int, parent) -> tuple:
    """What the path looks like: every atom near it, with its distances to both ends."""
    a, b = start.positions[atom], end.positions[atom]
    middle = (a + b) / 2
    near = find_mic(start.positions - middle, start.cell, start.pbc)[1] < 4.5
    near[atom] = False
    rows = sorted((sym, round(float(x), 1), round(float(y), 1)) for sym, x, y in zip(
        np.array(start.get_chemical_symbols())[near], find_mic(start.positions[near] - a, start.cell, start.pbc)[1],
        find_mic(start.positions[near] - b, start.cell, start.pbc)[1]))
    rows = tuple(sorted(rows + [(s, y, x) for s, x, y in rows]))  # a step and its reverse look alike
    height = round(float(middle @ parent.normal), 1) if parent.surface else None
    return (kind, start[atom].symbol, round(float(np.linalg.norm(b - a)), 2), height, rows)
