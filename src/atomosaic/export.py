"""Write structures together with the record needed to trace every atom."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from ase.constraints import FixAtoms
from ase.data import atomic_numbers
from ase.io import read, write

from .electrostatics import electrostatic_energy
from .md import write_gpumd, write_lammps
from .protons import place_protons

SUFFIX = {"extxyz": ".extxyz", "vasp": ".vasp", "gpumd": "/model.xyz", "lammps": ".data"}


@dataclass
class Pool:
    builder: object = field(repr=False)
    plan: object = field(repr=False)
    configurations: list = field(repr=False)
    requested: int
    seed: int
    stopped: str
    duplicates: int
    proton_failures: int
    steps: list[dict] = field(default_factory=list, repr=False)  # the recipe, for recipe.json
    calls: list[dict] = field(default_factory=list, repr=False)

    def __len__(self) -> int:
        return len(self.configurations)

    def __iter__(self):
        return iter(self.configurations)

    def __getitem__(self, k):
        return self.configurations[k]

    def named(self) -> list[tuple[str, object]]:
        return [(f"config_{k:04d}", c) for k, c in enumerate(self, 1)]

    def most_random(self, n: int, species: str, shells: int = 2, region=None) -> Pool:
        """Keep the ``n`` structures in which one dopant is closest to a random arrangement.

        They are ranked by the sum of the absolute Warren-Cowley parameters of the first ``shells`` shells.
        This picks from the structures at hand. It is not an optimised special quasirandom structure (SQS).
        """
        def distance(c):
            values = [c.short_range_order(species, species, k, region) for k in range(1, shells + 1)]
            return sum(abs(v) for v in values if v is not None)
        ranked = sorted(self.configurations, key=distance)
        return replace(self, configurations=ranked[:n], calls=[*self.calls, {"call": "most_random", "n": n, "species": species, "shells": shells,
                                              "region": None if region is None else {"region": region.spec, "text": region.text}}],
                       stopped=f"the {min(n, len(self))} most random of {len(self)} structures; {self.stopped}")

    def electrostatic_energies(self) -> list[float]:
        """Energy in eV of the formal point charges of every structure, for ionic crystals.

        Compare only structures of the same composition. Atoms are not relaxed and charges are not screened,
        so this is a rough guide and no substitute for a relaxation.
        """
        return [electrostatic_energy(c, self.builder.oxidation_states) for c in self.configurations]

    def lowest_electrostatic(self, n: int) -> Pool:
        """Keep the ``n`` structures with the lowest electrostatic energy, lowest first. They are no longer a random sample."""
        energies = self.electrostatic_energies()
        order = sorted(range(len(self)), key=energies.__getitem__)[:n]
        return replace(self, configurations=[self.configurations[k] for k in order], calls=[*self.calls, {"call": "lowest_electrostatic", "n": n}],
                       stopped=f"the {len(order)} of {len(self)} structures with the lowest electrostatic energy; {self.stopped}")

    def orientations(self, n: int, seed: int = 0) -> Pool:
        """Up to ``n`` versions of every structure that differ only in the directions of the O-H bonds."""
        if self.builder._adsorbates or self.builder._both_faces:
            raise ValueError("orientations() cannot be combined with adsorb() or equal_faces().")
        rng, out = np.random.default_rng(seed), []
        for c in self.configurations:
            known = {c.id: c}
            for _ in range(20 * n if c.protons else 0):
                if len(known) >= n:
                    break
                protons = place_protons(c.parent, c.occupancy, rng)
                if protons is not None:
                    new = replace(c, protons=protons)
                    known.setdefault(new.id, new)
            out += list(known.values())[:n]
        return replace(self, configurations=out, calls=[*self.calls, {"call": "orientations", "n": n, "seed": seed}],
                       stopped=f"up to {n} O-H arrangements for each of {len(self)} structures; {self.stopped}")

    def methods(self, versions: bool = True) -> str:
        """A draft paragraph for the methods section of a paper; see ``methods_text``. Edit it before you use it."""
        from .methods_text import methods_text
        return methods_text(self, versions)

    def relax(self, calculator, **options):
        """Relax every structure; see ``relax_all``."""
        from .relax import relax_all
        return relax_all(self, calculator, **options)

    def export(self, folder, format: str = "extxyz", fixed=None, rattle_A: float = 0.0, type_order=None) -> Path:
        """Write all structures as ``extxyz``, ``vasp``, ``gpumd`` or ``lammps``.

        ``fixed`` is a region whose atoms are marked as fixed in every file. ``type_order`` is the list of
        elements for LAMMPS types 1, 2, ..., which must agree with the potential, or the order of elements in POSCAR files.
        The default is alphabetical.

        ``rattle_A`` adds small random displacements to the atoms that are not fixed; see ``Configuration.atoms``.
        """
        order = _check(self, format, fixed, rattle_A, type_order)
        folder = _prepare(folder)
        rows = [{"name": name, **_write(c, folder, name, format, fixed=fixed, rattle_A=rattle_A, type_order=order)} for name, c in self.named()]
        _records(self, folder, rows, [
            f"- Requested: {self.requested}", f"- Written: {len(self)}", f"- Stopped because: {self.stopped}",
            f"- Symmetry duplicates skipped: {self.duplicates}", f"- Rejected, no room for O-H bonds or adsorbates: {self.proton_failures}"])
        return folder


def export_pairs(pairs, folder, format: str, fixed=None, rattle_A: float = 0.0, type_order=None) -> Path:
    order = _check(pairs, format, fixed, rattle_A, type_order)
    folder, rows = _prepare(folder), []
    for k, pair in enumerate(pairs, 1):
        for part, config in (("start", pair.start), ("end", pair.end)):
            name = f"pair_{k:04d}_{part}"
            rows.append({"name": name, "pair": k, "part": part, "moved_species": pair.species,
                         "start_site": pair.start_site, "end_site": pair.end_site,
                         "neighbors_of_moved": getattr(pair, f"{part}_neighbors"),
                         **_write(config, folder, name, format, fixed=fixed, rattle_A=rattle_A, type_order=order)})
    lines = [f"- Requested pairs: {pairs.requested}", f"- Written pairs: {len(pairs)}", f"- Stopped because: {pairs.stopped}",
             f"- Neighbours kept equal for: {', '.join(pairs.matched) or 'nothing'}"]
    lines += [f"- Backgrounds skipped, {reason}: {n}" for reason, n in pairs.rejected.items()]
    _records(pairs, folder, rows, lines)
    return folder


def rattled(config, rattle_A: float, fixed=None, seed: int = 0):
    """Atoms with small random displacements. Fixed sites, and what sits on them, stay in place."""
    atoms = config.atoms(rattle_A, seed)
    if rattle_A and fixed is not None:
        held = np.isin(atoms.arrays["host_id"], sorted(fixed.sites(config.parent)))
        atoms.positions[held] = config.atoms().positions[held]
    return atoms


def _check(result, format: str, fixed=None, rattle_A: float = 0.0, type_order=None) -> list[str] | None:
    """Refuse bad options before a folder is made. Returns the order of the LAMMPS types."""
    if format not in SUFFIX:
        raise ValueError(f"format must be one of {sorted(SUFFIX)}. For POSCAR files use 'vasp'.")
    if rattle_A < 0:
        raise ValueError("rattle_A cannot be negative.")
    if fixed is not None:
        fixed.sites(result.builder.parent)
    return _types([c for _, c in result.named()], format, type_order)


def _types(configurations, format: str, given) -> list[str] | None:
    """One order of elements for all structures: for LAMMPS types, and for POSCAR files that share a POTCAR."""
    if format not in ("lammps", "vasp"):
        if given is not None:
            raise ValueError("type_order is only used with format='lammps' and format='vasp'.")
        return None
    present = sorted({s for c in configurations for s in c.atoms().get_chemical_symbols()})
    missing = sorted(set(present) - set(given or present))
    if missing:
        raise ValueError(f"type_order does not contain {missing}.")
    return list(given or present)


def _prepare(folder) -> Path:
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} is not empty. Choose a new folder so that no results are overwritten.")
    (folder / "structures").mkdir(parents=True)
    return folder


def _write(config, folder: Path, name: str, format: str, atoms=None, fixed=None, rattle_A: float = 0.0, type_order=None) -> dict:
    atoms = rattled(config, rattle_A, fixed) if atoms is None else atoms
    if format == "vasp":  # POSCAR needs atoms grouped by element
        symbols = atoms.get_chemical_symbols()
        first = type_order or sorted(set(symbols))
        atoms = atoms[sorted(range(len(atoms)), key=lambda k: first.index(symbols[k]))]
    held, mask = [], None
    if fixed is not None:
        mask = np.isin(atoms.arrays["site_id"], sorted(fixed.sites(config.parent)))
        atoms = atoms.copy()
        atoms.set_constraint(FixAtoms(mask=mask))
        held = atoms.arrays["site_id"][mask].tolist()
    path = folder / "structures" / (name + SUFFIX[format])
    if format == "gpumd":
        path.parent.mkdir()
        write_gpumd(path, atoms, mask)
        back = read(path, format="extxyz")
    elif format == "lammps":
        write_lammps(path, atoms, type_order, mask)
        back = _read_lammps(path, atoms, type_order)
    else:
        write(path, atoms, format=format, **({"direct": True} if format == "vasp" else {}))
        back = read(path, format=format)
    shift = (back.positions - atoms.positions) @ np.linalg.inv(atoms.cell.array)
    if (back.numbers != atoms.numbers).any() or np.abs((shift - np.round(shift)) @ atoms.cell.array).max() > 1e-4:
        raise RuntimeError(f"{path} does not read back to the same structure.")
    return {"file": str(path.relative_to(folder)), "id": config.id, "counts": config.counts, "formal_charge": config.charge,
            "degeneracy": config.degeneracy, "pbc": atoms.pbc.tolist(),
            "occupancy": {s: config.sites(s) for s in config.counts},
            "symbols": atoms.get_chemical_symbols(),
            "adsorbate": atoms.arrays.get("adsorbate", np.zeros(len(atoms), int)).tolist(),
            "atom_parts": atoms.arrays["part"].tolist() if "part" in atoms.arrays else None,
            "site_ids": atoms.arrays["site_id"].tolist(), "host_ids": atoms.arrays["host_id"].tolist(),
            "adsorbates": [{"name": a.name, "sites": list(a.sites)} for a in config.adsorbates], "fixed_sites": held, "rattle_A": rattle_A}


def _read_lammps(path: Path, atoms, elements: list[str]):
    """Read a data file and turn it back into the cell of ``atoms``, to compare the two."""
    back = read(path, format="lammps-data", atom_style="atomic", units="metal")
    q, r = np.linalg.qr(atoms.cell.array.T)
    out = atoms.copy()
    out.positions = back.positions @ (q * np.sign(np.diag(r))).T
    types = back.arrays.get("type")
    out.numbers = back.numbers if types is None else [atomic_numbers[elements[t - 1]] for t in types]
    return out


STARTING = "These are starting structures. No energy was calculated, and the set is not a thermodynamic ensemble."


def _records(result, folder: Path, rows: list[dict], lines: list[str], closing: str = STARTING) -> None:
    parent = result.builder.parent
    with open(folder / "manifest.jsonl", "w", encoding="utf-8") as out:
        out.writelines(json.dumps(row) + "\n" for row in rows)
    write(folder / "parent.extxyz", parent.atoms, format="extxyz")
    with open(folder / "sites.csv", "w", newline="", encoding="utf-8") as out:
        table = csv.writer(out)
        eligible = result.plan.eligible
        table.writerow(["site_id", "element", "x", "y", "z", *(f"can_be_{s}" for s in sorted(eligible))])
        for i, (symbol, xyz) in enumerate(zip(parent.symbols, parent.atoms.positions)):
            table.writerow([i, symbol, *(f"{v:.6f}" for v in xyz), *(int(i in eligible[s]) for s in sorted(eligible))])
    from .recipe import to_json, versions  # recipe.py needs the builder, which needs this file
    first = parent.history[0][1]
    recipe = {"steps": result.steps, "calls": result.calls, "oxidation_states": result.builder.oxidation_states,
              "versions": versions(), "ids": [c.id for _, c in result.named()], "start": to_json(first, not first.pbc[2])}
    (folder / "recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    from .methods_text import methods_text
    (folder / "report.md").write_text("\n".join(["# AtoMosaic report", "", *lines, "", "```", str(result.plan), "```", "", closing, "",
                                                 "## Draft methods text", "", "Check and edit this before you use it.", "", methods_text(result), ""]),
                                      encoding="utf-8")
