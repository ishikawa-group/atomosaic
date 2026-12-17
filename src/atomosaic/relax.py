"""Optional static relaxation with any ASE calculator, and a check of what changed.

The calculator must cover all elements, charge states and surfaces involved.
AtoMosaic cannot test that for you.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.geometry import get_distances
from ase.optimize import FIRE
from scipy.optimize import linear_sum_assignment

from .configuration import Configuration
from .export import _check, _prepare, _records, _write, rattled
from .pairs import Pair
from .regions import Region


@dataclass
class Relaxed:
    configuration: Configuration = field(repr=False)
    atoms: Atoms = field(repr=False)
    energy: float  # eV
    max_force: float  # eV/A, over atoms that may move
    converged: bool
    steps: int
    max_shift: float  # A
    moved_protons: dict[int, int]  # starting oxygen site -> oxygen site after relaxation
    displaced_sites: list[int]  # non-hydrogen sites that moved by more than 1 A
    desorbed: list[int] = field(default_factory=list)  # adsorbates (numbered from 1) now over 3 A from the slab

    @property
    def intact(self) -> bool:
        """True when all defects are still where they were placed and no adsorbate left."""
        return not self.moved_protons and not self.displaced_sites and not self.desorbed

    def depth(self, species: str, side: str = "top") -> dict[int, float]:
        """Depth of each atom of a dopant or H (angstrom) below the outermost atom of the relaxed slab, by site ID.

        Protons and dopants keep the site ID they started with. Regions and layers always refer to the parent.
        """
        parent = self.configuration.parent
        parent._need_surface("Depth")
        if side not in ("top", "bottom"):
            raise ValueError("side must be 'top' or 'bottom'.")
        site, host = self.atoms.arrays["site_id"], self.atoms.arrays["host_id"]
        height = self.atoms.positions @ parent.normal * (1 if side == "top" else -1)
        wanted, own = set(self.configuration.sites(species)), self.atoms.get_chemical_symbols()
        return {int(host[k]): float(height[site >= 0].max() - height[k]) for k in range(len(own)) if own[k] == species and int(host[k]) in wanted}


def relax(configuration: Configuration, calculator, fmax: float = 0.05, steps: int = 300, fixed: Region | None = None,
          logfile=None, rattle_A: float = 0.0) -> Relaxed:
    """Optimise atomic positions at a fixed cell.

    ``rattle_A``, for example 0.05, first adds small random displacements, so that the run does not stop at a
    symmetric point that is not a minimum. Shifts are still measured from the unchanged structure.
    """
    atoms = configuration.atoms()
    start = atoms.positions.copy()
    atoms.positions = rattled(configuration, rattle_A, fixed).positions
    site, host = atoms.arrays["site_id"], atoms.arrays["host_id"]
    frozen = np.zeros(len(atoms), bool)
    if fixed is not None:
        frozen = np.isin(site, sorted(fixed.sites(configuration.parent)))
        atoms.set_constraint(FixAtoms(mask=frozen))
    atoms.calc = calculator
    optimizer = FIRE(atoms, logfile=logfile)
    optimizer.run(fmax=fmax, steps=steps)
    force = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
    shift = np.linalg.norm(atoms.positions - start, axis=1)
    moved = {}
    oxygen = np.flatnonzero(atoms.numbers == 8)
    group = atoms.arrays.get("adsorbate", np.zeros(len(atoms), int))
    for k in np.flatnonzero((site < 0) & (group == 0)):
        gap = get_distances(atoms.positions[[k]], atoms.positions[oxygen], cell=atoms.cell, pbc=atoms.pbc)[1][0]
        now = int(site[oxygen[np.argmin(gap)]])
        if now != host[k]:
            moved[int(host[k])] = now
    displaced = sorted(int(i) for i in site[(shift > 1.0) & (site >= 0)])
    desorbed = [int(g) for g in np.unique(group[group > 0])
                if get_distances(atoms.positions[group == g], atoms.positions[group == 0], cell=atoms.cell, pbc=atoms.pbc)[1].min() > 3.0]
    energy = float(atoms.get_potential_energy())
    plain = atoms.copy()
    plain.set_constraint()
    return Relaxed(configuration, plain, energy, force, force <= fmax, optimizer.nsteps, float(shift.max()), moved, displaced, desorbed)


@dataclass
class RelaxedPair:
    start: Relaxed
    end: Relaxed

    @property
    def energy_difference(self) -> float | None:
        """E(end) - E(start) in eV, or None unless both runs converged.

        This is the total-energy difference for one background. It is not a
        segregation free energy, and proton moves are included when they occur.
        """
        return self.end.energy - self.start.energy if self.start.converged and self.end.converged else None


def relax_pair(pair: Pair, calculator, **options) -> RelaxedPair:
    """Relax both members with the same calculator and settings."""
    return RelaxedPair(relax(pair.start, calculator, **options), relax(pair.end, calculator, **options))


def group_same(results: list[Relaxed], tolerance_A: float = 0.2, energy_tolerance_eV: float = 0.02) -> list[list[int]]:
    """Group results that ended in the same structure. Symmetry copies are not recognised."""
    groups: list[list[int]] = []
    for k, r in enumerate(results):
        for group in groups:
            if _same(results[group[0]], r, tolerance_A, energy_tolerance_eV):
                group.append(k)
                break
        else:
            groups.append([k])
    return groups


def _same(a: Relaxed, b: Relaxed, tolerance: float, energy_tolerance: float) -> bool:
    if abs(a.energy - b.energy) > energy_tolerance or sorted(a.atoms.numbers) != sorted(b.atoms.numbers):
        return False
    if not np.allclose(a.atoms.cell, b.atoms.cell):
        return False
    for number in set(a.atoms.numbers):
        p, q = (x.atoms.positions[x.atoms.numbers == number] for x in (a, b))
        gap = get_distances(p, q, cell=a.atoms.cell, pbc=a.atoms.pbc)[1]
        row, column = linear_sum_assignment(gap)
        if gap[row, column].max() > tolerance:
            return False
    return True


def relax_all(source, calculator, **options) -> RelaxedSet:
    """Relax all structures of a pool or pair set with the same settings.

    A structure whose calculation raises an error is skipped and listed in ``failed``.
    """
    inspect.signature(relax).bind(None, calculator, **options)  # a wrong option is an error, not a failed structure
    if options.get("fixed") is not None:
        options["fixed"].sites(source.builder.parent)
    results, failed = {}, {}
    for name, configuration in source.named():
        try:
            results[name] = relax(configuration, calculator, **options)
        except Exception as error:  # calculators raise many different types
            failed[name] = f"{type(error).__name__}: {error}"
    settings = {"calculator": type(calculator).__name__, **{k: v if isinstance(v, (int, float)) else repr(v) for k, v in options.items()}}
    return RelaxedSet(source, results, failed, settings)


@dataclass
class RelaxedSet:
    source: object = field(repr=False)
    results: dict[str, Relaxed] = field(repr=False)
    failed: dict[str, str]
    settings: dict
    note: str = ""

    def __len__(self) -> int:
        return len(self.results)

    def groups(self) -> list[list[str]]:
        """Names of structures that became the same during relaxation."""
        names = list(self.results)
        return [[names[k] for k in group] for group in group_same(list(self.results.values()))]

    def select(self, n: int, energy_window_eV: float = 1.0, only_intact: bool = True) -> RelaxedSet:
        """Choose low-energy structures with different local surroundings.

        Unconverged runs and copies that became the same are left out, and with
        ``only_intact`` also structures whose defects moved. The lowest energy comes
        first. Each further one, within ``energy_window_eV`` per cell of it, is the least
        similar to those already chosen. All structures must have the same composition,
        because total energies of different compositions cannot be compared.
        """
        usable = [group[0] for group in self.groups()]
        usable = [k for k in usable if self.results[k].converged and (self.results[k].intact or not only_intact)]
        if len({self.results[k].atoms.get_chemical_formula() for k in usable}) > 1:
            raise ValueError("The structures have different compositions, so their energies cannot be compared.")
        if not usable:
            return RelaxedSet(self.source, {}, {}, self.settings, "nothing was suitable")
        usable.sort(key=lambda k: self.results[k].energy)
        low = self.results[usable[0]].energy
        usable = [k for k in usable if self.results[k].energy <= low + energy_window_eV]
        shape = np.array([_surroundings(self.results[k]) for k in usable])
        chosen = [0]
        gap = np.linalg.norm(shape - shape[0], axis=1)
        while len(chosen) < min(n, len(usable)):
            gap[chosen] = -1
            chosen.append(int(np.argmax(gap)))
            gap = np.minimum(gap, np.linalg.norm(shape - shape[chosen[-1]], axis=1))
        return RelaxedSet(self.source, {usable[k]: self.results[usable[k]] for k in chosen}, {}, self.settings,
                          f"{len(chosen)} selected of {len(self)}; {len(usable)} were suitable; window {energy_window_eV:g} eV per cell")

    def export(self, folder, format: str = "extxyz", type_order=None):
        """Write the relaxed structures with energies, convergence and the changes that were found."""
        order = _check(self.source, format, type_order=type_order)
        folder = _prepare(folder)
        same = {name: group[0] for group in self.groups() for name in group}
        rows = []
        for name, r in self.results.items():
            rows.append({"name": name, **_write(r.configuration, folder, name, format, r.atoms, type_order=order),
                         "energy_eV": r.energy, "converged": r.converged, "max_force_eV_per_A": r.max_force, "steps": r.steps, "max_shift_A": r.max_shift,
                         "moved_protons": {str(k): v for k, v in r.moved_protons.items()}, "displaced_sites": r.displaced_sites, "desorbed": r.desorbed,
                         "same_structure_as": same[name], "settings": self.settings})
        done, changed = list(self.results.values()), [k for k, r in self.results.items() if not r.intact]
        lines = [f"- Relaxed structures written: {len(done)}", f"- Settings: {self.settings}", f"- Not converged: {sum(not r.converged for r in done)}",
                 f"- With moved protons, displaced sites or lost adsorbates, please check: {', '.join(changed) or 'none'}",
                 f"- Distinct structures after relaxation: {len(set(same.values()))}"]
        lines += [f"- Selection: {self.note}"] * bool(self.note) + [f"- Failed, {k}: {v}" for k, v in self.failed.items()]
        _records(self.source, folder, rows, lines, "Energies are total energies of the calculator named above. The set is not a "
                 "thermodynamic ensemble, and energies of different compositions must not be compared.")
        return folder


def _surroundings(r: Relaxed, reach: float = 6.0, width: float = 0.25) -> np.ndarray:
    """Smoothed distance histograms around the defects and adsorbates, the same for any atom order."""
    atoms, occupancy = r.atoms, r.configuration.occupancy
    site, symbols = atoms.arrays["site_id"], np.array(atoms.get_chemical_symbols())
    start = r.configuration.parent.atoms.positions
    grid, out = np.arange(0.75, reach, width), []
    for species in sorted({s for s, _ in occupancy}):
        sites = r.configuration.sites(species)
        if species == "H":
            centres = atoms.positions[(site < 0) & (atoms.arrays.get("adsorbate", np.zeros(len(atoms), int)) == 0)]
        elif species.startswith("V_"):
            centres = start[sites]  # a vacancy is where its atom was
        else:
            centres = atoms.positions[np.isin(site, sites)]
        gap = get_distances(centres, atoms.positions, cell=atoms.cell, pbc=atoms.pbc)[1]
        for element in sorted(set(symbols)):
            d = gap[:, symbols == element]
            d = d[(d > 0.1) & (d < reach + 1)]
            out.append(np.exp(-((d[:, None] - grid) / width) ** 2 / 2).sum(axis=0) / len(sites))
    added = atoms.arrays.get("adsorbate", np.zeros(len(atoms), int))
    if added.any():
        centres, solid = np.array([atoms.positions[added == k][0] for k in np.unique(added[added > 0])]), added == 0
        gap = get_distances(centres, atoms.positions[solid], cell=atoms.cell, pbc=atoms.pbc)[1]
        for element in sorted(set(symbols[solid])):
            d = gap[:, symbols[solid] == element]
            out.append(np.exp(-((d[d < reach + 1][:, None] - grid) / width) ** 2 / 2).sum(axis=0) / len(centres))
    return np.concatenate(out)
