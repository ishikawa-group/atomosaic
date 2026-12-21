"""The user-facing recipe: choose sites, set rules, then generate structures."""
from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import make_supercell
from ase.data import atomic_numbers
from ase.geometry import get_distances
from ase.io import read

from .adsorbates import AdsorbateRule, template
from .amorphous import Filling, coat
from .chemistry import Compensation, amount, exact, known_states, oxidation_state, whole, written
from .configuration import PROTON, Configuration, is_vacancy, vacancy
from .export import Pool
from .occupancy import mixture, read_occupancies
from .pairs import Pair, PairSet, environment
from .parent import Parent
from .protons import BondRule, place_protons
from .regions import Region
from .sampling import Draw
from .solver import BoundRule, CountRule, ExclusionRule, NeighborRule, PairRule, Problem
from .sqs import PairOrder, optimise
from .supercell import Supercell, find_supercells
from .surface import FlatSlab, composition_note, conventional_cell, cut_slab, is_primitive, list_flat_slabs, list_terminations, polarity_note
from .voids import EMPTY, find_voids
from .symmetry import SideSwap, SiteSymmetry


class PlanError(ValueError):
    """The requested rules cannot be met. The message says why."""


@dataclass
class Plan:
    """The result of checking a recipe."""
    status: str  # 'feasible', 'infeasible' or 'unknown' (the solver ran out of time)
    site_counts: dict[str, int] = field(default_factory=dict)
    defect_counts: dict[str, int] = field(default_factory=dict)
    charge: int | None = None
    reasons: list[str] = field(default_factory=list)
    suggestions: list[int] = field(default_factory=list)  # nearest workable dopant counts
    eligible: dict[str, frozenset[int]] = field(default_factory=dict, repr=False)  # sites that each species may take

    def __str__(self) -> str:
        lines = [f"status: {self.status}", f"selectable sites: {self.site_counts}"]
        if self.defect_counts:
            charge = "not checked" if self.charge is None else self.charge
            lines.append(f"defects: {self.defect_counts}, formal charge: {charge}")
        lines += [f"- {reason}" for reason in self.reasons]
        if self.suggestions:
            lines.append(f"nearest dopant counts that give whole numbers: {self.suggestions}")
        return "\n".join(lines)


def _storable(details: dict) -> dict:
    """Values as they are written to recipe.json; see recipe.py for the way back."""
    def one(v):
        if isinstance(v, Region):
            return {"region": v.spec, "text": v.text}
        if isinstance(v, Fraction):
            return str(v)
        if isinstance(v, Atoms):
            return {"symbols": v.get_chemical_symbols(), "positions": v.positions.tolist()}
        return v.item() if isinstance(v, np.generic) else v
    return {k: one(v) for k, v in details.items()}


def _limits(low, high) -> tuple[int, int | None]:
    low, high = whole("min", low), None if high is None else whole("max", high)
    if high is not None and high < low:
        raise ValueError("max must not be smaller than min.")
    return low, high


@dataclass
class _Substitution:
    host: str
    dopant: str
    region: Region
    count: int | None
    fraction: Fraction | None


class Builder:
    def __init__(self, atoms: Atoms, surface: bool = False, oxidation_states: dict[str, int] | None = None):
        self.parent = Parent(atoms, surface=surface)
        self.oxidation_states = {s: int(q) for s, q in (oxidation_states or {}).items()}
        for s, q in (oxidation_states or {}).items():
            if q != int(q):
                raise ValueError(f"The oxidation state of {s} must be a whole number, not {q}. Mixed valence is not supported.")
        self.parent.oxidation_states = self.oxidation_states
        self.recipe: list[dict] = []
        self.filling: Filling | None = None
        self._substitutions: list[_Substitution] = []
        self._compensation: tuple[Compensation, Region] | None = None
        self._vacancies: dict[str, tuple[int, Region]] = {}
        self.remarks: list[str] = []  # shown by validate()
        self._separations: list[tuple] = []
        self._quotas: list[tuple] = []
        self._pair_counts: list[tuple] = []
        self._bonds: list[tuple] = []  # (a, b, angstrom, shell, count, fraction) of bound()
        self._adsorbates: list[AdsorbateRule] = []
        self._both_faces = False
        self._mixed: dict[int, dict] = {}  # partly occupied sites of the file; atoms carry the number in the array 'mixed'
        self._first_rule = 0  # recipe steps from here on are rules, which cell_options() replays
        self.boundary = None  # set by grain_boundary()

    # -- starting structures ----------------------------------------------------
    @classmethod
    def from_file(cls, path, surface: bool = False, **options) -> Builder:
        """Read any ASE format. Set ``surface=True`` for a slab, because POSCAR and CIF cannot say so."""
        atoms = read(path)
        mixed = read_occupancies(atoms)
        if mixed:
            warnings.warn(f"{Path(path).name} has partly occupied sites ({'; '.join(map(mixture, mixed.values()))}). Each was filled "
                          "with one element. Make a supercell, then call fill_occupancies().", stacklevel=2)
        made = cls(atoms, surface=surface, **options)
        made._mixed = mixed
        made._note("from_file", file=Path(path).name, surface=surface)
        made._first_rule = len(made.recipe)
        return made

    def repeat(self, repeats) -> Builder:
        """Make a supercell from one number, three numbers or a 3 x 3 matrix; see also ``supercells()``.

        A single number repeats all periodic directions.
        """
        if isinstance(repeats, int):
            repeats = (repeats, repeats, 1 if self.parent.surface else repeats)
        if np.ndim(repeats) == 2:
            matrix = np.array(repeats)
            if matrix.shape != (3, 3) or (matrix != np.round(matrix)).any() or np.linalg.det(matrix) < 0.5:
                raise ValueError("The matrix must be 3 x 3, with whole numbers and a positive determinant.")
            matrix = matrix.astype(int)
            if self.parent.surface and (matrix[2].tolist() != [0, 0, 1] or matrix[:2, 2].any()):
                raise ValueError("A slab can be repeated in its plane only, so the last row and column must be 0, 0, 1.")
            atoms = make_supercell(self.parent.atoms, matrix)
            atoms.pbc = self.parent.atoms.pbc
            atoms.wrap()
            return self._restart(atoms, self.parent.surface, "repeat", f"Supercell of {round(np.linalg.det(matrix))} cells", repeats=matrix.tolist())
        if len(repeats) != 3:
            raise ValueError("Give one number, three numbers or a 3 x 3 matrix.")
        repeats = [whole("Each number of repeats", n, 1) for n in repeats]
        if self.parent.surface and repeats[2] != 1:
            raise ValueError("A slab can be repeated in its plane only, so the third number must be 1.")
        return self._restart(self.parent.atoms.repeat(repeats), self.parent.surface, "repeat",
                             "Supercell " + " x ".join(map(str, repeats)), repeats=list(repeats))

    def supercells(self, max_atoms: int, whole: dict | None = None) -> list[Supercell]:
        """Supercells whose periodic images are as far apart as possible. Pass ``matrix`` of one to ``repeat()``.

        The list grows in size, and each entry beats all smaller ones. ``whole={"Zr": "1/8"}`` keeps only sizes
        in which one eighth of the Zr sites is a whole number. A slab is repeated in its plane only.
        """
        multiple = 1
        for element, share in (whole or {}).items():
            multiple = np.lcm(multiple, (exact(share) * len(self.parent.sites(element))).denominator)
        return find_supercells(self.parent.atoms, self.parent.surface, max_atoms, int(multiple))

    def cell_options(self, max_atoms: int, min_image_A: float = 0.0, check: bool = False, time_limit: float = 10.0, diagonal: bool = False):
        """Supercells in which the rules given so far give whole numbers of every defect.

        Call it after the rules and before ``repeat()``: for every size up to ``max_atoms`` the supercell with the
        farthest periodic images is taken, the rules are applied to it, and the numbers are counted. Use fractions,
        not counts, so that the concentration stays the same. ``min_image_A`` drops cells whose images are closer.
        With ``check=True`` the solver also tests whether the defects fit; this takes longer. Options that are better
        than every smaller workable option are marked as best; pass ``option.matrix`` to ``repeat()``.
        With ``diagonal=True`` only plain repeats such as 2 x 2 x 5 are tried, every shape of every size.
        """
        from .cells import cell_options
        return cell_options(self, max_atoms, min_image_A, check, time_limit, diagonal)

    def strain(self, amount) -> Builder:
        """Stretch (positive) or compress (negative) the cell. 0.01 means 1 %.

        One number strains all periodic directions equally; three numbers are used along the three cell
        vectors. A slab is strained in its plane only, so its thickness stays the same until it is relaxed.
        """
        e = np.asarray(amount, float)
        if e.shape not in ((), (3,)):
            raise ValueError("Give one number or three numbers.")
        e = np.array([e, e, 0 if self.parent.surface else e]) if e.ndim == 0 else e
        if self.parent.surface and e[2]:
            raise ValueError("A slab can be strained in its plane only, so the third number must be 0.")
        if not (np.abs(e) <= 0.2).all():
            raise ValueError("Strains must be between -0.2 and 0.2. Note that 0.01 means 1 %.")
        atoms = self.parent.atoms.copy()
        atoms.set_cell(atoms.cell.array * (1 + e)[:, None], scale_atoms=True)
        return self._restart(atoms, self.parent.surface, "strain", "Strain " + ", ".join(f"{100 * x:+g} %" for x in e), amount=e.tolist())

    def conventional(self) -> Builder:
        """Switch to the conventional cell, to which Miller indices normally refer."""
        self._bulk_cell(True)
        return self._restart(conventional_cell(self.parent.atoms), False, "conventional", "Conventional cell")

    def terminations(self, miller, any_cell: bool = False) -> list:
        """The different planes a ``miller`` surface can end with. Print them to choose one."""
        self._bulk_cell(any_cell)
        return list_terminations(self.parent.atoms, miller, charges=self._charges(self.parent.atoms))

    def flat_slabs(self, max_index: int = 1, min_thickness_A: float = 10.0, any_cell: bool = False) -> list[FlatSlab]:
        """Slabs without a dipole, for all different surfaces with Miller indices up to ``max_index``.

        For every termination this gives the thinnest slab of at least ``min_thickness_A`` that has two equal faces,
        and the thinnest one that has the bulk composition and no formal dipole. If one slab is both, it is listed once.
        Slabs with a formal charge come last: they are stable only with defects or another surface structure. Use one with ``surface(**slab.options)``.
        """
        self._no_empty("flat_slabs()")
        self._bulk_cell(any_cell)
        return list_flat_slabs(self.parent.atoms, max_index, min_thickness_A, self._charges(self.parent.atoms))

    def _charges(self, atoms) -> dict[str, int] | None:
        """Oxidation states of a neutral ionic crystal, or None for metals, elements and unknown cases."""
        try:
            charges = {s: oxidation_state(s, self.oxidation_states) for s in set(atoms.get_chemical_symbols())}
        except ValueError:
            return None
        return None if sum(charges[s] for s in atoms.get_chemical_symbols()) else charges

    def surface(self, miller, top: str, planes: int, repeat_xy=(1, 1), vacuum_total_A: float = 20.0,
                termination: int | None = None, any_cell: bool = False) -> Builder:
        """Cut a slab from a bulk crystal. ``planes`` counts all atomic planes, e.g. BaO and ZrO2 separately.

        ``termination`` is needed when several different planes have the composition ``top``;
        see ``terminations()``. ``repeat_xy`` is two numbers or a 2 x 2 matrix, e.g. ((1, 1), (-1, 1))
        for a cell turned by 45 degrees. ``validate()`` reports a slab that is polar or does not
        have the bulk composition.
        """
        self._no_empty("surface()")
        self._bulk_cell(any_cell)
        slab = cut_slab(self.parent.atoms, miller, top, planes, repeat_xy, vacuum_total_A, termination=termination)
        made = self._restart(slab, True, "surface", f"Surface ({' '.join(map(str, miller))}), {top} on top", miller=list(miller), top=top,
                             planes=planes, repeat_xy=np.array(repeat_xy).tolist(), vacuum_total_A=vacuum_total_A, termination=termination)
        note = composition_note(slab, self.parent.atoms)
        made.remarks += [x for x in (note, polarity_note(slab, self._charges(self.parent.atoms))) if x]
        return made

    def surface_series(self, miller, top: str, planes, vacuum_total_A=(20.0,), **options) -> dict[str, Builder]:
        """Slabs for a convergence test: every thickness in ``planes`` with every vacuum in ``vacuum_total_A``.

        Other options are passed to ``surface()``. All slabs must end in the same way, so the thicknesses may
        differ only by whole units of the bulk. Returns the slabs by name, such as ``planes08_vacuum20``.
        """
        made = {}
        for n in planes:
            for gap in vacuum_total_A:
                made[f"planes{n:02d}_vacuum{gap:g}"] = self.surface(miller, top, n, vacuum_total_A=gap, **options)
        if not made:
            raise ValueError("Give at least one number of planes and one vacuum.")
        unit, counts = self.parent.atoms.symbols.formula.count(), {}
        for n, b in zip([n for n in planes for _ in vacuum_total_A], made.values()):
            counts[n] = b.parent.atoms.symbols.formula.count()
        first = min(counts)
        for n, count in counts.items():
            if len({Fraction(count.get(s, 0) - counts[first].get(s, 0), unit[s]) for s in unit}) > 1:
                raise ValueError(f"The slabs with {first} and {n} planes end differently, so they cannot be compared. "
                                 "Choose numbers from one list of terminations().")
        return made

    def _bulk_cell(self, any_cell: bool) -> None:
        if self.parent.surface:
            raise ValueError("This structure is already a surface.")
        if not any_cell and is_primitive(self.parent.atoms):
            raise ValueError("This is a primitive cell, so Miller indices would not have their usual meaning. "
                             "Call conventional() first, or pass any_cell=True to use this cell as it is.")

    def grain_boundary(self, plane, layers: int, repeat_xy=(1, 1), choice: int = 0, min_contact: float = 0.85, grid: int = 20,
                       any_cell: bool = False) -> Builder:
        """Make a periodic bicrystal with two mirror (symmetric tilt) boundaries on ``plane``, at 0 and 0.5 along c.

        ``layers`` is the thickness of each grain in repeats of the plane. The gap and in-plane shift are chosen so that
        no contact is shorter than ``min_contact`` times the same contact in the crystal; ``choice`` picks another shift
        from the list made by ``boundaries.mirror_boundaries``. The grains are the parts 'lower' and 'upper'; choose
        the boundaries with ``Region.grain_boundaries(width)``. Nothing is relaxed. ``boundary`` holds sigma and angle.
        """
        from .boundaries import mirror_boundaries
        self._no_empty("grain_boundary()")
        self._bulk_cell(any_cell)
        found = mirror_boundaries(self.parent.atoms, plane, layers, repeat_xy, choice + 1, min_contact, grid)
        if len(found) <= choice:
            raise ValueError(f"Only {len(found)} different shifts were found; choice counts from 0.")
        made = self._restart(found[choice].atoms, False, "grain_boundary", f"Grain boundary ({' '.join(map(str, plane))})", plane=list(plane),
                             layers=layers, repeat_xy=list(repeat_xy), choice=choice, min_contact=min_contact, grid=grid, any_cell=any_cell)
        made.boundary = found[choice]
        made.remarks.append(str(found[choice]))
        return made

    def nanoparticle(self, radius_A: float, vacuum_A: float = 10.0, stoichiometric: bool = True, center: int = 0) -> Builder:
        """Cut a roughly spherical particle of ``radius_A`` from the crystal and put it in a box with vacuum on every side.

        With ``stoichiometric=True`` the particle keeps the composition of the crystal; see ``analysis.nanoparticle``.
        Choose surface sites with ``Region.outer(depth_A)``. The box is periodic, so keep the vacuum large enough.
        """
        from .analysis import nanoparticle
        self._no_empty("nanoparticle()")
        if self.parent.surface:
            raise ValueError("A nanoparticle is cut from a bulk crystal, not from a slab.")
        ball = nanoparticle(self.parent.atoms, radius_A, vacuum_A, stoichiometric, center)
        return self._restart(ball, False, "nanoparticle", f"Nanoparticle of {len(ball)} atoms", radius_A=radius_A, vacuum_A=vacuum_A,
                             stoichiometric=stoichiometric, center=center)

    def add_amorphous_layer(self, composition: str, thickness_A: float, density_g_cm3: float, side: str = "top",
                            gap_A: float = 1.5, vacuum_total_A: float = 20.0, seed: int = 0,
                            min_distances: dict[str, float] | None = None) -> Builder:
        """Cover a slab with a random layer. The slab keeps its atoms, in-plane cell and site IDs.

        Choose sites with ``Region.part("crystal")`` or ``Region.part("amorphous")``.
        The achieved density and closest contacts are in ``filling``.
        """
        self._no_empty("add_amorphous_layer()")
        self.parent._need_surface("An amorphous layer")
        result = coat(self.parent.atoms, composition, thickness_A, density_g_cm3, side, gap_A, vacuum_total_A, seed, min_distances)
        made = self._restart(result.atoms, True, "add_amorphous_layer", f"With {composition} layer", composition=composition, thickness_A=thickness_A,
                             density_g_cm3=density_g_cm3, side=side, gap_A=gap_A, vacuum_total_A=vacuum_total_A,
                             seed=seed, min_distances=min_distances)
        made.filling = result
        return made

    def add_empty_sites(self, positions=None, *, scaled: bool = False, min_distance_A: float = 1.6) -> Builder:
        """Add places where ``interstitials()`` may put atoms.

        ``positions`` is a list of points in angstrom, or in fractions of the cell with ``scaled=True``.
        Without it, all voids at least ``min_distance_A`` from every atom are used; print
        ``len(builder.parent.sites("X"))`` to see how many. Empty sites have the symbol X in the parent
        and are left out of the generated structures. Cut the surface before this step.
        """
        p = self.parent
        if positions is None:
            points = find_voids(p, min_distance_A)
            if len(points) == 0:
                raise ValueError(f"There is no void at least {min_distance_A:g} A from all atoms.")
        else:
            points = np.atleast_2d(np.asarray(positions, float))
            points = points @ p.atoms.cell.array if scaled else points
            gap = get_distances(points, p.atoms.positions, cell=p.atoms.cell, pbc=p.atoms.pbc)[1]
            if gap.min() < 0.7:
                raise ValueError(f"Point {int(gap.min(axis=1).argmin())} is only {gap.min():.2f} A from an atom or another empty site.")
        atoms = p.atoms.copy()
        extra = Atoms([EMPTY] * len(points), positions=points)
        if "part" in atoms.arrays:  # an empty site belongs to the part of the nearest atom
            gap = get_distances(points, p.atoms.positions, cell=p.atoms.cell, pbc=p.atoms.pbc)[1]
            extra.set_array("part", atoms.arrays["part"][gap.argmin(axis=1)])
        made = self._restart(atoms + extra, p.surface, "add_empty_sites", f"With {len(points)} empty sites",
                             positions=None if positions is None else points.tolist(), min_distance_A=min_distance_A)
        made.filling = self.filling
        return made

    def _no_empty(self, step: str) -> None:
        if EMPTY in self.parent.symbols:
            raise ValueError(f"Call {step} before add_empty_sites().")

    def _restart(self, atoms, surface, step, label, **details) -> Builder:
        if any((self._substitutions, self._compensation, self._vacancies, self._separations, self._quotas, self._pair_counts, self._adsorbates,
                self._both_faces, self._bonds)):
            raise ValueError(f"Call {step}() before adding any rules.")
        made = Builder(atoms, surface=surface, oxidation_states=self.oxidation_states)
        made.parent.history = [*self.parent.history, (label, made.parent.atoms)]
        made.recipe, made.remarks = list(self.recipe), list(self.remarks)
        if "mixed" in atoms.arrays:
            made._mixed = self._mixed
        made._note(step, **details)
        made._first_rule = len(made.recipe)
        return made

    def _note(self, step: str, **details) -> None:
        self.recipe.append({"step": step, **_storable(details)})

    # -- rules -------------------------------------------------------------------
    def substitute(self, host: str, dopant: str, *, count: int | None = None, fraction=None,
                   region: Region | None = None, antisite: bool = False) -> Builder:
        """Replace ``host`` by ``dopant``. ``fraction`` refers to the host sites inside ``region``.

        Set ``antisite=True`` when the parent already contains ``dopant``, such as Ni on Li
        sites in LiNiO2. Rules about ``dopant`` then apply only to the atoms added here.
        """
        if (count is None) == (fraction is None):
            raise ValueError("Give either count or fraction.")
        if dopant in self.parent.symbols and not antisite:
            raise ValueError(f"The parent already contains {dopant}. Start from an undoped structure, or pass antisite=True; "
                             f"rules about {dopant} then apply only to the atoms added here.")
        if (dopant == PROTON and host != EMPTY) or dopant == host:
            raise ValueError("The dopant must differ from the host and must not be H.")
        if dopant not in atomic_numbers or dopant == EMPTY:
            raise ValueError(f"{dopant!r} is not an element symbol. Write it as in the periodic table, such as 'Fe'.")
        share = None if fraction is None else exact(fraction)
        if share is not None and not 0 <= share <= 1:
            raise ValueError("fraction must be between 0 and 1.")
        count = None if count is None else whole("count", count)
        region = region or Region.everywhere()
        area = self.parent.sites(host) & region.sites(self.parent)
        if not area:
            raise ValueError(f"{region} contains no {host} site.")
        for old in self._substitutions:
            if old.dopant == dopant and area & self.parent.sites(old.host) & old.region.sites(self.parent):
                raise ValueError(f"Two {dopant} rules share sites. Use separate regions or add a quota.")
        self._substitutions.append(_Substitution(host, dopant, region, count, share))
        self._note("substitute", host=host, dopant=dopant, count=count, fraction=share, region=region, antisite=antisite)
        return self

    def fill_occupancies(self, tolerance: float = 0.02, vacancies: bool = True) -> Builder:
        """Set up the dopants and vacancies that a CIF file describes with partly occupied sites.

        Numbers are rounded to whole atoms. If this changes an occupancy by more than ``tolerance``, the cell is
        refused as too small. ``validate()`` lists the occupancies that were reached. With ``vacancies=False`` only
        the elements are mixed, so that ``compensate()`` can set the vacancies.
        """
        if not self._mixed:
            raise ValueError("No partly occupied sites are known. They are read by from_file(), and lost by conventional().")
        labels, gaps, todo, empty = self.parent.atoms.arrays["mixed"], self.parent.distances, [], {}
        for number, shares in self._mixed.items():
            sites = np.flatnonzero(labels == number)
            if len(sites) == 0:
                continue  # not in this slab
            between = gaps[np.ix_(sites, np.flatnonzero(labels))]
            if between[between > 1e-3].min(initial=9) < 1.0:
                raise ValueError(f"The sites {mixture(shares)} are less than 1 A apart, so they cannot be filled independently. "
                                 "Keep one of them in the file.")
            host, total = str(self.parent.symbols[sites[0]]), len(sites)
            count = {s: round(x * total) for s, x in shares.items() if s != host}
            free = 1 - sum(shares.values())
            count[""] = round(free * total) if free > 1e-6 else 0
            count[host] = total - sum(count.values())
            worst = max(abs(count[s] / total - x) for s, x in (*shares.items(), ("", max(free, 0))))
            if count[host] < 0 or worst > tolerance:
                raise ValueError(f"{mixture(shares)} on {total} sites changes an occupancy by {worst:.3f} (tolerance {tolerance:g}). "
                                 "Use a larger supercell or a larger tolerance.")
            todo.append((host, sites.tolist(), count, shares))
        for host, sites, count, shares in todo:
            for element, n in count.items():
                if n and element not in ("", host):
                    self.substitute(host, element, count=n, region=Region.ids(sites), antisite=element in self.parent.symbols)
            if vacancies and count[""]:
                empty.setdefault(host, []).append((sites, count[""]))
            reached = {s: count[s] / len(sites) for s in shares}
            self.remarks.append(f"occupancy {mixture(shares)} became {mixture(reached)} on {len(sites)} sites"
                                + ("; its vacancies were not set" if count[""] and not vacancies else ""))
        for host, groups in empty.items():
            self.vacancies(sum(n for _, n in groups), region=Region.ids(i for sites, _ in groups for i in sites), element=host)
            if len(groups) > 1:
                for sites, n in groups:
                    self.quota(f"V_{host}", Region.ids(sites), min=n, max=n)
        return self

    def interstitials(self, element: str, count: int, region: Region | None = None) -> Builder:
        """Put ``count`` atoms of ``element`` on the sites made with ``add_empty_sites()``.

        Rules, regions and pairs work as for dopants. If the parent already contains the element, rules
        about it apply only to the atoms added here. H can be used only in structures without oxygen,
        because in oxides H means a proton on an oxygen atom; see ``compensate()``.
        """
        if EMPTY not in self.parent.symbols:
            raise ValueError("Call add_empty_sites() first.")
        if element == PROTON and "O" in self.parent.symbols:
            raise ValueError("In structures with oxygen, H means a proton on oxygen. Use compensate(hydration=...).")
        return self.substitute(EMPTY, element, count=count, region=region, antisite=True)

    def compensate(self, hydration=0, region: Region | None = None, vacancy: str = "O", charge: int = 0) -> Builder:
        """Balance the charge of the dopants with vacancies of one element, and optionally lattice protons.

        Use an anion (the default is O) for acceptor dopants and a cation for donors,
        e.g. ``vacancy="Ti"`` for Nb in TiO2. ``hydration`` is N(H) / deficit: 0 gives only
        vacancies, 1 gives only protons; it needs oxygen. ``charge`` is the formal charge that the cell
        shall have in the end, for charged defects; it is added to the deficit. Adsorbed water, electronic
        compensation and variable-valence ions are not included.
        """
        share = exact(hydration)
        if not 0 <= share <= 1:
            raise ValueError("hydration must be between 0 and 1.")
        if self._compensation or vacancy in self._vacancies:
            raise ValueError("Compensation or vacancies of this element are already set.")
        if share and vacancy != "O":
            raise ValueError("Protons are only supported together with oxygen vacancies.")
        self.parent.sites(vacancy)
        charge = whole("charge", charge, -10**6)
        self._compensation = (Compensation(share, vacancy, -oxidation_state(vacancy, self.oxidation_states), charge), region or Region.everywhere())
        self._note("compensate", hydration=share, region=self._compensation[1], vacancy=vacancy, charge=charge)
        return self

    def vacancies(self, count: int, region: Region | None = None, element: str = "O") -> Builder:
        """Remove a fixed number of atoms of ``element``. This does not balance the charge by itself."""
        if element in self._vacancies or (self._compensation and self._compensation[0].element == element):
            raise ValueError("Compensation or vacancies of this element are already set.")
        count = whole("count", count)
        self.parent.sites(element)
        self._vacancies[element] = (count, region or Region.everywhere())
        self._note("vacancies", count=count, region=self._vacancies[element][1], element=element)
        return self

    def equal_faces(self) -> Builder:
        """Place every defect twice, so that both faces of the slab are the same and no dipole is added.

        Counts are totals for both faces. Regions must include both sides, for example
        ``Region.layers("Zr", [1]) | Region.layers("Zr", [1], side="bottom")``.
        """
        self.parent._need_surface("equal_faces()")
        self._both_faces = True
        self._note("equal_faces")
        return self

    def adsorb(self, species, on: str, *, count: int | None = None, coverage=None, site: str = "atop", side: str = "top",
               height_A: float | None = None, bind: str | None = None, split_water: bool = False, depth_A: float = 1.5) -> Builder:
        """Put atoms or molecules on the surface.

        ``species`` is a symbol, a molecule name known to ASE (H2O, CO, OH, NH3 ...) or ASE
        atoms. ``on`` is the surface element below it, after doping, so ``on="Y"`` selects
        dopants; ``site`` is atop, bridge or hollow. ``coverage`` is the fraction of the
        parent's ``on`` atoms on that side. ``bind`` is the element that touches the surface.
        With ``split_water`` OH goes on ``on`` and the other H on a nearby surface oxygen.
        The turn about the normal is random. Adsorbates count as neutral, and positions are
        only a starting guess. With ``equal_faces()`` the count is for both faces together.
        """
        self.parent._need_surface("adsorb()")
        if (count is None) == (coverage is None):
            raise ValueError("Give either count or coverage.")
        if site not in ("atop", "bridge", "hollow"):
            raise ValueError("site must be 'atop', 'bridge' or 'hollow'.")
        if split_water and species != "H2O":
            raise ValueError("split_water needs species='H2O'.")
        name, atoms = template("OH" if split_water else species, bind)
        if coverage is not None:
            total = sum(self.parent.depth(side)[i] <= depth_A for i in self.parent.sites(on)) * (2 if self._both_faces else 1)
            wanted = exact(coverage) * total
            if wanted.denominator != 1 or wanted < 1:
                raise ValueError(f"A coverage of {written(exact(coverage))} on {total} {on} atoms is {amount(wanted)} molecules, not a whole number.")
            count = int(wanted)
        count = whole("count", count, 1)
        self._adsorbates.append(AdsorbateRule("H2O" if split_water else name, atoms, count, on, site, side, height_A, split_water, depth_A))
        self._note("adsorb", species=species, on=on, count=count, site=site, side=side, height_A=height_A,
                   bind=bind, split_water=split_water, depth_A=depth_A)
        return self

    def exclude_neighbors(self, a: str, b: str, shell: int = 1) -> Builder:
        """Keep ``a`` and ``b`` out of each other's first ``shell`` neighbour shells.

        Species are dopant symbols, vacancies such as "V_O", or "H" (measured from its oxygen).
        This does not depend on the lattice constant, unlike a distance in angstrom. If a dopant
        replaces several elements, shells are counted for every pair of elements.
        """
        self._separations.append((a, b, None, shell))
        self._note("exclude_neighbors", a=a, b=b, shell=shell)
        return self

    def min_distance(self, a: str, b: str, angstrom: float) -> Builder:
        """Keep the parent sites of ``a`` and ``b`` at least this far apart."""
        self._separations.append((a, b, float(angstrom), None))
        self._note("min_distance", a=a, b=b, angstrom=angstrom)
        return self

    def neighbor_pairs(self, a: str, b: str, *, count: int | None = None, min: int = 0, max: int | None = None,
                       shell: int = 1, angstrom: float | None = None) -> Builder:
        """Set how many ``a``-``b`` pairs are neighbours, to control clustering.

        Give ``count`` for an exact number, or ``min`` and/or ``max``. Neighbours are
        sites within the first ``shell`` shells, or closer than ``angstrom`` if given.
        Every pair of sites counts once. Three dopants in a row make two pairs.
        """
        if count is not None:
            if min or max is not None:
                raise ValueError("Give either count, or min and max.")
            min = max = count
        if max is None and min == 0:
            raise ValueError("Give count, min or max.")
        min, max = _limits(min, max)
        self._pair_counts.append((a, b, None if angstrom is None else float(angstrom), shell, min, max, PairRule))
        self._note("neighbor_pairs", a=a, b=b, min=min, max=max, shell=shell if angstrom is None else None, angstrom=angstrom)
        return self

    def neighbors_per_atom(self, a: str, b: str, *, count: int | None = None, min: int = 0, max: int | None = None,
                           shell: int = 1, angstrom: float | None = None) -> Builder:
        """Set how many ``b`` every single ``a`` has around it, such as at most one V_O next to each Y.

        Options are those of ``neighbor_pairs()``, which limits the total of the whole cell instead.
        The rule holds for every ``a``, not for every ``b``.
        """
        if count is not None:
            if min or max is not None:
                raise ValueError("Give either count, or min and max.")
            min = max = count
        if max is None and min == 0:
            raise ValueError("Give count, min or max.")
        min, max = _limits(min, max)
        self._pair_counts.append((a, b, None if angstrom is None else float(angstrom), shell, min, max, NeighborRule))
        self._note("neighbors_per_atom", a=a, b=b, min=min, max=max, shell=shell if angstrom is None else None, angstrom=angstrom)
        return self

    def bound(self, a: str, to: str, *, count: int | None = None, fraction=None, shell: int = 1, angstrom: float | None = None) -> Builder:
        """Set how many ``a`` have at least one ``to`` among their neighbours; all other ``a`` have none.

        For example ``bound("H", to="Y", fraction=0.6)`` puts 60 % of the protons next to a Y and keeps the rest away from
        every Y. ``fraction`` refers to all ``a`` of the cell. Neighbours are sites within the first ``shell`` shells,
        or closer than ``angstrom``. Together with ``neighbors_per_atom`` this describes defect complexes, such as
        Y-V_O-Y: ``neighbors_per_atom("V_O", "Y", count=2)``. Being neighbours says nothing about binding energies.
        """
        if (count is None) == (fraction is None):
            raise ValueError("Give either count or fraction.")
        share = None if fraction is None else exact(fraction)
        if share is not None and not 0 <= share <= 1:
            raise ValueError("fraction must be between 0 and 1.")
        count = None if count is None else whole("count", count)
        self._bonds.append((a, to, None if angstrom is None else float(angstrom), shell, count, share))
        self._note("bound", a=a, to=to, count=count, fraction=share, shell=shell if angstrom is None else None, angstrom=angstrom)
        return self

    def _bound_counts(self, dopants, native) -> tuple[list[int], list[str]]:
        """Whole numbers of bound atoms for every bound() rule, and any problems."""
        numbers, problems = [], []
        for a, b, _, _, count, share in self._bonds:
            total = sum(n for s, n in zip(self._substitutions, dopants) if s.dopant == a) + native.get(a, 0)
            wanted = Fraction(count) if count is not None else total * share
            if wanted.denominator != 1:
                problems.append(f"{written(share)} of {total} {a} is {amount(wanted)} {a} next to {b}, not a whole number")
            elif wanted > total:
                problems.append(f"{wanted} {a} next to {b} requested, but there are only {total} {a}")
            numbers.append(int(wanted) if wanted.denominator == 1 else 0)
        return numbers, problems

    def quota(self, species: str, region: Region, *, min: int = 0, max: int | None = None) -> Builder:
        """Limit how many of one species may sit in a region. A dopant on several elements is counted on all of them."""
        min, max = _limits(min, max)
        self._quotas.append((species, [region], min, max, f"{species} in {region.text}"))
        self._note("quota", species=species, region=region, min=min, max=max)
        return self

    def quota_per_layer(self, species: str, element: str, *, max: int, side: str = "top") -> Builder:
        """Allow at most ``max`` of one species in each layer of ``element``."""
        layers, (_, max) = self.parent.layers(element, side), _limits(0, max)
        self._quotas.append((species, [Region.ids(x) for x in layers], 0, max, f"{species} per {element} layer"))
        self._note("quota_per_layer", species=species, element=element, max=max, side=side)
        return self

    # -- checking ----------------------------------------------------------------
    def _hosts(self, species: str) -> list[str]:
        """Elements that a species replaces or sits on. A dopant may have several, such as Y on Zr and on Ba."""
        hosts = list(dict.fromkeys(s.host for s in self._substitutions if s.dopant == species))
        if hosts:
            return hosts
        if species == PROTON:
            return ["O"]
        if is_vacancy(species) and species[2:] in self.parent.symbols:
            return [species[2:]]
        raise ValueError(f"Unknown species {species!r}. Use a dopant symbol, 'H', or a vacancy such as 'V_O'.")

    def _numbers(self) -> tuple[list[int | None], dict[str, int], list[str]]:
        """Whole-number dopant counts, numbers of vacancies and protons, and any problems."""
        problems, dopants = [], []
        for s in self._substitutions:
            area = len(self.parent.sites(s.host) & s.region.sites(self.parent))
            wanted = Fraction(s.count) if s.count is not None else area * s.fraction
            if wanted.denominator != 1:
                problems.append(f"{written(s.fraction)} of {area} {s.host} sites is {amount(wanted)} {s.dopant}, not a whole number")
            elif wanted > area:
                problems.append(f"{wanted} {s.dopant} requested, but only {area} {s.host} sites can be used")
            dopants.append(int(wanted) if wanted.denominator == 1 else None)
        native = {vacancy(element): n for element, (n, _) in self._vacancies.items()}
        if problems or self._compensation is None:
            return dopants, native, problems
        rule = self._compensation[0]
        deficit = self._deficit(dopants)
        needed = deficit + rule.charge
        if rule.charge and needed * rule.vacancy_charge < 0:
            return dopants, native, [f"a cell charge of {rule.charge:+d} cannot be reached with {rule.element} vacancies or protons"]
        if needed * rule.vacancy_charge < 0:
            kind, other = ("donor", "a cation") if deficit < 0 else ("acceptor", "an anion")
            return dopants, native, [f"{kind} dopants cannot be balanced by {rule.element} vacancies or protons; "
                                     f"use compensate(vacancy=...) with {other}"]
        both = rule.counts(deficit)
        if both is None:
            wanted = f" and a cell charge of {rule.charge:+d}" if rule.charge else ""
            return dopants, native, [f"a charge deficit of {deficit}{wanted} at hydration {written(rule.hydration)} "
                                     f"does not give whole numbers of {rule.element} vacancies and protons"]
        return dopants, {**native, vacancy(rule.element): both[0], PROTON: both[1]}, []

    def _deficit(self, dopants) -> int:
        """Positive charge that is missing after substitution and any fixed vacancies."""
        q = self.oxidation_states
        known_states({s.host for s in self._substitutions} | {s.dopant for s in self._substitutions} | {e for e, (n, _) in self._vacancies.items() if n}, q)
        missing = sum(n * (oxidation_state(s.host, q) - oxidation_state(s.dopant, q)) for s, n in zip(self._substitutions, dopants))
        return missing + sum(n * oxidation_state(element, q) for element, (n, _) in self._vacancies.items() if n)

    def _suggest(self) -> list[int]:
        """Nearest dopant counts with whole numbers; checks counts only, not positions."""
        if len(self._substitutions) != 1:
            return []
        s = self._substitutions[0]
        area = len(self.parent.sites(s.host) & s.region.sites(self.parent))
        target = s.count if s.count is not None else area * s.fraction
        fine = [n for n in range(1, area + 1) if self._compensation is None
                or self._compensation[0].counts(self._deficit([n])) is not None]
        return sorted(sorted(fine, key=lambda n: (abs(n - target), n))[:2])

    def _problem(self, dopants, native: dict[str, int]) -> Problem:
        p, counts = self.parent, []
        for s, n in zip(self._substitutions, dopants):
            area = p.sites(s.host) & s.region.sites(p)
            counts.append(CountRule(f"{n} {s.dopant} on {s.host} in {s.region.text}", ((s.dopant, area, n, n),), True))
        for species, n in native.items():
            if n:
                element = self._hosts(species)[0]
                region = self._vacancies[element][1] if species == vacancy(element) and element in self._vacancies else self._compensation[1]
                counts.append(CountRule(f"{n} {species} in {region.text}", ((species, p.sites(element) & region.sites(p), n, n),), True))
        for species, regions, low, high, text in self._quotas:
            host = frozenset().union(*(p.sites(h) for h in self._hosts(species)))
            terms = tuple((species, host & r.sites(p), low, len(p) if high is None else high) for r in regions)
            bound = " and ".join([f"at least {low}"] * bool(low) + [f"at most {high}"] * (high is not None)) or "no limit"
            counts.append(CountRule(f"{bound} {text}", terms))
        problem = Problem(counts, [])
        for a, b, angstrom, shell in self._separations:
            text = (f"{a} and {b} not within neighbour shell {shell}" if angstrom is None
                    else f"{a} and {b} at least {angstrom:g} A apart")
            problem.exclusions.append(ExclusionRule(text, a, b, self._near(problem, a, b, angstrom, shell, text)))
        for a, b, angstrom, shell, low, high, kind in self._pair_counts:
            number = f"{low}" if low == high else " and ".join([f"at least {low}"] * bool(low) + [f"at most {high}"] * (high is not None))
            text = f"{number} {a}-{b} pairs " if kind is PairRule else f"{number} {b} around every {a} "
            text += (f"within neighbour shell {shell}" if angstrom is None else f"closer than {angstrom:g} A")
            near = self._near(problem, a, b, angstrom, shell, text)
            problem.pairs.append(kind(text, a, b, near, low, len(p) ** 2 if high is None else high))
        for (a, b, angstrom, shell, _, _), n in zip(self._bonds, self._bound_counts(dopants, native)[0]):
            text = f"{n} {a} next to a {b} and the others not, " + (f"within neighbour shell {shell}" if angstrom is None else f"closer than {angstrom:g} A")
            problem.pairs.append(BoundRule(text, a, b, self._near(problem, a, b, angstrom, shell, text), n, n))
        if self._both_faces:
            problem.swap = SideSwap(p, [*(area for rule in counts for _, area, _, _ in rule.terms)])
            problem.image = problem.swap.image
        return problem

    def _near(self, problem: Problem, a: str, b: str, angstrom: float | None, shell: int, text: str) -> dict[int, set[int]]:
        """Neighbouring selectable sites of ``b`` around every selectable site of ``a``."""
        p = self.parent
        cutoff = {(h, k): p.shell_cutoff(p.sites(h), p.sites(k), shell) if angstrom is None else angstrom - 1e-6
                  for h in self._hosts(a) for k in self._hosts(b)}
        if a == b and p.shortest_translation < max(cutoff[h, h] for h in self._hosts(a)):
            raise PlanError(f"{text}: the cell is too small, because {a} meets its own periodic image.")
        sites_b = np.array(sorted(problem.eligible.get(b, ())), dtype=int)
        near = {}
        for i in sorted(problem.eligible.get(a, ())):
            reach = np.array([cutoff[p.symbols[i], s] for s in p.symbols[sites_b]])
            near[i] = {int(j) for j in sites_b[p.distances[i, sites_b] < reach] if j != i}
        return near

    def validate(self, strict: bool = False, time_limit: float = 20.0) -> Plan:
        """Check whole numbers first, then whether the sites can satisfy all rules."""
        plan, _ = self._check(time_limit)
        if strict and plan.status != "feasible":
            raise PlanError(str(plan))
        return plan

    def _check(self, time_limit: float) -> tuple[Plan, Problem | None]:
        if not self._substitutions and not self._vacancies and not self._adsorbates and not (self._compensation and self._compensation[0].charge):
            raise ValueError("Nothing to build. Call substitute(), vacancies() or adsorb() first.")
        for species in {x for a, b, *_ in self._separations + self._pair_counts + self._bonds for x in (a, b)} | {q[0] for q in self._quotas}:
            self._hosts(species)
        sites: Counter = Counter()
        for s in self._substitutions:
            sites[s.dopant] += len(self.parent.sites(s.host) & s.region.sites(self.parent))
        dopants, native, problems = self._numbers()
        if problems:
            return Plan("infeasible", dict(sites), reasons=problems + self.remarks, suggestions=self._suggest()), None
        problems = self._bound_counts(dopants, native)[1]
        if problems:
            return Plan("infeasible", dict(sites), reasons=problems + self.remarks), None
        problem = self._problem(dopants, native)
        for species in native:
            if species in problem.eligible:
                sites[species] = len(problem.eligible[species])
        defects: Counter = Counter()
        for s, n in zip(self._substitutions, dopants):
            defects[s.dopant] += n
        defects.update(native)
        for rule in self._adsorbates:
            defects[rule.label] += rule.count
            if self._both_faces and rule.count % 2:
                return Plan("infeasible", dict(sites), reasons=[f"{rule.count} {rule.name} cannot be shared equally by two faces"]), None
        try:
            charge = -self._deficit(dopants)
            if self._compensation:
                rule = self._compensation[0]
                charge += rule.vacancy_charge * native[vacancy(rule.element)] + native[PROTON]
        except ValueError:
            if self._compensation:
                raise
            charge = None
        plan = Plan("feasible", dict(sites), dict(defects), charge, eligible={s: frozenset(area) for s, area in problem.eligible.items()})
        if charge is None:
            plan.reasons.append("formal charge not checked: an oxidation state is unknown")
        elif charge:
            asked = self._compensation is not None and charge == self._compensation[0].charge
            plan.reasons.append(f"the cell has the requested charge of {charge:+d}" if asked else "the cell is not charge neutral")
        plan.reasons += self.remarks
        rng, status = np.random.default_rng(0), "found"
        occupancy = problem.place_randomly(rng)
        if occupancy is None:
            status, occupancy = problem.exact().next(time_limit)
            if status == "infeasible":
                plan.reasons = [*self.remarks, "these rules cannot all hold: " + "; ".join(problem.conflict(time_limit))]
        if status == "found" and native.get(PROTON) and not self._room_for_protons(problem, occupancy, rng):
            status, _ = problem.exact(extra=BondRule(self.parent, problem)).next(time_limit)
            if status == "infeasible":
                plan.reasons = [*self.remarks, "the defects fit, but in every arrangement some O-H bond is too close to another atom. "
                                "Use fewer protons, a wider region or a larger cell"]
        if status == "unknown":
            plan.reasons = [*self.remarks, "no solution found in time; this does not prove there is none"]
        plan.status = "feasible" if status == "found" else status
        return plan, problem

    def _room_for_protons(self, problem: Problem, occupancy, rng) -> bool:
        """Whether a few random arrangements include one with room for all O-H bonds."""
        for _ in range(10):
            if place_protons(self.parent, occupancy, rng) is not None:
                return True
            occupancy = problem.place_randomly(rng) or occupancy
        return False

    # -- generating ----------------------------------------------------------------
    def generate(self, n: int, seed: int = 0, unique: bool = True, time_limit: float = 120.0,
                 distinguish_sides: bool = True) -> Pool:
        """Make up to ``n`` structures. The pool reports how many were really found and why.

        ``unique`` removes symmetry copies of the occupancy. Each occupancy gets one
        set of O-H directions. Sampling is random but not uniform, and is not a
        thermodynamic ensemble.
        """
        n = whole("n", n, 1)
        plan, problem = self._ready()
        draw = Draw(self, problem, seed, unique, distinguish_sides, time_limit)
        found = []
        while len(found) < n and (config := draw.next(plan.charge)) is not None:
            found.append(config)
        reason = "complete" if len(found) == n else draw.stopped
        return Pool(self, plan, found, requested=n, seed=seed, stopped=reason, duplicates=draw.duplicates,
                    proton_failures=draw.proton_failures + draw.adsorbate_failures, steps=list(self.recipe),
                    calls=[{"call": "generate", "n": n, "seed": seed, "unique": unique, "time_limit": time_limit,
                            "distinguish_sides": distinguish_sides}])

    def generate_sqs(self, n: int = 1, species=None, shells: int = 2, steps: int = 5000, seed: int = 0,
                     time_limit: float = 120.0) -> Pool:
        """Make special quasirandom structures: ``n`` different ones whose dopant pairs are closest to a random alloy.

        Dopants are moved by simulated annealing, at most ``steps`` moves per structure, to bring the Warren-Cowley
        parameters of all pairs of ``species`` in the first ``shells`` shells to zero. All rules stay valid.
        ``species`` is one symbol or a list; the default is all dopants. The best structure comes first. Only pairs
        are optimised, not groups of three or more, and the result need not be the best possible one.
        """
        plan, problem = self._ready()
        if self._both_faces:
            raise ValueError("generate_sqs() cannot be combined with equal_faces().")
        if n < 1 or shells < 1 or steps < 1:
            raise ValueError("n, shells and steps must be at least 1.")
        species = [species] if isinstance(species, str) else sorted({s.dopant for s in self._substitutions} if species is None else set(species))
        species = [s for s in species if s in problem.eligible]
        if not species or (PROTON in species and self._hosts(PROTON) == ["O"]):
            raise ValueError(f"species must be dopants or vacancies of this recipe: {sorted(set(problem.eligible) - {PROTON})}.")
        mixed = [s for s in species if len(self._hosts(s)) > 1]
        if mixed:
            raise ValueError(f"{mixed[0]} replaces several elements ({', '.join(self._hosts(mixed[0]))}), so its pairs have no common random reference. "
                             "Leave it out of species.")
        order = PairOrder(self.parent, problem, species, shells, lambda s: self._hosts(s)[0])
        draw = Draw(self, problem, seed, True, True, time_limit)
        found, seen, repeated, failed = [], set(), 0, 0
        while len(found) < n and repeated < 20 and failed < 20 and (first := draw.next(plan.charge)) is not None:
            occupancy, value = optimise(problem, order, first.occupancy, draw.rng, steps, draw.deadline)
            key, _, degeneracy = draw._copies(occupancy)
            if key in seen:
                repeated += 1
                continue
            protons = draw._protons(occupancy)
            config = None if protons is None else Configuration(self.parent, occupancy, protons, plan.charge, degeneracy)
            cover = None if config is None else draw._cover(config) if self._adsorbates else ()
            if cover is None:
                failed += 1
                continue
            seen.add(key)
            repeated = 0
            found.append((value, replace(config, adsorbates=cover)))
        found.sort(key=lambda item: item[0])
        reason = ("complete" if len(found) == n else "20 searches in a row gave structures already found" if repeated >= 20
                  else "no room for O-H bonds or adsorbates in 20 structures" if failed >= 20 else draw.stopped)
        return Pool(self, plan, [c for _, c in found], requested=n, seed=seed, stopped=reason, duplicates=repeated, proton_failures=failed,
                    steps=list(self.recipe), calls=[{"call": "generate_sqs", "n": n, "species": species, "shells": shells, "steps": steps,
                                                     "seed": seed, "time_limit": time_limit}])

    def enumerate(self, limit: int = 100_000, time_limit: float = 120.0, distinguish_sides: bool = True):
        """List every allowed occupancy of a small cell: ``(representatives, degeneracies, total)``."""
        if self._adsorbates:
            raise ValueError("enumerate() lists defects on lattice sites only, not adsorbates.")
        _, problem = self._ready()
        everything, complete = problem.exact().all(limit, time_limit)
        if not complete:
            raise PlanError(f"More than {limit} solutions, or the time limit was reached. Use generate() instead.")
        symmetry = SiteSymmetry(self.parent, problem, distinguish_sides=distinguish_sides)
        representatives, degeneracies, seen = [], [], set()
        for occupancy in everything:
            if occupancy not in seen:
                copies = symmetry.occupancies(symmetry.images(occupancy))
                seen.update(copies)
                representatives.append(copies[0])
                degeneracies.append(len(copies))
        return representatives, degeneracies, len(everything)

    def pairs(self, n: int, species: str, start: Region, end: Region, seed: int = 0, match=True,
              time_limit: float = 120.0, shells: int = 1) -> PairSet:
        """Pairs that differ by moving one dopant from ``start`` to ``end``.

        All other defects and all coordinates stay the same. With ``match=True`` the
        moved dopant also has the same number of neighbouring dopants, vacancies and
        protons at both places, so the pair does not mix depth with clustering.
        Pass a list such as ``["Y"]`` to match only some species, or False for none.
        With ``shells=2`` the second neighbour shell must match too; its counts are named like "Y (shell 2)".
        Each pair uses a different background.
        """
        n = whole("n", n, 1)
        plan, problem = self._ready()
        hosts = self._hosts(species)
        if self._both_faces:
            raise ValueError("A pair moves a single dopant, so it cannot be combined with equal_faces().")
        if species == PROTON or is_vacancy(species):
            raise ValueError("Only dopants can be moved.")
        present = sorted(problem.eligible)
        matched = present if match is True else [] if match is False else list(match)
        if not set(matched) <= set(present):
            raise ValueError(f"match can contain {present}.")
        for host in hosts:  # a dopant can only move between sites of one element
            area = [self.parent.sites(host) & r.sites(self.parent) for r in (start, end)]
            if area[0] and area[1]:
                break
        if not area[0] or not area[1] or area[0] & area[1]:
            raise ValueError("start and end must both contain host sites and must not overlap.")
        near = {}
        if shells < 1:
            raise ValueError("shells counts from 1.")
        gaps = self.parent.distances
        for other in present:
            inner = np.zeros(len(self.parent))  # for every site of `other`, because its shells depend on the element there
            for k in range(1, shells + 1):
                outer = np.zeros(len(self.parent))
                for h in self._hosts(other):
                    outer[self.parent.symbols == h] = self.parent.shell_cutoff(self.parent.sites(host), self.parent.sites(h), k)
                near[other if k == 1 else f"{other} (shell {k})"] = (other, (gaps >= inner) & (gaps < outer))
                inner = outer
        matched = [label for label, (other, _) in near.items() if other in matched]
        draw = Draw(self, problem, seed, True, True, time_limit)
        found, rejected = [], Counter()
        while len(found) < n and (config := draw.next(plan.charge)) is not None:
            used = {i for _, i in config.occupancy}
            covered = {i for a in config.adsorbates for i in (*a.sites, *a.hosts)}  # an adsorbate would change the surroundings
            here = [i for i in config.sites(species) if i in area[0] and i not in covered]
            there = sorted(area[1] - used - covered)
            moves = [(i, j) for i in here for j in there]
            if not moves:
                rejected["no dopant to move or no free target"] += 1
                continue
            reasons = Counter()
            for k in draw.rng.permutation(len(moves)):
                i, j = moves[k]
                background = config.occupancy - {(species, i)}
                before, after = (environment(background, near, site) for site in (i, j))
                if any(before[s] != after[s] for s in matched):
                    reasons["no move keeps the same neighbours"] += 1
                    continue
                moved = background | {(species, j)}
                if problem.violations(moved):
                    reasons["every matching move breaks a rule"] += 1
                    continue
                twin = Configuration(self.parent, moved, config.protons, config.charge, adsorbates=config.adsorbates)
                found.append(Pair(config, twin, species, host, i, j, before, after))
                break
            else:
                rejected[reasons.most_common(1)[0][0]] += 1
        call = {"n": n, "species": species, "start": start, "end": end, "seed": seed, "match": match if isinstance(match, bool) else list(match),
                "time_limit": time_limit, "shells": shells}
        return PairSet(self, plan, found, requested=n, seed=seed, stopped="complete" if len(found) == n else draw.stopped,
                       matched=matched, rejected=dict(rejected), steps=list(self.recipe),
                       calls=[{"call": "pairs", **_storable(call)}])

    def series(self, n: int, species: str, regions, seed: int = 0, match=True, shells: int = 1, time_limit: float = 120.0):
        """Series in which one dopant visits several regions, such as layers 1 to 5, on the same background.

        ``regions`` is a list, or a dict whose keys name the members. The dopant starts in the first region and is moved
        into each other one; all other defects and all coordinates stay the same. ``match`` and ``shells`` work as in
        ``pairs()``, so every member has the same neighbouring defects around the moved dopant. Returns a ``Series``.
        """
        from .series import make_series
        return make_series(self, n, species, regions, seed, match, shells, time_limit)

    def _ready(self) -> tuple[Plan, Problem]:
        plan, problem = self._check(20.0)
        if plan.status != "feasible":
            raise PlanError(str(plan))
        return plan, problem
