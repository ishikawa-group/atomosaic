"""One generated structure, with the parent site behind every atom."""
from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from ase import Atoms

from .adsorbates import Adsorbate
from .parent import Parent
from .solver import Occupancy
from .voids import EMPTY

PROTON = "H"


def vacancy(element: str) -> str:
    """Name of a vacancy species, such as V_O or V_Mg."""
    return f"V_{element}"


def is_vacancy(species: str) -> bool:
    return species.startswith("V_")


@dataclass(frozen=True)
class Configuration:
    parent: Parent = field(repr=False)
    occupancy: Occupancy = field(repr=False)
    protons: tuple = field(repr=False)  # ((oxygen site, (x, y, z)), ...)
    charge: int | None  # formal charge relative to the parent; None if an oxidation state is unknown
    degeneracy: int | None = None  # number of symmetry copies; None if not computed
    adsorbates: tuple[Adsorbate, ...] = field(default=(), repr=False)

    @property
    def id(self) -> str:
        text = repr((sorted(self.occupancy), [(o, np.round(p, 4).tolist()) for o, p in self.protons])
                    + ((sorted((a.name, np.round(a.positions, 4).tolist()) for a in self.adsorbates),) if self.adsorbates else ()))
        return hashlib.sha256(text.encode()).hexdigest()[:12]

    @property
    def counts(self) -> dict[str, int]:
        """Number of each defect. Adsorbates are marked with a star, such as H2O*."""
        return dict(sorted((Counter(s for s, _ in self.occupancy) + Counter(f"{a.name}*" for a in self.adsorbates)).items()))

    def sites(self, species: str) -> list[int]:
        if species.endswith("*"):
            return sorted(a.sites[0] for a in self.adsorbates if f"{a.name}*" == species)
        return sorted(i for s, i in self.occupancy if s == species)

    def short_range_order(self, a: str, b: str, shell: int = 1, region=None) -> float | None:
        """Warren-Cowley parameter of two species in one neighbour shell.

        It is 1 - (pairs found) / (pairs expected for a random arrangement of the same numbers).
        0 means random, positive means that they avoid each other, negative that they cluster.
        ``region`` limits the sites; use the region that was doped. None if no pair is expected.
        """
        p, limit = self.parent, None if region is None else region.sites(self.parent)
        where = [[i for i in self.sites(s) if limit is None or i in limit] for s in (a, b)]
        if not all(where):
            return None
        hosts = [{str(p.symbols[i]) for i in group} for group in where]
        whole = [frozenset(i for h in hs for i in p.sites(h)) for hs in hosts]
        lattice = [np.array(sorted(sites if limit is None else sites & limit)) for sites in whole]
        near = p.distances <= p.shell_cutoff(*whole, shell)
        if shell > 1:
            near &= p.distances > p.shell_cutoff(*whole, shell - 1)
        np.fill_diagonal(near, False)
        found = near[np.ix_(where[0], where[1])].sum()
        links = near[np.ix_(lattice[0], lattice[1])].sum()
        n, m = len(lattice[0]), len(lattice[1])
        # Two different atoms cannot share a site, so one site fewer is left for the second atom on the same lattice.
        same = hosts[0] == hosts[1]
        chance = len(where[0]) / n * ((len(where[1]) - (a == b)) / (m - 1) if same and m > 1 else len(where[1]) / m)
        return float(1 - found / (links * chance)) if links * chance else None

    def atoms(self, rattle_A: float = 0.0, seed: int = 0) -> Atoms:
        """ASE atoms. ``site_id`` holds the parent ID. Added atoms have -1 and the site they sit on in ``host_id``.

        With adsorbates, ``adsorbate`` numbers them from 1 (0 for all other atoms).

        ``rattle_A`` moves every site by a random amount with this standard deviation per direction, which
        breaks the symmetry before a relaxation. Protons and adsorbates move with their site. The same
        seed moves the same site equally in every structure, so the members of a pair stay comparable.
        """
        out, keep = heavy_atoms(self.parent, self.occupancy)
        host = list(keep)
        for oxygen, position in self.protons:
            out += Atoms("H", positions=[position])
            host.append(oxygen)
        for a in self.adsorbates:
            out += Atoms(a.symbols, positions=a.positions)
            host += a.hosts
        out.set_array("site_id", np.array(keep + [-1] * (len(host) - len(keep))))
        if self.adsorbates:
            solid = len(keep) + len(self.protons)
            out.set_array("adsorbate", np.array([0] * solid + [k for k, a in enumerate(self.adsorbates, 1) for _ in a.symbols]))
        out.set_array("host_id", np.array(host))
        if "part" in self.parent.atoms.arrays:  # 'crystal' or 'amorphous'; a proton belongs with its oxygen
            out.set_array("part", self.parent.atoms.arrays["part"][host])
        if rattle_A < 0:
            raise ValueError("rattle_A cannot be negative.")
        if rattle_A:
            out.positions += np.random.default_rng(seed).normal(0, rattle_A, (len(self.parent), 3))[host]
        return out


def heavy_atoms(parent: Parent, occupancy: Occupancy) -> tuple[Atoms, list[int]]:
    out = Atoms(parent.symbols.tolist(), positions=parent.atoms.positions, cell=parent.atoms.cell, pbc=parent.atoms.pbc)
    gone = set()
    for species, site in occupancy:
        if is_vacancy(species):
            gone.add(site)
        elif species != PROTON or parent.symbols[site] == EMPTY:
            out[site].symbol = species
    keep = [i for i in range(len(parent)) if i not in gone and out.numbers[i]]  # unused interstitial sites are left out
    return out[keep], keep
