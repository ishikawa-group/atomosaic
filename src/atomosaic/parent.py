"""The parent structure: numbered sites, atomic layers and periodic distances."""
from __future__ import annotations

from functools import cached_property

import numpy as np
from ase import Atoms
from ase.geometry import get_distances, minkowski_reduce
from ase.io import read


class Parent:
    """A defect-free structure whose atom indices are permanent site IDs (from 0).

    With ``surface=True`` the third cell vector is treated as non-periodic.
    File formats such as POSCAR do not store this, so it has to be stated.
    """

    def __init__(self, atoms: Atoms, surface: bool = False, min_vacuum: float = 5.0):
        atoms = atoms.copy()
        if len(atoms) == 0:
            raise ValueError("The structure has no atoms.")
        if abs(atoms.cell.volume) < 1e-6:
            raise ValueError("The structure needs a three-dimensional cell.")
        atoms.pbc = [True, True, not surface]
        self.surface = surface
        self.oxidation_states: dict[str, int] = {}  # those given to the builder
        normal = np.cross(atoms.cell[0], atoms.cell[1])
        self.normal = normal / np.linalg.norm(normal)
        if self.normal @ atoms.cell[2] < 0:
            self.normal = -self.normal
        self.period = float(self.normal @ atoms.cell[2])
        if surface:
            self._unwrap(atoms, min_vacuum)
        self.atoms = atoms
        self.history: list[tuple[str, Atoms]] = [("Surface" if surface else "Bulk", atoms)]  # all stages up to this one

    @classmethod
    def from_file(cls, path, surface: bool = False) -> Parent:
        return cls(read(path), surface=surface)

    def _unwrap(self, atoms: Atoms, min_vacuum: float) -> None:
        """Join a slab that is split by the cell boundary and check the vacuum."""
        height = atoms.positions @ self.normal
        folded = np.sort(height % self.period)
        gaps = np.diff(np.append(folded, folded[0] + self.period))
        widest = int(np.argmax(gaps))
        if gaps[widest] < min_vacuum:
            raise ValueError(
                f"surface=True, but the widest empty gap along the normal is only "
                f"{gaps[widest]:.1f} A (at least {min_vacuum:g} A expected)."
            )
        start = folded[(widest + 1) % len(folded)] - 1e-6
        images = np.floor((height - start) / self.period)
        atoms.positions -= images[:, None] * atoms.cell[2]
        if (atoms.positions @ self.normal).min() < 0:
            atoms.positions += atoms.cell[2]

    def __len__(self) -> int:
        return len(self.atoms)

    @cached_property
    def symbols(self) -> np.ndarray:
        return np.array(self.atoms.get_chemical_symbols())

    @cached_property
    def heights(self) -> np.ndarray:
        """Height of every site along the surface normal, in angstrom."""
        return self.atoms.positions @ self.normal

    @cached_property
    def distances(self) -> np.ndarray:
        """Shortest periodic distance between every pair of sites."""
        p, n = self.atoms.positions, len(self)
        sides = self.atoms.cell.array[self.atoms.pbc]
        lengths = np.linalg.norm(sides, axis=1)
        axes = sides / lengths[:, None]
        square = np.abs(axes @ axes.T - np.eye(len(axes))).max(initial=0) < 1e-9
        out = np.empty((n, n))
        for low in range(0, n, 256):  # in blocks, to keep the memory small
            block = slice(low, low + 256)
            if square:  # perpendicular cell vectors: the nearest image is found by rounding
                d = p[block, None] - p[None]
                for axis, length in zip(axes, lengths):
                    d -= (length * np.round(d @ axis / length))[..., None] * axis
                out[block] = np.sqrt(np.einsum("ijk,ijk->ij", d, d))
            else:
                out[block] = get_distances(p[block], p, cell=self.atoms.cell, pbc=self.atoms.pbc)[1]
        return out

    @cached_property
    def shortest_translation(self) -> float:
        """Distance from a site to its own nearest periodic image."""
        cell = minkowski_reduce(self.atoms.cell, self.atoms.pbc)[0]  # a strongly skewed cell hides its shortest vector
        reach = [range(-2, 3) if periodic else (0,) for periodic in self.atoms.pbc]
        shifts = np.array([(i, j, k) for i in reach[0] for j in reach[1] for k in reach[2] if (i, j, k) != (0, 0, 0)])
        return float(np.linalg.norm(shifts @ np.asarray(cell), axis=1).min())

    def sites(self, element: str) -> frozenset[int]:
        found = frozenset(np.flatnonzero(self.symbols == element).tolist())
        if not found:
            raise ValueError(f"The structure contains no {element}. Elements present: {sorted(set(self.symbols.tolist()))}")
        return found

    def depth(self, side: str = "top") -> np.ndarray:
        """Distance of every site below the outermost atom of one side."""
        self._need_surface("Depth")
        solid = self.heights[self.symbols != "X"]  # empty interstitial sites do not count as the surface
        if side == "top":
            return solid.max() - self.heights
        if side == "bottom":
            return self.heights - solid.min()
        raise ValueError("side must be 'top' or 'bottom'.")

    def layers(self, element: str, side: str = "top", tolerance: float = 0.8) -> list[list[int]]:
        """Layers of one element, counted from one side. Layer 1 is ``layers(...)[0]``.

        Two neighbouring heights belong to different layers when they differ by
        more than ``tolerance``, so moderate surface rumpling is allowed.
        """
        ids = np.array(sorted(self.sites(element)))
        depth = self.depth(side)[ids]
        order = np.argsort(depth, kind="stable")
        cuts = np.flatnonzero(np.diff(depth[order]) > tolerance) + 1
        return [sorted(ids[part].tolist()) for part in np.split(order, cuts)]

    def shell_cutoff(self, a: frozenset[int], b: frozenset[int], shell: int = 1, gap: float = 0.3) -> float:
        """Cutoff that includes the first ``shell`` neighbour shells between two site sets."""
        if shell < 1:
            raise ValueError("shell counts from 1.")
        block = self.distances[np.ix_(sorted(a), sorted(b))].ravel()
        values = np.unique(np.round(block[block > 1e-3], 6))
        if len(values) == 0:
            raise ValueError("There are no neighbours between these sites.")
        cuts = np.flatnonzero(np.diff(values) > gap)
        if shell <= len(cuts):
            edge = cuts[shell - 1]
            start = cuts[shell - 2] + 1 if shell > 1 else 0
            if values[edge] - values[start] > 1.0:
                raise ValueError("Neighbour shells overlap in this structure. Use min_distance instead.")
            return float((values[edge] + values[edge + 1]) / 2)
        raise ValueError(f"The cell is too small to separate neighbour shell {shell}. Use min_distance or a larger cell.")

    def _need_surface(self, what: str) -> None:
        if not self.surface:
            raise ValueError(f"{what} needs a surface. Load the structure with surface=True.")
