"""Electrostatic energy of formal point charges (Ewald sum)."""
from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list
from scipy.special import erfc

from .chemistry import oxidation_state

COULOMB = 14.399645  # e^2 / (4 pi eps0) in eV A


def ewald_energy(atoms: Atoms, charges, accuracy: float = 1e-8) -> float:
    """Energy in eV of point charges in a neutral periodic cell.

    When the third direction is not periodic, the images of the slab along it are decoupled with the
    dipole correction of Yeh and Berkowitz; the cell must then contain vacuum.
    """
    q = np.asarray(charges, float)
    if abs(q.sum()) > 1e-9:
        raise ValueError(f"The cell has a charge of {q.sum():+g}. The electrostatic energy needs a neutral cell.")
    cell, p, volume = atoms.cell.array, atoms.positions, atoms.get_volume()
    depth = np.sqrt(-np.log(accuracy))
    split = 1.8 * np.sqrt(np.pi) * (len(atoms) / volume ** 2) ** (1 / 6)  # shares the work between both sums
    near, far = depth / split, 2 * split * depth
    whole = Atoms(numbers=atoms.numbers, positions=p, cell=cell, pbc=True)
    i, j, d = neighbor_list("ijd", whole, near)
    energy = 0.5 * np.sum(q[i] * q[j] * erfc(split * d) / d)
    back = 2 * np.pi * np.linalg.inv(cell).T
    steps = np.floor(far * np.linalg.norm(cell, axis=1) / (2 * np.pi)).astype(int)
    k = np.stack(np.meshgrid(*(np.arange(-n, n + 1) for n in steps), indexing="ij"), -1).reshape(-1, 3)
    k = k[len(k) // 2 + 1:] @ back  # one of k and -k
    k2 = np.einsum("ij,ij->i", k, k)
    k, k2 = k[k2 <= far ** 2], k2[k2 <= far ** 2]
    for low in range(0, len(k), 4096):
        part = slice(low, low + 4096)
        phase = p @ k[part].T
        wave = (q @ np.cos(phase)) ** 2 + (q @ np.sin(phase)) ** 2
        energy += 4 * np.pi / volume * np.sum(np.exp(-k2[part] / (4 * split ** 2)) / k2[part] * wave)
    energy -= split / np.sqrt(np.pi) * np.sum(q ** 2)
    if not atoms.pbc[2]:
        normal = np.cross(cell[0], cell[1])
        energy += 2 * np.pi / volume * (q @ p @ (normal / np.linalg.norm(normal))) ** 2
    return float(COULOMB * energy)


def electrostatic_energy(config, oxidation_states: dict[str, int] | None = None) -> float:
    """Energy in eV of the formal charges of one structure. Adsorbates count as neutral."""
    atoms = config.atoms()
    added = atoms.arrays.get("adsorbate", np.zeros(len(atoms), int))
    q = [0 if a else oxidation_state(s, oxidation_states or {}) for s, a in zip(atoms.get_chemical_symbols(), added)]
    return ewald_energy(atoms, q)
