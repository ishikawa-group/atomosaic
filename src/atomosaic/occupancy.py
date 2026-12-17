"""Partly occupied sites of a CIF file."""
from __future__ import annotations

import numpy as np
from ase import Atoms


def read_occupancies(atoms: Atoms) -> dict[int, dict[str, float]]:
    """Number the partly occupied kinds of sites from 1, in the array ``mixed`` (0 for full sites)."""
    table, kinds = atoms.info.get("occupancy"), atoms.arrays.get("spacegroup_kinds")
    if not isinstance(table, dict) or kinds is None:
        return {}
    found, labels = {}, np.zeros(len(atoms), int)
    for kind in sorted(set(kinds.tolist())):
        shares = table.get(str(kind), table.get(kind)) or {}
        if len(shares) > 1 or (shares and min(shares.values()) < 1):
            if sum(shares.values()) > 1.001:
                raise ValueError(f"The occupancies {mixture(shares)} add up to more than 1.")
            found[len(found) + 1] = dict(shares)
            labels[kinds == kind] = len(found)
    if found:
        atoms.set_array("mixed", labels)
    return found


def mixture(shares: dict[str, float]) -> str:
    return " + ".join(f"{share:.3g} {element}" for element, share in shares.items())
