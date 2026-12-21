"""Run a saved ``recipe.json`` again."""
from __future__ import annotations

import json
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from ase import Atoms

from .builder import Builder
from .regions import Region

CALLS = ("generate", "generate_sqs", "pairs", "series", "most_random", "lowest_electrostatic", "orientations")  # all that a recipe may ask for
PACKAGES = ("atomosaic", "ase", "numpy", "scipy", "spglib", "ortools")


def versions() -> dict[str, str | None]:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def to_json(atoms: Atoms, surface: bool) -> dict:
    """The starting structure with full precision, so that the recipe needs no other file."""
    data = {"symbols": atoms.get_chemical_symbols(), "positions": atoms.positions.tolist(), "cell": atoms.cell.array.tolist(), "surface": surface}
    if "part" in atoms.arrays:
        data["part"] = atoms.arrays["part"].tolist()
    return data


def load(path) -> dict:
    path = Path(path)
    data = json.loads((path / "recipe.json" if path.is_dir() else path).read_text(encoding="utf-8"))
    if "start" not in data:
        raise ValueError("This recipe was saved by an older version and does not contain the starting structure.")
    return data


def _plain(value):
    """Turn saved regions and molecules back into objects."""
    if isinstance(value, dict) and "region" in value:
        return Region.from_spec(value["region"], value["text"])
    if isinstance(value, dict) and "positions" in value:
        return Atoms(value["symbols"], positions=value["positions"])
    return value


def rebuild(path) -> Builder:
    """The builder of a saved recipe, ready for ``generate()`` or further rules. ``path`` is the file or its folder."""
    data = load(path)
    start = data["start"]
    atoms = Atoms(start["symbols"], positions=start["positions"], cell=start["cell"], pbc=True)
    if "part" in start:
        atoms.set_array("part", np.array(start["part"]))
    b = Builder(atoms, surface=start["surface"], oxidation_states=data["oxidation_states"])
    for step in data["steps"]:
        options = {k: _plain(v) for k, v in step.items() if k != "step"}
        if step["step"] == "from_file":
            b.recipe.append(dict(step))
            continue
        if options.get("shell", 1) is None:
            del options["shell"]
        b = getattr(b, step["step"])(**options)
    return b


def rerun(path):
    """Generate the structures or pairs of a saved recipe again.

    The result is identical when the package versions are the same; a warning names those that differ.
    """
    data = load(path)
    now = versions()
    changed = [f"{k} {v} -> {now.get(k)}" for k, v in data["versions"].items() if now.get(k) != v]
    if changed:
        warnings.warn(f"Other package versions than in the recipe: {', '.join(changed)}. The structures may differ.", stacklevel=2)
    result = rebuild(path)
    unknown = [call["call"] for call in data["calls"] if call["call"] not in CALLS]
    if unknown:
        raise ValueError(f"The recipe asks for {unknown[0]!r}, which is not a way to make structures.")
    for call in data["calls"]:
        result = getattr(result, call["call"])(**{k: _plain(v) for k, v in call.items() if k != "call"})
    return result
