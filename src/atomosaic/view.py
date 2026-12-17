"""Write a stand-alone web page that shows structures. It needs no server or internet."""
from __future__ import annotations

import json
import tempfile
import webbrowser
from importlib.resources import files
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read

from .amorphous import Filling
from .builder import Builder
from .configuration import Configuration, is_vacancy
from .md import Run
from .pairs import Pair
from .relax import Relaxed, RelaxedPair, RelaxedSet

MAX_FRAMES = 100  # of one trajectory file


def view(*items, path=None, open_browser: bool = True, history: bool = False) -> Path:
    """Show any stage of the work in the browser, from the bulk crystal to the relaxed structure.

    ``items`` can be files (also trajectories), ASE atoms, builders, configurations, pools, pairs,
    amorphous boxes, relaxed results and MD runs. A builder shows every structure step so far, such as bulk, supercell and surface.
    With ``history=True`` these steps are also put in front of configurations, pairs and relaxed results.

    Returns the path of the HTML page. With no ``path`` it goes to a temporary folder.
    """
    pages = _Pages(history)
    for item in items:
        pages.add(item)
    data = json.dumps(pages.frames).replace("<", "\\u003c")
    page = files("atomosaic").joinpath("viewer.html").read_text(encoding="utf-8").replace("/*DATA*/[]", data)
    path = Path(path) if path else Path(tempfile.mkdtemp(prefix="atomosaic-")) / "viewer.html"
    path.write_text(page, encoding="utf-8")
    if open_browser:
        webbrowser.open(path.resolve().as_uri())
    return path


class _Pages:
    """The structures of one page. ``compare`` is the number of the structure that a frame is compared with."""

    def __init__(self, history: bool):
        self.history, self.frames, self.parents = history, [], {}

    def add(self, item, name: str | None = None) -> None:
        if isinstance(item, Builder):
            self._stages(item.parent)
        elif isinstance(item, Configuration):
            self._configuration(item, name)
        elif isinstance(item, Pair):
            first = self._configuration(item.start, "start")
            self._configuration(item.end, "end", compare=first)
        elif isinstance(item, Relaxed):
            self._relaxed(item, name)
        elif isinstance(item, RelaxedPair):
            self._relaxed(item.start, "start")
            self._relaxed(item.end, "end")
        elif isinstance(item, RelaxedSet):
            for key, result in item.results.items():
                self._relaxed(result, key)
        elif isinstance(item, Filling):
            self._frame(name or "Amorphous", item.atoms, note=f"{item.placed} atoms were filled in at {item.density_g_cm3:.3f} g/cm3.")
        elif isinstance(item, Atoms):
            self._frame(name or f"structure {len(self.frames) + 1}", item)
        elif isinstance(item, (str, Path)):
            self._steps(Path(item).name, read(item, index=":"))
        elif isinstance(item, Run):
            self._steps(item.name, item.frames)
        else:
            for x in item:
                self.add(x)

    def _stages(self, parent) -> int:
        """Show the steps that led to a parent, once. Returns the number of the parent's own frame."""
        if id(parent) not in self.parents:
            for label, atoms in parent.history:
                atoms = atoms.copy()
                atoms.set_array("site_id", np.arange(len(atoms)))
                self.parents[id(parent)] = self._frame(label, atoms)
        return self.parents[id(parent)]

    def _configuration(self, c: Configuration, name: str | None, compare: int | None = None, atoms=None, note: str = "") -> int:
        if self.history:
            before = self._stages(c.parent)
            compare = before if compare is None else compare
        parts = c.parent.atoms.arrays.get("part")
        markers = [{"label": s, "position": c.parent.atoms.positions[i].tolist(), "part": None if parts is None else str(parts[i])}
                   for s, i in sorted(c.occupancy) if is_vacancy(s)]
        return self._frame(name or f"structure {len(self.frames) + 1}", c.atoms() if atoms is None else atoms, markers, compare, note)

    def _relaxed(self, r: Relaxed, name: str | None) -> None:
        name = name or "structure"
        before = self._configuration(r.configuration, f"{name}, before relaxation")
        note = f"Energy {r.energy:.3f} eV, {'converged' if r.converged else 'not converged'}. Largest shift {r.max_shift:.2f} A."
        if not r.intact:
            note += " Some defects or adsorbates moved away from their places."
        self._configuration(r.configuration, f"{name}, relaxed", before, r.atoms, note)

    def _steps(self, name: str, steps: list[Atoms]) -> None:
        shown = np.unique(np.linspace(0, len(steps) - 1, min(len(steps), MAX_FRAMES)).round().astype(int))
        for k in shown:
            note = f"Frame {k + 1} of {len(steps)}." if len(steps) > 1 else ""
            self._frame(name if len(steps) == 1 else f"{name} frame {k + 1}", steps[k], note=note)

    def _frame(self, name: str, atoms: Atoms, markers=(), compare: int | None = None, note: str = "") -> int:
        ids = {key: atoms.arrays[key].tolist() if key in atoms.arrays else None for key in ("site_id", "host_id", "part")}
        has_cell = abs(atoms.cell.volume) > 1e-6
        self.frames.append({"name": name, "symbols": atoms.get_chemical_symbols(), "positions": atoms.positions.tolist(), **ids,
                            "cell": atoms.cell.array.tolist() if has_cell else None, "pbc": atoms.pbc.tolist(),
                            "markers": list(markers), "compare": compare, "note": note})
        return len(self.frames) - 1
