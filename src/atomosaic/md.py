"""Files for GPUMD and LAMMPS, and reading their trajectories back with the parent site IDs."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import atomic_masses, atomic_numbers
from ase.geometry import get_distances
from ase.io import read


def write_gpumd(path: Path, atoms: Atoms, held: np.ndarray | None) -> None:
    """``model.xyz`` with only the columns GPUMD knows. With fixed atoms, group 0 is fixed and group 1 is free."""
    cell = " ".join(f"{v:.10f}" for v in atoms.cell.array.ravel())
    pbc = " ".join("T" if p else "F" for p in atoms.pbc)
    lines = [str(len(atoms)), f'pbc="{pbc}" Lattice="{cell}" Properties=species:S:1:pos:R:3' + ("" if held is None else ":group:I:1")]
    for k, (symbol, p) in enumerate(zip(atoms.get_chemical_symbols(), atoms.positions)):
        lines.append(f"{symbol} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" + ("" if held is None else f" {0 if held[k] else 1}"))
    path.write_text("\n".join(lines) + "\n")


def write_lammps(path: Path, atoms: Atoms, elements: list[str], held: np.ndarray | None) -> None:
    """A data file (``atom_style atomic``, metal units) and a short input file that reads it."""
    missing = sorted(set(atoms.get_chemical_symbols()) - set(elements))
    if missing:
        raise ValueError(f"type_order does not contain {missing}.")
    cell = atoms.cell.array
    if np.linalg.det(cell) <= 0:
        raise ValueError("LAMMPS needs a right-handed cell.")
    # LAMMPS wants a along x and b in the x-y plane. Turn the cell and the atoms together.
    r = np.linalg.qr(cell.T)[1]
    sign = np.sign(np.diag(r))
    low = (r * sign[:, None]).T
    f = atoms.get_scaled_positions(wrap=False)
    f[:, atoms.pbc] %= 1.0
    f[f > 1 - 1e-12] = 0.0
    if not atoms.pbc[2]:  # keep a slab inside the box
        f[:, 2] -= np.floor(f[:, 2].min())
    # A strongly tilted cell is described by an equivalent one with smaller tilts.
    box = low.copy()
    box[2] -= np.round(box[2, 1] / box[1, 1]) * box[1]
    box[2] -= np.round(box[2, 0] / box[0, 0]) * box[0]
    box[1] -= np.round(box[1, 0] / box[0, 0]) * box[0]
    p = f @ low
    g = p @ np.linalg.inv(box)
    g[:, atoms.pbc] %= 1.0
    p = g @ box
    lines = [f"AtoMosaic; types: {' '.join(elements)}", "", f"{len(atoms)} atoms", f"{len(elements)} atom types", "",
             *(f"0.0 {box[k, k]:.10f} {a}lo {a}hi" for k, a in enumerate("xyz"))]
    if np.abs([box[1, 0], box[2, 0], box[2, 1]]).max() > 1e-8:
        lines.append(f"{box[1, 0]:.10f} {box[2, 0]:.10f} {box[2, 1]:.10f} xy xz yz")
    lines += ["", "Masses", "", *(f"{k} {atomic_masses[atomic_numbers[e]]:.6f}  # {e}" for k, e in enumerate(elements, 1)), "", "Atoms  # atomic", ""]
    lines += [f"{k} {elements.index(s) + 1} {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for k, (s, v) in enumerate(zip(atoms.get_chemical_symbols(), p), 1)]
    path.write_text("\n".join(lines) + "\n")
    text = [f"# Types: {', '.join(f'{k} = {e}' for k, e in enumerate(elements, 1))}. Your potential must use the same order.",
            "units metal", "atom_style atomic", "boundary p p p" + ("  # the slab has vacuum along z" if not atoms.pbc[2] else ""), f"read_data {path.name}"]
    if held is not None:
        ids = [str(k + 1) for k in np.flatnonzero(held)]
        text += [f"group fixed id {' '.join(ids[k:k + 20])}" for k in range(0, len(ids), 20)]
        text += ["group free subtract all fixed", "# Use your integrator on the group free only; the group fixed then stays in place."]
    path.with_suffix(".in").write_text("\n".join(text) + "\n")


@dataclass
class Run:
    """A trajectory whose atoms carry their parent site IDs again."""
    name: str
    frames: list[Atoms] = field(repr=False)
    record: dict = field(repr=False)

    def __len__(self) -> int:
        return len(self.frames)

    def __iter__(self):
        return iter(self.frames)

    def __getitem__(self, k) -> Atoms:
        return self.frames[k]

    def proton_hosts(self) -> np.ndarray:
        """Site ID of the oxygen nearest to each lattice proton: one row per frame, one column per proton."""
        first = self.frames[0]
        h = np.flatnonzero((first.arrays["site_id"] < 0) & (first.arrays["adsorbate"] == 0) & (first.numbers == 1))
        oxygen = np.flatnonzero((first.numbers == 8) & (first.arrays["site_id"] >= 0))
        if len(h) == 0:
            return np.empty((len(self), 0), int)
        return np.array([first.arrays["site_id"][oxygen[get_distances(a.positions[h], a.positions[oxygen], cell=a.cell, pbc=a.pbc)[1].argmin(axis=1)]]
                         for a in self.frames])


def read_run(trajectory, folder, name: str) -> Run:
    """Read a GPUMD or LAMMPS trajectory of one exported structure.

    ``trajectory`` is an extended XYZ file, such as the output of GPUMD's ``dump_xyz``, or a LAMMPS text dump
    with atom IDs. ``folder`` is the export folder and ``name`` the structure, such as ``config_0001``.
    The trajectory must contain all atoms. Every frame gets ``site_id``, ``host_id`` and ``adsorbate``.
    """
    folder = Path(folder)
    rows = [json.loads(line) for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    row = next((r for r in rows if r["name"] == name), None)
    if row is None:
        raise ValueError(f"{folder} has no structure called {name!r}.")
    with open(trajectory) as text:
        dump = text.readline().startswith("ITEM:")
    frames = _read_dump(Path(trajectory)) if dump else read(trajectory, index=":")
    if not frames:
        raise ValueError(f"{trajectory} has no complete frame.")
    symbols = row["symbols"]
    for k, a in enumerate(frames):
        if len(a) != len(symbols):
            raise ValueError(f"Frame {k + 1} has {len(a)} atoms, but {name} has {len(symbols)}. Write all atoms to the trajectory.")
        if dump:
            a.symbols = symbols
        elif a.get_chemical_symbols() != symbols:
            raise ValueError(f"The elements in frame {k + 1} are not in the order of {name}. Was another structure used?")
        for key, values in (("site_id", row["site_ids"]), ("host_id", row["host_ids"]), ("adsorbate", row["adsorbate"])):
            a.set_array(key, np.array(values))
        if row["atom_parts"]:
            a.set_array("part", np.array(row["atom_parts"]))
    return Run(name, frames, row)


def _read_dump(path: Path) -> list[Atoms]:
    """LAMMPS text dump, with the atoms sorted by ID."""
    lines, frames, at = path.read_text().splitlines(), [], 0
    while at < len(lines):
        box = columns = None
        while at < len(lines):
            head = lines[at]
            if head.startswith("ITEM: NUMBER OF ATOMS"):
                number = int(lines[at + 1])
                at += 2
            elif head.startswith("ITEM: BOX BOUNDS"):
                box, flags = np.array([[float(v) for v in lines[at + k].split()] for k in (1, 2, 3)]), head.split()[3:]
                at += 4
            elif head.startswith("ITEM: ATOMS"):
                columns = head.split()[2:]
                at += 1
                break
            else:
                at += 1
        if columns is None or at + number > len(lines):
            break  # the last frame was not finished
        if "id" not in columns:
            raise ValueError("The LAMMPS dump needs the column id.")
        table = [line.split() for line in lines[at:at + number]]
        at += number
        table.sort(key=lambda w: int(w[columns.index("id")]))
        xy, xz, yz = box[:, 2] if box.shape[1] == 3 else (0.0, 0.0, 0.0)
        low = box[:, 0] - [min(0, xy, xz, xy + xz), min(0, yz), 0]
        high = box[:, 1] - [max(0, xy, xz, xy + xz), max(0, yz), 0]
        cell = np.diag(high - low)
        cell[1, 0], cell[2, 0], cell[2, 1] = xy, xz, yz
        for names, scaled in ((("x", "y", "z"), False), (("xu", "yu", "zu"), False), (("xs", "ys", "zs"), True), (("xsu", "ysu", "zsu"), True)):
            if set(names) <= set(columns):
                p = np.array([[float(w[columns.index(c)]) for c in names] for w in table])
                break
        else:
            raise ValueError("The LAMMPS dump needs positions: x y z, xu yu zu, xs ys zs or xsu ysu zsu.")
        frames.append(Atoms(["X"] * number, positions=p @ cell if scaled else p - low, cell=cell, pbc=[f[0] == "p" for f in flags[-3:]]))
    return frames
