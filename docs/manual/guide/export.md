# Export

```python
from pathlib import Path
from atomosaic import Builder

model = Builder.from_file("BaZrO3.cif").repeat(3).substitute("Zr", "Y", count=4).compensate(hydration=0.5)
folder = model.generate(3, seed=1).export("out", format="vasp")
print(*sorted(str(p.relative_to(folder)) for p in Path(folder).rglob("*") if p.is_file()), sep="\n")
```

```text
manifest.jsonl
parent.extxyz
recipe.json
report.md
sites.csv
structures/config_0001.vasp
structures/config_0002.vasp
structures/config_0003.vasp
```

| File | Content |
|---|---|
| `structures/` | one file per structure, `extxyz` (default), `vasp`, `gpumd` or `lammps` |
| `manifest.jsonl` | one line per structure: counts, charge, occupied sites, and the site ID of every atom in file order |
| `sites.csv` | all parent sites with coordinates, and which species may go there |
| `recipe.json` | everything needed to [run it again](rerun.md) |
| `report.md` | numbers requested and found, duplicates, and the plan |
| `parent.extxyz` | the perfect structure |

Every file is read back and compared before the export ends. A folder that is not empty is refused, so old results are
never overwritten.

## Trace an atom

```python
import json

row = json.loads((folder / "manifest.jsonl").read_text().splitlines()[0])
print(row["occupancy"])
print(row["site_ids"][:3], [(row["site_ids"][k], row["host_ids"][k]) for k, s in enumerate(row["symbols"]) if s == "H"])
```

```text
{'H': [3, 113], 'V_O': [134], 'Y': [6, 36, 81, 106]}
[0, 5, 10] [(-1, 3), (-1, 113)]
```

Protons and adsorbates have the site ID -1. `host_ids` then gives the site they sit on. POSCAR files group atoms by element, so
always use this list, not the order of the parent.

## Order of elements

POSCAR files list the elements in alphabetical order, the same in all files of an export, so one POTCAR order fits all files that
contain the same elements. Choose another order with `type_order=["Ba", "Zr", "Y", "O", "H"]`.

## Small random displacements

`rattle_A=0.05` moves the atoms by a random amount of about 0.05 Å in each direction. This breaks the symmetry, so that a
relaxation does not stop at a symmetric point that is not a minimum. Both members of a pair get the same displacements, protons
move with their oxygen, and fixed atoms stay in place.

## Fixed atoms

`fixed=Region...` marks atoms as fixed: selective dynamics in POSCAR, `move_mask` in extended XYZ, and groups
for [GPUMD and LAMMPS](md.md).
