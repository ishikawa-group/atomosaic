# Check a structure

`inspect_structure` looks for common mistakes in any structure, made here or elsewhere: atoms that overlap, atoms without
a neighbour, a formal charge, unusual coordination, thin vacuum, a polar slab, protons without an oxygen and more.
Nothing is changed and no energy is calculated.

```python
from atomosaic import Builder, inspect_structure

slab = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="BaO", planes=7, repeat_xy=(2, 2))
print(inspect_structure(slab.parent.atoms))
```

```text
Ba16O40Zr12, 68 atoms: 4 info
[INFO ] periodicity: periodic images are 8.40 A apart
[INFO ] surface: vacuum of 20.0 A
[INFO ] coordination: Ba: 8 neighbours x8, 12 neighbours x8; O: 5 neighbours x8, 6 neighbours x32; Zr: 6 neighbours x12
[INFO ] export: atoms of one element are not listed together; VASP files group them when written
[OK   ] geometry: no atoms overlap
[OK   ] geometry: every atom has a bonded neighbour
[OK   ] chemistry: the formal charge is zero
[OK   ] surface: both faces have the same composition
```

Every finding has a level: **error** (almost surely wrong), **warning** (look at it), **info** and **passed**. A structure
is `ok` when it has no error.

```python
atoms = slab.parent.atoms.copy()
atoms.positions[0] += [0.0, 0.0, 1.8]
report = inspect_structure(atoms)
print(report.ok)
print(report.errors[0])
```

```text
False
[ERROR] geometry: 1 atom pairs are too close; the closest is Ba-Ba at 2.40 A (atoms 0, 5)
```

## What is checked

| Topic | Checks |
|---|---|
| geometry | pairs closer than `overlap` (0.6) times the sum of covalent radii; atoms with no neighbour within `bond` (1.25) times that sum |
| periodicity | distance to the nearest periodic image (warning below `min_image_A`, 8 A); a gap in a cell that is not called a slab |
| surface | vacuum (warning below `min_vacuum_A`, 10 A); the composition of both faces; the formal dipole across the slab |
| chemistry | formal charge, from the oxidation states of the [table](charge.md) or `oxidation_states` |
| coordination | neighbours of the opposite charge for every element; atoms inside the structure that differ by two or more from the usual number |
| protons | H without an oxygen within 1.25 A; H-H pairs closer than 1.5 A |
| export | elements not listed together, fixed atoms, per-atom arrays |
| NEB | with `end=`, whether both ends have the same atoms in the same order, and how far atoms move |

A slab is recognised by a gap of more than 5 A; pass `surface=True` or `False` to say so. Surface atoms are left out of the
coordination test, because fewer neighbours are normal there. Give your own limits, such as `coordination={"Zr": (6, 8)}`,
for grain boundaries or amorphous parts, where other numbers are normal.

## Save or use the report

```python
report.export("check.html")  # also .json and .md
print([c.topic for c in report.warnings])
```

```text
['surface']
```

From the command line, `atomosaic inspect POSCAR` prints the same report; see [command line](../cli.md).
