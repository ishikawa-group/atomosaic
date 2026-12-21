# Choose the cell from the rules

Normally a supercell is chosen first, and only then does it turn out that 20 % of its Zr sites is not a whole number, or
that the vacancies and protons do not come out whole. `cell_options` turns this around: give the rules first, as
**fractions**, and it lists the cells in which they work.

```python
from atomosaic import Builder

bulk = Builder.from_file("BaZrO3.cif")
bulk.substitute("Zr", "Y", fraction=0.2).compensate(hydration=0.5)
options = bulk.cell_options(max_atoms=320)
print(options)
```

```text
  100 atoms  oblique  images 12.60 A  whole numbers  H 2, V_O 1, Y 4 (best so far)
  200 atoms  oblique  images 15.71 A  whole numbers  H 4, V_O 2, Y 8 (best so far)
  300 atoms  oblique  images 18.31 A  whole numbers  H 6, V_O 3, Y 12 (best so far)
61 other cells do not give whole numbers or do not fit; see the full list
```

For every size up to `max_atoms`, the cell with the farthest periodic images is tried, as in
[supercells()](structures.md). Printing shows only the cells that work; `list(options)` has all of them, each with the
reason why it fails. An option marked *best so far* has farther images than every smaller workable one, so these are the
cells worth comparing: more atoms buy more distance between a defect and its images.

Then make the cell and give the same rules again:

```python
best = options.best()[0]
cell = Builder.from_file("BaZrO3.cif").repeat(best.matrix)
cell.substitute("Zr", "Y", fraction=0.2).compensate(hydration=0.5)
print(cell.validate().status, best.counts)
```

```text
feasible {'H': 2, 'V_O': 1, 'Y': 4}
```

## Options

- `min_image_A=12` drops cells whose images are closer than 12 A.
- `diagonal=True` tries only plain repeats such as 2 x 2 x 5, which are easier to read and to compare.
- `check=True` also asks the solver whether all rules, such as distances between dopants, can hold in each cell. This takes longer.

```python
plain = bulk.cell_options(max_atoms=320, diagonal=True, check=True)
print(plain.best()[0])
```

```text
  100 atoms  5x2x2    images  8.40 A  feasible       H 2, V_O 1, Y 4 (best so far)
```

Use fractions, not counts: a count stays the same in every cell, so the concentration would change. Regions work as long as
they do not use a Python function of their own. For a slab only the surface cell is repeated.
