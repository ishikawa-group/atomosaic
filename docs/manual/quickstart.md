# Quick start

This page dopes a BaZrO₃(001) surface with yttrium, balances the charge, and writes the structures. The
input files are in `examples/structures`. Run the commands in that folder.

## 1. Cut the surface

```python
from atomosaic import Builder, Region, view

slab = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="BaO", planes=12, repeat_xy=(5, 4))
print(len(slab.parent), "atoms;", [len(layer) for layer in slab.parent.layers("Zr")], "Zr per layer")
```

```text
600 atoms; [20, 20, 20, 20, 20, 20] Zr per layer
```

`planes` counts all atomic planes, so 12 planes are six BaO and six ZrO₂ planes.

## 2. Say what may change

```python
slab.substitute("Zr", "Y", fraction=0.20, region=Region.layers("Zr", [1, 2, 3]))
slab.compensate(hydration=0.5)
slab.exclude_neighbors("V_O", "V_O")
```

One fifth of the Zr in the three outer layers becomes Y. Oxygen vacancies and protons balance the charge,
and no two vacancies are neighbours. Layer 1 is the outermost one.

## 3. Check the recipe

```python
print(slab.validate())
```

```text
status: feasible
selectable sites: {'Y': 60, 'V_O': 360, 'H': 360}
defects: {'Y': 12, 'V_O': 3, 'H': 6}, formal charge: 0
```

The same recipe on a smaller slab cannot work, and the report says why:

```python
small = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="BaO", planes=12, repeat_xy=(3, 3))
small.substitute("Zr", "Y", fraction=0.20, region=Region.layers("Zr", [1, 2, 3])).compensate(hydration=0.5)
print(small.validate())
```

```text
status: infeasible
selectable sites: {'Y': 27}
- 1/5 of 27 Zr sites is 5.4 Y, not a whole number
nearest dopant counts that give whole numbers: [4, 8]
```

## 4. Generate and export

```python
pool = slab.generate(20, seed=42)
pool.export("pool", format="vasp")
print(len(pool), "structures;", pool[0].counts, "in", len(pool[0].atoms()), "atoms")
```

```text
20 structures; {'H': 6, 'V_O': 3, 'Y': 12} in 603 atoms
```

The folder `pool` now holds the structures and a record of every atom. See [Export](guide/export.md).

## 5. Look at one

```python
page = view(pool[0], path="first.html", open_browser=False)
```

Open `first.html` in a browser. Leave out both options to open it at once. Add `history=True` to
step from the bulk crystal to this structure. See [Viewer](guide/viewer.md).

## 6. Compare one dopant in two layers

```python
pairs = slab.pairs(5, "Y", start=Region.layers("Zr", [3]), end=Region.layers("Zr", [1]), seed=42)
first = pairs[0]
print(first.difference())
print("neighbours before:", first.start_neighbors)
print("neighbours after: ", first.end_neighbors)
```

```text
{165: ('Y', 'Zr'), 415: ('Zr', 'Y')}
neighbours before: {'H': 0, 'V_O': 0, 'Y': 1}
neighbours after:  {'H': 0, 'V_O': 0, 'Y': 1}
```

The two structures differ at two sites only, and the moved Y has the same number of neighbouring defects at
both places. See [Matched pairs](guide/pairs.md).
