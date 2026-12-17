# A complete example

**Question:** does yttrium prefer the outermost layer of a hydrated BaZrO₃(001) surface, or a deeper one?

To answer it you need structures that differ only in the position of one Y. This page makes them, from the crystal to the input
files of an MD program, and reads the results back.

## 1. Choose the slab

```python
from atomosaic import Builder, Region, read_run, view

crystal = Builder.from_file("BaZrO3.cif")
for s in crystal.flat_slabs(max_index=1, min_thickness_A=12):
    if not s.charged:
        print(s)
```

```text
(0 0 1) BaO on top, termination 1, 7 planes, 12.6 A: equal faces
(0 0 1) BaO on top, termination 1, 8 planes, 14.7 A: bulk composition
(0 0 1) ZrO2 on top, termination 2, 7 planes, 12.6 A: equal faces
(0 0 1) ZrO2 on top, termination 2, 8 planes, 14.7 A: bulk composition
```

The (001) surface has uncharged slabs, (110) and (111) do not. Take BaO on top and equal faces:

```python
slab = crystal.surface((0, 0, 1), top="BaO", planes=13, repeat_xy=(4, 4))
print(slab.parent.atoms.get_chemical_formula(), [len(x) for x in slab.parent.layers("Zr")])
```

```text
Ba112O304Zr96 [16, 16, 16, 16, 16, 16]
```

## 2. Set the rules

Yttrium may enter the three outer layers. Half of the missing charge is filled with protons and half with oxygen vacancies.

```python
L = Region.layers
slab.substitute("Zr", "Y", count=8, region=L("Zr", [1, 2, 3])).compensate(hydration=0.5)
slab.exclude_neighbors("V_O", "V_O")
print(slab.validate())
```

```text
status: feasible
selectable sites: {'Y': 48, 'V_O': 304, 'H': 304}
defects: {'Y': 8, 'V_O': 2, 'H': 4}, formal charge: 0
- the undoped slab is Ba7Zr6O19, not the bulk composition BaZrO3
```

The slab itself has one BaO plane more than the bulk composition. The report says so, and this is intended.

## 3. Make matched pairs

```python
pairs = slab.pairs(4, "Y", start=L("Zr", [3]), end=L("Zr", [1]), seed=1)
for p in pairs:
    print(p.difference(), p.start_neighbors, p.end_neighbors)
```

```text
{177: ('Y', 'Zr'), 507: ('Zr', 'Y')} {'H': 0, 'V_O': 0, 'Y': 1} {'H': 0, 'V_O': 0, 'Y': 1}
{123: ('Zr', 'Y'), 497: ('Y', 'Zr')} {'H': 0, 'V_O': 0, 'Y': 1} {'H': 0, 'V_O': 0, 'Y': 1}
{187: ('Zr', 'Y'), 209: ('Y', 'Zr')} {'H': 0, 'V_O': 0, 'Y': 0} {'H': 0, 'V_O': 0, 'Y': 0}
{241: ('Y', 'Zr'), 475: ('Zr', 'Y')} {'H': 0, 'V_O': 0, 'Y': 1} {'H': 0, 'V_O': 0, 'Y': 1}
```

In each pair one Y moves from layer 3 to layer 1. Everything else stays in place, and the Y has the same number of neighbouring
defects before and after. The energy difference is therefore not mixed up with clustering.

## 4. Look at one pair

```python
page = view(pairs[0], path="pair.html", open_browser=False, history=True)
```

```{structure} steps
A smaller slab of the same kind. Use **Next** to go from the crystal to the pair.
```

## 5. Write the files

```python
bottom = Region.depth(0, 4, side="bottom")
folder = pairs.export("pairs_gpumd", format="gpumd", fixed=bottom)
print(*sorted(p.name for p in (folder / "structures").iterdir()))
```

```text
pair_0001_end pair_0001_start pair_0002_end pair_0002_start pair_0003_end pair_0003_start pair_0004_end pair_0004_start
```

For DFT use `format="vasp"`, for LAMMPS `format="lammps"`. See [Export](guide/export.md).

## 6. Read the results

After the run, `read_run` gives the site IDs back. Here the starting structure stands in for the trajectory:

```python
name = sorted(p.name for p in (folder / "structures").iterdir())[0]
run = read_run(folder / "structures" / name / "model.xyz", folder, name)
print(len(run), "frame; oxygen sites of the protons:", run.proton_hosts()[0])
```

```text
1 frame; oxygen sites of the protons: [157 284 343 451]
```

## What the result can tell you

The energy difference of a relaxed pair belongs to **one** background of defects. Compare several pairs, and check that no proton has moved to
another oxygen during the relaxation. See [Relaxation](guide/relaxation.md). It is not a segregation free energy.
