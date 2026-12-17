# Surfaces

## See which surfaces exist

A Miller plane can often be cut in several ways. List them first:

```python
from atomosaic import Builder, Region

ceria = Builder.from_file("CeO2.cif", oxidation_states={"Ce": 4})
for t in ceria.terminations((1, 1, 1)):
    print(t)
```

```text
1: Ce on top, 0.78 A above O / O / Ce / O; bulk composition with 3, 6, 9, 12 planes; equal faces with 4, 7, 10, 13 planes; polar
2: O on top, 0.78 A above Ce / O / O / Ce; bulk composition with 3, 6, 9, 12 planes; equal faces with 3, 6, 9, 12 planes; not polar
3: O on top, 1.56 A above O / Ce / O / O; bulk composition with 3, 6, 9, 12 planes; equal faces with 2, 5, 8, 11 planes; polar
```

Each line gives the termination number, the top plane, the planes below it, the numbers of planes that keep the bulk
composition, the numbers of planes that give two equal faces, and whether the cut is polar. Here number 2 is the usual
O–Ce–O surface: it keeps the composition, has equal faces and is not polar.

## Let AtoMosaic find slabs without a dipole

`flat_slabs` checks all different surfaces up to a Miller index and gives the thinnest suitable slabs:

```python
for s in ceria.flat_slabs(max_index=1, min_thickness_A=10):
    print(s)
```

```text
(1 1 0) CeO2 on top, termination 1, 7 planes, 11.5 A: equal faces and bulk composition
(1 1 1) O on top, termination 2, 12 planes, 10.9 A: equal faces and bulk composition
(0 0 1) Ce on top, termination 1, 9 planes, 10.8 A: equal faces, but formally charged
(0 0 1) O on top, termination 2, 9 planes, 10.8 A: equal faces, but formally charged
(1 1 1) Ce on top, termination 1, 13 planes, 12.5 A: equal faces, but formally charged
(1 1 1) O on top, termination 3, 11 planes, 10.9 A: equal faces, but formally charged
```

The best slabs have equal faces and the bulk composition. Slabs with a formal charge come last. They belong to polar surfaces, which
need vacancies or a reconstruction to be stable. Cut one with `ceria.surface(**s.options, repeat_xy=(2, 2))`.

The list says nothing about the surface energy. Planes of equal composition and spacing are taken as equal faces.

## Cut the slab

```python
slab = ceria.surface((1, 1, 1), top="O", termination=2, planes=9, repeat_xy=(2, 2), vacuum_total_A=20)
print(slab.parent.atoms.get_chemical_formula())
```

```text
Ce48O96
```

```{structure} surface
CeO₂(111), from the bulk to the slab.
```

- `termination` is needed only when several different planes have the composition `top`.
- `repeat_xy` can be a matrix. `((1, 1), (-1, 1))` turns a square cell by 45° (√2 × √2).
- `vacuum_total_A` is the whole empty space, half of it on each side.

Miller indices refer to the conventional cell. A primitive cell is refused. Call `conventional()` first.

`validate()` reports a slab that is polar, charged, or without the bulk composition:

```python
rock = Builder.from_file("MgO.cif").surface((1, 1, 1), top="O", planes=6, repeat_xy=(2, 2))
print(rock.substitute("Mg", "Zn", count=1).validate())
```

```text
status: feasible
selectable sites: {'Zn': 48}
defects: {'Zn': 1}, formal charge: 0
- the undoped slab is polar: formal dipole -0.95 e/A along the normal; consider a slab with equal faces or a dipole correction
```

The polarity check uses formal charges in the ideal, undoped slab.

## Equal faces

Defects on one face only add a dipole. With `equal_faces()` every defect is placed twice, related by an operation that
exchanges the faces. Counts are totals, and regions must include both sides.

```python
outer = Region.layers("Zr", [1]) | Region.layers("Zr", [1], side="bottom")
slab = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="ZrO2", planes=9, repeat_xy=(3, 3))
slab.substitute("Zr", "Y", count=4, region=outer).compensate().equal_faces()
print(slab.generate(3)[0].counts)
```

```text
{'V_O': 2, 'Y': 4}
```

This needs a slab with two equal faces, so choose `planes` from the list above.

## Convergence tests

`surface_series` makes slabs of several thicknesses and vacuums:

```python
series = Builder.from_file("BaZrO3.cif").surface_series((0, 0, 1), "BaO", planes=(6, 8, 10), vacuum_total_A=(15, 25))
for name, b in series.items():
    b.parent.atoms.write(f"{name}.vasp", direct=True, sort=True)
print(*series)
```

```text
planes06_vacuum15 planes06_vacuum25 planes08_vacuum15 planes08_vacuum25 planes10_vacuum15 planes10_vacuum25
```

Each entry is a normal builder, so you can dope all of them in the same way. Thicknesses that end differently are refused, because
their energies cannot be compared.

## Fix the lowest layers

```python
pool = slab.generate(3)
folder = pool.export("slabs", format="vasp", fixed=Region.depth(0, 4, side="bottom"))
print((folder / "structures" / "config_0001.vasp").read_text().splitlines()[7])
```

```text
Selective dynamics
```
