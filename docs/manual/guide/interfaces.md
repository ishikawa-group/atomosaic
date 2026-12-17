# Interfaces and grain boundaries

AtoMosaic puts defects into a boundary that you supply. It does not search for boundary structures.

```python
from atomosaic import Builder, Region

crystal = Builder.from_file("ZrO2_bicrystal.extxyz")
middle, edge = Region.near_plane(0.5, 5.0), Region.near_plane(0.0, 5.0)
print(len(crystal.parent), "atoms;", [len(r.sites(crystal.parent) & crystal.parent.sites("Zr")) for r in (middle, edge)], "Zr")
```

```text
384 atoms; [48, 48] Zr
```

The first number of `near_plane` is the position along the third cell vector, from 0 to 1. A periodic cell with two
grains always has **two** boundaries, here at 0.5 and at 0. Choose each one explicitly.

```python
crystal.substitute("Zr", "Y", count=8, region=middle).compensate(region=middle).min_distance("V_O", "V_O", 3.0)
print(crystal.generate(5, seed=7)[0].counts)
```

```text
{'V_O': 4, 'Y': 8}
```

```{structure} boundary
Y and O vacancies at the middle boundary only.
```

Use `min_distance` instead of `exclude_neighbors`, because neighbour shells are not clear at a boundary.

To compare the boundary with the grain interior, use [pairs](pairs.md) with `match=False` or match only some species.
These structures show the distribution you asked for. They do not show whether the dopant prefers the boundary.

`ZrO2_bicrystal.extxyz` is an ideal, unrelaxed example made by `examples/make_ysz_bicrystal.py`.
