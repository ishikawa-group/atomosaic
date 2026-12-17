# Amorphous structures

Atoms are placed at random and pushed apart until no pair is too close. Composition and density are exact or reported.

:::{warning}
This is only a first guess. In the SiO₂ box below each Si has fewer than two O neighbours on average; in real silica glass it has four.
Melt and quench, or at least relax, before use.
:::

## A box

```python
from atomosaic import Builder, Region, amorphous_box

glass = amorphous_box("SiO2", density_g_cm3=2.2, n_atoms=600, seed=42)
print(glass.atoms.cell.lengths().round(2), glass.nearest, glass.coordination)
```

```text
[20.85 20.85 20.85] {'O-O': 2.2, 'O-Si': 1.506, 'Si-Si': 2.607} {'Si': 1.67}
```

`nearest` holds the shortest distance of each element pair, `allowed` the limits that were used, and `coordination` the
mean number of anions around each cation. Change limits with `min_distances={"Si-O": 1.6}`.

## A layer on a slab

```python
slab = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="BaO", planes=8, repeat_xy=(4, 4))
coated = slab.add_amorphous_layer("SiO2", thickness_A=12, density_g_cm3=2.2, side="top", seed=42)
print(coated.filling.placed, "atoms,", round(coated.filling.density_g_cm3, 3), "g/cm3")
```

```text
225 atoms, 2.209 g/cm3
```

The slab atoms keep their places and IDs. The density refers to area × thickness, without the gap and the vacuum. Only
whole formula units are used, so the real density can differ a little from the request.

Defects can then be limited to one part:

```python
coated.substitute("Zr", "Y", count=4, region=Region.part("crystal")).compensate(region=Region.part("crystal"))
print(coated.generate(1)[0].counts)
```

```text
{'V_O': 2, 'Y': 4}
```

```{structure} coated
SiO₂ on doped BaZrO₃. Hide one part in the full viewer.
```

If atoms cannot be separated, a `PackingError` names the crowded pairs. Try another seed or a lower density. The error
does not prove that a solution is impossible.
