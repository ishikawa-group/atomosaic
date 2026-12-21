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

## Check and improve the coordination

A random structure has the right density, but many atoms have too few or too many neighbours. `coordination_numbers`,
`rdf` and `bond_angles` show this:

```python
from atomosaic import amorphous_box, coordination_numbers, refine_coordination

glass = amorphous_box("SiO2", density_g_cm3=2.2, n_atoms=150, seed=1)
print(coordination_numbers(glass.atoms, "Si", "O", cutoff=2.0))
```

```text
{0: 10, 1: 13, 2: 19, 3: 8}
```

`refine_coordination` moves single atoms at random, keeping the moves that bring the numbers closer to the targets, until
the temperature of the search falls to zero. No pair comes closer than the limits of `amorphous_box`.

```python
fit = refine_coordination(glass.atoms, {"Si-O": (4, 2.0), "O-Si": (2, 2.0)}, bond_lengths={"Si-O": 1.62}, steps=30000)
print(fit.coordination_after)
```

```text
{'Si-O': {2: 3, 3: 25, 4: 22}, 'O-Si': {0: 1, 1: 34, 2: 60, 3: 5}}
```

Here each Si should have four O within 2.0 A and each O two Si. In a slab with an amorphous layer, only the part
`amorphous` moves. This is a geometric fit, not a simulation: it gives a better start for melting and annealing, not a glass.
