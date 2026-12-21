# Interfaces and grain boundaries

AtoMosaic can build two kinds of boundary itself: **mirror grain boundaries** (symmetric tilt boundaries) and a **film on a
substrate** found by lattice matching. It can also put defects into any boundary that you supply as a file, which is how
other boundaries are handled. None of these boundaries is relaxed, so they are starting structures.

## A boundary from a file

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

## Build a mirror grain boundary

`grain_boundary` cuts the crystal along a plane, mirrors one grain and puts both together in a periodic cell, with the
two boundaries at 0 and 0.5 along c. The gap and the in-plane shift are chosen so that no contact across a boundary is
shorter than `min_contact` (85 %) of the same contact in the crystal.

```python
from atomosaic import Region

ceria = Builder.from_file("CeO2.cif", oxidation_states={"Ce": 4}).grain_boundary((3, 1, 0), layers=8, repeat_xy=(1, 2))
print(ceria.boundary)
```

```text
(3 1 0) mirror boundary, sigma 5, 36.87 deg about [0, 0, 1]; 384 atoms; gap 1.50 A, shift (4.28, 0.00) A, closest contact 86% of the crystal value
```

`layers` is the thickness of each grain in repeats of the plane. For cubic crystals sigma and the misorientation are
given. The grains are the parts `lower` and `upper`, so `Region.part("upper")` chooses one grain, and
`Region.grain_boundaries(width)` chooses both boundaries:

```python
ceria.substitute("Ce", "Gd", count=8, region=Region.grain_boundaries(4.0)).compensate(region=Region.grain_boundaries(4.0))
print(ceria.generate(2, seed=1)[0].counts)
```

```text
{'Gd': 8, 'V_O': 4}
```

Other shifts give other boundary structures. `boundaries.mirror_boundaries(..., n=5)` lists the densest different ones,
and `choice=` picks one of them. Only mirror boundaries are built; twist and asymmetric boundaries have to come from a file.

## Put a film on a substrate

`match_interfaces` searches for supercells of two slabs whose surface cells nearly match, following Zur and McGill. The
film takes the strain.

```python
from atomosaic import match_interfaces

film = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="BaO", planes=7)
substrate = Builder.from_file("CeO2.cif", oxidation_states={"Ce": 4}).surface((0, 0, 1), top="O", planes=9)
matches = match_interfaces(film, substrate, max_area_A2=300, max_strain=0.03)
print(matches)
```

```text
  0: 276 atoms, area 146.3 A2, film strain +1.83 % / +1.83 %, film turned by 18.4 deg
  1: 445 atoms, area 234.1 A2, film strain +1.05 % / +1.05 %, film turned by 11.3 deg
  2: 569 atoms, area 292.7 A2, film strain -1.21 % / -1.21 %, film turned by -4.4 deg
```

Matches are sorted by area, then strain. A larger cell that only repeats a smaller match is left out, and so are turns
that differ by a symmetry of the lattices. `build` stacks the film on the substrate; the parts are `film` and `substrate`:

```python
interface = matches[0].build(gap_A=2.5, oxidation_states={"Ce": 4})
print(len(interface.parent), interface.parent.atoms.get_chemical_formula())
```

```text
276 Ba32Ce40O180Zr24
```

With `vacuum_total_A=None` the cell is periodic along the normal and has a second interface.

### Matches that can hold the defects

A small cell with little strain is useless if the wanted doping cannot be reached in it. Pass the rules as a function,
and every match is built and checked:

```python
rules = lambda b: b.substitute("Zr", "Y", fraction="1/8", region=Region.part("film")).compensate(hydration=1)
checked = match_interfaces(film, substrate, max_area_A2=300, rules=rules, oxidation_states={"Ce": 4})
print(checked)
```

```text
  0: 276 atoms, area 146.3 A2, film strain +1.83 % / +1.83 %, film turned by 18.4 deg, rules feasible
  1: 445 atoms, area 234.1 A2, film strain +1.05 % / +1.05 %, film turned by 11.3 deg, rules infeasible
  2: 569 atoms, area 292.7 A2, film strain -1.21 % / -1.21 %, film turned by -4.4 deg, rules infeasible
```

`checked.workable()` keeps the matches in which all rules can hold. The gap and the in-plane shift are only a starting
guess; relax the interface and compare a few shifts if the result depends on them.
