# Matched pairs

A pair consists of two structures that differ by the place of **one** dopant. All other defects and all coordinates are
the same. This isolates the effect of the place, for example surface against subsurface.

```python
from atomosaic import Builder, Region

slab = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="BaO", planes=12, repeat_xy=(5, 4))
slab.substitute("Zr", "Y", count=12, region=Region.layers("Zr", [1, 2, 3])).compensate(hydration=0.5)
pairs = slab.pairs(5, "Y", start=Region.layers("Zr", [3]), end=Region.layers("Zr", [1]), seed=42)
for p in pairs:
    print(p.start_site, "->", p.end_site, p.start_neighbors, p.end_neighbors)
```

```text
165 -> 415 {'H': 0, 'V_O': 0, 'Y': 1} {'H': 0, 'V_O': 0, 'Y': 1}
165 -> 55 {'H': 0, 'V_O': 0, 'Y': 1} {'H': 0, 'V_O': 0, 'Y': 1}
255 -> 445 {'H': 0, 'V_O': 0, 'Y': 1} {'H': 0, 'V_O': 0, 'Y': 1}
195 -> 265 {'H': 0, 'V_O': 0, 'Y': 1} {'H': 0, 'V_O': 0, 'Y': 1}
165 -> 145 {'H': 0, 'V_O': 0, 'Y': 0} {'H': 0, 'V_O': 0, 'Y': 0}
```

```{structure} pair
One Y moves from layer 3 to layer 1. Orange rings mark the two sites that differ.
```

## Why matching matters

If the dopant is moved without care, its number of neighbouring dopants often changes too. An energy difference then mixes
depth with clustering. By default AtoMosaic accepts only moves that keep the number of neighbouring dopants, vacancies and
protons.

- `match=["Y"]` keeps only the number of Y neighbours.
- `match=False` accepts every allowed move.

- `shells=2` also matches the second neighbour shell. Fewer moves fit, so fewer pairs may be found.

A surface site still differs from a deeper one in other ways, such as missing
neighbours and free space.

## Energies

The energy difference of one pair belongs to that one background. It is not a segregation free energy. Use many pairs to
see how much it varies. See [Relaxation](relaxation.md).
