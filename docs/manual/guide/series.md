# Series

A series changes **one** thing and keeps the rest. [Matched pairs](pairs.md) are series of two; here a dopant can visit
any number of regions, and the cell, the strain, the dopant element or the hydration can be varied as well.

## A dopant at several depths

```python
from atomosaic import Builder, Region

slab = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="BaO", planes=12, repeat_xy=(5, 4))
slab.substitute("Zr", "Y", count=4, region=Region.layers("Zr", [1, 2, 3, 4])).compensate(hydration=1)
layers = {f"layer{k}": Region.layers("Zr", [k]) for k in (1, 2, 3, 4)}
series = slab.series(2, "Y", layers, seed=3)
print(series.table())
```

```text
   1  layer1       site    25  H 0, Y 0
   1  layer2       site   350  H 0, Y 0
   1  layer3       site   345  H 0, Y 0
   1  layer4       site   490  H 0, Y 0
   2  layer1       site   565  H 0, Y 0
   2  layer2       site   440  H 0, Y 0
   2  layer3       site   405  H 0, Y 0
   2  layer4       site    70  H 0, Y 0
```

Every row of `series` is one background with one structure per region. The dopant starts in the first region and is moved
into each other one. All other defects and all coordinates are the same, and as in pairs, the moved dopant keeps the same
number of neighbouring dopants, vacancies and protons (`match`, `shells`). `series.export(folder)` writes them with the
member names, and `atomosaic run` makes them again.

## Strain, element and hydration

```python
from atomosaic import hydration_series, strain_series, swap_species

bulk = Builder.from_file("BaZrO3.cif").repeat(4)
bulk.substitute("Zr", "Y", fraction=0.125).compensate(hydration=1)
config = bulk.generate(1)[0]

strained = strain_series(config, [-0.02, -0.01, 0.01, 0.02])
print(list(strained))
print(swap_species(config, "Y", "Sc").counts)
for hydration, pool in hydration_series(bulk, config, ["0", "1/2", "1"]).items():
    print(hydration, pool[0].counts)
```

```text
['-2%', '-1%', '+1%', '+2%']
{'H': 8, 'Sc': 8}
0 {'V_O': 4, 'Y': 8}
1/2 {'H': 4, 'V_O': 2, 'Y': 8}
1 {'H': 8, 'Y': 8}
```

- `strain_series` strains the cell; sites keep their fractional positions and every O-H bond keeps its length.
- `swap_species` puts another element of the same oxidation state on the same sites.
- `hydration_series` keeps the dopants on their sites and sets the vacancies and protons for each hydration again.

Nothing is relaxed. Relax every member in the same way before comparing energies.
