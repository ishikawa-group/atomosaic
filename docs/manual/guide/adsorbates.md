# Adsorbates

```python
from atomosaic import Builder, Region

metal = lambda: Builder.from_file("Pt.cif").surface((1, 1, 1), top="Pt", planes=4, repeat_xy=(1, 1))
for site in ("atop", "bridge", "hollow"):
    pool = metal().adsorb("CO", on="Pt", site=site, count=1).generate(10, seed=1)
    print(site, len(pool), "different by symmetry;", pool.stopped)
```

```text
atop 1 different by symmetry; no new arrangement in 200 tries; this does not prove that all were found
bridge 1 different by symmetry; no new arrangement in 200 tries; this does not prove that all were found
hollow 2 different by symmetry; no new arrangement in 200 tries; this does not prove that all were found
```

The two hollow sites are the fcc and hcp hollows.

| Option | Meaning |
|---|---|
| `species` | a symbol (`"H"`), a molecule known to ASE (`"H2O"`, `"CO"`, `"OH"`, `"NH3"`) or an ASE object |
| `on` | the surface element below it, **after doping**, so `on="Y"` selects dopants |
| `count` or `coverage` | a number, or the fraction of the parent's `on` atoms on that side |
| `site` | `"atop"`, `"bridge"` or `"hollow"` |
| `side` | `"top"` or `"bottom"` |
| `bind` | the element that touches the surface; the default is C for CO, otherwise the first atom that is not H |
| `height_A` | height above the site; the default gives a typical bond length |
| `depth_A` | how far below the outermost atom a surface site may be (1.5 Å) |

## Split water

With `split_water=True` the OH group goes on `on`, and the other H on a nearby surface oxygen.

```python
slab = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="ZrO2", planes=8, repeat_xy=(3, 3))
slab.substitute("Zr", "Y", count=2, region=Region.layers("Zr", [1])).compensate()
slab.adsorb("H2O", on="Y", count=1, split_water=True)
c = slab.generate(1, seed=1)[0]
print(c.counts, c.adsorbates[0].symbols)
```

```text
{'H2O*': 1, 'V_O': 1, 'Y': 2} ('O', 'H', 'H')
```

```{structure} water
Split water: OH on Y and H on a surface oxygen.
```

## What to keep in mind

- The turn about the surface normal is random, and the height is a guess. Relax before use.
- Defects are placed first. Neighbour rules do not apply to adsorbates.
- In the exported files the array `adsorbate` numbers the molecules from 1. All other atoms have 0.
- A surface atom that is covered by others gives "no room". Choose an `on` element of the outermost plane.
