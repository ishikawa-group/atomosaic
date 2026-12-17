# Local environments

Three tools start from a structure that you already have. `identify` recognises the defects in a file, `reduce_cell` looks for a
smaller cell with the same surroundings, and `transfer` repeats a defect in another host.

## Start from your own file

```python
from atomosaic import Builder
from atomosaic.environments import identify

host = Builder.from_file("BaZrO3.cif").repeat(2)
found = identify("BZY_shifted.vasp", host)
print(found.configuration.counts)
```

```text
{'H': 1, 'Y': 1}
```

`BZY_shifted.vasp` is an example with one Y and one proton, whose atoms were moved at random to look like a relaxed file.

The host is the perfect crystal or slab in the same supercell. The file may be relaxed, shifted or in another order. Each atom goes to its
nearest host site, and empty sites become vacancies. Adsorbed molecules are not on a host site: drop them with `leave_out=True`.
`found.close_protons` lists protons that are too near to another atom, which can fly off at the start of a simulation.
Identify all files with the **same** `host` object if you want to compare or reduce them together.

## A smaller cell for a pair

```python
from atomosaic import Builder, Region
from atomosaic.environments import reduce_cell, transfer

L = lambda *i: Region.layers("Zr", list(i))
slab = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="BaO", planes=12, repeat_xy=(5, 4))
slab.substitute("Zr", "Y", count=12, region=L(1, 2, 3)).compensate(hydration=0.5).min_distance("V_O", "V_O", 3.0)
pair = slab.pairs(1, "Y", start=L(3), end=L(1), seed=1)[0]

small = reduce_cell(pair, radius_A=4.5)
print(small)
```

```text
status: ok
The cell has 5 of 20 repeat units. No smaller cell meets the conditions.
structure 1: 603 -> 148 atoms, charge 0 -> 0; H 1.667 -> 0 %, V_O 0.833 -> 2.222 %, Y 10 -> 13.333 %
structure 2: 603 -> 148 atoms, charge 0 -> 0; H 1.667 -> 0 %, V_O 0.833 -> 2.222 %, Y 10 -> 13.333 %
background sites changed: 0
cells refused, kept regions overlap: 19
```

Both structures get the same cell and the same background, so they still differ only by the moved Y. Within 4.5 Å of both sites
every atom, vacancy and O–H bond is where it was. `small[0].structures` holds the two new configurations, and `small.export("small/")` writes them.

Look at the concentrations: they changed. Same surroundings, zero charge and same composition are three different conditions.

## Keep the composition too

```python
exact = reduce_cell(pair, radius_A=4.5, composition=0)
print(exact)
close = reduce_cell(pair, radius_A=4.5, composition="1/4", max_changes=None, apart={("V_O", "V_O"): 3.0})
print(close)
```

```text
status: impossible counts
6 H, 3 V_O, 12 Y in 20 repeat units give whole numbers only in multiples of 20 units, so no smaller cell keeps this composition. Allow a change of composition, or start from a larger structure.
status: ok
The cell has 11 of 20 repeat units. No smaller cell meets the conditions.
structure 1: 603 -> 331 atoms, charge 0 -> 0; H 1.667 -> 1.515 %, V_O 0.833 -> 1.01 %, Y 10 -> 10.606 %
structure 2: 603 -> 331 atoms, charge 0 -> 0; H 1.667 -> 1.515 %, V_O 0.833 -> 1.01 %, Y 10 -> 10.606 %
background sites changed: 3
cells refused, kept regions overlap: 24
cells refused, no background meets the rules: 15
```

| Option | Meaning |
|---|---|
| `composition` | `None`: free; `0`: every concentration stays the same; `"1/4"`: each may change by a quarter of its value |
| `keep_charge` | keep the formal charge (default); needs the oxidation states of all elements, taken from the builder or from `oxidation_states` |
| `apart` | shortest distances between defects |
| `max_changes` | sites of the background that may be altered; `0` by default, `None` for any number |
| `centers` | site IDs to keep; needed for a single structure |

| `status` | Meaning |
|---|---|
| `ok` | a cell was found |
| `impossible counts` | no smaller cell can hold whole numbers of these defects |
| `no common cell` | all smaller cells were tried |
| `time limit` | not decided; raise `time_limit` |

"Smallest" counts repeat units of the host. With the default `max_changes=0` it holds for a background that is copied unchanged.

## Into another host

```python
bulk = Builder.from_file("BaZrO3.cif").repeat(4).substitute("Zr", "Y", count=2).compensate(hydration=1)
source = next(c for c in bulk.generate(50, seed=1) if min(c.parent.distances[c.sites("Y")[0], c.sites("H")]) < 2.5)
host = Builder.from_file("BaZrO3.cif").repeat(4)
found = transfer(source, host, center=source.sites("Y")[0], at=min(host.parent.sites("Zr")), radius_A=4.5,
                 species_map={"Y": "Sc"})
print(len(found), "orientations;", found[0].configuration.counts, "residual", round(found[0].residual_A, 3), "A")
```

```text
24 orientations; {'H': 1, 'Sc': 1} residual 0.0 A
```

`species_map` also translates host elements, such as `{"Zr": "Sn"}`. The target may be turned, strained by up to `max_strain`, or a slab. At a surface
some neighbours are missing; allow this with `min_match=0.6`. If the place does not fit, the error says why.

Only the defects within the radius are moved, so the new cell can be charged. Check `configuration.charge`.

## Limits

- **Surroundings are not energies.** Compare the energy difference of a pair at several radii before you trust a small cell. For eight pairs
  of a BaZrO₃ slab with 8 Y and 8 H, a machine-learned potential (cutoff 6 Å) gave these mean errors of the energy difference without
  relaxation: 0.38 eV at 3 Å, 0.21 eV at 4.5 Å, 0.11 eV at 6 Å and 0.03 eV at 7.5 Å.
- After relaxation the same structure can end in different local minima, far apart in energy. Relax each one from several starting
  points (`rattle_A`) before you compare.
- Shifts of relaxed atoms are not carried over; all atoms start from ideal sites.
- `reduce_cell` needs a host that repeats. Amorphous and distorted hosts are refused. A slab keeps its thickness.
- Bulk cells of many repeat units have very many shapes, so the search can reach its time limit.
- Adsorbates are not supported.

## Related work

Cutting small periodic cells out of large simulations is an established idea.

| Work | What it does |
|---|---|
| [Hodapp and Shapeev, 2020](https://doi.org/10.1088/2632-2153/aba373) | small periodic cells around uncertain atoms, for training potentials |
| [npj Comput. Mater., 2025](https://doi.org/10.1038/s41524-025-01599-1) | periodic cells for extended defects in metals |
| [Stimac et al., 2026](https://arxiv.org/abs/2607.26018) | compares six ways to extract environments; restores the stoichiometry of SiO₂ outside a fixed core |
| [PARS, 2026](https://arxiv.org/abs/2611.22626) | searches the cell boundary around a fixed core; composition is one term of the ranking |
| [doped](https://doped.readthedocs.io/en/latest/stenciling_tutorial.html) | moves a relaxed defect to a larger or smaller cell of the same host, including its relaxation |

`reduce_cell` handles other questions: one cell for several structures, exact counts and formal charge as conditions, and a reason when no cell exists.
For one relaxed defect in the same host, use `doped`.
