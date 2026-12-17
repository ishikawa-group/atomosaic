# Interstitials

An interstitial atom needs a place that is empty in the parent. Add such places first, then fill some of them.

```python
from atomosaic import Builder

ceria = Builder.from_file("CeO2.cif", oxidation_states={"Ce": 4}).repeat(2)
ceria = ceria.add_empty_sites(min_distance_A=2.2)
print(len(ceria.parent.sites("X")), "empty sites")
```

```text
32 empty sites
```

Without a list of positions, AtoMosaic uses the points that are farthest from the atoms around them. In fcc metals these
are the octahedral and tetrahedral sites, and in fluorite the empty cube centres. `min_distance_A` is the smallest allowed
distance to an atom. This is geometry only and does not show where an atom is stable.

You can give your own points, in Å or as fractions of the cell:

```python
palladium = Builder.from_file("Pt.cif").add_empty_sites([(0.5, 0.5, 0.5), (0.5, 0, 0)], scaled=True)
```

## Fill them

All rules work as for dopants. This makes oxygen Frenkel pairs whose members are at least 4 Å apart:

```python
ceria.interstitials("O", 2).vacancies(2, element="O").min_distance("O", "V_O", 4.0)
c = ceria.generate(3, seed=1)[0]
print(c.counts, "charge", c.charge, c.atoms().get_chemical_formula())
```

```text
{'O': 2, 'V_O': 2} charge 0 Ce32O64
```

```{structure} interstitial
The empty sites of CeO₂, and two of them filled with O. The last step also has two O vacancies.
```

- Empty sites have the symbol X in the parent. They never appear in the generated structures.
- If the parent already contains the element, rules and counts refer only to the atoms you add.
- The charge of an interstitial is its oxidation state. `compensate` can balance it.
- In structures with oxygen, H always means a proton on oxygen. In metals, `interstitials("H", 4)` puts H into the voids.
- Cut the surface before you add empty sites.
