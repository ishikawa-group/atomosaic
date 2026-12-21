# Defect complexes

A defect complex is a group of defects that sit next to each other, such as a proton next to a Y dopant, or an oxygen
vacancy between two Y. The rules on [rules](rules.md) describe most of them; `bound` adds the share of defects that are in
a complex.

## Bound and free defects

`bound(a, to=b, fraction=...)` puts that share of all `a` next to at least one `b`, and keeps **every other** `a` away from all `b`.

```python
from atomosaic import Builder

cell = Builder.from_file("BaZrO3.cif").repeat((5, 4, 4))
cell.substitute("Zr", "Y", fraction=0.125).compensate(hydration=1).bound("H", to="Y", fraction=0.6)
pool = cell.generate(3, seed=1)
p = cell.parent
near = p.distances < p.shell_cutoff(p.sites("O"), p.sites("Zr"))
for c in pool:
    print(c.counts, sum(near[h, c.sites("Y")].any() for h in c.sites("H")), "protons next to a Y")
```

```text
{'H': 10, 'Y': 10} 6 protons next to a Y
{'H': 10, 'Y': 10} 6 protons next to a Y
{'H': 10, 'Y': 10} 6 protons next to a Y
```

In every structure six of the ten protons sit on an oxygen next to a Y; the other four have no Y neighbour. Neighbours are the first neighbour
shell, or `shell=2`, or closer than `angstrom=`. Use `count=` for a number instead of a share.

## Common complexes

| Complex | Rules |
|---|---|
| Y-H pairs (every proton next to a Y) | `neighbors_per_atom("H", "Y", min=1)` |
| some protons trapped, the rest free | `bound("H", to="Y", fraction=0.6)` |
| Y-V_O-Y (every vacancy between two Y) | `neighbors_per_atom("V_O", "Y", count=2)` |
| vacancies apart from each other | `exclude_neighbors("V_O", "V_O")` or `min_distance("V_O", "V_O", 5.0)` |
| no Y-Y clusters | `neighbor_pairs("Y", "Y", count=0)` |
| complexes far from each other | `min_distance` between the members of different complexes |

```python
ceria = Builder.from_file("CeO2.cif", oxidation_states={"Ce": 4}).repeat(2)
ceria.substitute("Ce", "Y", count=4).compensate().neighbors_per_atom("V_O", "Y", count=2)
print(ceria.generate(1, seed=2)[0].counts)
```

```text
{'V_O': 2, 'Y': 4}
```

If the rules cannot hold together, `validate()` names the smallest set of rules that conflict.

Neighbours on a lattice say nothing about binding energies. Whether a complex is stable has to be found by calculation.
