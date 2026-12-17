# Placement rules

| Rule | Meaning |
|---|---|
| `exclude_neighbors("V_O", "V_O")` | never in the first neighbour shell; `shell=2` for the first two |
| `min_distance("Y", "Y", 5.0)` | at least 5 Å apart |
| `neighbor_pairs("Y", "Y", count=3)` | exactly three neighbouring pairs; or `min=` and `max=` |
| `neighbors_per_atom("Y", "V_O", max=1)` | at most one vacancy next to every single Y; or `min=` and `count=` |
| `quota("Y", region, max=4)` | at most four in a region; `min=` is possible too |
| `quota_per_layer("Y", "Zr", max=4)` | at most four in every Zr layer |

Distances are measured between **parent sites** with periodic boundaries. A proton counts at its oxygen.

Shells do not depend on the lattice constant, so prefer them in crystals. In boundaries and disordered structures
shells overlap. Use distances there.

## Control clustering

```python
from atomosaic import Builder, Region

for number in (0, 4, 8):
    model = Builder.from_file("BaZrO3.cif").repeat(4).substitute("Zr", "Y", count=8)
    model.neighbor_pairs("Y", "Y", count=number)
    print(number, "pairs:", len(model.generate(10, seed=1)), "structures")
```

```text
0 pairs: 10 structures
4 pairs: 10 structures
8 pairs: 10 structures
```

Every pair of sites counts once, so three Y in a row make two pairs.

## Limit the neighbours of each atom

`neighbor_pairs` limits the total of the cell. `neighbors_per_atom` limits every single atom of the first species.

```python
model = Builder.from_file("BaZrO3.cif").repeat(4).substitute("Zr", "Y", count=8).compensate()
model.neighbors_per_atom("Y", "V_O", count=1)
c = model.generate(1, seed=1)[0]
near = c.parent.distances[sorted(c.sites("Y"))][:, sorted(c.sites("V_O"))] < 2.2
print(near.sum(axis=1))
```

```text
[1 1 1 1 1 1 1 1]
```

The order matters: this rule says nothing about how many Y surround a vacancy.

## Measure the order

`short_range_order` gives the Warren–Cowley parameter: 0 for a random arrangement, positive when the species avoid each
other, negative when they cluster.

```python
model = Builder.from_file("BaZrO3.cif").repeat(4).substitute("Zr", "Y", count=16)
pool = model.generate(50, seed=1)
best = pool.most_random(3, "Y")
for c in best:
    print([round(c.short_range_order("Y", "Y", shell=k), 2) for k in (1, 2)])
```

```text
[0.04, -0.01]
[0.04, -0.01]
[-0.05, -0.01]
```

`most_random` picks the structures closest to 0 from a pool. Pass the doped region with `region=`, or a doped surface layer
will look like a cluster.

## Special quasirandom structures

`generate_sqs` moves the dopants until their pairs are as frequent as in a random alloy. All rules stay valid.

```python
from ase.build import bulk

alloy = Builder(bulk("Pt", cubic=True)).repeat(4).substitute("Pt", "Ni", count=64).substitute("Pt", "Co", count=64)
picked = alloy.generate(100, seed=1).most_random(1, "Ni")[0]
made = alloy.generate_sqs(1, seed=1)[0]
for c in (picked, made):
    print([round(c.short_range_order(a, b, k), 3) for a, b in (("Ni", "Ni"), ("Ni", "Co"), ("Co", "Co")) for k in (1, 2)])
```

```text
[0.009, -0.012, 0.009, -0.079, 0.041, 0.157]
[-0.001, 0.009, -0.001, -0.006, -0.001, 0.009]
```

- `shells=2` sets how many neighbour shells count. The cell must be wide enough for them.
- Only pairs are optimised, not groups of three or more atoms.
- The search stops when it reaches the best possible value, or after `steps` moves. It need not find the very best structure.

## Conflicts

When no arrangement exists, the report names a smallest set of rules that cannot hold together. Removing any one of
them would solve the conflict.

```python
slab = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="BaO", planes=12, repeat_xy=(5, 4))
slab.substitute("Zr", "Y", count=12, region=Region.layers("Zr", [1])).quota_per_layer("Y", "Zr", max=4)
print(slab.validate())
```

```text
status: infeasible
selectable sites: {'Y': 20}
defects: {'Y': 12}, formal charge: -12
- these rules cannot all hold: 12 Y on Zr in Zr layers [1] from the top; at most 4 Y per Zr layer
```
