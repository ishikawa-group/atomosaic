# Migration steps for NEB

`find_hops` lists every single migration step of a mobile species and makes the start and end structures, with the same
atoms in the same order. It calculates no energy and does not run a NEB; it prepares the input.

```python
from atomosaic import Builder, find_hops

cell = Builder.from_file("BaZrO3.cif").repeat(3)
cell.substitute("Zr", "Y", count=2).compensate(hydration=1).min_distance("Y", "Y", 5.0).neighbors_per_atom("H", "Y", min=1)
config = cell.generate(1, seed=2)[0]
hops = find_hops(config, "H")
print(hops)
```

```text
14 hops:
   10 x rotation, Y1 -> Y1
    1 x transfer, Y1 -> Y1
    3 x transfer, Y1 -> none
```

| Species | Steps |
|---|---|
| `"H"` | `transfer` to another oxygen within `max_distance_A` (3.2 A), and `rotation` around its own oxygen |
| a vacancy, such as `"V_O"` | a neighbouring atom of the first neighbour shell moves into the vacancy |
| an element on empty sites | a jump to a free empty site within `max_distance_A` (3.5 A); see [interstitials](interstitials.md) |

Steps that look the same, judged from all atoms near the path, are kept once; `unique=False` keeps all. A step and its
reverse look alike. The environment lists the defects within `environment_A` (2.6 A) of the start and the end, here the
Y next to each oxygen.

## Choose and write

```python
chosen = hops.select(4)
for hop in chosen:
    print(hop)
chosen.export("neb", images=5)
```

```text
rotation of H: site 42 -> 42, 1.13 A, Y1 -> Y1
transfer of H: site 42 -> 14, 2.15 A, Y1 -> none
transfer of H: site 83 -> 9, 1.40 A, Y1 -> Y1
rotation of H: site 42 -> 42, 1.39 A, Y1 -> Y1
```

`select` takes steps from as many environments as possible. `export` writes, for each step, the folders `00` to `06` with
a POSCAR each, as VASP expects, and `hops.csv`. With `format="extxyz"` each step is one file. The images in between are a
straight line, or ASE's IDPP path with `method="idpp"`. Relax both ends before the NEB, and check them with
[inspect_structure](inspect.md) and `end=`.
