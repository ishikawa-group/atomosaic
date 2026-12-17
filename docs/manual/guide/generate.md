# Generating structures

```python
from atomosaic import Builder

model = Builder.from_file("BaZrO3.cif").repeat(2).substitute("Zr", "Y", count=2).compensate()
pool = model.generate(100, seed=1)
print(len(pool), "of", pool.requested, "-", pool.stopped)
```

```text
11 of 100 - all solutions found
```

Only a few structures exist here, and the pool says so.

| `stopped` | Meaning |
|---|---|
| `complete` | the requested number was reached |
| `all solutions found` | there are no others |
| `time limit` | there may be more; raise `time_limit` (seconds) |
| other text | no room for O–H bonds or adsorbates, or no new arrangement after many tries |

## Symmetry

By default only one of several equivalent structures is kept. `degeneracy` gives the number of equivalent copies. The two
faces of a slab are kept apart; use `distinguish_sides=False` to treat them as the same. Use `unique=False` to keep all.

Operations that would move a defect out of its region are not used.

## Several O–H directions

Each structure has one set of O–H directions. `orientations` adds others for the same arrangement of defects:

```python
wet = Builder.from_file("BaZrO3.cif").repeat(2).substitute("Zr", "Y", count=2).compensate(hydration=1)
print(len(wet.generate(3, seed=1).orientations(4)), "structures")
```

```text
12 structures
```

## All structures of a small cell

```python
structures, copies, total = model.enumerate()
print(len(structures), "different structures,", total, "in all; copies:", copies)
```

```text
11 different structures, 672 in all; copies: [96, 24, 48, 96, 24, 96, 48, 96, 48, 48, 48]
```

## Sampling

Structures are random but not uniformly distributed, and have no Boltzmann weight. Do not average a property over a pool
as if it were an equilibrium ensemble.

Use [`generate_sqs`](rules.md#special-quasirandom-structures) for a few structures that represent a random alloy.

## Sort by electrostatic energy

In ionic crystals, formal point charges give a fast first guess of which arrangements are favourable:

```python
from atomosaic import Builder

ionic = Builder.from_file("BaZrO3.cif").repeat(3).substitute("Zr", "Y", count=4).compensate(hydration=0.5).generate(50, seed=1)
print([round(e - min(ionic.electrostatic_energies()), 1) for e in ionic.electrostatic_energies()[:5]], "eV above the lowest")
likely = ionic.lowest_electrostatic(10)
print(likely.stopped)
```

```text
[10.8, 14.7, 5.1, 6.2, 6.0] eV above the lowest
the 10 of 50 structures with the lowest electrostatic energy; complete
```

The charges are not screened and the atoms are not relaxed, so the differences are far too large. Use only the order, only for equal
compositions, and relax the structures afterwards. The chosen structures are no longer a random sample.
