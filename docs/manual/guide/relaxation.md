# Relaxation

This step is optional and works with any ASE calculator. The example uses EMT, a simple potential in ASE for a few metals.

```python
from ase.calculators.emt import EMT
from atomosaic import Builder, Region

alloy = Builder.from_file("Pt.cif").surface((1, 1, 1), top="Pt", planes=5, repeat_xy=(2, 2)).substitute("Pt", "Ni", count=4)
pool = alloy.generate(6, seed=1)
done = pool.relax(EMT(), fmax=0.05, steps=200, fixed=Region.depth(0, 3, side="bottom"))
for name, r in done.results.items():
    print(f"{name}: {r.energy:.3f} eV, converged {r.converged}, largest shift {r.max_shift:.2f} A")
```

```text
config_0001: 9.883 eV, converged True, largest shift 0.30 A
config_0002: 10.621 eV, converged True, largest shift 0.12 A
config_0003: 10.248 eV, converged True, largest shift 0.30 A
config_0004: 10.676 eV, converged True, largest shift 0.13 A
config_0005: 10.176 eV, converged True, largest shift 0.15 A
config_0006: 10.266 eV, converged True, largest shift 0.27 A
```

A calculation that fails is listed in `done.failed`, and the others continue.

Add `rattle_A=0.05` to start from slightly displaced atoms; see [Export](export.md).

```{structure} relaxed
Before and after relaxation.
```

## What is checked

| Field | Meaning |
|---|---|
| `converged`, `max_force`, `steps` | whether the forces became small enough |
| `moved_protons` | protons that now sit on another oxygen |
| `displaced_sites` | atoms that moved by more than 1 Å |
| `desorbed` | adsorbates more than 3 Å away from the slab |
| `intact` | none of these three happened |

`r.depth("Y")` gives the depth of every Y below the relaxed surface. `done.groups()` lists structures that became the same.

## Choose some for DFT

`select` starts with the lowest energy and then adds structures with different surroundings of the defects.
Unconverged, changed and repeated structures are left out.

```python
chosen = done.select(3, energy_window_eV=1.0)
print(chosen.note)
chosen.export("selected", format="vasp")
```

```text
3 selected of 6; 6 were suitable; window 1 eV per cell
```

The window is the energy per cell above the lowest one. Structures of different composition are refused, because their
total energies cannot be compared.

## Pairs

```python
from atomosaic import relax_pair

pair = alloy.pairs(1, "Ni", start=Region.layers("Pt", [2]), end=Region.layers("Pt", [1]), match=False)[0]
result = relax_pair(pair, EMT(), fmax=0.05, steps=200)
print(f"{result.energy_difference:.3f} eV")
```

```text
0.315 eV
```

`energy_difference` is E(end) − E(start), or `None` unless both converged.

:::{warning}
AtoMosaic cannot tell whether a potential is suitable. Compare it with DFT for your elements, charge states and surfaces first.
:::
