# Doping

```{structure} doped
Three arrangements of 8 Y in BaZrO₃, with vacancies (dashed circles) and protons.
```

## Number or fraction

```python
from atomosaic import Builder, Region

model = Builder.from_file("BaZrO3.cif").repeat(4).substitute("Zr", "Y", fraction="1/8")
print(model.validate())
```

```text
status: feasible
selectable sites: {'Y': 64}
defects: {'Y': 8}, formal charge: -8
- the cell is not charge neutral
```

Use `count=8` for a number. `fraction` refers to the host sites **inside the region**, not to the whole cell. A fraction
that does not give a whole number is refused, because rounding would change the composition.

## Several dopants

```python
model = Builder.from_file("BaZrO3.cif").repeat(4)
model.substitute("Zr", "Y", count=6).substitute("Zr", "Sc", count=2)
print(model.generate(1)[0].counts)
```

```text
{'Sc': 2, 'Y': 6}
```

Use separate regions for a depth profile:

```python
slab = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="BaO", planes=12, repeat_xy=(4, 4))
for layer, number in ((1, 5), (2, 3), (3, 1)):
    slab.substitute("Zr", "Y", count=number, region=Region.layers("Zr", [layer]))
slab.compensate(hydration=1)
c = slab.generate(1)[0]
print([len(set(c.sites("Y")) & set(layer)) for layer in slab.parent.layers("Zr")])
```

```text
[5, 3, 1, 0, 0, 0]
```

## Vacancies

`vacancies` removes a fixed number of atoms of any element:

```python
mgo = Builder.from_file("MgO.cif").repeat(2).vacancies(2, element="Mg").vacancies(2, element="O")
print(mgo.validate())
```

```text
status: feasible
selectable sites: {'V_Mg': 32, 'V_O': 32}
defects: {'V_Mg': 2, 'V_O': 2}, formal charge: 0
```

## Exchanged atoms

If the parent already contains the dopant, pass `antisite=True`. Rules about that element then apply **only to the atoms
you add**, not to those that were there before.

```python
mixed = Builder.from_file("BaZrO3.cif").repeat(3)
mixed.substitute("Ba", "Zr", count=1, antisite=True).substitute("Zr", "Ba", count=1, antisite=True)
print(mixed.generate(1)[0].atoms().get_chemical_formula())
```

```text
Ba27O81Zr27
```

## Alloys

Metals work the same way. Their charge is not checked.

```python
alloy = Builder.from_file("Pt.cif").repeat(3).substitute("Pt", "Ni", fraction="1/4").exclude_neighbors("Ni", "Ni")
print(alloy.generate(1)[0].atoms().get_chemical_formula())
```

```text
Ni27Pt81
```
