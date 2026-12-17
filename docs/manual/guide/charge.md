# Charge balance

A dopant with another oxidation state leaves a formal charge. `compensate` adds the defects that remove it.

## Acceptors

Y³⁺ on Zr⁴⁺ lacks one charge. By default this deficit is filled by oxygen vacancies (charge +2) and lattice protons
(charge +1):

$$ \text{deficit} = 2N(V_O) + N(H), \qquad \text{hydration} = N(H) / \text{deficit} $$

```python
from atomosaic import Builder

for hydration in (0, "1/2", 1):
    model = Builder.from_file("BaZrO3.cif").repeat(4).substitute("Zr", "Y", count=8).compensate(hydration)
    print(hydration, model.validate().defect_counts)
```

```text
0 {'Y': 8, 'V_O': 4, 'H': 0}
1/2 {'Y': 8, 'V_O': 2, 'H': 4}
1 {'Y': 8, 'V_O': 0, 'H': 8}
```

Each proton sits 0.98 Å from an oxygen atom, in one of 26 directions without close contacts. This is a starting guess, not
the best proton site. If no arrangement leaves room for all protons, `validate()` says so.

`compensate(region=...)` limits the sites of the vacancies and protons, for example to one side of a slab.

Elements that occur with several charges, such as Ti and Fe, need an oxidation state. Use the charge of the ion in your material: Fe³⁺ on
Ti⁴⁺ is an acceptor, but Fe⁴⁺ needs no vacancies.

```python
titanate = Builder.from_file("SrTiO3.cif", oxidation_states={"Ti": 4, "Fe": 3}).repeat(3)
print(titanate.substitute("Ti", "Fe", count=4).compensate().validate().defect_counts)
```

```text
{'Fe': 4, 'V_O': 2, 'H': 0}
```

## Donors

A donor needs vacancies of a cation:

```python
titania = Builder.from_file("TiO2.cif", oxidation_states={"Ti": 4, "Nb": 5}).repeat(3)
titania.substitute("Ti", "Nb", count=4).compensate(vacancy="Ti")
print(titania.validate().defect_counts)
```

```text
{'Nb': 4, 'V_Ti': 1, 'H': 0}
```

Any element of the crystal can be the vacancy, for example `vacancy="F"` in CaF₂ or `vacancy="N"` in GaN. Protons work
only together with oxygen.

## Charged cells

`charge` sets the total formal charge of the cell, for example for a charged defect. The default is 0.

```python
for charge in (0, 2, -2):
    model = Builder.from_file("BaZrO3.cif").repeat(4).substitute("Zr", "Y", count=8).compensate(charge=charge)
    plan = model.validate()
    print(plan.charge, plan.defect_counts)
```

```text
0 {'Y': 8, 'V_O': 4, 'H': 0}
2 {'Y': 8, 'V_O': 5, 'H': 0}
-2 {'Y': 8, 'V_O': 3, 'H': 0}
```

The exported files hold atoms only. Set the number of electrons in the input of your own calculation, such as `NELECT` in VASP.

## Limits

Electrons, holes and ions that change their valence are not handled. Fixed vacancies from `vacancies()` are included in
the balance. Adsorbates count as neutral.
