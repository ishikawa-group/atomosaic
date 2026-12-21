# Nanoparticles

`nanoparticle` cuts a roughly spherical particle from the crystal and puts it in a box with vacuum on every side.

```python
from atomosaic import Builder, Region

particle = Builder.from_file("CeO2.cif", oxidation_states={"Ce": 4}).nanoparticle(radius_A=8.0)
print(len(particle.parent), particle.parent.atoms.get_chemical_formula())
```

```text
132 Ce44O88
```

The particle is centred on the first atom of the cell. With `stoichiometric=True` (the default) atoms of the element in
excess are removed, the least coordinated and outermost first, until the particle has the composition of the crystal.
`Region.outer(depth_A)` chooses the sites near the outside:

```python
particle.substitute("Ce", "Y", count=4, region=Region.outer(3.0)).compensate(region=Region.outer(4.0))
print(particle.generate(1, seed=1)[0].counts)
```

```text
{'V_O': 2, 'Y': 4}
```

The shape is not a Wulff shape and nothing is relaxed. The box is periodic, so keep `vacuum_A` (10 A on each side) large
enough for your method.
