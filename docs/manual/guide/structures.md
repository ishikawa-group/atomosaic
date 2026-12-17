# Starting structures

## Read a file

`Builder.from_file` reads every format that ASE knows, such as CIF, POSCAR and extended XYZ.

```python
from atomosaic import Builder

crystal = Builder.from_file("BaZrO3.cif")
print(crystal.parent.atoms.get_chemical_formula())
```

```text
BaO3Zr
```

For a slab, say `surface=True`. POSCAR and CIF files do not record that one direction is not periodic.

```python
made = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="BaO", planes=6, repeat_xy=(2, 2))
made.parent.atoms.write("slab.vasp")
slab = Builder.from_file("slab.vasp", surface=True)
print(slab.parent.surface, len(slab.parent.layers("Zr")), "Zr layers")
```

```text
True 3 Zr layers
```

The third cell vector must point out of the surface, with at least 5 Å of vacuum. A slab that is split by the cell
boundary is joined again.

## Use an ASE object

```python
from ase.build import bulk

copper = Builder(bulk("Cu", cubic=True))
```

## Make a supercell

```python
print(len(crystal.repeat(3).parent), len(crystal.repeat((4, 4, 2)).parent))
```

```text
135 160
```

The best supercell for a defect keeps its periodic images far apart with few atoms. `supercells` finds it by trying all shapes:

```python
for s in crystal.supercells(max_atoms=320, whole={"Zr": "1/8"}):
    print(s)
```

```text
40 atoms (8 cells), images 8.40 A apart: repeat(((2, 0, 0), (0, 2, 0), (0, 0, 2)))
80 atoms (16 cells), images 11.88 A apart: repeat(((2, 0, 2), (0, 2, 2), (-2, 0, 2)))
120 atoms (24 cells), images 12.60 A apart: repeat(((2, 1, 2), (-2, -1, 2), (2, -2, 1)))
160 atoms (32 cells), images 14.55 A apart: repeat(((2, 2, 2), (-2, 2, -2), (-2, -2, 2)))
200 atoms (40 cells), images 15.71 A apart: repeat(((1, 2, 3), (-1, 2, -3), (-3, -2, 1)))
240 atoms (48 cells), images 16.80 A apart: repeat(((0, 4, 0), (0, 0, 4), (3, 2, 2)))
280 atoms (56 cells), images 17.32 A apart: repeat(((0, 4, 1), (-4, 0, -1), (1, 1, 4)))
320 atoms (64 cells), images 18.31 A apart: repeat(((1, -3, 3), (3, 3, -1), (-3, 1, 3)))
```

Each line beats all smaller cells. `whole` keeps only sizes in which one eighth of the Zr is a whole number. Use one with:

```python
large = crystal.repeat(s.matrix)
```

These cells are often skewed. Use a plain `repeat(4)` when you need a cubic box, for example to cut a surface. A slab is repeated
in its plane only.

## Strain

```python
stretched = crystal.repeat(3).strain(0.01)               # 1 % longer in all directions
film = made.strain(-0.02)                                # a slab is strained in its plane only
print(stretched.parent.atoms.cell.lengths().round(3), film.parent.atoms.cell.lengths().round(3))
```

```text
[12.726 12.726 12.726] [ 8.232  8.232 30.5  ]
```

Give three numbers for a different strain along each cell vector. The thickness of a strained slab does not change by itself, so
relax it.

## Partly occupied sites

A CIF file can have sites that are shared by several elements or partly empty. When it is read, each such site is filled with one
element, and a warning gives the occupancies. Make a supercell and call `fill_occupancies`:

```python
mixed = Builder.from_file("BZY20.cif").repeat(5).fill_occupancies()
print(mixed.validate())
```

```text
status: feasible
selectable sites: {'Y': 125, 'V_O': 375}
defects: {'Y': 25, 'V_O': 12}, formal charge: -1
- the cell is not charge neutral
- occupancy 0.8 Zr + 0.2 Y became 0.8 Zr + 0.2 Y on 125 sites
- occupancy 0.967 O became 0.968 O on 375 sites
```

- Numbers are rounded to whole atoms. A cell in which an occupancy changes by more than `tolerance=0.02` is refused as too small.
- Rounding, or an incomplete file, can leave a charge. `fill_occupancies(vacancies=False).compensate(...)` sets only the dopants from the
  file and balances the charge.
- Sites less than 1 Å apart, such as split proton positions, are refused.

## Oxidation states

Elements with one usual oxidation state are known. For others, such as transition metals, you have to state it when
charge matters:

```python
ceria = Builder.from_file("CeO2.cif", oxidation_states={"Ce": 4})
```

The known values are in `atomosaic.chemistry.OXIDATION_STATES`. Your values take precedence.
