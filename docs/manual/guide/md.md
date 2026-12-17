# Molecular dynamics

## GPUMD

```python
from pathlib import Path
from atomosaic import Builder, Region, read_run

slab = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="BaO", planes=8, repeat_xy=(3, 3))
slab.substitute("Zr", "Y", count=4).compensate(hydration=0.5)
pool = slab.generate(2, seed=1)
folder = pool.export("gpumd", format="gpumd", fixed=Region.depth(0, 3, side="bottom"))
print(*(folder / "structures/config_0001/model.xyz").read_text().splitlines()[1:4], sep="\n")
```

```text
pbc="T T F" Lattice="12.6000000000 0.0000000000 0.0000000000 0.0000000000 12.6000000000 0.0000000000 0.0000000000 0.0000000000 34.7000000000" Properties=species:S:1:pos:R:3:group:I:1
Y 2.1000000000 2.1000000000 10.0000000000 0
O 0.0000000000 2.1000000000 10.0000000000 0
```

Each structure gets its own folder with a `model.xyz`, so you can add `run.in` and the potential there. With `fixed`, group 0
holds the fixed atoms and group 1 all others. Put `fix 0` in `run.in` before each run.

Write all atoms to the trajectory:

```text
dump_xyz 1000 dump.xyz
```

## LAMMPS

```python
order = ["Ba", "Zr", "Y", "O", "H"]
folder_lammps = pool.export("lammps", format="lammps", type_order=order, fixed=Region.depth(0, 3, side="bottom"))
print(*(folder_lammps / "structures/config_0001.in").read_text().splitlines()[:5], sep="\n")
```

```text
# Types: 1 = Ba, 2 = Zr, 3 = Y, 4 = O, 5 = H. Your potential must use the same order.
units metal
atom_style atomic
boundary p p p  # the slab has vacuum along z
read_data config_0001.data
```

- `type_order` gives the elements of types 1, 2, 3 ... **It must match your potential.** It may hold elements that a structure does
  not contain. Without it the order is alphabetical. All files of one export use the same order.
- The `.in` file reads the data file and defines the groups `fixed` and `free`. Add your potential and run commands.
- LAMMPS needs the first cell vector along x, so the structure can be turned. Distances do not change.
- Atoms have no charges in the data file (`atom_style atomic`).

Write a trajectory that contains the atom IDs:

```text
dump 1 all custom 1000 dump.lammpstrj id type x y z
```

## Read the trajectory

Trajectory files do not contain site IDs. `read_run` puts them back, with the help of the export folder. Here the starting
structure stands in for a trajectory:

```python
run = read_run(folder / "structures/config_0001/model.xyz", folder, "config_0001")
print(len(run), "frame;", run.proton_hosts())
```

```text
1 frame; [[49 64]]
```

- `run[k]` is an ASE structure with `site_id` and `host_id`, so you can follow a dopant or a layer through time.
- `proton_hosts()` gives the site ID of the nearest oxygen for every proton in every frame. A change means that the proton moved
  to another oxygen. Near the middle of a jump the nearest oxygen can switch back and forth.
- `view(run)` plays up to 100 frames.

`read_run` refuses a trajectory with missing atoms or another order of elements. It cannot notice a file of another structure with
the same elements in the same order, so keep each trajectory next to its `model.xyz`.

:::{note}
The LAMMPS files were tested with LAMMPS itself. The GPUMD files follow its documentation, but were not yet run in GPUMD.
:::
