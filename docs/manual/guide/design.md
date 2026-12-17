# Design page

The design page builds structures by clicking. Start it from the command line:

```bash
atomosaic design                 # or: atomosaic design POSCAR
```

It opens in the browser and works on your computer only. Nothing is sent to the internet. Press Ctrl-C in the terminal to stop it.

![The design page with a gadolinium-doped cerium oxide surface](../_static/design.jpg)

## Steps

1. **Start.** Open a CIF, POSCAR or XYZ file, or make a crystal: choose its type, then write the elements and lattice constants.
   Nine types are included, such as perovskite, fluorite, rock salt, rutile, wurtzite and the fcc, bcc and hcp metals.
   Any other material can be opened from a file. You can also fill a box with an amorphous material of a given formula and density.
2. **Cell.** Repeat or strain the cell. **Find surfaces** lists slabs without a dipole; click one to cut it.
   A slab can be covered with an amorphous layer.
3. **Change atoms.** There are two ways, and they can be combined:
   - **Select atoms**, click atoms or draw a box around them, then press **Replace** or **Remove**. Hold Alt to rotate while you select.
   - Give a number and an element, and let the program choose the places, in the whole structure, in some layers, among the selected atoms,
     in the crystal or amorphous part, or around a height such as a grain boundary.
4. **Rules.** Balance the charge with vacancies and protons, in the whole structure or only in the place chosen under 3, or keep two species apart.
5. **Save.** Download the structure on the screen as POSCAR or XYZ, or all structures as a zip file for VASP, XYZ, GPUMD or LAMMPS.
   The zip file also holds the recipe and a Python script.

The box at the top says whether the rules can be obeyed, the total charge and the number of each defect. If the rules conflict, it says why.

## Correct and repeat

Each action is listed under **Steps**. Press **×** to remove one, or use **Undo** and **Redo**. If a change to the cell renumbers the
atoms, the sites that you selected by hand are removed from the list, and the page says so.

**Save design** keeps all steps in a file, which **Open design** reads again. **Python script** shows the same work as code,
so you can start by clicking and continue in Python.

## Good to know

- An element with more than one common charge needs a value under **Oxidation states**, for example `Ce=4`. Without it the charge is not checked.
- The lattice constants in the form are only examples. Use your own relaxed values.
- The positions are not relaxed. A new element takes the place of the old one.
- The page is limited to 3000 atoms and 100 structures.
- An amorphous part is only a first guess. See [Amorphous structures](amorphous.md).
- The page does not build grain boundaries. Open a file that has one; a periodic cell has two, see [Interfaces](interfaces.md).
- Interstitials, adsorbates, special quasirandom structures and matched pairs are available in Python only.
