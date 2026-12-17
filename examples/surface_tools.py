"""Tutorial 5. Surface tools: terminations, turned cells, equal faces, adsorbates and fixed layers."""
import sys
from pathlib import Path

from ase.build import bulk
from ase.spacegroup import crystal

from atomosaic import Builder, Region, view

out = Path(sys.argv[1] if len(sys.argv) > 1 else "surface_tools_results")
perovskite = crystal(["Ba", "Zr", "O"], [(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)], spacegroup=221, cellpar=[4.2] * 3 + [90] * 3)

# Which (001) and (110) faces exist, and are they polar?
for miller in ((0, 0, 1), (1, 1, 0)):
    print(miller, *Builder(perovskite).terminations(miller), sep="\n  ")

# Y and vacancies on both faces of a symmetric ZrO2-terminated slab. The lowest layers stay fixed in the files.
outer = Region.layers("Zr", [1]) | Region.layers("Zr", [1], side="bottom")
slab = Builder(perovskite).surface((0, 0, 1), top="ZrO2", planes=9, repeat_xy=((2, 2), (-2, 2)))
slab.substitute("Zr", "Y", count=4, region=outer).compensate().equal_faces()
pool = slab.generate(5, seed=1)
print("\nequal faces:", len(pool), "structures,", pool[0].counts)

# Split water on surface Y, one-sided, with the bottom 6 angstrom fixed.
wet = Builder(perovskite).surface((0, 0, 1), top="ZrO2", planes=8, repeat_xy=(3, 3))
wet.substitute("Zr", "Y", count=2, region=Region.layers("Zr", [1])).compensate()
wet.adsorb("H2O", on="Y", count=1, split_water=True)
pool = wet.generate(5, seed=1)
pool.export(out / "split_water", format="vasp", fixed=Region.depth(0, 6, side="bottom"))
print("split water:", len(pool), "structures,", pool[0].counts)
print("Viewer page:", view(pool[0], path=out / "split_water.html", open_browser=False))

# CO on the different sites of Pt(111).
for site in ("atop", "bridge", "hollow"):
    metal = Builder(bulk("Pt", cubic=True)).surface((1, 1, 1), top="Pt", planes=4).adsorb("CO", on="Pt", site=site, count=1)
    pool = metal.generate(10, seed=1)
    print(f"CO on Pt(111), {site}: {len(pool)} different by symmetry")
