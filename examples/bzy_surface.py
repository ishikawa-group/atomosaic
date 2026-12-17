"""Tutorial 2. Layer-controlled Y doping at BaZrO3(001), and matched pairs."""
import sys
from pathlib import Path

from ase.spacegroup import crystal

from atomosaic import Builder, Region, view

out = Path(sys.argv[1] if len(sys.argv) > 1 else "bzy_surface_results")
bulk = crystal(["Ba", "Zr", "O"], [(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)], spacegroup=221, cellpar=[4.2] * 3 + [90] * 3)


def recipe(repeat_xy):
    slab = Builder(bulk).surface((0, 0, 1), top="BaO", planes=12, repeat_xy=repeat_xy)
    slab.substitute("Zr", "Y", fraction=0.20, region=Region.layers("Zr", [1, 2, 3]))
    return slab.compensate(hydration=0.5).exclude_neighbors("V_O", "V_O")


print("3 x 3 slab\n", recipe((3, 3)).validate(), "\n", sep="")  # cannot work: 20% of 27 sites is 5.4
model = recipe((5, 4))
print("5 x 4 slab\n", model.validate(), "\n", sep="")

model.generate(10, seed=42).export(out / "pool")
pairs = model.pairs(5, "Y", start=Region.layers("Zr", [3]), end=Region.layers("Zr", [1]), seed=42)
pairs.export(out / "pairs", format="vasp")
for p in pairs:
    print(f"Y moves from site {p.start_site} to {p.end_site}; neighbours before {p.start_neighbors}, after {p.end_neighbors}")
print("Viewer page:", view(pairs[0], path=out / "pair_1.html", open_browser=False))

# The same slab under a random SiO2 layer. Defects stay in the crystal.
coated = Builder(bulk).surface((0, 0, 1), top="BaO", planes=12, repeat_xy=(5, 4)).add_amorphous_layer("SiO2", 12, 2.2, seed=42)
f = coated.filling
print(f"\nSiO2 layer: {f.placed} atoms, {f.density_g_cm3:.3f} g/cm3 (asked {f.target_density_g_cm3})")
print("shortest contacts (A):", f.nearest)
crystal_part = Region.part("crystal")
coated.substitute("Zr", "Y", count=12, region=Region.layers("Zr", [1, 2, 3])).compensate(hydration=0.5, region=crystal_part)
coated.generate(2, seed=42).export(out / "coated")
