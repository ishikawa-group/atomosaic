"""Tutorial 3. Y and compensating vacancies near one boundary of a ZrO2 bicrystal.

The structures have the distribution you ask for. They say nothing about whether
Y would really segregate there.
"""
import sys
from pathlib import Path

from atomosaic import Builder, Region, view

source = sys.argv[1] if len(sys.argv) > 1 else "ysz_bicrystal.extxyz"  # made by make_ysz_bicrystal.py
out = Path(sys.argv[2] if len(sys.argv) > 2 else "ysz_boundary_results")

# A periodic bicrystal has two boundaries: here at 0.5 and at 0 (= 1) along the third axis.
middle, edge = Region.near_plane(0.5, 5.0), Region.near_plane(0.0, 5.0)


def recipe(region):
    model = Builder.from_file(source).substitute("Zr", "Y", count=8, region=region)
    # Neighbour shells are not well defined at a boundary, so distances are used.
    return model.compensate(region=region).min_distance("V_O", "V_O", 3.0)


for name, region in (("boundary at 0.5", middle), ("boundary at 0", edge), ("grain interior", ~(middle | edge))):
    model = recipe(region)
    pool = model.generate(5, seed=7)
    parent = model.parent
    z = parent.heights / parent.period
    offset = [abs(z[i] - 0.5) * parent.period for c in pool for i in c.sites("Y")]
    print(f"{name}: {len(pool)} structures, {pool[0].counts}, charge {pool[0].charge}, "
          f"Y is {min(offset):.1f}-{max(offset):.1f} A from the middle boundary")
    pool.export(out / name.replace(" ", "_"))

pairs = recipe(Region.everywhere()).pairs(3, "Y", start=~(middle | edge), end=middle, seed=7, match=False)
pairs.export(out / "pairs")
print(f"{len(pairs)} pairs move one Y from the grain interior to the boundary at 0.5")
print("Viewer page:", view(pairs[0], path=out / "pair_1.html", open_browser=False))
