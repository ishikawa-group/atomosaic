"""Tutorial 1. The same Y arrangement in bulk BaZrO3 at three hydration levels."""
import sys
from pathlib import Path

from ase.spacegroup import crystal

from atomosaic import Builder, Region

out = Path(sys.argv[1] if len(sys.argv) > 1 else "bzy_bulk_results")
bulk = crystal(["Ba", "Zr", "O"], [(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)], spacegroup=221, cellpar=[4.2] * 3 + [90] * 3)

# First choose the Y arrangement alone. Change count to make it more or less clustered.
dopants = Builder(bulk).repeat(4).substitute("Zr", "Y", fraction="1/8").neighbor_pairs("Y", "Y", count=2)
y_sites = dopants.generate(1, seed=1)[0].sites("Y")
print("Y sites:", y_sites)

# Then hold Y there and vary only the vacancies and protons.
for hydration in ("0", "1/2", "1"):
    model = Builder(bulk).repeat(4).substitute("Zr", "Y", count=len(y_sites), region=Region.ids(y_sites)).compensate(hydration)
    pool = model.generate(5, seed=1)
    c = pool[0]
    assert all(x.sites("Y") == y_sites for x in pool)
    print(f"hydration {hydration}: {len(pool)} structures, {c.counts}, formal charge {c.charge}, {len(c.atoms())} atoms")
    pool.export(out / f"hydration_{hydration.replace('/', '_')}")
