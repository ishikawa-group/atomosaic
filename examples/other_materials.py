"""Tutorial 4. The same steps for other crystals: oxides, a nitride, an alloy and a layered cathode."""
from ase.build import bulk
from ase.spacegroup import crystal

from atomosaic import Builder, Region

ceria = crystal(["Ce", "O"], [(0, 0, 0), (0.25, 0.25, 0.25)], spacegroup=225, cellpar=[5.41] * 3 + [90] * 3)
rutile = crystal(["Ti", "O"], [(0, 0, 0), (0.305, 0.305, 0)], spacegroup=136, cellpar=[4.594, 4.594, 2.959, 90, 90, 90])
gan = crystal(["Ga", "N"], [(1 / 3, 2 / 3, 0), (1 / 3, 2 / 3, 0.377)], spacegroup=186, cellpar=[3.189, 3.189, 5.185, 90, 90, 120])
cathode = crystal(["Li", "Ni", "O"], [(0, 0, 0.5), (0, 0, 0), (0, 0, 0.258)], spacegroup=166, cellpar=[2.88, 2.88, 14.2, 90, 90, 120])


def show(title, model):
    c = model.generate(3, seed=1)[0]
    print(f"{title}: {c.counts}, formal charge {'not checked' if c.charge is None else c.charge}, {len(c.atoms())} atoms")


# Look at the possible surfaces first. Several planes of CeO2(111) are pure oxygen.
start = Builder(ceria, oxidation_states={"Ce": 4})
print("CeO2(111) terminations")
for t in start.terminations((1, 1, 1)):
    print("  ", t)
slab = start.surface((1, 1, 1), top="O", termination=2, planes=9, repeat_xy=(2, 2))
show("Gd in the outer two Ce layers of CeO2(111)", slab.substitute("Ce", "Gd", count=4, region=Region.layers("Ce", [1, 2])).compensate())

# A donor needs vacancies on a cation site.
tio2 = Builder(rutile, oxidation_states={"Ti": 4, "Nb": 5}).repeat(3)
show("Nb-doped TiO2 with Ti vacancies", tio2.substitute("Ti", "Nb", count=4).compensate(vacancy="Ti"))
show("Mg-doped GaN with N vacancies", Builder(gan).repeat((4, 4, 2)).substitute("Ga", "Mg", count=3).compensate(vacancy="N"))

# Charge is not used for a metal.
alloy = Builder(bulk("Pt", cubic=True)).repeat(3).substitute("Pt", "Ni", fraction="1/4")
show("Pt3Ni without Ni-Ni neighbours", alloy.exclude_neighbors("Ni", "Ni"))

# Exchange Li and Ni in a layered cathode.
mixed = Builder(cathode, oxidation_states={"Ni": 3}).repeat((4, 4, 1))
show("LiNiO2 with two Li/Ni exchanges", mixed.substitute("Li", "Ni", count=2, antisite=True).substitute("Ni", "Li", count=2, antisite=True))
