"""Bulk and surface building for crystals other than BaZrO3.

Charge, composition and bond lengths are recomputed from the finished atoms.
"""
import warnings

import numpy as np
import pytest
from ase.build import bulk
from ase.geometry import get_distances
from ase.spacegroup import crystal

from atomosaic import Builder, Region


def make(symbols, basis, group, cell):
    return crystal(symbols, basis, spacegroup=group, cellpar=cell)


CUBIC = [90] * 3
CRYSTALS = {
    "MgO": bulk("MgO", "rocksalt", a=4.21, cubic=True),
    "SrTiO3": make(["Sr", "Ti", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0)], 221, [3.905] * 3 + CUBIC),
    "CeO2": make(["Ce", "O"], [(0, 0, 0), (.25, .25, .25)], 225, [5.41] * 3 + CUBIC),
    "TiO2": make(["Ti", "O"], [(0, 0, 0), (.305, .305, 0)], 136, [4.594, 4.594, 2.959, *CUBIC]),
    "Al2O3": make(["Al", "O"], [(0, 0, .352), (.306, 0, .25)], 167, [4.759, 4.759, 12.991, 90, 90, 120]),
    "GaN": make(["Ga", "N"], [(1 / 3, 2 / 3, 0), (1 / 3, 2 / 3, .377)], 186, [3.189, 3.189, 5.185, 90, 90, 120]),
    "CaF2": make(["Ca", "F"], [(0, 0, 0), (.25, .25, .25)], 225, [5.46] * 3 + CUBIC),
    "CsPbI3": make(["Cs", "Pb", "I"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0)], 221, [6.29] * 3 + CUBIC),
    "LiCoO2": make(["Li", "Co", "O"], [(0, 0, .5), (0, 0, 0), (0, 0, .2605)], 166, [2.816, 2.816, 14.05, 90, 90, 120]),
    "m-ZrO2": make(["Zr", "O", "O"], [(.2754, .0395, .2083), (.07, .3317, .3447), (.4496, .7569, .4792)], 14, [5.15, 5.212, 5.317, 90, 99.23, 90]),
    "Si": bulk("Si", cubic=True),
    "Pt": bulk("Pt", cubic=True),
}
CHARGE = {"Mg": 2, "Al": 3, "O": -2, "H": 1, "Ce": 4, "Gd": 3, "Ti": 4, "Nb": 5, "Ga": 3, "N": -3, "Ca": 2, "Na": 1, "F": -1, "Li": 1, "Co": 3, "Zr": 4, "Y": 3}


def shortest(atoms):
    d = get_distances(atoms.positions, atoms.positions, cell=atoms.cell, pbc=atoms.pbc)[1]
    return d[d > 1e-6].min()


def ratio(atoms):
    return {s: n / len(atoms) for s, n in atoms.symbols.formula.count().items()}


@pytest.mark.parametrize("name, repeat, host, dopant, count, options", [
    ("CeO2", 2, "Ce", "Gd", 4, {"hydration": "1/2"}),
    ("m-ZrO2", 2, "Zr", "Y", 4, {"hydration": 1}),
    ("Al2O3", (2, 2, 1), "Al", "Mg", 4, {"hydration": "1/2"}),
    ("MgO", 2, "Mg", "Al", 2, {"vacancy": "Mg"}),
    ("TiO2", 3, "Ti", "Nb", 4, {"vacancy": "Ti"}),
    ("GaN", (4, 4, 2), "Ga", "Mg", 3, {"vacancy": "N"}),
    ("CaF2", 2, "Ca", "Na", 2, {"vacancy": "F"}),
])
def test_charge_is_balanced_in_the_finished_atoms(name, repeat, host, dopant, count, options):
    model = Builder(CRYSTALS[name], oxidation_states=CHARGE).repeat(repeat).substitute(host, dopant, count=count).compensate(**options)
    pool = model.generate(3, seed=1)
    assert len(pool) == 3 and pool[0].charge == 0
    for c in pool:
        assert sum(CHARGE[s] for s in c.atoms().get_chemical_symbols()) == 0
        assert (c.atoms().symbols == dopant).sum() == count


MILLER = {"MgO": [(0, 0, 1), (1, 1, 0), (1, 1, 1)], "SrTiO3": [(0, 0, 1), (1, 1, 0)], "CeO2": [(1, 1, 1)], "TiO2": [(1, 1, 0), (1, 0, 1)],
          "Al2O3": [(0, 0, 1)], "GaN": [(0, 0, 1), (1, 0, 0)], "CsPbI3": [(0, 0, 1)], "LiCoO2": [(0, 0, 1), (1, 0, 4)],
          "m-ZrO2": [(1, 1, 1), (-1, 1, 1)], "Si": [(1, 1, 1)], "Pt": [(1, 1, 1), (2, 1, 1)]}


@pytest.mark.parametrize("name, miller", [(n, m) for n, all_ in MILLER.items() for m in all_])
def test_every_termination_gives_a_sound_slab(name, miller):
    parent = CRYSTALS[name]
    for t in Builder(parent).terminations(miller):
        planes = next(p for p in t.stoichiometric if p >= 3)
        slab = Builder(parent).surface(miller, top=t.top, planes=planes, termination=t.number)
        assert ratio(slab.parent.atoms) == pytest.approx(ratio(parent)) and not any("composition" in x for x in slab.remarks)
        if len(slab.parent) > 3 * len(set(parent.symbols)):
            assert shortest(slab.parent.atoms) == pytest.approx(shortest(parent.repeat(2)), abs=1e-3)
        top = slab.parent.atoms[slab.parent.depth() < 0.15].symbols
        assert set(top) <= set(Builder(parent).parent.symbols) and slab.parent.surface


def test_known_stable_terminations_are_found():
    """O-Ce-O trilayers of CeO2(111) and the bridging-oxygen face of rutile (110): whole and symmetric every 3 planes."""
    for name, miller in (("CeO2", (1, 1, 1)), ("TiO2", (1, 1, 0))):
        both = [t for t in Builder(CRYSTALS[name]).terminations(miller) if set(t.stoichiometric) & set(t.symmetric)]
        assert len(both) == 1 and both[0].top == "O" and both[0].stoichiometric == both[0].symmetric == (3, 6, 9, 12)


def test_choices_that_need_the_user_are_not_made_silently():
    with pytest.raises(ValueError, match="2 different O planes"):
        Builder(CRYSTALS["CeO2"]).surface((1, 1, 1), top="O", planes=6)
    with pytest.raises(ValueError, match="Possible"):
        Builder(CRYSTALS["CeO2"]).surface((1, 1, 1), top="Ce", planes=6, termination=2)
    odd = Builder(CRYSTALS["SrTiO3"]).surface((0, 0, 1), top="SrO", planes=5, repeat_xy=(2, 2)).substitute("Ti", "Zr", count=1)
    assert "not the bulk composition" in str(odd.validate()) and odd.validate().status == "feasible"
    for primitive in (bulk("Fe"), bulk("Si"), bulk("MgO", "rocksalt", a=4.21)):
        with pytest.raises(ValueError, match="primitive cell"):
            Builder(primitive).surface((1, 1, 0), top=primitive.get_chemical_formula(), planes=4)
    iron = Builder(bulk("Fe")).conventional().surface((1, 1, 0), top="Fe", planes=4)
    assert np.diff(np.unique(iron.parent.heights.round(4))) == pytest.approx(2.87 / np.sqrt(2), abs=0.01)
    with pytest.raises(ValueError, match="donor.*cation"):
        Builder(CRYSTALS["TiO2"], oxidation_states=CHARGE).repeat(2).substitute("Ti", "Nb", count=2).compensate().validate(strict=True)
    with pytest.raises(ValueError, match="only supported together with oxygen"):
        Builder(CRYSTALS["MgO"]).compensate(hydration=1, vacancy="Mg")


def test_layers_pairs_and_neighbours_on_other_surfaces():
    cases = [("CeO2", (1, 1, 1), "O", 9, 2, "Ce", "Gd"), ("TiO2", (1, 1, 0), "O", 9, 2, "Ti", "Zr"), ("Pt", (1, 1, 1), "Pt", 5, 1, "Pt", "Ni"),
             ("SrTiO3", (0, 0, 1), "TiO2", 6, None, "Ti", "Zr")]
    for name, miller, top, planes, number, host, dopant in cases:
        b = Builder(CRYSTALS[name]).surface(miller, top=top, planes=planes, repeat_xy=(2, 2), termination=number)
        b.substitute(host, dopant, count=3).neighbor_pairs(dopant, dopant, min=1)
        for p in b.pairs(2, dopant, Region.layers(host, [2]), Region.layers(host, [1]), seed=3):
            assert p.difference() == {p.start_site: (dopant, host), p.end_site: (host, dopant)}
            assert p.start_site in b.parent.layers(host)[1] and p.end_site in b.parent.layers(host)[0]


def test_several_vacancies_and_antisites():
    c = Builder(CRYSTALS["MgO"]).repeat(2).vacancies(2).vacancies(2, element="Mg").exclude_neighbors("V_O", "V_Mg").generate(2)[1]
    assert c.charge == 0 and c.counts == {"V_Mg": 2, "V_O": 2} and ratio(c.atoms()) == {"Mg": .5, "O": .5}
    assert c.parent.distances[np.ix_(c.sites("V_O"), c.sites("V_Mg"))].min() > 2.2
    lone = Builder(CRYSTALS["CsPbI3"]).repeat(2).vacancies(1, element="I")
    assert lone.validate().status == "feasible"
    b = Builder(CRYSTALS["LiCoO2"], oxidation_states=CHARGE).repeat((3, 3, 1))
    with pytest.raises(ValueError, match="antisite=True"):
        b.substitute("Li", "Co", count=2)
    c = b.substitute("Li", "Co", count=2, antisite=True).substitute("Co", "Li", count=2, antisite=True).generate(1)[0]
    assert c.charge == 0 and ratio(c.atoms()) == pytest.approx(ratio(CRYSTALS["LiCoO2"]))
    assert {b.parent.symbols[i] for i in c.sites("Co")} == {"Li"}


def test_repeat_by_one_number():
    assert len(Builder(CRYSTALS["MgO"]).repeat(2).parent) == 64
    assert len(Builder(CRYSTALS["SrTiO3"]).surface((0, 0, 1), top="SrO", planes=4).repeat(2).parent) == 40


@pytest.mark.parametrize("name", list(CRYSTALS))
def test_distances_agree_with_ase(name):
    from ase.geometry import get_distances

    for parent in (Builder(CRYSTALS[name]).repeat((2, 1, 2)).parent, *[Builder(CRYSTALS[name]).surface(m, top=t.top, planes=3, termination=t.number).parent
                                                                      for m in MILLER.get(name, [])[:1] for t in Builder(CRYSTALS[name]).terminations(m)[:1]]):
        a = parent.atoms
        assert np.allclose(parent.distances, get_distances(a.positions, a.positions, cell=a.cell, pbc=a.pbc)[1], atol=1e-9)


def test_partly_occupied_sites_are_reported(tmp_path):
    head = "data_x\n" + "".join(f"_cell_length_{a} 4.2\n" for a in "abc") + "".join(f"_cell_angle_{a} 90\n" for a in ("alpha", "beta", "gamma"))
    head += "_symmetry_space_group_name_H-M 'P m -3 m'\nloop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n_atom_site_occupancy\n"
    (tmp_path / "mixed.cif").write_text(head + "Ba1 Ba 0 0 0 1\nZr1 Zr 0.5 0.5 0.5 0.8\nY1 Y 0.5 0.5 0.5 0.2\nO1 O 0.5 0.5 0 1\n")
    with pytest.warns(UserWarning, match="0.8 Zr.*0.2 Y"):
        Builder.from_file(tmp_path / "mixed.cif")
    (tmp_path / "full.cif").write_text(head + "Ba1 Ba 0 0 0 1\nZr1 Zr 0.5 0.5 0.5 1\nO1 O 0.5 0.5 0 1\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        made = Builder.from_file(tmp_path / "full.cif")
    assert str(tmp_path) not in str(made.recipe)  # recipes are shared, so they hold no folder names
