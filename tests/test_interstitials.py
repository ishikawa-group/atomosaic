"""Interstitial sites, checked against known crystal geometry, and the newer regions."""
import numpy as np
import pytest
from ase.geometry import get_distances
from ase.build import bulk
from ase.io import read

from atomosaic import Builder, Region, amorphous_box, relax, view
from conftest import perovskite, slab
from test_general import CRYSTALS
from test_relax import Springs


def near(atoms, points):
    return get_distances(points, atoms.positions, cell=atoms.cell, pbc=atoms.pbc)[1]


def empties(b):
    p = b.parent
    return p.atoms.positions[p.symbols == "X"], p.atoms[p.symbols != "X"]


def test_fcc_voids():
    a = 3.92
    b = Builder(bulk("Pt", cubic=True, a=a))
    points, solid = empties(b.add_empty_sites(min_distance_A=1.6))
    closest = np.sort(near(solid, points).min(axis=1))
    assert len(points) == 12  # 8 tetrahedral and 4 octahedral per cubic cell
    assert closest == pytest.approx([a * 3 ** .5 / 4] * 8 + [a / 2] * 4)
    assert len(empties(b.add_empty_sites(min_distance_A=1.9))[0]) == 4
    with pytest.raises(ValueError, match="no void"):
        b.add_empty_sites(min_distance_A=3)


def test_fluorite_void_and_supercell_agree():
    """The large void of fluorite is the empty cube centre, 4 per cell."""
    b = Builder(CRYSTALS["CeO2"])
    assert len(empties(b.add_empty_sites(min_distance_A=2.2))[0]) == 4
    assert len(empties(b.repeat(2).add_empty_sites(min_distance_A=2.2))[0]) == 32
    assert len(empties(b.add_empty_sites(min_distance_A=2.2).repeat(2))[0]) == 32


def test_oxygen_interstitials_balance_a_donor_free_crystal(tmp_path):
    b = Builder(CRYSTALS["CeO2"], oxidation_states={"Ce": 4}).repeat(2).add_empty_sites(min_distance_A=2.2)
    b.interstitials("O", 2).vacancies(2, element="O").min_distance("O", "V_O", 4.0)  # separated Frenkel pairs
    pool = b.generate(4, seed=1)
    assert len(pool) == 4
    for c in pool:
        a = c.atoms()
        assert c.charge == 0 and c.counts == {"O": 2, "V_O": 2}
        assert a.get_chemical_formula() == "Ce32O64" and "X" not in a.symbols
        assert all(b.parent.distances[i, j] >= 4 for i in c.sites("O") for j in c.sites("V_O"))
        gap = near(a, a.positions)
        assert gap[gap > 1e-6].min() > 2.0
    folder = pool.export(tmp_path / "out", format="vasp")
    assert len(read(next((folder / "structures").iterdir()))) == 96


def test_charged_interstitial_and_acceptor():
    """Li+ between the atoms balances Al3+ on Si4+, the usual pair in quartz."""
    b = Builder(CRYSTALS["MgO"]).repeat(2).add_empty_sites()
    b.interstitials("Li", 1)
    assert b.generate(1)[0].charge == 1
    both = Builder(perovskite()).repeat(2).add_empty_sites(min_distance_A=1.2)
    both.substitute("Zr", "Y", count=1).interstitials("Li", 1)
    assert both.generate(1)[0].charge == 0


def test_hydrogen_in_a_metal_but_not_in_an_oxide():
    b = Builder(bulk("Pd", cubic=True)).repeat(2).add_empty_sites(min_distance_A=1.9).interstitials("H", 4).exclude_neighbors("H", "H")
    c = b.generate(1)[0]
    a = c.atoms()
    assert a.get_chemical_formula() == "H4Pd32" and (a.arrays["site_id"] >= 0).all()
    assert near(a, a.positions[a.symbols == "H"])[:, a.symbols == "Pd"].min(axis=1) == pytest.approx([3.89 / 2] * 4)
    with pytest.raises(ValueError, match="proton on oxygen"):
        Builder(perovskite()).add_empty_sites().interstitials("H", 1)


def test_count_of_different_places_by_symmetry():
    b = Builder(bulk("Pt", cubic=True)).repeat(2).add_empty_sites().interstitials("C", 1)
    structures, copies, total = b.enumerate()
    assert total == 96 and sorted(copies) == [32, 64]


def test_given_points_slab_depth_and_order_of_steps():
    b = slab((2, 2))
    top = b.parent.atoms.positions[:, 2].max()
    made = b.add_empty_sites([(1.0, 1.0, top + 1.5)])
    assert made.parent.depth()[-1] == pytest.approx(-1.5)
    assert made.parent.depth().tolist()[:-1] == pytest.approx(b.parent.depth().tolist())
    inner, _ = empties(b.add_empty_sites(min_distance_A=1.4))
    assert inner[:, 2].max() < top
    with pytest.raises(ValueError, match="only 0.00 A"):
        b.add_empty_sites([b.parent.atoms.positions[3]])
    with pytest.raises(ValueError, match="before add_empty_sites"):
        Builder(perovskite()).add_empty_sites().surface((0, 0, 1), top="BaO", planes=4)
    with pytest.raises(ValueError, match="first"):
        b.interstitials("Li", 1)


def test_between_and_around():
    p = Builder(perovskite()).repeat(4).parent
    f = p.atoms.get_scaled_positions()[:, 2] % 1
    assert Region.between(0.3, 0.6).sites(p) == set(np.flatnonzero((f > 0.3 - 1e-6) & (f < 0.6 + 1e-6)))
    assert Region.between(0.9, 0.1).sites(p) == set(np.flatnonzero((f > 0.9 - 1e-6) | (f < 0.1 + 1e-6)))
    zr = sorted(p.sites("Zr"))[0]
    shell = Region.around([zr], 2.2).sites(p)
    assert len(shell) == 7 and zr in shell and sum(p.symbols[i] == "O" for i in shell) == 6


def test_orientations_change_only_protons():
    pool = slab((3, 3)).substitute("Zr", "Y", count=4).compensate(hydration=1).generate(2)
    many = pool.orientations(5)
    assert len(many) == 10 and len({c.id for c in many}) == 10
    assert len({c.occupancy for c in many}) == 2 and many[0].id == pool[0].id
    for c in many:
        a = c.atoms()
        gap = near(a, a.positions[a.symbols == "H"])
        assert np.sort(gap, axis=1)[:, 1] == pytest.approx([0.98] * 4)
    dry = slab((3, 3)).substitute("Zr", "Y", count=4).compensate().generate(2)
    assert len(dry.orientations(5)) == 2


def test_depth_after_relaxation():
    c = slab((2, 2)).substitute("Zr", "Y", count=2, region=Region.layers("Zr", [1])).compensate(hydration=1).generate(1)[0]
    goal = c.atoms().positions
    goal[np.array(c.atoms().symbols == "Y")] -= [0, 0, 0.4]
    r = relax(c, Springs(goal), fmax=0.001, steps=500)
    before = c.parent.depth()
    assert r.depth("Y") == pytest.approx({i: before[i] + 0.4 for i in c.sites("Y")}, abs=1e-2)
    assert set(r.depth("H")) == set(c.sites("H"))


def test_amorphous_box_can_be_viewed(tmp_path):
    box = amorphous_box("SiO2", density_g_cm3=2.2, n_atoms=60, seed=1)
    assert "60 atoms" in view(box, path=tmp_path / "a.html", open_browser=False).read_text()
