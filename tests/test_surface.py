"""Surface tools, checked from the finished atoms."""
import json

import numpy as np
import pytest
from ase.geometry import get_distances
from ase.io import read

from atomosaic import Builder, Region
from conftest import fluorite, perovskite, slab
from test_general import CHARGE, CRYSTALS

L = lambda *i: Region.layers("Zr", i)
BOTH = lambda *i: Region.layers("Zr", i) | Region.layers("Zr", i, side="bottom")


def gaps(atoms, p, q):
    return get_distances(p, q, cell=atoms.cell, pbc=atoms.pbc)[1]


@pytest.mark.parametrize("name, miller, expected", [
    ("MgO", (0, 0, 1), {False}), ("MgO", (1, 1, 1), {True}), ("GaN", (0, 0, 1), {True}), ("GaN", (1, 0, 0), {False}),
    ("SrTiO3", (0, 0, 1), {False}), ("SrTiO3", (1, 1, 0), {True}), ("CeO2", (0, 0, 1), {True}), ("CeO2", (1, 1, 0), {False}),
    ("CeO2", (1, 1, 1), {True, False}), ("TiO2", (1, 1, 0), {True, False}), ("Pt", (1, 1, 1), {None})])
def test_polarity_agrees_with_textbook_cases(name, miller, expected):
    found = Builder(CRYSTALS[name], oxidation_states=CHARGE | {"Sr": 2}).terminations(miller)
    assert {t.polar for t in found} == expected
    if expected == {True, False}:  # only the whole O-metal-O trilayer is not polar
        assert [t.stoichiometric == t.symmetric for t in found if t.polar is False] == [True]


def test_polar_slab_is_reported():
    b = Builder(CRYSTALS["MgO"]).surface((1, 1, 1), top="O", planes=6, repeat_xy=(2, 2)).substitute("Mg", "Zn", count=1)
    assert "polar" in str(b.validate())
    assert not slab().remarks


def test_turned_cell():
    b = Builder(perovskite()).surface((0, 0, 1), top="BaO", planes=4, repeat_xy=((1, 1), (-1, 1)))
    a = b.parent.atoms
    assert len(a) == 20 and a.cell.lengths()[:2] == pytest.approx([4.2 * 2 ** .5] * 2) and a.cell.angles() == pytest.approx([90] * 3)
    d = gaps(a, a.positions, a.positions)
    assert d[d > 1e-6].min() == pytest.approx(2.1)
    assert len(b.substitute("Zr", "Y", count=1).generate(1)) == 1
    with pytest.raises(ValueError, match="determinant"):
        Builder(perovskite()).surface((0, 0, 1), top="BaO", planes=4, repeat_xy=((1, 1), (1, 1)))


@pytest.mark.parametrize("format", ["vasp", "extxyz"])
def test_fixed_bottom_layers_are_written(tmp_path, format):
    b = slab((3, 3)).substitute("Zr", "Y", count=4).compensate(hydration=0.5)
    deep = Region.depth(0, 5, side="bottom")
    folder = b.generate(2).export(tmp_path / "out", format=format, fixed=deep)
    for row in map(json.loads, open(folder / "manifest.jsonl")):
        atoms = read(folder / row["file"])
        held = set(atoms.constraints[0].index.tolist())
        low = atoms.positions[:, 2] < atoms.positions[:, 2].min() + 5
        assert held == set(np.flatnonzero(low & (np.array(row["site_ids"]) >= 0))) and held
        assert row["fixed_sites"]


def flipped(atoms):
    """The same slab turned over; it must match itself up to an in-plane shift."""
    z = atoms.positions[:, 2]
    return z.min() + z.max() - z


def test_equal_faces_give_equal_faces_and_no_dipole():
    b = slab((4, 4), planes=13).substitute("Zr", "Y", count=8, region=BOTH(1, 2)).compensate(hydration=0.5)
    pool = b.equal_faces().exclude_neighbors("Y", "Y").generate(6, seed=2)
    assert len(pool) == 6
    charge = {"Ba": 2, "Zr": 4, "Y": 3, "O": -2, "H": 1}
    for c in pool:
        a = c.atoms()
        assert c.counts == {"H": 4, "V_O": 2, "Y": 8}
        for s in set(a.symbols):
            z = np.sort(a.positions[a.symbols == s, 2])
            assert np.allclose(z, np.sort(flipped(a)[a.symbols == s]), atol=1e-6)
        q = np.array([charge[s] for s in a.symbols])
        assert abs(q @ (a.positions[:, 2] - a.positions[:, 2].mean())) < 1e-6 * len(a) + abs(q.sum()) * 1e-6
        h = a.positions[a.symbols == "H"]
        assert gaps(a, h, a.positions[a.symbols == "O"]).min(axis=1) == pytest.approx([0.98] * 4)
        assert all(pool[0].parent.distances[i, j] > 5 for i in c.sites("Y") for j in c.sites("Y") if i != j)


def test_equal_faces_exact_solver_and_refusals():
    tight = slab((4, 4), planes=13).substitute("Zr", "Y", count=32, region=BOTH(1, 2)).exclude_neighbors("Y", "Y").equal_faces()
    c = tight.generate(1)[0]
    assert len(c.sites("Y")) == 32
    with pytest.raises(ValueError, match="same region on both sides"):
        slab((3, 3), planes=13).substitute("Zr", "Y", count=2, region=L(1)).equal_faces().validate()
    with pytest.raises(ValueError, match="No operation"):
        slab((3, 3), planes=12).substitute("Zr", "Y", count=2).equal_faces().validate()
    odd = slab((3, 3), planes=13).substitute("Zr", "Y", count=3, region=BOTH(1)).equal_faces().validate()
    assert odd.status == "infeasible"
    with pytest.raises(ValueError, match="single dopant"):
        slab((3, 3), planes=13).substitute("Zr", "Y", count=2).equal_faces().pairs(1, "Y", L(1), L(2))


def platinum(site, species="CO", **options):
    return Builder(CRYSTALS["Pt"]).surface((1, 1, 1), top="Pt", planes=4, repeat_xy=(1, 1)).adsorb(species, "Pt", site=site, **options)


@pytest.mark.parametrize("site, touching", [("atop", 1), ("bridge", 2), ("hollow", 3)])
def test_sites_on_platinum(site, touching):
    pool = platinum(site, count=1).generate(4, seed=1)
    assert len(pool)
    for c in pool:
        a = c.atoms()
        carbon, oxygen = (a.positions[a.symbols == s] for s in "CO")
        d = np.sort(gaps(a, carbon, a.positions[a.symbols == "Pt"])[0])
        assert np.ptp(d[:touching]) < 1e-3 and d[touching] > d[0] + 0.3 and 1.8 < d[0] < 2.4
        assert oxygen[0, 2] > carbon[0, 2] + 1 and carbon[0, 2] > a.positions[a.symbols == "Pt", 2].max()
        assert c.counts == {"CO*": 1} and len(c.adsorbates[0].sites) == touching


def test_number_of_different_sites():
    """Pt(111) has one atop and one bridge site by symmetry, and two hollows (fcc and hcp)."""
    count = lambda site: platinum(site, "H", count=1).generate(5, seed=1, unique=True)
    assert len(count("atop")) == 1 and len(count("bridge")) == 1
    hollow = count("hollow")
    assert len(hollow) == 2 and "does not prove" in hollow.stopped


def test_square_lattice_hollow():
    b = Builder(CRYSTALS["MgO"]).surface((0, 0, 1), top="MgO", planes=4, repeat_xy=(2, 2)).adsorb("H2O", "Mg", site="hollow", count=1, height_A=2.5)
    assert len(b.generate(1)[0].adsorbates[0].sites) == 4


def test_coverage_side_and_contacts():
    top = slab().adsorb("H2O", "Ba", coverage="1/4")
    c = top.generate(3, seed=5)[2]
    a = c.atoms()
    assert c.counts == {"H2O*": 5} and len(a) == 615
    water = a.arrays["adsorbate"] > 0
    assert a.positions[water, 2].min() > a.positions[~water, 2].max()
    for k in range(1, 6):
        mine, others = a.arrays["adsorbate"] == k, (a.arrays["adsorbate"] != k) & water
        assert gaps(a, a.positions[mine], a.positions[others]).min() >= 1.5
    low = slab().adsorb("H2O", "Zr", count=2, side="bottom").generate(1)[0].atoms()
    water = low.arrays["adsorbate"] > 0
    assert low.positions[water, 2].max() < low.positions[~water, 2].min()
    with pytest.raises(ValueError, match="not a whole number"):
        slab().adsorb("H2O", "Ba", coverage=0.33)


def test_split_water_on_doped_surface_and_dopant_anchor(tmp_path):
    base = lambda: Builder(perovskite()).surface((0, 0, 1), top="ZrO2", planes=7, repeat_xy=(3, 3)).substitute("Zr", "Y", count=4, region=L(1)).compensate()
    c = base().adsorb("H2O", on="Y", count=2, split_water=True).generate(2, seed=1)[0]
    a = c.atoms()
    ads = a.arrays["adsorbate"]
    assert (ads > 0).sum() == 6 and c.charge == 0
    for k in (1, 2):
        part = a[ads == k]
        assert sorted(part.symbols) == ["H", "H", "O"]
        hydroxyl = part.positions[part.symbols == "O"][0]
        rest = a[ads != k]
        near = int(np.argmin(gaps(a, [hydroxyl], rest.positions)[0]))
        assert rest[near].symbol == "Y"
        lattice = gaps(a, part.positions[part.symbols == "H"], a.positions[(ads == 0) & (a.symbols == "O")]).min(axis=1)
        assert sorted(lattice)[0] == pytest.approx(0.98) and sorted(lattice)[1] > 1.5
    folder = base().adsorb("H2O", on="Y", count=2).generate(2).export(tmp_path / "wet")
    row = json.loads(open(folder / "manifest.jsonl").readline())
    assert len(row["adsorbates"]) == 2 and "adsorbate" in read(folder / row["file"]).arrays
    assert set(a["sites"][0] for a in row["adsorbates"]) <= set(row["occupancy"]["Y"])


def test_adsorbates_on_both_faces_and_in_pairs():
    b = slab((3, 3), planes=13).substitute("Zr", "Y", count=2, region=BOTH(1)).equal_faces().adsorb("H2O", "Ba", count=4)
    a = b.generate(1)[0].atoms()
    water = a.arrays["adsorbate"] > 0
    middle = (a.positions[~water, 2].min() + a.positions[~water, 2].max()) / 2
    height = np.sort(np.abs(a.positions[water, 2] - middle))
    assert (a.positions[water, 2] > middle).sum() == 6 and np.allclose(height[::2], height[1::2], atol=1e-6)
    p = slab().substitute("Zr", "Y", count=12, region=L(1, 2, 3)).adsorb("H2O", "Ba", count=2).pairs(2, "Y", L(3), L(1), seed=1)[0]
    assert len(p.difference()) == 2 and len(p.start.atoms()) == 606


def test_crowded_or_hidden_sites_stop_with_a_reason():
    none = slab((2, 2)).adsorb("H2O", "Zr", count=1, depth_A=3.0).generate(1)
    assert len(none) == 0 and "no room" in none.stopped
    bad = slab((2, 2))
    for call in (lambda: bad.adsorb("CO", "Ba"), lambda: bad.adsorb("CO", "Ba", count=1, site="side"), lambda: bad.adsorb("CO", "Ba", count=1, split_water=True)):
        with pytest.raises(ValueError):
            call()


def test_lost_molecule_is_noticed():
    from test_relax import Springs
    from atomosaic import relax
    c = slab((2, 2)).adsorb("H2O", "Ba", count=1).generate(1)[0]
    target = c.atoms().positions
    assert relax(c, Springs(target)).intact
    away = target + np.where(c.atoms().arrays["adsorbate"] > 0, 3.0, 0)[:, None] * [0, 0, 1]
    r = relax(c, Springs(away), fmax=0.01)
    assert r.desorbed == [1] and not r.intact and not r.moved_protons


def test_site_numbers_do_not_depend_on_rounding(monkeypatch):
    """Another processor rounds and sorts equal heights differently. The numbers of the sites must stay the same."""
    import atomosaic.surface as module
    cells = [(perovskite(), (0, 0, 1), "BaO"), (perovskite(), (1, 1, 0), "O"), (fluorite(), (1, 1, 1), None)]
    original = module.ase_surface

    def build(noise):
        rng = np.random.default_rng(noise)

        def shaken(*args, **options):
            atoms = original(*args, **options)
            atoms.positions[:, 2] += noise and rng.uniform(-1e-12, 1e-12, len(atoms))
            return atoms
        monkeypatch.setattr(module, "ase_surface", shaken)
        out = []
        for cell, miller, top in cells:
            b = Builder(cell)
            chosen = None if top else b.terminations(miller)[0]
            options = {"top": top} if top else {"top": chosen.top, "termination": chosen.number}
            out.append(b.surface(miller, planes=7, repeat_xy=(2, 2), **options).parent.atoms)
        return out
    for noise in (1, 2, 3):
        for a, b in zip(build(0), build(noise)):
            assert a.get_chemical_symbols() == b.get_chemical_symbols() and np.allclose(a.positions, b.positions, atol=1e-9)
