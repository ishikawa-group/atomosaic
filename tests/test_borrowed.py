"""Partly occupied sites, best supercells, electrostatic energy and slab series."""
import itertools
import warnings

import numpy as np
import pytest
from ase.build import bulk
from ase.geometry import minkowski_reduce

from atomosaic import Builder, Region, rerun
from atomosaic.electrostatics import COULOMB, electrostatic_energy, ewald_energy
from atomosaic.supercell import _sublattices
from conftest import fluorite, perovskite, slab

SITES = "Ba1 Ba 0 0 0 1\nZr1 Zr 0.5 0.5 0.5 {zr}\nY1 Y 0.5 0.5 0.5 {y}\nO1 O 0.5 0.5 0 {o}\n"


def cif(path, sites):
    head = "data_x\n" + "".join(f"_cell_length_{a} 4.2\n" for a in "abc") + "".join(f"_cell_angle_{a} 90\n" for a in ("alpha", "beta", "gamma"))
    head += "_symmetry_space_group_name_H-M 'P m -3 m'\nloop_\n" + "".join(f"_atom_site_{x}\n" for x in ("label", "type_symbol", "fract_x", "fract_y", "fract_z", "occupancy"))
    path.write_text(head + sites)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Builder.from_file(path)


# -- occupancies ---------------------------------------------------------------------
def test_occupancies_become_dopants_and_vacancies(tmp_path):
    b = cif(tmp_path / "a.cif", SITES.format(zr=0.75, y=0.25, o=0.9583)).repeat(2).fill_occupancies()
    pool = b.generate(3)
    for c in pool:
        assert c.counts == {"V_O": 1, "Y": 2} and c.charge == 0
        assert c.atoms().get_chemical_formula() == "Ba8O23Y2Zr6"
    assert "0.75 Zr + 0.25 Y became 0.75 Zr + 0.25 Y on 8 sites" in str(b.validate())
    folder = pool.export(tmp_path / "out")
    assert [c.id for c in rerun(folder)] == [c.id for c in pool]


def test_occupancies_on_a_surface_and_with_own_compensation(tmp_path):
    b = cif(tmp_path / "a.cif", SITES.format(zr=0.8, y=0.2, o=0.9667)).surface((0, 0, 1), top="BaO", planes=10, repeat_xy=(2, 2))
    b.fill_occupancies(vacancies=False).compensate(hydration=0.5)
    c = b.generate(1)[0]
    assert c.counts == {"H": 2, "V_O": 1, "Y": 4} and "vacancies were not set" in str(b.validate())


def test_small_cells_and_wrong_files_are_refused(tmp_path):
    b = cif(tmp_path / "a.cif", SITES.format(zr=0.8, y=0.2, o=1))
    with pytest.raises(ValueError, match="larger supercell"):
        b.repeat(2).fill_occupancies()
    assert b.repeat(2).fill_occupancies(tolerance=0.06).generate(1)[0].counts == {"Y": 2}
    with pytest.raises(ValueError, match="No partly"):
        Builder(perovskite()).fill_occupancies()
    with pytest.raises(ValueError, match="more than 1"):
        cif(tmp_path / "b.cif", SITES.format(zr=0.9, y=0.2, o=1))
    split = cif(tmp_path / "c.cif", "Ba1 Ba 0 0 0 1\nZr1 Zr 0.5 0.5 0.5 1\nO1 O 0.5 0.45 0 0.5\n")
    with pytest.raises(ValueError, match="less than 1 A apart"):
        split.repeat(2).fill_occupancies()


def test_two_groups_of_the_same_element_keep_their_own_vacancies(tmp_path):
    b = cif(tmp_path / "a.cif", "Ba1 Ba 0 0 0 1\nZr1 Zr 0.5 0.5 0.5 1\nO1 O 0.5 0.5 0 0.875\nO2 O 0.5 0 0 0.75\n").repeat(2).fill_occupancies()
    labels = b.parent.atoms.arrays["mixed"]
    for c in b.generate(4):
        assert sorted(labels[c.sites("V_O")]) == [1] * 3 + [2] * 6


# -- supercells ----------------------------------------------------------------------
def shortest(cell, periodic=3):
    small = minkowski_reduce(cell, pbc=[k < periodic for k in range(3)])[0]
    steps = np.array([v for v in itertools.product((-1, 0, 1), repeat=periodic) if any(v)])
    return np.linalg.norm(steps @ small[:periodic], axis=1).min()


@pytest.mark.parametrize("atoms", [perovskite(), bulk("Pt"), bulk("Ti"), bulk("Cu", a=3.6, cubic=True)], ids=["cubic", "fcc primitive", "hcp", "fcc"])
def test_supercells_agree_with_a_full_search(atoms):
    b = Builder(atoms)
    found = {s.cells: s for s in b.supercells(12 * len(atoms))}
    best = 0
    for n in range(1, 13):
        top = max(shortest(h @ atoms.cell.array) for h in _sublattices(n, 3))
        if top > best + 1e-6:
            assert found[n].distance_A == pytest.approx(top)
            made = b.repeat(found[n].matrix).parent
            assert len(made) == n * len(atoms) and shortest(made.atoms.cell.array) == pytest.approx(top)
            best = top
        else:
            assert n not in found


def test_number_of_sublattices_is_the_known_series():
    assert [len(_sublattices(n, 3)) for n in range(1, 9)] == [1, 7, 13, 35, 31, 91, 57, 155]
    assert [len(_sublattices(n, 2)) for n in range(1, 9)] == [1, 3, 4, 7, 6, 12, 8, 15]


def test_supercells_for_whole_numbers_and_slabs():
    b = Builder(perovskite())
    assert all(s.cells % 8 == 0 for s in b.supercells(200, whole={"Zr": "1/8"}))
    s = slab((1, 1), planes=6)
    best = s.supercells(30 * 8)[-1]
    big = s.repeat(best.matrix)
    assert big.parent.surface and np.allclose(big.parent.atoms.cell[2], s.parent.atoms.cell[2])
    assert shortest(big.parent.atoms.cell.array, 2) == pytest.approx(best.distance_A)
    assert [len(x) for x in big.parent.layers("Zr")] == [best.cells] * 3
    with pytest.raises(ValueError, match="in its plane only"):
        s.repeat(((1, 0, 0), (0, 1, 0), (0, 0, 2)))
    with pytest.raises(ValueError, match="positive determinant"):
        b.repeat(((1, 0, 0), (0, 1, 0), (0, 0, -1)))
    with pytest.raises(ValueError, match="too small"):
        b.supercells(20, whole={"Zr": "1/8"})


def test_matrix_repeat_can_be_replayed(tmp_path):
    b = Builder(perovskite())
    pool = b.repeat(b.supercells(80)[-1].matrix).substitute("Zr", "Y", count=2).compensate().generate(2)
    assert [c.id for c in rerun(pool.export(tmp_path / "a"))] == [c.id for c in pool]


# -- electrostatics ------------------------------------------------------------------
@pytest.mark.parametrize("kind, madelung", [("rocksalt", 1.747565), ("cesiumchloride", 1.762675), ("zincblende", 1.638055)])
def test_madelung_constants(kind, madelung):
    a = bulk("NaCl", kind, a=4.0, cubic=kind != "cesiumchloride") * (2, 1, 1)
    q = np.where(a.numbers == 11, 1, -1)
    r = min(x for x in (a * 2).get_all_distances(mic=True)[0] if x > 0.1)
    assert -ewald_energy(a, q) / (len(a) / 2) * r / COULOMB == pytest.approx(madelung, abs=2e-6)


def test_slab_energy_does_not_depend_on_the_vacuum():
    energies = []
    for gap in (25, 60):
        b = slab((2, 2), planes=6)  # polar stacking of neutral planes; move one oxygen to create a dipole
        a = b.parent.atoms.copy()
        a.cell[2, 2] += gap
        a.positions[int(np.argmax(a.positions[:, 2]))] += [0, 0, 0.5]
        q = [{"Ba": 2, "Zr": 4, "O": -2}[s] for s in a.get_chemical_symbols()]
        energies.append(ewald_energy(a, q))
    assert energies[0] == pytest.approx(energies[1], abs=1e-3)


def test_lowest_electrostatic_ranks_and_replays(tmp_path):
    pool = Builder(perovskite()).repeat(3).substitute("Zr", "Y", count=2).compensate().generate(20)
    e = pool.electrostatic_energies()
    best = pool.lowest_electrostatic(4)
    assert [electrostatic_energy(c) for c in best] == pytest.approx(sorted(e)[:4])
    # unlike charges attract: the best structure has a vacancy (+2) next to a dopant (-1)
    d = pool.builder.parent.distances
    assert min(d[v, y] for v in best[0].sites("V_O") for y in best[0].sites("Y")) < 2.2
    assert [c.id for c in rerun(best.export(tmp_path / "a"))] == [c.id for c in best]
    with pytest.raises(ValueError, match="neutral"):
        Builder(perovskite()).repeat(2).substitute("Zr", "Y", count=1).generate(1).electrostatic_energies()
    with pytest.raises(ValueError, match="State the oxidation state of"):
        Builder(bulk("Pt", cubic=True)).substitute("Pt", "Ni", count=1).generate(1).electrostatic_energies()


# -- slab series ---------------------------------------------------------------------
def test_surface_series():
    crystal = Builder(perovskite())
    made = crystal.surface_series((0, 0, 1), "BaO", planes=(6, 8, 10), vacuum_total_A=(15, 25), repeat_xy=(2, 2))
    assert list(made) == [f"planes{n:02d}_vacuum{v}" for n in (6, 8, 10) for v in (15, 25)]
    for name, b in made.items():
        z = b.parent.atoms.positions[:, 2]
        assert b.parent.atoms.cell[2, 2] - np.ptp(z) == pytest.approx(int(name[-2:]))
    with pytest.raises(ValueError, match="end differently"):
        crystal.surface_series((0, 0, 1), "BaO", planes=(6, 7))
    ceria = Builder(fluorite()).surface_series((1, 1, 1), "O", planes=(6, 9, 12), termination=2)
    assert [len(b.parent) for b in ceria.values()] == [24, 36, 48]


def test_series_can_be_doped_alike():
    for b in Builder(perovskite()).surface_series((0, 0, 1), "BaO", planes=(6, 8), repeat_xy=(2, 2)).values():
        b.substitute("Zr", "Y", count=2, region=Region.layers("Zr", [1])).compensate()
        assert b.generate(1)[0].counts == {"V_O": 1, "Y": 2}
