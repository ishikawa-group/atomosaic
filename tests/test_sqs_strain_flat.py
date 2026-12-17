"""Special quasirandom structures, strain, and the list of slabs without a dipole."""
import numpy as np
import pytest
from ase.build import bulk

from atomosaic import Builder, Region, rerun
from atomosaic.configuration import Configuration
from atomosaic.surface import different_planes
from conftest import fluorite, perovskite, slab


def order(c, species, shells=2, region=None):
    pairs = [(a, b) for i, a in enumerate(species) for b in species[i:]]
    return sum(abs(c.short_range_order(a, b, k, region) or 0) for a, b in pairs for k in range(1, shells + 1))


@pytest.mark.parametrize("count", [4, 6])
def test_sqs_reaches_the_best_of_all_structures(count):
    b = Builder(perovskite()).repeat(3).substitute("Zr", "Y", count=count)
    if count == 4:
        every, _, _ = b.enumerate()
        lowest = min(order(Configuration(b.parent, o, (), 0), ["Y"], 1) for o in every)
    else:
        lowest = min(order(c, ["Y"], 1) for c in b.generate(300, seed=3))
    assert order(b.generate_sqs(1, shells=1)[0], ["Y"], 1) <= lowest + 1e-6


def test_sqs_beats_picking_for_an_alloy_with_three_elements():
    b = Builder(bulk("Pt", cubic=True)).repeat(4).substitute("Pt", "Ni", count=64).substitute("Pt", "Co", count=64)
    made = b.generate_sqs(2, seed=1)
    values = [order(c, ["Co", "Ni"]) for c in made]
    assert values == sorted(values) and made[0].counts == {"Co": 64, "Ni": 64}
    assert values[1] < 0.5 * min(order(c, ["Co", "Ni"]) for c in b.generate(100, seed=1))


def test_sqs_keeps_every_rule_and_can_be_run_again(tmp_path):
    top = Region.layers("Zr", [1, 2])
    b = slab((4, 4)).substitute("Zr", "Y", count=8, region=top).compensate(hydration=0.5).exclude_neighbors("V_O", "V_O")
    b.quota("Y", Region.layers("Zr", [1]), max=3).exclude_neighbors("Y", "V_O")
    pool = b.generate_sqs(3, "Y", shells=1, seed=2)
    _, problem = b._ready()
    assert len({c.id for c in pool}) == 3 and not any(problem.violations(c.occupancy) for c in pool)
    assert all(len(c.protons) == c.counts["H"] for c in pool)
    assert [c.id for c in rerun(pool.export(tmp_path / "out"))] == [c.id for c in pool]


def test_sqs_refusals():
    b = Builder(perovskite()).repeat(3).substitute("Zr", "Y", count=4)
    with pytest.raises(ValueError, match="too small to separate neighbour shell 3"):
        b.generate_sqs(shells=3)
    with pytest.raises(ValueError, match="two sides of the cell"):
        Builder(perovskite()).repeat((3, 4, 2)).substitute("Zr", "Y", count=4).generate_sqs(shells=1)
    with pytest.raises(ValueError, match="species must be"):
        b.generate_sqs(species="Ni")
    few = Builder(perovskite()).repeat(3).substitute("Zr", "Y", count=1).generate_sqs(3, shells=1)
    assert len(few) == 1 and few.stopped != "complete"


def test_strain():
    b = Builder(perovskite()).repeat(2)
    s = b.strain(0.01)
    assert np.allclose(s.parent.atoms.cell.lengths(), 8.4 * 1.01)
    assert np.allclose(s.parent.atoms.get_scaled_positions(), b.parent.atoms.get_scaled_positions())
    assert np.allclose(b.strain((0, 0, -0.02)).parent.atoms.cell.lengths(), [8.4, 8.4, 8.4 * 0.98])
    flat = slab((2, 2))
    thin = flat.strain(-0.02)
    assert np.allclose(thin.parent.heights, flat.parent.heights)
    assert np.allclose(thin.parent.atoms.cell.lengths(), flat.parent.atoms.cell.lengths() * [0.98, 0.98, 1])
    for wrong in (1, (0.1, 0.1), (0, 0, float("nan"))):
        with pytest.raises(ValueError):
            b.strain(wrong)
    with pytest.raises(ValueError, match="in its plane only"):
        flat.strain((0, 0, 0.01))


def test_strain_keeps_layer_and_recipe(tmp_path):
    b = slab((2, 2)).strain(0.01).add_amorphous_layer("SiO2", 8, 2.2).substitute("Zr", "Y", count=2)
    pool = b.generate(2)
    assert [c.id for c in rerun(pool.export(tmp_path / "out"))] == [c.id for c in pool]
    coated = slab((2, 2)).add_amorphous_layer("SiO2", 8, 2.2).strain(0.01)
    assert len(Region.part("amorphous").sites(coated.parent))


def test_faces_with_opposite_rumpling_are_not_equal():
    """In ZnO (111) every plane holds Zn and O, with Zn always on the same side."""
    zno = Builder(bulk("ZnO", "wurtzite", a=3.25, c=5.2))
    assert all(t.polar and not t.symmetric for t in zno.terminations((1, 1, 1)))
    assert all(t.symmetric for t in zno.terminations((1, 1, 0)))


def test_different_planes():
    assert different_planes(perovskite(), 1) == [(0, 0, 1), (1, 1, 0), (1, 1, 1)]
    assert len(different_planes(perovskite(), 2)) == 6  # 001 110 111 210 211 221
    rutile_like = perovskite()
    rutile_like.set_cell([4.2, 4.2, 4.5], scale_atoms=True)
    assert len(different_planes(rutile_like, 1)) == 5  # 001 100 110 101 111


@pytest.mark.parametrize("name", ["ceria", "perovskite", "metal", "wurtzite"])
def test_flat_slabs_have_no_dipole(name):
    b = {"ceria": lambda: Builder(fluorite()), "perovskite": lambda: Builder(perovskite()), "metal": lambda: Builder(bulk("Pt", cubic=True)),
         "wurtzite": lambda: Builder(bulk("ZnO", "wurtzite", a=3.25, c=5.2))}[name]()
    found = b.flat_slabs(min_thickness_A=9)
    assert found
    for s in found:
        made = b.surface(**s.options)
        a, charge = made.parent.atoms, b._charges(b.parent.atoms)
        assert np.ptp(a.positions[:, 2]) == pytest.approx(s.thickness_A, abs=0.3) and s.thickness_A >= 9
        if charge:
            q = np.array([charge[x] for x in a.get_chemical_symbols()])
            z = a.positions[:, 2]
            assert abs(q @ (z - (z.max() + z.min()) / 2)) < 1e-6 * len(a) + 0.02 * np.linalg.norm(np.cross(*a.cell[:2]))
            assert bool(q.sum()) == s.charged
    if name == "wurtzite":
        assert not any(s.miller[:2] == (0, 0) for s in found)  # both basal faces are polar
    if name == "ceria":
        best = [s for s in found if s.miller == (1, 1, 1) and s.bulk_composition]
        assert len(best) == 1 and best[0].top == "O" and best[0].planes % 3 == 0
