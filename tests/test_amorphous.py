"""Mass, volume and periodic distances are recomputed here without the package's own report."""
import numpy as np
import pytest
from ase.geometry import get_distances

from atomosaic import Builder, PackingError, Region, amorphous_box, coat
from conftest import perovskite, slab


def shortest(atoms, a, b):
    p, q = atoms.positions[atoms.symbols == a], atoms.positions[atoms.symbols == b]
    d = get_distances(p, q, cell=atoms.cell, pbc=atoms.pbc)[1]
    return d[d > 1e-9].min()


def test_silica_box_from_the_design_document():
    f = amorphous_box("SiO2", 2.2, 600, seed=42)
    count = f.atoms.symbols.formula.count()
    assert count == {"Si": 200, "O": 400}
    assert f.atoms.cell.lengths() == pytest.approx([20.855] * 3, abs=0.01)
    assert f.atoms.get_masses().sum() / f.atoms.get_volume() / 0.602214 == pytest.approx(2.2, abs=1e-3)
    for pair, allowed in f.allowed.items():
        assert shortest(f.atoms, *pair.split("-")) >= allowed - 1e-9
    again = amorphous_box("SiO2", 2.2, 600, seed=42)
    assert np.array_equal(again.atoms.positions, f.atoms.positions)


@pytest.mark.parametrize("side", ["top", "bottom"])
def test_layer_keeps_the_slab_and_respects_all_distances(side):
    base = slab((3, 3))
    b = base.add_amorphous_layer("SiO2", 12, 2.2, side=side, seed=1)
    n, atoms = len(base.parent), b.parent.atoms
    assert len(atoms) == n + b.filling.placed and (atoms.numbers[:n] == base.parent.atoms.numbers).all()
    old, new = base.parent.atoms.positions, atoms.positions[:n]
    assert np.allclose(old - old[0], new - new[0], atol=1e-8)
    assert np.allclose(atoms.cell[:2], base.parent.atoms.cell[:2]) and atoms.pbc.tolist() == [True, True, False]
    layer, crystal = atoms.positions[n:, 2], new[:, 2]
    gap = layer.min() - crystal.max() if side == "top" else crystal.min() - layer.max()
    assert gap >= 1.5 - 1e-6 and np.ptp(layer) <= 12 + 1e-6
    assert atoms.cell[2, 2] - np.ptp(atoms.positions[:, 2]) >= 20 - 1e-6
    mass = atoms.get_masses()[n:].sum()
    assert mass / (12 * np.linalg.norm(np.cross(*atoms.cell[:2]))) / 0.602214 == pytest.approx(b.filling.density_g_cm3, rel=1e-4)
    everything = get_distances(atoms.positions, atoms.positions[n:], cell=atoms.cell, pbc=atoms.pbc)[1]
    everything[everything < 1e-9] = 99
    s = atoms.get_chemical_symbols()
    for i, j in zip(*np.where(everything < 4)):
        assert everything[i, j] >= b.filling.allowed["-".join(sorted((s[i], s[n + j])))] - 1e-9


def test_defects_can_be_limited_to_one_part():
    b = slab((3, 3)).add_amorphous_layer("SiO2", 10, 2.2, seed=1)
    c = b.substitute("Zr", "Y", count=4, region=Region.part("crystal")).compensate(region=Region.part("crystal")).generate(2)[0]
    part = b.parent.atoms.arrays["part"]
    assert {part[i] for _, i in c.occupancy} == {"crystal"}
    glass = Builder(amorphous_box("SiO2", 2.2, 150, seed=2).atoms)
    few = Region.coordination("Si", "O", 2.0, 0, 2)
    sites = few.sites(glass.parent)
    d = glass.parent.distances
    assert sites and all((d[i, sorted(glass.parent.sites("O"))] < 2.0).sum() <= 2 for i in sites)


def test_bad_requests():
    with pytest.raises(ValueError, match="Use 99 or 102"):
        amorphous_box("SiO2", 2.2, 100)
    with pytest.raises(PackingError, match="does not prove"):
        amorphous_box("SiO2", 12.0, 60)
    with pytest.raises(ValueError, match="not present"):
        amorphous_box("SiO2", 2.2, 60, min_distances={"Zr-O": 2})
    with pytest.raises(ValueError, match="surface"):
        Builder(perovskite().repeat(3)).add_amorphous_layer("SiO2", 10, 2.2)
    with pytest.raises(ValueError, match="too thin"):
        coat(slab((1, 1)).parent.atoms, "SiO2", 0.1, 2.2)
