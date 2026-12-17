"""Short-range order and random displacements."""
import json

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import read

from atomosaic import Builder, Region, relax
from conftest import perovskite, slab


def test_known_orders():
    """L1_0 and L1_2 order in fcc, against values worked out by hand."""
    from atomosaic.configuration import Configuration

    parent = Builder(bulk("Pt", cubic=True)).repeat(4).parent
    height = (parent.atoms.positions[:, 2] / 1.96).round().astype(int)
    layered = Configuration(parent, frozenset(("Ni", int(i)) for i in np.flatnonzero(height % 2 == 0)), (), 0)
    n = len(parent)  # 256 sites, half Ni; in L1_0 a Ni has 4 of 12 first and all 6 second neighbours alike
    random_chance = (n / 2 - 1) / (n - 1)
    assert layered.short_range_order("Ni", "Ni") == pytest.approx(1 - (4 / 12) / random_chance)
    assert layered.short_range_order("Ni", "Ni", shell=2) == pytest.approx(1 - 1 / random_chance)
    corner = Configuration(parent, frozenset(("Ni", i) for i in range(0, n, 4)), (), 0)
    assert corner.short_range_order("Ni", "Ni") == pytest.approx(1)  # L1_2: no Ni-Ni first neighbours


def test_random_structures_average_to_zero_and_rules_show():
    model = lambda: Builder(perovskite()).repeat(4).substitute("Zr", "Y", count=16)
    mean = np.mean([c.short_range_order("Y", "Y") for c in model().generate(300, unique=False, seed=3)])
    assert abs(mean) < 0.05
    assert all(c.short_range_order("Y", "Y") == pytest.approx(1) for c in model().exclude_neighbors("Y", "Y").generate(3))
    assert all(c.short_range_order("Y", "Y") < -0.5 for c in model().neighbor_pairs("Y", "Y", min=24).generate(3))


def test_order_between_two_sublattices():
    b = Builder(perovskite()).repeat(3).substitute("Zr", "Y", count=4).compensate()
    values = [c.short_range_order("Y", "V_O") for c in b.generate(400, unique=False, seed=1)]
    assert abs(np.mean(values)) < 0.1
    assert b.generate(1)[0].short_range_order("Y", "H") is None
    far = b.exclude_neighbors("Y", "V_O").generate(2)
    assert all(c.short_range_order("Y", "V_O") == pytest.approx(1) for c in far)


def test_region_sets_the_reference():
    top = Region.layers("Zr", [1])
    pool = slab().substitute("Zr", "Y", count=10, region=top).generate(200, unique=False)
    assert abs(np.mean([c.short_range_order("Y", "Y", region=top) for c in pool])) < 0.05
    assert np.mean([c.short_range_order("Y", "Y") for c in pool]) < -1  # against the whole slab this is clustering


def test_most_random():
    pool = Builder(perovskite()).repeat(4).substitute("Zr", "Y", count=16).generate(30, seed=1)
    size = lambda c: abs(c.short_range_order("Y", "Y", 1)) + abs(c.short_range_order("Y", "Y", 2))
    best = pool.most_random(3, "Y")
    assert sorted(map(size, pool))[:3] == pytest.approx([size(c) for c in best]) and len(pool) == 30


def test_rattle_is_small_shared_by_a_pair_and_keeps_bonds(tmp_path):
    L = lambda *i: Region.layers("Zr", i)
    b = slab((3, 3)).substitute("Zr", "Y", count=8, region=L(1, 2, 3)).compensate(hydration=0.5)
    pairs = b.pairs(1, "Y", L(3), L(1))
    start, end = pairs[0].start, pairs[0].end
    moved = start.atoms(0.05).positions - start.atoms().positions
    assert moved.std() == pytest.approx(0.05, rel=0.1)
    assert np.allclose(moved, end.atoms(0.05).positions - end.atoms().positions)
    a = start.atoms(0.05)
    for k in np.flatnonzero(a.symbols == "H"):
        home = np.flatnonzero(a.arrays["site_id"] == a.arrays["host_id"][k])[0]
        assert a.get_distance(k, home, mic=True) == pytest.approx(0.98)
    deep = Region.depth(0, 5, side="bottom")
    folder = pairs.export(tmp_path / "out", format="vasp", fixed=deep, rattle_A=0.05)
    row = json.loads(open(folder / "manifest.jsonl").readline())
    back, ideal = read(folder / row["file"]), start.atoms()
    order = [int(np.flatnonzero(ideal.arrays["site_id"] == i)[0]) for i in row["site_ids"] if i >= 0]
    gap = back.positions[np.array(row["site_ids"]) >= 0] - ideal.positions[order]
    gap -= np.round(gap @ np.linalg.inv(ideal.cell.array)) @ ideal.cell.array
    held = np.isin([i for i in row["site_ids"] if i >= 0], row["fixed_sites"])
    assert np.abs(gap[held]).max() < 1e-6 and np.linalg.norm(gap[~held], axis=1).min() > 1e-4 and row["rattle_A"] == 0.05


def test_rattle_helps_to_leave_a_symmetric_point():
    """One atom in the middle of a wide Pt channel has no force by symmetry, but is not at a minimum."""
    from ase import Atoms
    from atomosaic.configuration import Configuration
    from atomosaic.parent import Parent

    box = Atoms("Pt2", positions=[(0, 0, 0), (0, 0, 3.4)], cell=(12, 12, 6.8), pbc=True)
    c = Configuration(Parent(box), frozenset(), (), 0)
    still = relax(c, EMT(), fmax=0.01, steps=200)
    free = relax(c, EMT(), fmax=0.01, steps=200, rattle_A=0.05)
    assert still.steps == 0 and free.energy < still.energy - 0.1
