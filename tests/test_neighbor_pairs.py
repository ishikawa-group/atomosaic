"""Neighbour pairs are recounted here from the finished atoms, without the solver."""
import itertools

import numpy as np
import pytest
from ase.geometry import get_distances

from atomosaic import Builder, Region
from conftest import fluorite, perovskite, slab

L = lambda *i: Region.layers("Zr", i)


def count(atoms, a, b, cutoff):
    p, q = atoms.positions[atoms.symbols == a], atoms.positions[atoms.symbols == b]
    d = get_distances(p, q, cell=atoms.cell, pbc=atoms.pbc)[1]
    n = ((d < cutoff) & (d > 1e-6)).sum()
    return n // 2 if a == b else n


@pytest.mark.parametrize("wanted", [0, 3, 9, 14])
def test_exact_number_of_pairs_on_a_surface(wanted):
    pool = slab().substitute("Zr", "Y", count=12, region=L(1, 2, 3)).neighbor_pairs("Y", "Y", count=wanted).generate(10, seed=4)
    assert len(pool) == 10 and {count(c.atoms(), "Y", "Y", 5.0) for c in pool} == {wanted}
    assert len({c.occupancy for c in pool}) == 10


def test_two_species_limits_and_distance():
    b = Builder(perovskite().repeat(4)).substitute("Zr", "Y", count=6).substitute("Zr", "Sc", count=6)
    for c in b.neighbor_pairs("Y", "Sc", min=4, max=6).neighbor_pairs("Y", "Y", max=1, angstrom=6.5).generate(8, seed=1):
        assert 4 <= count(c.atoms(), "Y", "Sc", 5.0) <= 6 and count(c.atoms(), "Y", "Y", 6.5) <= 1


def test_vacancy_next_to_dopant():
    c = Builder(fluorite().repeat(2)).substitute("Zr", "Y", count=4).compensate().neighbor_pairs("Y", "V_O", count=0).generate(3)[0]
    parent = c.parent
    assert parent.distances[np.ix_(c.sites("Y"), c.sites("V_O"))].min() > 3


def test_enumeration_matches_brute_force():
    b = Builder(perovskite().repeat(3)).substitute("Zr", "Y", count=3)
    zr = sorted(b.parent.sites("Zr"))
    d = b.parent.distances
    by_hand = {k: 0 for k in range(4)}
    for trio in itertools.combinations(zr, 3):
        by_hand[sum(d[i, j] < 5 for i, j in itertools.combinations(trio, 2))] += 1
    for k in range(4):
        model = Builder(perovskite().repeat(3)).substitute("Zr", "Y", count=3).neighbor_pairs("Y", "Y", count=k)
        assert model.enumerate()[2] == by_hand[k] and sum(model.enumerate()[1]) == by_hand[k]


def test_impossible_number_is_named_and_bad_input_refused():
    plan = slab().substitute("Zr", "Y", count=4, region=L(1)).neighbor_pairs("Y", "Y", count=7).validate()
    assert plan.status == "infeasible" and "7 Y-Y pairs" in str(plan)
    for bad in ({}, {"count": 2, "max": 3}, {"min": 3, "max": 2}):
        with pytest.raises(ValueError):
            slab().neighbor_pairs("Y", "Y", **bad)
    with pytest.raises(ValueError, match="Unknown species"):
        slab().substitute("Zr", "Y", count=4).neighbor_pairs("Y", "Sc", count=1).validate()


def test_matched_pairs_keep_the_number():
    b = slab().substitute("Zr", "Y", count=12, region=L(1, 2, 3)).neighbor_pairs("Y", "Y", count=5)
    for p in b.pairs(3, "Y", L(3), L(1), seed=2):
        assert count(p.start.atoms(), "Y", "Y", 5.0) == count(p.end.atoms(), "Y", "Y", 5.0) == 5
