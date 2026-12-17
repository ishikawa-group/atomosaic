"""Cell charge, neighbours per atom and provable O-H directions, checked without the code under test."""
import itertools
from pathlib import Path

import numpy as np
import pytest

from atomosaic import Builder, Region
from atomosaic.protons import BondRule
from conftest import fluorite, perovskite, slab
from test_rules import brute_force

L = lambda *i: Region.layers("Zr", i)
CHARGE = {"Ba": 2, "Zr": 4, "Y": 3, "O": -2, "H": 1}


# -- charge ------------------------------------------------------------------
@pytest.mark.parametrize("dopants,hydration,charge,vacancies,protons", [
    (2, 0, 2, 2, 0), (3, 0, 1, 2, 0), (4, 0, -2, 1, 0), (4, "1/2", 4, 2, 4), (4, 1, -3, 0, 1), (2, 0, -2, 0, 0), (0, 0, 2, 1, 0)])
def test_the_finished_atoms_have_the_wanted_charge(dopants, hydration, charge, vacancies, protons):
    b = Builder(perovskite().repeat(3))
    if dopants:
        b.substitute("Zr", "Y", count=dopants)
    c = b.compensate(hydration, charge=charge).generate(1, seed=3)[0]
    assert sum(CHARGE[s] for s in c.atoms().symbols) == charge == c.charge
    assert len(c.sites("V_O")) == vacancies and c.atoms().symbols.count("H") == protons


def test_charge_with_cation_vacancies_and_what_cannot_work():
    b = Builder(fluorite().repeat(2), oxidation_states={"Nb": 5}).substitute("Zr", "Nb", count=5).compensate(vacancy="Zr", charge=1)
    c = b.generate(1)[0]
    assert len(c.sites("V_Zr")) == 1 and c.charge == 1
    plan = Builder(perovskite().repeat(2)).substitute("Zr", "Y", count=2).compensate(charge=-4).validate()
    assert plan.status == "infeasible" and "a cell charge of -4 cannot be reached" in str(plan)
    plan = Builder(perovskite().repeat(2)).substitute("Zr", "Y", count=2).compensate(charge=1).validate()
    assert plan.status == "infeasible" and "cell charge of +1" in str(plan)
    with pytest.raises(ValueError, match="charge"):
        Builder(perovskite()).compensate(charge=0.5)


# -- neighbours per atom -----------------------------------------------------
def around(d, a, b, cutoff):
    return [sum(1e-6 < d[i, j] < cutoff for j in b) for i in a]


@pytest.mark.parametrize("low,high", [(0, 1), (1, 1), (2, 3), (1, None)])
def test_every_solution_of_a_small_cell(low, high):
    atoms = perovskite().repeat((2, 2, 1))
    d = atoms.get_all_distances(mic=True)
    expected = set()
    for occupancy in brute_force(atoms, 2, 3, 0):
        n = around(d, [i for s, i in occupancy if s == "Y"], [i for s, i in occupancy if s == "V_O"], 2.5)
        if all(low <= k and (high is None or k <= high) for k in n):
            expected.add(occupancy)
    assert 0 < len(expected) < len(brute_force(atoms, 2, 3, 0))
    b = Builder(atoms).substitute("Zr", "Y", count=2).vacancies(count=3).neighbors_per_atom("Y", "V_O", min=low, max=high)
    _, problem = b._ready()
    found, complete = problem.exact().all(10**6, 120)
    assert complete and set(found) == expected and not any(problem.violations(o) for o in found)
    others = brute_force(atoms, 2, 3, 0) - expected
    assert all(problem.violations(o) for o in others)


def test_rule_is_about_the_first_species_and_itself():
    atoms = perovskite().repeat(4)
    b = Builder(atoms).substitute("Zr", "Y", count=12).neighbors_per_atom("Y", "Y", count=2)
    d = atoms.get_all_distances(mic=True)
    for c in b.generate(5, seed=1):
        y = sorted(c.sites("Y"))
        assert set(around(d, y, y, 5.0)) == {2}
    b = Builder(atoms).substitute("Zr", "Y", count=2).vacancies(count=4).neighbors_per_atom("Y", "V_O", count=2)
    for c in b.generate(5, seed=1):
        assert around(d, sorted(c.sites("Y")), sorted(c.sites("V_O")), 2.5) == [2, 2]


def test_neighbor_rule_holds_in_pairs_sqs_and_equal_faces():
    def check(configs):
        for c in configs:
            d = c.parent.distances
            assert max(around(d, sorted(c.sites("Y")), sorted(c.sites("V_O")), 2.5)) <= 1
    recipe = lambda: slab().substitute("Zr", "Y", count=8, region=L(1, 2, 3)).compensate().neighbors_per_atom("Y", "V_O", max=1)
    pairs = recipe().pairs(3, "Y", L(3), L(1), seed=1)
    assert len(pairs) == 3
    check([c for p in pairs for c in (p.start, p.end)])
    check(recipe().generate_sqs(1, species="Y", steps=500))
    both = slab((3, 3), planes=13).substitute("Zr", "Y", count=4).compensate().neighbors_per_atom("Y", "V_O", max=1).equal_faces().generate(3)
    assert len(both) == 3
    check(both)


def test_impossible_neighbors_are_named_and_bad_input_refused():
    b = Builder(perovskite().repeat(2)).substitute("Zr", "Y", count=4).vacancies(count=1).neighbors_per_atom("Y", "V_O", min=1)
    plan = b.validate()  # one vacancy touches two Zr sites only
    assert plan.status == "infeasible" and "at least 1 V_O around every Y" in str(plan)
    for bad in ({}, {"count": 2, "max": 3}, {"min": 3, "max": 2}):
        with pytest.raises(ValueError):
            slab().neighbors_per_atom("Y", "Y", **bad)


def test_new_rules_are_kept_in_the_recipe(tmp_path):
    from atomosaic import recipe
    b = Builder(perovskite().repeat(3)).substitute("Zr", "Y", count=3).compensate(charge=1).neighbors_per_atom("Y", "V_O", max=1)
    pool = b.generate(3, seed=5)
    folder = pool.export(tmp_path / "out")
    again = recipe.rerun(next(folder.glob("recipe*")))
    assert [c.occupancy for c in again] == [c.occupancy for c in pool] and again[0].charge == 1


# -- O-H directions ----------------------------------------------------------
def has_room(atoms, occupancy):
    """Try every combination of the 26 directions, one oxygen after another."""
    gone = {i for s, i in occupancy if s == "V_O"}
    rest = [i for i in range(len(atoms)) if i not in gone]
    inverse = np.linalg.inv(atoms.cell.array)
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3))) @ atoms.cell.array

    def gap(p, q):
        v = p - q
        v = v - np.round(v @ inverse) @ atoms.cell.array
        return np.linalg.norm(v + shifts, axis=1).min()

    options = []
    for oxygen in [i for s, i in occupancy if s == "H"]:
        free = []
        for k in itertools.product((-1, 0, 1), repeat=3):
            if any(k):
                p = atoms.positions[oxygen] + 0.98 * np.array(k) / np.linalg.norm(k)
                if all(i == oxygen or gap(p, atoms.positions[i]) >= (1.35 if atoms.symbols[i] == "O" else 1.7) for i in rest):
                    free.append(p)
        options.append(free)

    def fill(n, placed):
        return n == len(options) or any(fill(n + 1, [*placed, p]) for p in options[n] if all(gap(p, q) >= 1.5 for q in placed))
    return fill(0, [])


@pytest.mark.parametrize("a,seed,hydration,with_room", [(3.15, 3, 1, 1), (3.15, 2, 1, 9), (3.15, 2, "1/2", 140), (3.1, 1, 1, 0)])
def test_only_arrangements_with_room_for_the_protons(a, seed, hydration, with_room):
    """Small distorted cells, where most arrangements have no room for the O-H bonds."""
    atoms = perovskite(a).repeat((2, 2, 1))
    atoms.rattle(0.12, seed=seed)
    b = Builder(atoms).substitute("Zr", "Y", count=4).compensate(hydration)
    problem = b._problem(*b._numbers()[:2])
    vacancies, protons = (0, 4) if hydration == 1 else (1, 2)
    expected = {o for o in brute_force(atoms, 4, vacancies, protons) if has_room(atoms, o)}
    assert len(expected) == with_room
    found, complete = problem.exact(extra=BondRule(b.parent, problem)).all(10**6, 120)
    assert complete and set(found) == expected
    plan = b.validate()
    if not expected:
        assert plan.status == "infeasible" and "O-H bond is too close" in str(plan)
        return
    assert plan.status == "feasible"
    pool = b.generate(1000, seed=1, unique=False)
    assert {c.occupancy for c in pool} == expected and pool.stopped == "all solutions found"
    for c in pool:
        final = c.atoms()
        d = final.get_all_distances(mic=True)
        h = [i for i, s in enumerate(final.symbols) if s == "H"]
        for i in h:
            near = sorted((d[i, j], final.symbols[j]) for j in range(len(final)) if j != i)
            assert near[0][1] == "O" and abs(near[0][0] - 0.98) < 1e-6
            assert all(x >= {"O": 1.35, "H": 1.5}.get(s, 1.7) - 1e-6 for x, s in near[1:])


def test_wrong_input_is_named():
    b = Builder.from_file(Path(__file__).parents[1] / "examples/structures/SrTiO3.cif").repeat(3)
    for name in ("iron", "Xx", "fe", "X"):
        with pytest.raises(ValueError, match="not an element symbol"):
            b.substitute("Ti", name, count=2)
    with pytest.raises(ValueError, match="Fe and Ti"):
        b.substitute("Ti", "Fe", count=2).compensate().validate()
    with pytest.raises(ValueError, match="10%"):
        b.substitute("Ti", "Nb", fraction="ten")
    with pytest.raises(ValueError, match="use 'vasp'"):
        Builder(b.parent.atoms).substitute("Ti", "Zr", count=1).generate(1).export("never_made", format="poscar")


def test_poscars_of_one_export_have_one_order(tmp_path):
    b = Builder.from_file(Path(__file__).parents[1] / "examples/structures/BaZrO3.cif").repeat(2).substitute("Zr", "Y", fraction="50%").compensate()
    pool = b.generate(8, seed=1)
    for name, options, order in (("a", {}, ["Ba", "O", "Y", "Zr"]), ("b", {"type_order": ["Ba", "Zr", "Y", "O", "H"]}, ["Ba", "Zr", "Y", "O"])):
        files = sorted((pool.export(tmp_path / name, format="vasp", **options) / "structures").iterdir())
        assert len(files) == len(pool) and all(f.read_text().splitlines()[5].split() == order for f in files)
