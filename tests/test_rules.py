"""M2: counts, constraints and conflicts, checked against independent enumeration."""
import itertools
from collections import Counter

import pytest

from atomosaic import Builder, PlanError, Region
from conftest import fluorite, perovskite, slab

L = lambda *i: Region.layers("Zr", i)


def brute_force(atoms, n_y, n_v, n_h, yy=None, vv=None):
    """Every allowed (Y, V_O, H) choice, written without using the package."""
    zr = [a.index for a in atoms if a.symbol == "Zr"]
    o = [a.index for a in atoms if a.symbol == "O"]
    far = lambda group, d: d is None or all(atoms.get_distance(i, j, mic=True) >= d for i, j in itertools.combinations(group, 2))
    found = set()
    for ys in itertools.combinations(zr, n_y):
        if not far(ys, yy):
            continue
        for vs in itertools.combinations(o, n_v):
            if not far(vs, vv):
                continue
            for hs in itertools.combinations([i for i in o if i not in vs], n_h):
                found.add(frozenset([("Y", i) for i in ys] + [("V_O", i) for i in vs] + [("H", i) for i in hs]))
    return found


@pytest.mark.parametrize("cell,n_y,hydration,yy,vv", [
    ((2, 2, 1), 2, 0, None, None),
    ((2, 2, 1), 2, 1, None, None),
    ((2, 2, 1), 4, 0.5, None, None),
    ((2, 2, 2), 2, 0, 5.0, None),
    ((2, 2, 1), 4, 0, None, 3.5),
    ((2, 2, 2), 4, 0, 5.0, 4.0),
])
def test_solver_finds_exactly_the_brute_force_solutions(cell, n_y, hydration, yy, vv):
    atoms = perovskite().repeat(cell)
    b = Builder(atoms).substitute("Zr", "Y", count=n_y).compensate(hydration=hydration)
    if yy:
        b.min_distance("Y", "Y", yy)
    if vv:
        b.min_distance("V_O", "V_O", vv)
    n_h = int(n_y * hydration)
    expected = brute_force(atoms, n_y, (n_y - n_h) // 2, n_h, yy, vv)
    if not expected:
        assert b.validate().status == "infeasible"
        return
    _, problem = b._ready()
    found, complete = problem.exact().all(10**6, 120)
    assert complete and len(found) == len(set(found))
    assert set(found) == expected
    representatives, degeneracy, total = b.enumerate()
    assert sum(degeneracy) == total == len(expected)
    assert set(representatives) <= expected


def test_impossible_rules_are_reported_not_searched_forever():
    atoms = perovskite().repeat((2, 2, 2))
    b = Builder(atoms).substitute("Zr", "Y", count=3).min_distance("Y", "Y", 7.0)
    assert not brute_force(atoms, 3, 0, 0, 7.0)
    plan = b.validate()
    assert plan.status == "infeasible" and "Y and Y at least 7 A apart" in plan.reasons[-1]


def test_three_by_three_counterexample():
    b = slab((3, 3)).substitute("Zr", "Y", fraction=0.20, region=L(1, 2, 3)).compensate(hydration=0.5)
    plan = b.validate()
    assert plan.status == "infeasible" and plan.suggestions == [4, 8] and "5.4 Y" in plan.reasons[0]
    with pytest.raises(PlanError, match="5.4 Y"):
        b.generate(1)


def test_layer_quota_conflict_names_exactly_the_two_rules(bzy_slab):
    b = bzy_slab.substitute("Zr", "Y", count=12, region=L(1)).compensate(hydration=0.5)
    b.exclude_neighbors("V_O", "V_O").quota_per_layer("Y", "Zr", max=4)
    reason = b.validate().reasons[-1]
    assert "12 Y on Zr" in reason and "at most 4 Y per Zr layer" in reason and "V_O" not in reason


def test_timeout_is_unknown_not_infeasible(bzy_slab, monkeypatch):
    from atomosaic.solver import ExactSearch, Problem
    b = bzy_slab.substitute("Zr", "Y", count=12, region=L(1, 2, 3))
    monkeypatch.setattr(Problem, "place_randomly", lambda *a, **k: None)
    monkeypatch.setattr(ExactSearch, "next", lambda *a, **k: ("unknown", None))
    plan = b.validate()
    assert plan.status == "unknown" and "does not prove" in plan.reasons[0]


def test_main_example_counts(bzy_slab):
    b = bzy_slab.substitute("Zr", "Y", fraction=0.2, region=L(1, 2, 3)).compensate(hydration=0.5)
    plan = b.validate(strict=True)
    assert plan.site_counts["Y"] == 60 and plan.defect_counts == {"Y": 12, "V_O": 3, "H": 6} and plan.charge == 0


@pytest.mark.parametrize("hydration,atoms,v,h", [(0, 594, 6, 0), (0.5, 603, 3, 6), (1, 612, 0, 12)])
def test_atom_numbers_match_the_design_document(hydration, atoms, v, h):
    c = slab().substitute("Zr", "Y", fraction=0.2, region=L(1, 2, 3)).compensate(hydration=hydration).generate(1)[0]
    symbols = Counter(c.atoms().get_chemical_symbols())
    assert sum(symbols.values()) == atoms and symbols["O"] == 360 - v and symbols["H"] == h and symbols["Y"] == 12


def test_neighbour_rule_does_not_depend_on_the_lattice_constant():
    """3.0 A forbids neighbouring vacancies at a = 4.19 A but not at 4.25 A; the shell rule always does."""
    by_distance, by_shell = [], []
    for a in (4.19, 4.25):
        for store, rule in ((by_distance, lambda b: b.min_distance("V_O", "V_O", 3.0)),
                            (by_shell, lambda b: b.exclude_neighbors("V_O", "V_O"))):
            store.append(rule(Builder(perovskite(a).repeat((2, 2, 2))).vacancies(2)).enumerate()[2])
    assert by_distance[0] < by_distance[1]
    assert by_shell[0] == by_shell[1] == by_distance[0]


def test_own_periodic_image_is_noticed():
    b = Builder(perovskite().repeat((1, 3, 3))).substitute("Zr", "Y", count=1).min_distance("Y", "Y", 5.0)
    with pytest.raises(PlanError, match="own periodic image"):
        b.validate()


def test_neighbours_across_the_boundary_are_excluded():
    b = Builder(perovskite().repeat(4)).substitute("Zr", "Y", count=8).exclude_neighbors("Y", "Y")
    for c in b.generate(30, seed=1):
        atoms, ys = c.atoms(), [a.index for a in c.atoms() if a.symbol == "Y"]
        assert min(atoms.get_distance(i, j, mic=True) for i, j in itertools.combinations(ys, 2)) > 5.0


def test_tight_rules_fall_back_to_the_exact_solver(bzy_slab):
    b = bzy_slab.substitute("Zr", "Y", count=24, region=L(1, 2, 3)).exclude_neighbors("Y", "Y")
    assert len(b.generate(5, seed=3)) == 5
    other = slab().substitute("Zr", "Y", count=25, region=L(1, 2, 3)).exclude_neighbors("Y", "Y")
    assert other.validate().status == "infeasible"  # each 5 x 4 layer holds at most 8


def test_codoping_and_other_structures():
    b = Builder(perovskite().repeat(3)).substitute("Zr", "Y", count=2).substitute("Zr", "Sc", count=2)
    c = b.compensate(hydration=0.5).exclude_neighbors("Y", "Sc").generate(3)[2]
    assert c.counts == {"H": 2, "Sc": 2, "V_O": 1, "Y": 2} and not set(c.sites("Y")) & set(c.sites("Sc"))
    ysz = Builder(fluorite().repeat(2)).substitute("Zr", "Y", fraction="1/4").compensate()
    assert ysz.validate().defect_counts == {"Y": 8, "V_O": 4, "H": 0} and len(ysz.generate(5)) == 5
    ceria = Builder(fluorite().repeat(2), oxidation_states={"Zr": 4, "Fe": 3}).substitute("Zr", "Fe", count=2).compensate()
    assert ceria.validate().charge == 0


def test_bad_input_is_refused(bzy_slab):
    with pytest.raises(ValueError, match="either count or fraction"):
        bzy_slab.substitute("Zr", "Y")
    with pytest.raises(ValueError, match="oxidation state of Fe"):
        slab().substitute("Zr", "Fe", count=2).compensate().validate()
    with pytest.raises(ValueError, match="Unknown species"):
        slab().substitute("Zr", "Y", count=2).quota("Sc", L(1), max=1).validate()
    with pytest.raises(ValueError, match="share sites"):
        slab().substitute("Zr", "Y", count=2).substitute("Zr", "Y", count=2)
    donor = Builder(perovskite().repeat(2), oxidation_states={"Nb": 5}).substitute("Zr", "Nb", count=1).compensate()
    assert "donor" in donor.validate().reasons[0]
    unknown = Builder(perovskite().repeat(2)).substitute("Zr", "Fe", count=1)
    assert unknown.validate().charge is None and "not checked" in str(unknown.validate())
