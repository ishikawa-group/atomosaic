"""M3: symmetry, proton geometry, matched pairs and export."""
import csv
import itertools
import json

import numpy as np
import pytest
from ase.geometry import get_distances
from ase.io import read

from atomosaic import Builder, Region
from conftest import fluorite, perovskite, slab

L = lambda *i: Region.layers("Zr", i)


def recipe(xy=(5, 4), hydration=0.5):
    return slab(xy).substitute("Zr", "Y", fraction=0.2, region=L(1, 2, 3)).compensate(hydration=hydration).exclude_neighbors("V_O", "V_O")


def test_known_number_of_inequivalent_pairs():
    """Two dopants among 8 simple-cubic sites of a 2x2x2 cell: edge, face and body diagonal."""
    _, degeneracy, total = Builder(perovskite().repeat(2)).substitute("Zr", "Y", count=2).enumerate()
    assert total == 28 and sorted(degeneracy) == [4, 12, 12]


def test_orbits_match_a_distance_fingerprint():
    """Independent check: classify all Y-V_O cells by their sorted interatomic distances."""
    atoms = perovskite().repeat(2)
    b = Builder(atoms).substitute("Zr", "Y", count=2).compensate()
    representatives, degeneracy, _ = b.enumerate()
    zr = [a.index for a in atoms if a.symbol == "Zr"]
    ox = [a.index for a in atoms if a.symbol == "O"]
    d = atoms.get_all_distances(mic=True).round(3)

    def fingerprint(y, v):
        return float(d[y[0], y[1]]), tuple(sorted(float(d[i, v]) for i in y))

    classes = {fingerprint(y, v) for y in itertools.combinations(zr, 2) for v in ox}
    mine = [fingerprint([i for s, i in r if s == "Y"], next(i for s, i in r if s == "V_O")) for r in representatives]
    assert set(mine) == classes and len(mine) >= len(classes) and sum(degeneracy) == 28 * 24


def test_top_and_bottom_are_not_mixed():
    """A symmetric slab has two equivalent sides, which stay separate unless asked otherwise."""
    b = lambda: Builder(perovskite()).surface((0, 0, 1), top="BaO", planes=5, repeat_xy=(2, 2)).substitute("Zr", "Y", count=1)
    assert sorted(b().enumerate()[1]) == [4, 4]
    assert b().enumerate(distinguish_sides=False)[1] == [8]


def test_region_blocks_operations_that_would_leave_it():
    one_side = Builder(perovskite()).surface((0, 0, 1), top="BaO", planes=5, repeat_xy=(2, 2)).substitute("Zr", "Y", count=1, region=L(1))
    assert one_side.enumerate(distinguish_sides=False)[1] == [4]


def test_small_cell_is_exhausted_honestly():
    pool = Builder(perovskite().repeat(2)).substitute("Zr", "Y", count=2).generate(1000)
    assert len(pool) == 3 and pool.requested == 1000 and pool.stopped == "all solutions found"
    raw = Builder(perovskite().repeat(2)).substitute("Zr", "Y", count=2).generate(1000, unique=False)
    assert len(raw) == 28


def test_generated_structures_obey_every_rule():
    b = recipe()
    pool = b.generate(40, seed=5)
    _, problem = b._ready()
    assert len({c.id for c in pool}) == 40
    top = L(1, 2, 3).sites(b.parent)
    for c in pool:
        atoms = c.atoms()
        assert not problem.violations(c.occupancy) and set(c.sites("Y")) <= top
        v = b.parent.atoms.positions[c.sites("V_O")]
        gaps = get_distances(v, v, cell=atoms.cell, pbc=atoms.pbc)[1][np.triu_indices(len(v), 1)]
        assert gaps.min() > 3.0
        all_d = atoms.get_all_distances(mic=True)
        for k in np.flatnonzero(atoms.numbers == 1):
            near = np.argsort(all_d[k])
            assert atoms.arrays["site_id"][near[1]] == atoms.arrays["host_id"][k]
            assert all_d[k, near[1]] == pytest.approx(0.98) and all_d[k, near[2]] >= 1.35


def test_same_seed_same_result():
    ids = lambda seed: [c.id for c in recipe().generate(5, seed=seed)]
    assert ids(7) == ids(7) != ids(8)


def first_shell(atoms, site, symbol, cutoff):
    d = get_distances(atoms.positions[[site]], atoms.positions, cell=atoms.cell, pbc=atoms.pbc)[1][0]
    return int(((d < cutoff) & (d > 0.1) & (np.array(atoms.get_chemical_symbols()) == symbol)).sum())


def test_matched_pairs_move_one_dopant_and_keep_its_neighbours():
    pairs = recipe().pairs(25, "Y", L(3), L(1), seed=0)
    assert len(pairs) == 25
    for p in pairs:
        assert p.difference() == {p.start_site: ("Y", "Zr"), p.end_site: ("Zr", "Y")}
        a, b = p.start.atoms(), p.end.atoms()
        where = {int(s): k for k, s in enumerate(a.arrays["site_id"])}
        i, j = where[p.start_site], where[p.end_site]
        # counted again from the finished atoms: Y-Y pairs, oxygen (so vacancies) and protons
        assert first_shell(a, i, "Y", 5.0) == first_shell(b, j, "Y", 5.0)
        assert first_shell(a, i, "O", 2.5) == first_shell(b, j, "O", 2.5)
        total = lambda x: sum(first_shell(x, k, "Y", 5.0) for k in np.flatnonzero(x.numbers == 39))
        assert total(a) == total(b)


def test_unmatched_pairs_do_change_the_clustering():
    pairs = recipe().pairs(40, "Y", L(3), L(1), seed=0, match=False)
    assert any(p.start_neighbors["Y"] != p.end_neighbors["Y"] for p in pairs)


def test_pairs_respect_rules_after_the_move():
    b = recipe().exclude_neighbors("Y", "Y")
    _, problem = b._ready()
    assert all(not problem.violations(p.end.occupancy) for p in b.pairs(10, "Y", L(3), L(1)))
    fixed = slab().substitute("Zr", "Y", count=4, region=L(1)).substitute("Zr", "Y", count=4, region=L(3))
    result = fixed.pairs(1, "Y", L(3), L(1), time_limit=3)
    assert len(result) == 0 and "every matching move breaks a rule" in result.rejected


@pytest.mark.parametrize("format", ["vasp", "extxyz"])
def test_export_can_be_traced_back_to_the_parent(tmp_path, format):
    b = recipe()
    folder = b.generate(3, seed=2).export(tmp_path / "out", format=format)
    rows = [json.loads(x) for x in (folder / "manifest.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    for row in rows:
        atoms = read(folder / row["file"])
        for atom, site in zip(atoms, row["site_ids"]):
            if site < 0:
                assert atom.symbol == "H"
                continue
            expected = "Y" if site in row["occupancy"]["Y"] else b.parent.symbols[site]
            assert atom.symbol == expected
            shift = np.linalg.solve(atoms.cell.array.T, atom.position - b.parent.atoms.positions[site])
            assert np.allclose(shift, np.round(shift), atol=1e-5)
        assert not set(row["occupancy"]["V_O"]) & set(row["site_ids"])
    with open(folder / "sites.csv") as f:
        table = list(csv.DictReader(f))
    assert len(table) == 600 and sum(int(r["can_be_Y"]) for r in table) == 60
    assert "Requested: 3" in (folder / "report.md").read_text()
    with pytest.raises(FileExistsError):
        b.generate(1).export(folder)


def test_pair_export(tmp_path):
    folder = recipe().pairs(2, "Y", L(3), L(1)).export(tmp_path / "p", format="vasp")
    rows = [json.loads(x) for x in (folder / "manifest.jsonl").read_text().splitlines()]
    assert [r["part"] for r in rows] == ["start", "end"] * 2
    assert rows[0]["neighbors_of_moved"] == rows[1]["neighbors_of_moved"]


def test_protons_in_another_crystal_structure():
    pool = Builder(fluorite().repeat(2)).substitute("Zr", "Y", count=4).compensate(hydration=1).generate(5)
    assert len(pool) == 5 and all(c.counts == {"H": 4, "Y": 4} for c in pool)
