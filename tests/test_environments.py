"""Smaller cells, transfer to other hosts and recognition of defects. Surroundings are compared here from the finished atoms only."""
import functools
import itertools
import json
from collections import Counter

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import read
from ase.neighborlist import neighbor_list
from ase.spacegroup import crystal

from atomosaic import Builder, Configuration, Parent, Region, amorphous_box, read_run
from atomosaic.environments import identify, reduce_cell, transfer
from atomosaic.environments.lattice import all_cells
from atomosaic.protons import place_protons
from conftest import fluorite, perovskite, slab

L = lambda *i: Region.layers("Zr", i)


def wet_pair(xy=(5, 4), seed=1):
    b = slab(xy).substitute("Zr", "Y", fraction="1/5", region=L(1, 2, 3)).compensate("1/2").min_distance("V_O", "V_O", 3.0)
    return b.pairs(1, "Y", L(3), L(1), seed=seed)[0]


def around(config, site, radius):
    """Element and vector of everything within the radius of one occupied site."""
    atoms = config.atoms()
    k = atoms.arrays["site_id"].tolist().index(site)
    i, j, d = neighbor_list("ijD", atoms, radius + 1e-5)
    near = Counter((atoms.symbols[n], *(np.round(v, 3) + 0.0).tolist()) for n, v in zip(j[i == k], d[i == k]))
    return atoms.symbols[k], near


def assert_kept(originals, result, centers, radius):
    for new in result:
        for old, made in zip(originals, new.structures):
            for c, n in zip(centers, new.centers):
                assert around(old, c, radius) == around(made, n, radius)


def charge(config, states):
    """Charge from the atoms alone."""
    return sum(states[s] for s in config.atoms().symbols)


BZY = {"Ba": 2, "Zr": 4, "Y": 3, "O": -2, "H": 1}


# -- smaller cells -----------------------------------------------------------
def test_every_cell_shape_once():
    sigma = lambda n: sum(d for d in range(1, n + 1) if n % d == 0)
    for n in range(1, 13):
        flat, full = list(all_cells(n, 2)), list(all_cells(n, 3))
        assert len(flat) == len({m.tobytes() for m in flat}) == sigma(n)
        assert len(full) == len({m.tobytes() for m in full}) == sum(d * sigma(d) for d in range(1, n + 1) if n % d == 0)
        assert all(round(np.linalg.det(m)) == n for m in flat + full)


@pytest.mark.parametrize("radius", [3.0, 4.5, 6.0])
def test_a_pair_gets_one_smaller_cell(radius):
    pair = wet_pair()
    result = reduce_cell(pair, radius, n=3)
    assert result.status == "ok" and result[0].cells < 20
    assert_kept([pair.start, pair.end], result, [pair.start_site, pair.end_site], radius)
    for new in result:
        a, b = (c.atoms() for c in new.structures)
        assert (a.positions == b.positions).all() and (a.cell == b.cell).all()
        changed = {int(a.arrays["site_id"][k]): (a.symbols[k], b.symbols[k]) for k in range(len(a)) if a.symbols[k] != b.symbols[k]}
        assert changed == dict(zip(new.centers, [("Y", "Zr"), ("Zr", "Y")]))  # nothing else differs
        assert charge(new.structures[0], BZY) == charge(new.structures[1], BZY) == 0 and new.structures[0].charge == 0
        assert not new.changed_sites


def test_unchanged_background_is_a_piece_of_the_original():
    pair = wet_pair()
    new = reduce_cell(pair, 4.5)[0]
    old, made = pair.start, new.structures[0]
    content = lambda c: {i: s for s, i in c.occupancy}
    assert {i: content(old).get(s) for i, s in enumerate(new.source_ids)} == {i: content(made).get(i) for i in range(len(new.source_ids))}
    assert [old.parent.symbols[s] for s in new.source_ids] == made.parent.symbols.tolist()


def test_smallest_cell_by_hand():
    """One Ni in Pt: the smallest cell is the one whose shortest period exceeds the radius."""
    c = Builder(bulk("Pt", cubic=True)).repeat(3).substitute("Pt", "Ni", count=1).generate(1)[0]
    center = c.sites("Ni")[0]
    d = 3.92 / 2**0.5  # nearest neighbours
    for radius, sites in ((0.9 * d, 1), (1.01 * d, 2)):
        result = reduce_cell(c, radius, [center])
        periods = {}
        for n in range(1, 30):
            best = 0
            for m in all_cells(n, 3):
                cell = m @ bulk("Pt").cell.array
                points = np.array([v for v in itertools.product(range(-6, 7), repeat=3) if any(v)]) @ cell
                best = max(best, np.linalg.norm(points, axis=1).min())
            periods[n] = best
            if best > radius:
                break
        assert result[0].cells == len(result[0].source_ids) == n >= sites
        assert result.largest_searched == n


def test_exact_composition_is_refused_by_counting():
    pair = wet_pair()
    result = reduce_cell(pair, 4.5, composition=0)
    assert result.status == "impossible counts" and not result and "multiples of 20" in result.reason
    # 12 Y, 3 V_O and 6 H in 20 units: no smaller number of units gives three whole numbers
    assert all((12 * k % 20, 3 * k % 20, 6 * k % 20) != (0, 0, 0) for k in range(1, 20))


def test_exact_composition_is_found_again_in_a_doubled_slab():
    """The original pair is hidden in a slab of twice the size. The search is not told where."""
    pair = wet_pair()
    small = pair.start.parent
    big = Parent(small.atoms.repeat((2, 1, 1)), surface=True)
    n, shift = len(small), big.atoms.positions[0] - small.atoms.positions[0]

    def double(first, second):
        occupancy = {(s, i) for s, i in first.occupancy} | {(s, i + n) for s, i in second.occupancy}
        protons = [(o, np.array(p) + shift) for o, p in first.protons] + [(o + n, np.array(p) + shift + small.atoms.cell[0]) for o, p in second.protons]
        return Configuration(big, frozenset(occupancy), tuple((o, tuple(p)) for o, p in protons), 0)
    large = [double(pair.start, pair.start), double(pair.end, pair.start)]
    assert len(large[0].atoms()) == 1206
    result = reduce_cell(large, 4.5, composition=0)
    assert result.status == "ok" and result[0].cells == 20 and result.largest_searched == 20
    assert [len(c.atoms()) for c in result[0].structures] == [603, 603]
    assert result[0].structures[0].counts == pair.start.counts
    assert_kept(large, result, [pair.start_site, pair.end_site], 4.5)


def test_exact_composition_with_an_unrelated_background():
    """Nothing is repeated in this 10 x 4 slab, so the background has to be rearranged."""
    pair = wet_pair((10, 4), seed=3)
    result = reduce_cell(pair, 4.5, composition=0, max_changes=None, apart={("V_O", "V_O"): 3.0})
    assert result.status == "ok" and result[0].cells == 20
    assert [c.counts for c in result[0].structures] == [{"H": 6, "V_O": 3, "Y": 12}] * 2
    assert_kept([pair.start, pair.end], result, [pair.start_site, pair.end_site], 4.5)


def test_changed_background_meets_every_rule():
    pair = wet_pair()
    result = reduce_cell(pair, 4.5, composition="1/4", max_changes=None, apart={("V_O", "V_O"): 3.0}, n=2)
    assert result.status == "ok"
    assert_kept([pair.start, pair.end], result, [pair.start_site, pair.end_site], 4.5)
    for new in result:
        for old, made in zip((pair.start, pair.end), new.structures):
            for s in ("Y", "V_O", "H"):
                share = len(made.sites(s)) / new.cells / (len(old.sites(s)) / 20)
                assert 0.75 - 1e-9 <= share <= 1.25 + 1e-9
            v = made.sites("V_O")
            assert charge(made, BZY) == 0 and (len(v) < 2 or min(made.parent.distances[i, j] for i, j in itertools.combinations(v, 2)) >= 3)
            assert all(i in {i for row in made.parent.layers("Zr")[:3] for i in row} for i in made.sites("Y"))  # dopants stay in their layers
    limited = reduce_cell(pair, 4.5, composition="1/4", max_changes=1, apart={("V_O", "V_O"): 3.0})
    assert len(limited[0].changed_sites) <= 1 and limited[0].cells >= result[0].cells


def test_common_cell_can_be_larger_than_either_alone():
    """Two single dopants at neighbouring sites: each alone repeats earlier than both together."""
    b = Builder(bulk("Pt", cubic=True)).repeat(4).substitute("Pt", "Ni", count=1)
    i, j = 0, int(np.argsort(b.parent.distances[0])[1])
    first, second = (Configuration(b.parent, frozenset({("Ni", k)}), (), None) for k in (i, j))
    d = b.parent.distances[i, j]
    alone = [reduce_cell(c, 0.9 * d, [k])[0].cells for c, k in ((first, i), (second, j))]
    both = reduce_cell([first, second], 0.9 * d)
    assert alone == [1, 1] and both[0].cells == 2
    assert_kept([first, second], both, [i, j], 0.9 * d)


@pytest.mark.parametrize("host", ["fluorite", "oblique", "hexagonal slab", "shuffled"])
def test_other_hosts(host):
    states = {"Zr": 4, "Y": 3, "O": -2}
    if host == "hexagonal slab":
        b = Builder(fluorite()).surface((1, 1, 1), top="O", planes=9, repeat_xy=(4, 4), termination=2)
    elif host == "oblique":
        b = Builder(fluorite()).repeat([[2, 1, 0], [0, 2, 1], [1, 0, 2]])
    elif host == "shuffled":
        atoms = fluorite().repeat(2)
        b = Builder(atoms[np.random.default_rng(0).permutation(len(atoms))])
    else:
        b = Builder(fluorite()).repeat(2)
    c = b.substitute("Zr", "Y", count=2).compensate().generate(1, seed=2)[0]
    center = c.sites("Y")[0]
    result = reduce_cell(c, 3.0, [center])
    assert result.status == "ok"
    assert_kept([c], result, [center], 3.0)
    assert charge(result[0].structures[0], states) == 0
    if host == "hexagonal slab":  # the thickness stays
        assert np.ptp(result[0].parent.heights) == pytest.approx(np.ptp(c.parent.heights), abs=1e-6)


def test_bad_input_is_explained():
    pair = wet_pair()
    with pytest.raises(ValueError, match="outside the kept regions"):
        reduce_cell(pair, 3.0, [pair.start_site])
    with pytest.raises(ValueError, match="State the centers"):
        reduce_cell(pair.start, 3.0)
    with pytest.raises(ValueError, match="share one parent"):
        reduce_cell([pair.start, wet_pair().end], 3.0)
    with pytest.raises(ValueError, match="Unknown species"):
        reduce_cell(pair, 3.0, apart={("V_O", "Sc"): 3.0})
    glass = Parent(amorphous_box("SiO2", 2.0, 60, seed=1).atoms)
    with pytest.raises(ValueError, match="no repeat unit"):
        reduce_cell(Configuration(glass, frozenset({("V_O", int(min(glass.sites("O"))))}), (), 2), 3.0, [0])
    rattled = perovskite().repeat(3)
    rattled.rattle(0.1, seed=1)
    with pytest.raises(ValueError, match="no repeat unit"):
        reduce_cell(Builder(rattled).substitute("Zr", "Y", count=1).generate(1)[0], 3.0, [0])
    nothing = reduce_cell(pair, 12.0)
    assert nothing.status == "no common cell" and nothing.largest_searched == 19


def test_time_limit_is_not_called_impossible():
    c = Builder(bulk("Pt", cubic=True)).repeat(5).substitute("Pt", "Ni", count=20).generate(1, unique=False)[0]
    result = reduce_cell(c, 8.5, c.sites("Ni")[:1], time_limit=0.5)
    assert result.status == "time limit" and not result


def test_export_also_reports_a_failure(tmp_path):
    pair = wet_pair()
    result = reduce_cell(pair, 4.5, n=2)
    folder = result.export(tmp_path / "a", format="vasp")
    report = json.loads((folder / "report.json").read_text())
    assert len(report["structures"]) == 2 * len(result) and report["status"] == "ok"
    for row in report["structures"]:
        back = read(folder / row["file"])
        made = result[row["candidate"] - 1].structures[row["structure"] - 1]
        assert Counter(back.symbols) == Counter(made.atoms().symbols) and list(back.symbols) == row["symbols"]
    empty = reduce_cell(pair, 4.5, composition=0).export(tmp_path / "b")
    assert json.loads((empty / "report.json").read_text())["status"] == "impossible counts" and not list((empty / "structures").iterdir())


# -- transfer ----------------------------------------------------------------
@functools.cache
def trapped():
    """Three Y, one of them next to both a vacancy and a proton."""
    parent = Builder(perovskite().repeat(4)).parent
    d, zr, oxygen = parent.distances, sorted(parent.sites("Zr")), sorted(parent.sites("O"))
    y = zr[0]
    empty, wet = [o for o in oxygen if d[y, o] < 2.5][:2]
    far = [i for i in zr if d[y, i] > 7][:2]
    occupancy = frozenset({*(("Y", i) for i in (y, *far)), ("V_O", empty), ("H", wet)})
    return Configuration(parent, occupancy, place_protons(parent, occupancy, np.random.default_rng(1)), 0), y


def motif(config, center, radius, names=None):
    """Distances from the centre to every defect, and between the defects."""
    p, names = config.parent, names or {}
    near = [(names.get(s, s), p.atoms.positions[i]) for s, i in config.occupancy if p.distances[center, i] <= radius]
    near += [("proton", np.array(x)) for o, x in config.protons if p.distances[center, o] <= radius]
    probe = Atoms("X" * (len(near) + 1), positions=[p.atoms.positions[center], *(x for _, x in near)], cell=p.atoms.cell, pbc=p.atoms.pbc)
    d = probe.get_all_distances(mic=True)
    labels = ["center", *(s for s, _ in near)]
    return sorted((*sorted((labels[i], labels[j])), round(d[i, j], 2)) for i, j in itertools.combinations(range(len(labels)), 2))


def test_back_into_the_same_host_at_another_site():
    c, y = trapped()
    for at in (sorted(c.parent.sites("Zr"))[0], sorted(c.parent.sites("Zr"))[-1]):
        found = transfer(c, c.parent, y, at, 4.5)
        assert len(found) >= 1 and found[0].residual_A < 1e-6 and found[0].strain < 1e-6
        assert all(motif(t.configuration, at, 4.5) == motif(c, y, 4.5) for t in found)
        assert len({t.configuration.occupancy for t in found}) <= 24  # the proper rotations of a cube
        assert all(np.linalg.det(t.rotation) == pytest.approx(1) for t in found)


def test_other_dopant_and_other_host():
    c, y = trapped()
    tin = Builder(Atoms(perovskite(4.12).get_chemical_symbols(), positions=perovskite(4.12).positions, cell=[4.12] * 3, pbc=True)).repeat(4)
    atoms = tin.parent.atoms
    atoms.symbols[atoms.symbols == "Zr"] = "Sn"
    tin = Builder(atoms, oxidation_states={"Sn": 4})
    at = sorted(tin.parent.sites("Sn"))[5]
    found = transfer(c, tin, y, at, 4.5, {"Zr": "Sn", "Y": "Sc"}, oxidation_states={"Sn": 4})
    best = found[0].configuration
    assert best.atoms().symbols[best.atoms().arrays["site_id"].tolist().index(at)] == "Sc"
    assert found[0].strain == pytest.approx(0.08 / 4.2, abs=1e-6)
    assert best.charge == charge(best, {"Ba": 2, "Sn": 4, "Sc": 3, "O": -2, "H": 1})
    for o, x in best.protons:  # the bond keeps its length and its oxygen
        assert np.linalg.norm(np.array(x) - best.parent.atoms.positions[o]) == pytest.approx(0.98) and best.parent.symbols[o] == "O"
    count = lambda config, site: Counter(s for s, i in config.occupancy if config.parent.distances[site, i] <= 4.5)
    assert count(best, at) == Counter({"Sc" if s == "Y" else s: n for s, n in count(c, y).items()})


def test_turned_shuffled_and_strained_target():
    c, y = trapped()
    atoms = perovskite().repeat(4)
    atoms = atoms[np.random.default_rng(3).permutation(len(atoms))]
    atoms.rotate(33, (1, 2, 3), rotate_cell=True)
    strained = atoms.copy()
    strained.set_cell(atoms.cell.array @ np.diag([1.03, 1.0, 0.98]), scale_atoms=True)
    for target, strain in ((atoms, 0), (strained, 0.03)):
        b = Builder(target)
        at = sorted(b.parent.sites("Zr"))[7]
        found = transfer(c, b, y, at, 4.5)
        assert found[0].strain == pytest.approx(strain, abs=1e-6) and found[0].matched == found[0].total
        if not strain:
            assert motif(found[0].configuration, at, 4.5) == motif(c, y, 4.5)


def test_bulk_to_surface_and_distorted_host():
    c, y = trapped()
    b = slab((5, 5))
    second = b.parent.layers("Zr")[2][3]
    found = transfer(c, b, y, second, 4.5)
    assert motif(found[0].configuration, second, 4.5) == motif(c, y, 4.5)
    top = b.parent.layers("Zr")[0][3]
    with pytest.raises(ValueError, match="no partner"):
        transfer(c, b, y, top, 4.5)
    assert transfer(c, b, y, top, 4.5, min_match=0.6)[0].matched < found[0].total
    rough = perovskite().repeat(4)
    rough.rattle(0.05, seed=2)
    result = transfer(c, Builder(rough), y, int(np.flatnonzero(rough.symbols == "Zr")[9]), 4.5)[0]
    assert 0.01 < result.residual_A < 0.3


def test_mirror_image_is_not_used():
    """Four different dopants around a site form a handed group."""
    host = bulk("Pt", cubic=True).repeat(4)
    p = Parent(host)
    d = host.get_distances(0, range(len(host)), mic=True, vector=True)
    find = lambda v: int(np.argmin(np.linalg.norm(d - np.array(v) * 1.96, axis=1)))
    sites = [find(v) for v in ((1, 1, 0), (0, 1, 1), (2, 0, 0))]
    c = Configuration(p, frozenset({("Ni", 0), *zip(("Cu", "Ag", "Au"), sites)}), (), None)

    def hand(config):
        place = {s: i for s, i in config.occupancy}
        v = host.get_distances(place["Ni"], [place[s] for s in ("Cu", "Ag", "Au")], mic=True, vector=True)
        return round(np.linalg.det(v), 3)
    found = transfer(c, p, 0, 17, 4.5)
    assert len(found) == 24 and {hand(t.configuration) for t in found} == {hand(c)} and hand(c) != 0


def test_refused_transfers_say_why():
    c, y = trapped()
    with pytest.raises(ValueError, match="already holds a defect"):
        transfer(c, c, y, y, 4.5)
    with pytest.raises(ValueError, match="is needed there"):
        transfer(c, c.parent, y, min(c.parent.sites("O")), 4.5)
    with pytest.raises(ValueError, match="half the shortest period"):
        transfer(c, c.parent, y, y, 9.0)
    with pytest.raises(ValueError, match="cannot be placed"):
        transfer(c, Builder(perovskite(5.5)).repeat(4), y, 1, 4.5)
    with pytest.raises(ValueError, match="target cell is too small"):
        transfer(c, Builder(perovskite()).repeat(1), y, 1, 4.5)
    other = c.parent
    kept = transfer(c, Configuration(other, frozenset({("Y", max(other.sites("Zr") - set(c.sites("Y"))))}), (), -1), y, min(other.sites("Zr")), 4.5)
    assert all(len(t.configuration.sites("Y")) >= 2 for t in kept)


# -- recognise defects -------------------------------------------------------
def finished(c, seed, shift=(0.0, 0.0, 0.0), strain=1.0, noise=0.12):
    """A structure as another program would return it: new order, moved, slightly strained, wrapped and relaxed."""
    atoms, rng = c.atoms(), np.random.default_rng(seed)
    atoms = Atoms(atoms.symbols, positions=atoms.positions + rng.normal(0, noise, (len(atoms), 3)), cell=atoms.cell, pbc=atoms.pbc)
    atoms.set_cell(atoms.cell.array * strain, scale_atoms=True)
    atoms.positions += shift
    atoms.wrap()
    return atoms[rng.permutation(len(atoms))]


@pytest.mark.parametrize("seed", range(4))
def test_defects_of_a_relaxed_file_are_found_again(seed, tmp_path):
    b = Builder(perovskite().repeat(3)).substitute("Zr", "Y", count=4).compensate("1/2")
    c = b.generate(1, seed=seed)[0]
    finished(c, seed, strain=1.01).write(tmp_path / "CONTCAR", format="vasp")
    found = identify(tmp_path / "CONTCAR", Builder(perovskite().repeat(3)))
    assert found.configuration.occupancy == c.occupancy and found.configuration.charge == 0 and not found.left_out
    assert found.strain == pytest.approx(1 - 1 / 1.01, abs=2e-3) or found.strain == pytest.approx(0.01, abs=2e-3)
    for (o, x), (q, y) in zip(found.configuration.protons, sorted(c.protons)):
        assert o == q and np.linalg.norm(np.array(x) - found.configuration.parent.atoms.positions[o]) == pytest.approx(0.98)


def test_moved_origin_gives_an_equivalent_structure():
    c = Builder(perovskite().repeat(3)).substitute("Zr", "Y", count=3).compensate("1/3").generate(1, seed=1)[0]
    found = identify(finished(c, 1, shift=(1.3, -0.7, 5.1)), Builder(perovskite().repeat(3))).configuration

    def fingerprint(config):
        kind = {i: s for s, i in config.occupancy}
        ids = sorted(kind)
        return sorted((*sorted((kind[i], kind[j])), round(config.parent.distances[i, j], 3)) for i, j in itertools.combinations(ids, 2))
    assert found.counts == c.counts and fingerprint(found) == fingerprint(c)


def test_slab_with_water_and_what_cannot_be_read():
    b = slab((3, 3)).substitute("Zr", "Y", count=2, region=L(1)).compensate().adsorb("H2O", "Ba", count=2)
    c = b.generate(1, seed=2)[0]
    atoms, host = finished(c, 2, noise=0.03), slab((3, 3))
    with pytest.raises(ValueError, match="6 atoms are not on a host site"):
        identify(atoms, host)
    found = identify(atoms, host, leave_out=True)
    assert Counter(atoms.symbols[list(found.left_out)]) == {"H": 4, "O": 2}
    assert found.configuration.occupancy == c.occupancy
    with pytest.raises(ValueError, match="not that of the host"):
        identify(atoms, slab((2, 3)))


def test_a_known_proton_may_stay_where_it_was():
    """A relaxed O-H bond can be closer to its neighbours than the limits for new bonds."""
    parent = Builder(perovskite().repeat(4)).parent
    y = min(parent.sites("Zr"))
    o = next(i for i in sorted(parent.sites("O")) if parent.distances[y, i] < 2.5)
    toward = parent.atoms.get_distance(o, y, mic=True, vector=True)
    side = np.cross(toward, [0.3, 1, 0.2])
    bond = 0.98 * (0.72 * toward / np.linalg.norm(toward) + 0.694 * side / np.linalg.norm(side))
    c = Configuration(parent, frozenset({("Y", y), ("H", o)}), ((o, tuple(parent.atoms.positions[o] + bond)),), 0)
    h = c.atoms()
    assert min(h.get_distances(len(h) - 1, [y], mic=True)) < 1.7
    assert not identify(h, parent).close_protons
    bad = h.copy()
    bad.positions[-1] = h.positions[h.arrays["site_id"].tolist().index(o)] + 0.7 * toward / np.linalg.norm(toward)  # points at the cation
    assert identify(bad, parent).close_protons.keys() == {o}
    result = reduce_cell(c, 3.0, [y])
    assert result.status == "ok"
    assert_kept([c], result, [y], 3.0)
    assert transfer(c, parent, y, max(parent.sites("Zr")), 4.5)[0].residual_A < 1e-6


def test_a_run_of_an_exported_small_cell_can_be_read(tmp_path):
    b = slab((4, 3)).substitute("Zr", "Y", count=1, region=L(1)).compensate(1)
    c = b.generate(1, seed=1)[0]
    result = reduce_cell(c, 3.0, c.sites("Y"))
    assert result.status == "ok"
    folder = result.export(tmp_path / "small", format="gpumd")
    run = read_run(folder / "structures/cell_0001_1/model.xyz", folder, "cell_0001_1")
    assert run[0].arrays["site_id"].tolist() == result[0].structures[0].atoms().arrays["site_id"].tolist()
    assert run.proton_hosts()[0].tolist() == [o for o, _ in result[0].structures[0].protons]


def test_oxidation_states_of_the_builder_are_used():
    cell = crystal(["Sr", "Ti", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0)], spacegroup=221, cellpar=[3.905] * 3 + [90] * 3)
    T = lambda *i: Region.layers("Ti", list(i))
    b = Builder(cell, oxidation_states={"Ti": 4}).surface((0, 0, 1), top="SrO", planes=12, repeat_xy=(5, 4))
    pair = b.substitute("Ti", "Al", count=8, region=T(1, 2, 3)).compensate().pairs(1, "Al", start=T(3), end=T(1), seed=1)[0]
    result = reduce_cell(pair, 4.5)
    for c in result[0].structures:
        assert charge(c, {"Sr": 2, "Ti": 4, "Al": 3, "O": -2}) == 0 and c.charge == 0
    b.parent.oxidation_states = {}
    assert "NOT checked" in reduce_cell(pair, 4.5).reason


@pytest.mark.parametrize("seed, options", [*((s, {}) for s in range(5, 10)), (7, {"composition": "1/2", "max_changes": None})])
def test_no_proton_enters_the_kept_region(seed, options):
    b = slab((5, 4)).substitute("Zr", "Y", count=12, region=L(1, 2, 3)).compensate("1/2")
    for pair in b.pairs(3, "Y", start=L(3), end=L(1), seed=seed):
        result = reduce_cell(pair, 4.5, **options)
        assert_kept([pair.start, pair.end], result, sorted([pair.start_site, pair.end_site]), 4.5)
