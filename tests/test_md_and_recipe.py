"""Files for MD codes, trajectories that come back, and recipes that run again."""
import json

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.geometry import get_distances
from ase.io import read, write

from atomosaic import Builder, Region, read_run, rebuild, rerun, view
from atomosaic.__main__ import main
from conftest import perovskite, slab

L = lambda *i: Region.layers("Zr", i)


def wet(xy=(3, 3)):
    return slab(xy).substitute("Zr", "Y", count=4, region=L(1, 2)).compensate(hydration=0.5)


def rows(folder):
    return [json.loads(x) for x in (folder / "manifest.jsonl").read_text().splitlines()]


def all_gaps(atoms):
    return get_distances(atoms.positions, atoms.positions, cell=atoms.cell, pbc=True)[1]


def parse_data(path):
    """Independent reader for LAMMPS data files."""
    lines = path.read_text().splitlines()
    n = int(next(x for x in lines if x.endswith(" atoms")).split()[0])
    side = [float(next(x for x in lines if x.endswith(f"{a}lo {a}hi")).split()[1]) for a in "xyz"]
    tilt = next(([float(v) for v in x.split()[:3]] for x in lines if x.endswith("xy xz yz")), [0, 0, 0])
    cell = [[side[0], 0, 0], [tilt[0], side[1], 0], [tilt[1], tilt[2], side[2]]]
    at = lines.index("Masses") + 2
    names = []
    while lines[at]:
        names.append(lines[at].split("#")[1].strip())
        at += 1
    start = next(k for k, x in enumerate(lines) if x.startswith("Atoms")) + 2
    table = [x.split() for x in lines[start:start + n]]
    assert [int(w[0]) for w in table] == list(range(1, n + 1))
    return Atoms([names[int(w[1]) - 1] for w in table], positions=[[float(v) for v in w[2:5]] for w in table], cell=cell, pbc=True), tilt, side


def test_gpumd_file_has_only_columns_gpumd_knows(tmp_path):
    folder = wet().generate(2).export(tmp_path / "a", format="gpumd", fixed=Region.depth(0, 5, side="bottom"))
    row = rows(folder)[0]
    assert row["file"] == "structures/config_0001/model.xyz"
    lines = (folder / row["file"]).read_text().splitlines()
    assert lines[1].startswith('pbc="T T F" Lattice="') and lines[1].endswith("Properties=species:S:1:pos:R:3:group:I:1")
    group = [int(x.split()[4]) for x in lines[2:]]
    assert [i for i, g in zip(row["site_ids"], group) if g == 0] == row["fixed_sites"] and set(group) == {0, 1}
    plain = wet().generate(1).export(tmp_path / "b", format="gpumd")
    assert "group" not in (plain / "structures/config_0001/model.xyz").read_text()


CELLS = {"slab": lambda: wet(), "turned": lambda: Builder(perovskite()).surface((0, 0, 1), top="BaO", planes=6, repeat_xy=((2, 1), (-1, 2))).substitute("Zr", "Y", count=2),
         "hexagonal": lambda: Builder(bulk("Pt", cubic=True)).surface((1, 1, 1), top="Pt", planes=4, repeat_xy=(3, 2)).substitute("Pt", "Ni", count=3),
         "primitive": lambda: Builder(bulk("Pt", cubic=False)).repeat((3, 4, 5)).substitute("Pt", "Ni", count=7)}


@pytest.mark.parametrize("name", CELLS)
def test_lammps_data_is_the_same_structure(tmp_path, name):
    pool = CELLS[name]().generate(2)
    folder = pool.export(tmp_path / "out", format="lammps")
    for row, c in zip(rows(folder), pool):
        found, tilt, side = parse_data(folder / row["file"])
        ideal = c.atoms()
        assert found.get_chemical_symbols() == ideal.get_chemical_symbols() == row["symbols"]
        assert np.allclose(all_gaps(found), all_gaps(ideal), atol=1e-5)
        assert abs(tilt[0]) <= side[0] / 2 + 1e-6 and abs(tilt[1]) <= side[0] / 2 + 1e-6 and abs(tilt[2]) <= side[1] / 2 + 1e-6


def test_type_order_is_the_same_in_all_files(tmp_path):
    order = ["O", "H", "Y", "Zr", "Ba", "Sc"]
    folder = wet().generate(2).export(tmp_path / "a", format="lammps", type_order=order)
    for row in rows(folder):
        text = (folder / row["file"]).read_text()
        assert "6 atom types" in text and "types: O H Y Zr Ba Sc" in text
        assert "1 = O, 2 = H" in (folder / row["file"]).with_suffix(".in").read_text()
    with pytest.raises(ValueError, match="does not contain"):
        wet().generate(1).export(tmp_path / "b", format="lammps", type_order=["O"])
    with pytest.raises(ValueError, match="only used"):
        wet().generate(1).export(tmp_path / "c", type_order=order)


def test_gpumd_trajectory_comes_back_with_site_ids(tmp_path):
    folder = wet().generate(1).export(tmp_path / "out", format="gpumd")
    start = read(folder / "structures/config_0001/model.xyz")
    later = start.copy()
    row = rows(folder)[0]
    proton = row["site_ids"].index(-1)
    home = row["host_ids"][proton]
    oxygens = [k for k, (s, i) in enumerate(zip(row["symbols"], row["site_ids"])) if s == "O" and i != home]
    target = min(oxygens, key=lambda k: start.get_distance(proton, k, mic=True))
    later.positions[proton] = later.positions[target] + [0, 0, 0.98]
    later.wrap()
    write(tmp_path / "dump.xyz", [start, later], format="extxyz")
    run = read_run(tmp_path / "dump.xyz", folder, "config_0001")
    hosts = run.proton_hosts()
    assert hosts.shape == (2, 2) and hosts[0].tolist() == [i for i, s in zip(row["host_ids"], row["site_ids"]) if s < 0]
    assert hosts[1, 0] == row["site_ids"][target] and hosts[1, 1] == hosts[0, 1]
    assert run[1].arrays["site_id"].tolist() == row["site_ids"]
    assert view(run, path=tmp_path / "v.html", open_browser=False).read_text().count("config_0001 frame") == 2
    write(tmp_path / "part.xyz", start[:-1], format="extxyz")
    with pytest.raises(ValueError, match="all atoms"):
        read_run(tmp_path / "part.xyz", folder, "config_0001")
    with pytest.raises(ValueError, match="order"):
        write(tmp_path / "mixed.xyz", start[::-1], format="extxyz")
        read_run(tmp_path / "mixed.xyz", folder, "config_0001")
    with pytest.raises(ValueError, match="no structure called"):
        read_run(tmp_path / "dump.xyz", folder, "config_0009")


@pytest.mark.parametrize("scaled", [False, True])
def test_lammps_dump_comes_back_in_any_order(tmp_path, scaled):
    folder = CELLS["hexagonal"]().generate(1).export(tmp_path / "out", format="lammps")
    row = rows(folder)[0]
    a, (xy, xz, yz), side = parse_data(folder / row["file"])
    low = [min(0, xy, xz, xy + xz), min(0, yz), 0]
    high = [side[0] + max(0, xy, xz, xy + xz), side[1] + max(0, yz), side[2]]
    p = a.get_scaled_positions(wrap=False) if scaled else a.positions
    lines = []
    for step in (0, 100):
        lines += ["ITEM: TIMESTEP", str(step), "ITEM: NUMBER OF ATOMS", str(len(a)), "ITEM: BOX BOUNDS xy xz yz pp pp pp",
                  *(f"{lo} {hi} {t}" for lo, hi, t in zip(low, high, (xy, xz, yz))), "ITEM: ATOMS id type " + ("xs ys zs" if scaled else "x y z")]
        lines += [f"{k + 1} 1 {p[k][0]:.12g} {p[k][1]:.12g} {p[k][2]:.12g}" for k in np.random.default_rng(step).permutation(len(a))]
    (tmp_path / "dump").write_text("\n".join(lines + ["ITEM: TIMESTEP", "200", "ITEM: NUMBER OF ATOMS"][:2]) + "\n")
    run = read_run(tmp_path / "dump", folder, "config_0001")
    assert len(run) == 2 and run[1].get_chemical_symbols() == row["symbols"]
    assert np.allclose(all_gaps(run[1]), all_gaps(a), atol=1e-5)


def everything():
    both = L(1) | Region.layers("Zr", [1], side="bottom")
    water = Atoms("OH2", positions=[(0, 0, 0), (0.76, 0, 0.59), (-0.76, 0, 0.59)])
    yield "pool", wet().exclude_neighbors("V_O", "V_O").quota("Y", L(1), max=2).quota_per_layer("Y", "Zr", max=3).generate(4, seed=5)
    yield "pairs", wet().neighbor_pairs("Y", "Y", min=1).pairs(2, "Y", L(2), L(1), seed=3, match=["Y"])
    yield "faces", slab((3, 3), planes=13).substitute("Zr", "Y", fraction="2/9", region=both).compensate().equal_faces().generate(2)
    yield "adsorbed", wet().adsorb("H2O", "Ba", coverage="2/9").adsorb(water, "Zr", count=1, side="bottom").generate(2, seed=8)
    yield "coated", slab((3, 3)).add_amorphous_layer("SiO2", 8, 2.2, seed=4).substitute("Zr", "Y", count=2, region=~Region.part("amorphous")).generate(2)
    yield "voids", Builder(bulk("Pt", cubic=True)).repeat(2).add_empty_sites().interstitials("H", 3).min_distance("H", "H", 2.5).generate(3)
    yield "antisite", Builder(perovskite()).repeat(3).substitute("Ba", "Zr", count=1, antisite=True).substitute("Zr", "Ba", count=1, antisite=True).generate(2)
    yield "chosen", Builder(perovskite()).repeat(3).substitute("Zr", "Y", count=6).compensate(1).generate(12).most_random(3, "Y", shells=1).orientations(2, seed=9)


@pytest.mark.parametrize("name, result", list(everything()), ids=lambda x: x if isinstance(x, str) else "")
def test_recipe_gives_identical_structures(tmp_path, name, result):
    folder = result.export(tmp_path / "first")
    again = rerun(folder)
    assert [c.id for _, c in again.named()] == [c.id for _, c in result.named()] and len(result)
    for (_, a), (_, b) in zip(result.named(), again.named()):
        assert np.array_equal(a.atoms().positions, b.atoms().positions)
    second = again.export(tmp_path / "second")
    assert json.loads((second / "recipe.json").read_text()) == json.loads((folder / "recipe.json").read_text())


def test_recipe_is_the_state_at_generation(tmp_path):
    b = wet()
    pool = b.generate(2)
    b.exclude_neighbors("Y", "Y")  # a later change must not enter the saved recipe
    folder = pool.export(tmp_path / "out")
    assert [c.id for c in rerun(folder)] == [c.id for c in pool]
    assert rebuild(folder).validate().status == "feasible"


def test_command_line_run_and_other_versions(tmp_path, capsys):
    folder = wet().generate(2).export(tmp_path / "a")
    assert main(["run", str(folder / "recipe.json"), "-o", str(tmp_path / "b"), "--format", "gpumd"]) == 0
    assert "2 made; identical" in capsys.readouterr().out and (tmp_path / "b/structures/config_0002/model.xyz").exists()
    data = json.loads((folder / "recipe.json").read_text())
    data["versions"]["numpy"] = "1.0"
    (folder / "recipe.json").write_text(json.dumps(data))
    with pytest.warns(UserWarning, match="numpy 1.0"):
        rerun(folder)


def test_own_function_regions_are_refused_clearly(tmp_path):
    mine = Region(lambda p: p.layers("Zr")[0], "my layer")
    folder = slab().substitute("Zr", "Y", count=2, region=mine).generate(1).export(tmp_path / "a")
    with pytest.raises(ValueError, match="own Python function"):
        rerun(folder)


def test_pairs_can_match_the_second_shell():
    b = slab().substitute("Zr", "Y", count=12, region=L(1, 2, 3)).compensate(hydration=0.5)
    pairs = b.pairs(8, "Y", L(3), L(1), shells=2)
    assert len(pairs) == 8
    d = b.parent.distances
    for p in pairs:
        for (low, high) in ((0.1, 5), (5, 6.6)):  # 4.2 and 5.94 A
            near = lambda c, i: sum(low < d[i, j] < high for j in c.sites("Y"))
            assert near(p.start, p.start_site) == near(p.end, p.end_site)
        assert "Y (shell 2)" in p.start_neighbors


def test_relaxed_export_keeps_the_recipe(tmp_path):
    from ase.calculators.emt import EMT

    done = CELLS["hexagonal"]().generate(2, seed=4).relax(EMT(), steps=3)
    folder = done.export(tmp_path / "out", format="lammps", type_order=["Pt", "Ni"])
    assert [c.id for c in rerun(folder)] == json.loads((folder / "recipe.json").read_text())["ids"]


def test_gpumd_output_columns_are_read(tmp_path):
    folder = wet().generate(1).export(tmp_path / "out", format="gpumd")
    lines = (folder / "structures/config_0001/model.xyz").read_text().splitlines()
    head = 'Time=1000.0 ' + lines[1].split(" Properties")[0] + ' energy=-1.5 virial="1 2 3 4 5 6 7 8 9" stress="1 2 3 4 5 6 7 8 9" Properties=species:S:1:pos:R:3:vel:R:3:unwrapped_position:R:3'
    frame = [lines[0], head, *(f"{x} 0.1 0.2 0.3 {' '.join(x.split()[1:])}" for x in lines[2:])]
    (tmp_path / "dump.xyz").write_text("\n".join(frame * 3) + "\n")
    run = read_run(tmp_path / "dump.xyz", folder, "config_0001")
    assert len(run) == 3 and run[2].arrays["unwrapped_position"].shape == (len(run[2]), 3)


def test_embedded_pages_have_the_compact_mode(tmp_path):
    page = view(wet(), path=tmp_path / "v.html", open_browser=False).read_text()
    assert 'location.hash==="#embed"' in page and 'id="full"' in page
