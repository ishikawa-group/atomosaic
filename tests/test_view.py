"""The page is checked in a browser by hand; these tests cover the data it receives."""
import json
import re


from ase import Atoms

from atomosaic import Region, view
from atomosaic.__main__ import main
from conftest import slab

L = lambda *i: Region.layers("Zr", i)


def data(path):
    return json.loads(re.search(r'id="data">(.*?)</script>', path.read_text(encoding="utf-8"), re.S).group(1))


def test_pair_page_holds_both_structures_and_vacancies(tmp_path):
    b = slab((3, 3)).substitute("Zr", "Y", count=8, region=L(1, 2, 3)).compensate(hydration=0.5)
    pair = b.pairs(1, "Y", L(3), L(1))[0]
    start, end = data(view(pair, path=tmp_path / "p.html", open_browser=False))
    assert (start["name"], end["name"]) == ("start", "end")
    assert start["positions"] == end["positions"] and len(start["markers"]) == 2
    changed = {i for i, a, c in zip(start["site_id"], start["symbols"], end["symbols"]) if a != c}
    assert changed == {pair.start_site, pair.end_site}


def test_file_names_cannot_break_the_page(tmp_path):
    atoms = Atoms("OH", positions=[(0, 0, 0), (0, 0, 1)])
    name = tmp_path / "a<b>.xyz"
    atoms.write(name)
    page = view(name, path=tmp_path / "p.html", open_browser=False)
    assert data(page)[0]["name"] == "a<b>.xyz" and "a<b>" not in page.read_text()
    assert data(page)[0]["cell"] is None


def test_command_line(tmp_path, capsys):
    assert main(["view", "--no-open", "-o", str(tmp_path / "e.html")]) == 0
    assert main(["view", "--no-open", str(tmp_path / "missing.xyz")]) == 1
    assert "missing.xyz" in capsys.readouterr().err


def test_parts_survive_export_and_reach_the_page(tmp_path):
    from ase.io import read

    b = slab((3, 3)).add_amorphous_layer("SiO2", 8, 2.2, seed=1)
    b.substitute("Zr", "Y", count=4).compensate(hydration=0.5, region=Region.part("crystal"))
    folder = b.generate(1).export(tmp_path / "out")
    file = next((folder / "structures").iterdir())
    atoms = read(file)
    crystal = len(slab((3, 3)).parent)
    assert all((p == "crystal") == (s < crystal) for p, s in zip(atoms.arrays["part"], atoms.arrays["site_id"]) if s >= 0)
    assert data(view(file, path=tmp_path / "p.html", open_browser=False))[0]["part"] == atoms.arrays["part"].tolist()


def names(page):
    return [s["name"] for s in data(page)]


def test_every_stage_from_bulk_to_relaxed(tmp_path):
    from ase.calculators.emt import EMT
    from ase.build import bulk
    from atomosaic import Builder

    b = Builder(bulk("Pt", cubic=True)).surface((1, 1, 1), top="Pt", planes=3, repeat_xy=(2, 2))
    out = tmp_path / "p.html"
    assert names(view(b, path=out, open_browser=False)) == ["Bulk", "Surface (1 1 1), Pt on top"]
    pool = b.substitute("Pt", "Ni", count=2).generate(2)
    done = pool.relax(EMT(), steps=3)
    frames = data(view(done, path=out, open_browser=False, history=True))
    assert [f["name"] for f in frames] == ["Bulk", "Surface (1 1 1), Pt on top", "config_0001, before relaxation", "config_0001, relaxed",
                                           "config_0002, before relaxation", "config_0002, relaxed"]
    assert [f["compare"] for f in frames] == [None, None, 1, 2, 1, 4] and "eV" in frames[3]["note"]
    changed = [i for i, s in zip(frames[2]["site_id"], frames[2]["symbols"]) if s != frames[1]["symbols"][i]]
    assert changed == pool[0].sites("Ni")
    assert frames[3]["positions"] != frames[2]["positions"]
    for item, n in ((done.results["config_0001"], 2), (pool, 2), (pool[0], 1), ([b, pool[0]], 3)):
        assert len(names(view(item, path=out, open_browser=False))) == n


def test_all_structure_steps_are_kept(tmp_path):
    from conftest import perovskite
    from atomosaic import Builder

    b = Builder(perovskite()).repeat((1, 1, 2)).surface((0, 0, 1), top="BaO", planes=4, repeat_xy=(3, 3)).add_amorphous_layer("SiO2", 8, 2.2)
    pair = b.substitute("Zr", "Y", count=2).pairs(1, "Y", L(1), L(2))[0]
    frames = data(view(pair, path=tmp_path / "p.html", open_browser=False, history=True))
    assert [f["name"] for f in frames] == ["Bulk", "Supercell 1 x 1 x 2", "Surface (0 0 1), BaO on top", "With SiO2 layer", "start", "end"]
    assert [f["compare"] for f in frames][-2:] == [3, 4]


def test_trajectory_shows_all_frames_up_to_a_limit(tmp_path):
    from ase.io import write

    write(tmp_path / "md.extxyz", [Atoms("O", positions=[(k, 0, 0)]) for k in range(250)])
    frames = data(view(tmp_path / "md.extxyz", path=tmp_path / "p.html", open_browser=False))
    assert len(frames) == 100 and frames[0]["positions"][0][0] == 0 and frames[-1]["positions"][0][0] == 249
    assert frames[-1]["note"] == "Frame 250 of 250."
