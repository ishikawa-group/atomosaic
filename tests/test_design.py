"""The design page: steps to structures, the script it writes, exports, and who may talk to the server."""
import io
import json
import threading
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pytest
from ase.io import read

from atomosaic.design import TYPES, Design, build, export, page, serve, surfaces
from conftest import slab

CUT = {"kind": "surface", "miller": [0, 0, 1], "top": "BaO", "termination": 1, "planes": 8, "repeat_xy": [3, 3], "vacuum_total_A": 20}


def made(kind):
    elements, a, c = TYPES[kind][3]
    return {"type": kind, "elements": elements.split(), "a": a, "c": c}


CERIA = made("Fluorite AX2")


def doc(*steps, start=None, **more):
    return {"start": start or made("Perovskite ABX3"), "oxidation_states": {}, "steps": list(steps), "n": 1, "seed": 0, **more}


def sites(d, element, k=1):
    return sorted(Design(d).b.parent.sites(element))[:k]


def changed(answer, frame=0):
    """Site -> element for every site that differs from the parent, with missing atoms as None."""
    f = answer["frames"][frame]
    there = dict(zip(f["site_id"], f["symbols"]))
    return {i: there.get(i) for i, s in enumerate(answer["symbols"]) if there.get(i) != s}


def test_chosen_atoms_are_the_ones_that_change():
    base = doc({"kind": "repeat", "repeats": [3, 3, 3]})
    zr, o = sites(base, "Zr", 2), sites(base, "O", 1)
    answer = build(doc(*base["steps"], {"kind": "pick", "sites": zr, "to": "Y"}, {"kind": "pick", "sites": o, "to": "vacancy"}))
    assert answer["status"] == "feasible" and answer["charge"] == 0
    assert changed(answer) == {zr[0]: "Y", zr[1]: "Y", o[0]: None}


def test_last_choice_counts_and_own_element_restores():
    base = doc({"kind": "repeat", "repeats": [2, 2, 2]})
    a, b = sites(base, "Zr", 2)
    picks = [{"kind": "pick", "sites": [a, b], "to": "Y"}, {"kind": "pick", "sites": [a], "to": "Sc"}]
    assert changed(build(doc(*base["steps"], *picks))) == {a: "Sc", b: "Y"}
    back = build(doc(*base["steps"], *picks, {"kind": "pick", "sites": [a, b], "to": "Zr"}))
    assert changed(back) == {} and back["status"] == ""


def test_hand_and_random_go_together_and_balance_uses_the_chosen_vacancy():
    base = doc(CUT)
    zr, o = sites(base, "Zr", 1), sites(base, "O", 1)
    steps = [CUT, {"kind": "pick", "sites": zr, "to": "Y"}, {"kind": "pick", "sites": o, "to": "vacancy"},
             {"kind": "random", "host": "Zr", "dopant": "Y", "count": 3, "region": None}, {"kind": "compensate", "hydration": "0", "vacancy": "O"},
             {"kind": "apart", "a": "V_O", "b": "V_O"}]
    answer = build(doc(*steps, n=3))
    assert len(answer["frames"]) == 3 and answer["defects"] == {"Y": 4, "V_O": 2, "H": 0} and answer["charge"] == 0
    for k in range(3):
        new = changed(answer, k)
        assert new[zr[0]] == "Y" and new[o[0]] is None and sorted(map(str, new.values())) == ["None"] * 2 + ["Y"] * 4


def test_random_vacancies_add_to_the_chosen_ones():
    base = doc({"kind": "repeat", "repeats": [3, 3, 3]})
    o = sites(base, "O", 2)
    steps = [*base["steps"], {"kind": "pick", "sites": o, "to": "vacancy"}]
    for region in (None, ["ids", [sorted(Design(base).b.parent.sites("O"))[10:20]]]):
        new = changed(build(doc(*steps, {"kind": "vacancies", "element": "O", "count": 3, "region": region})))
        assert len(new) == 5 and set(o) <= set(new)


def test_impossible_rules_are_explained_and_keep_the_picture():
    zr = sites(doc(CUT), "Zr", 1)
    answer = build(doc(CUT, {"kind": "pick", "sites": zr, "to": "Y"}, {"kind": "compensate", "hydration": "0", "vacancy": "O"}))
    assert answer["status"] == "infeasible" and answer["report"] and changed(answer) == {zr[0]: "Y"}


@pytest.mark.parametrize("kind", list(TYPES))
def test_script_makes_the_same_structure(kind, tmp_path, monkeypatch):
    d = doc({"kind": "repeat", "repeats": [2, 2, 2]}, {"kind": "strain", "amount": 0.01}, start=made(kind))
    host = made(kind)["elements"][0]
    d["steps"] += [{"kind": "pick", "sites": sites(d, host), "to": "Y"}, {"kind": "random", "host": host, "dopant": "Sc", "count": 2, "region": None}]
    monkeypatch.chdir(tmp_path)
    space = {}
    exec(build(d)["script"], space)
    assert [c.id for c in space["pool"]] == [c.id for c in Design(d).pool()]
    saved = read(tmp_path / "structures/structures/config_0001.vasp")
    shown = build(d)["frames"][0]
    assert sorted(saved.symbols) == sorted(shown["symbols"]) and np.allclose(saved.cell, shown["cell"])


def test_crystal_types():
    count = {"Perovskite ABX3": 5, "Fluorite AX2": 12, "Rock salt AX": 8, "Rutile AX2": 6, "Wurtzite AX": 4, "Zinc blende AX": 8, "fcc metal": 4, "bcc metal": 2, "hcp metal": 2}
    shortest = {"Perovskite ABX3": 2.1, "Fluorite AX2": 2.343, "Rock salt AX": 2.105, "Rutile AX2": 1.95, "Wurtzite AX": 1.95, "Zinc blende AX": 2.343,
                "fcc metal": 2.772, "bcc metal": 2.485, "hcp metal": 2.9}
    for kind in TYPES:
        parent = Design(doc(start=made(kind))).b.parent
        assert len(parent) == count[kind]
        assert parent.distances[parent.distances > 0.1].min() == pytest.approx(shortest[kind], abs=0.03), kind
    other = build(doc(start={"type": "Perovskite ABX3", "elements": ["Sr", "Ti", "O"], "a": 3.905}))
    assert other["elements"] == {"O": 3, "Sr": 1, "Ti": 1}
    for wrong in (["Sr", "O"], ["Sr", "Qq", "O"], ["O", "O", "O"]):
        with pytest.raises(ValueError, match="needs 3 different"):
            build(doc(start={"type": "Perovskite ABX3", "elements": wrong, "a": 4}))


def test_amorphous_box_and_layer(tmp_path, monkeypatch):
    glass = doc({"kind": "random", "host": "Si", "dopant": "Al", "count": 4, "region": None}, {"kind": "compensate", "hydration": "0", "vacancy": "O"},
                start={"amorphous": "SiO2", "n_atoms": 150, "density_g_cm3": 2.2})
    inside = {"region": ["part", ["crystal"]]}
    layer = {"kind": "add_amorphous_layer", "composition": "SiO2", "thickness_A": 8, "density_g_cm3": 2.2, "side": "top", "seed": 0}
    coated = doc(CUT, layer, {"kind": "random", "host": "Zr", "dopant": "Y", "count": 2, **inside}, {"kind": "compensate", "hydration": "0", "vacancy": "O", **inside})
    monkeypatch.chdir(tmp_path)
    for d, parts in ((glass, ["amorphous"]), (coated, ["amorphous", "crystal"])):
        answer = build(d)
        assert answer["parts"] == parts and answer["charge"] == 0 and any("first guess" in x for x in answer["report"])
        space = {}
        exec(answer["script"].replace('"structures"', repr(parts[-1])), space)
        assert [c.id for c in space["pool"]] == [c.id for c in Design(d).pool()]
    part = Design(coated).b.parent.atoms.arrays["part"]
    assert all(part[i] == "crystal" for i in changed(build(coated)))
    with pytest.raises(ValueError, match="limited to"):
        build(doc(start={"amorphous": "SiO2", "n_atoms": 30000, "density_g_cm3": 2.2}))
    with pytest.raises(ValueError, match="between 0 and 60"):
        build(doc(CUT, {**layer, "thickness_A": 500}))


def test_dopants_near_a_height_and_chosen_vacancy_outside_it():
    near = {"region": ["near_plane", [0.5, 3.0]]}
    base = doc({"kind": "repeat", "repeats": [2, 2, 4]})
    parent = Design(base).b.parent
    o = [next(i for i in sorted(parent.sites("O")) if parent.heights[i] < 1)]
    answer = build(doc(*base["steps"], {"kind": "random", "host": "Zr", "dopant": "Y", "count": 4, **near}, {"kind": "pick", "sites": o, "to": "vacancy"},
                       {"kind": "compensate", "hydration": "0", "vacancy": "O", **near}))
    new = changed(answer)
    assert len(new) == 6 and o[0] in new
    assert all(abs(parent.heights[i] - parent.period / 2) <= 3.001 for i in new if i != o[0])


def test_surface_list_and_cut():
    found = surfaces(doc({"kind": "repeat", "repeats": [3, 3, 3]}, start=CERIA, oxidation_states={"Ce": 4}, max_index=1, min_thickness_A=10))
    best = found["slabs"][1]
    assert best["options"]["miller"] == (1, 1, 1) and not best["charged"] and not found["conventional"]
    steps = [{"kind": "surface", **best["options"], "repeat_xy": [2, 2], "vacuum_total_A": 15}]
    answer = build(json.loads(json.dumps(doc(*steps, start=CERIA))))
    assert answer["surface"] and answer["layers"]["Ce"] == 4


def test_unknown_charge_is_said():
    found = surfaces(doc(start=CERIA))["slabs"]
    assert "charge not checked" not in found[0]["text"] and all("charge not checked" in s["text"] for s in found if "bulk composition" not in s["text"])


def test_files_and_exports(tmp_path):
    slab((2, 2), planes=8).parent.atoms.write(tmp_path / "POSCAR", format="vasp", direct=True, sort=True)
    d = doc(start={"name": "POSCAR", "text": (tmp_path / "POSCAR").read_text(), "surface": True})
    assert build(d)["layers"]["Zr"] == 4
    name, _, body = export({**d, "format": "vasp", "fix_A": 3})
    assert name == "POSCAR" and body.decode().count(" F   F   F") > 5
    d["steps"] = [{"kind": "random", "host": "Zr", "dopant": "Y", "count": 2, "region": ["layers", ["Zr", [1], "top", 0.8]]}]
    d["n"] = 2
    name, _, body = export({**d, "format": "vasp", "one": 1})
    one = read(io.StringIO(body.decode()), format="vasp")
    assert one.symbols.count("Y") == 2 and sorted(one.symbols) == sorted(build(d)["frames"][1]["symbols"])
    assert np.allclose(np.sort(one.positions[:, 2]), np.sort(np.array(build(d)["frames"][1]["positions"])[:, 2]), atol=1e-6)
    name, _, body = export({**d, "format": "gpumd"})
    inside = zipfile.ZipFile(io.BytesIO(body)).namelist()
    assert name == "structures.zip" and {"structures/recipe.json", "structures/build.py", "structures/structures/config_0002/model.xyz"} <= set(inside)


def test_limits_and_bad_input():
    for d, words in ((doc({"kind": "repeat", "repeats": [20, 20, 20]}), "limited to"), (doc(start={"name": "run.py", "text": ""}), "cannot be opened"),
                     (doc(n=1000), "between 1 and"), (doc({"kind": "pick", "sites": [99], "to": "Y"}), "does not exist")):
        with pytest.raises(ValueError, match=words):
            build(d)


def test_server_answers_only_its_own_page():
    server, address = serve()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base, key = address.split("/?key=")
    ask = lambda path, data=None, **head: urllib.request.urlopen(urllib.request.Request(base + path, data, head), timeout=20)
    try:
        assert b"AtoMosaic" in ask(f"/?key={key}").read()
        answer = json.loads(ask("/build", json.dumps(doc()).encode(), **{"X-Key": key}).read())
        assert len(answer["frames"][0]["symbols"]) == 5
        assert "error" in json.loads(ask("/build", b"{}", **{"X-Key": key}).read())
        for path, data, head in (("/", None, {}), ("/build", b"{}", {}), ("/build", b"{}", {"X-Key": "wrong"}), (f"/?key={key}", None, {"Host": "evil.example"})):
            with pytest.raises(urllib.error.HTTPError) as caught:
                ask(path, data, **head)
            assert caught.value.code == 403
    finally:
        server.shutdown()
        server.server_close()


def test_page_is_complete_and_plain_viewer_has_no_design():
    from importlib.resources import files
    assert 'id="design"' in page() and "/*START*/null" not in page()
    assert 'id="design"' not in files("atomosaic").joinpath("viewer.html").read_text()
