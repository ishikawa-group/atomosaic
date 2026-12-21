"""Inspector, cell options, bound(), series, migration, grain boundaries, interfaces, methods text, particles and amorphous fits."""
import numpy as np
import pytest
from ase.spacegroup import crystal
from conftest import fluorite, perovskite, slab

from atomosaic import (Builder, Region, amorphous_box, bond_angles, coordination_numbers, find_hops, hydration_series, inspect_structure,
                       match_interfaces, mirror_boundaries, rdf, refine_coordination, rerun, strain_series, swap_species)
from atomosaic.__main__ import main
from atomosaic.boundaries import misorientation


def test_inspector_finds_overlap_charge_and_unbonded_protons(tmp_path):
    good = inspect_structure(perovskite().repeat(2))
    assert good.ok and not good.warnings
    assert good.coordination["Zr"] == {6: 8}
    bad = perovskite().repeat(2)
    bad.positions[0] += [0.1, 0.1, 1.9]
    report = inspect_structure(bad)
    assert not report.ok and report.errors[0].atoms == (0, 5)
    lost = perovskite().repeat(2)
    lost += crystal("H", [(0.3, 0.3, 0.3)], cellpar=[8.4] * 3 + [90] * 3)
    lost.set_cell(perovskite().repeat(2).cell)
    report = inspect_structure(lost)
    assert any("formal charge +1" in c.message for c in report.warnings)
    assert any(c.topic == "protons" and c.level == "warning" for c in report.checks)
    for ending in (".json", ".md", ".html"):
        assert report.export(tmp_path / f"r{ending}").stat().st_size > 100
    with pytest.raises(ValueError):
        report.export(tmp_path / "r.txt")


def test_inspector_on_slabs_and_neb_ends():
    b = Builder(perovskite()).surface((0, 0, 1), top="BaO", planes=6, repeat_xy=(2, 2))
    report = inspect_structure(b.parent.atoms)
    assert any("faces differ" in c.message for c in report.checks) and not report.warnings  # BaO and ZrO2 planes are neutral
    from ase.build import surface
    mgo = surface(crystal(["Mg", "O"], [(0, 0, 0), (.5, .5, .5)], spacegroup=225, cellpar=[4.21] * 3 + [90] * 3), (1, 1, 1), 3, vacuum=10)
    assert any("dipole" in c.message for c in inspect_structure(mgo).warnings)  # Mg on one face and O on the other
    a = perovskite().repeat(3)
    far = a.copy()
    far.positions[3] += [0, 0, 4.5]
    assert any(c.topic == "NEB" and c.level == "warning" for c in inspect_structure(a, end=far).checks)
    assert inspect_structure(a, end=a[:-1]).errors


def test_inspect_command(tmp_path, capsys):
    from ase.io import write
    write(tmp_path / "x.vasp", perovskite().repeat(2))
    assert main(["inspect", str(tmp_path / "x.vasp"), "-o", str(tmp_path / "r.json")]) == 0
    assert "formal charge is zero" in capsys.readouterr().out


def test_cell_options_find_whole_numbers():
    b = Builder(perovskite()).substitute("Zr", "Y", fraction=0.2).compensate(hydration=0.5)
    options = b.cell_options(320)
    good = options.workable()
    assert [o.atoms for o in good] == [100, 200, 300]
    assert good[0].counts == {"H": 2, "V_O": 1, "Y": 4} and all(o.best for o in good)
    plain = b.cell_options(320, diagonal=True, check=True)
    assert plain.workable()[0].shape in ("5x2x2", "2x5x2", "2x2x5") and plain.workable()[0].status == "feasible"
    made = Builder(perovskite()).repeat(good[0].matrix).substitute("Zr", "Y", fraction=0.2).compensate(hydration=0.5)
    assert made.validate().status == "feasible"
    with pytest.raises(ValueError, match="rules first"):
        Builder(perovskite()).cell_options(100)
    assert "100 atoms" in str(options)


def test_bound_controls_the_share_of_trapped_protons():
    b = Builder(perovskite()).repeat((5, 4, 4)).substitute("Zr", "Y", fraction=0.125).compensate(hydration=1).bound("H", to="Y", fraction=0.6)
    pool = b.generate(4, seed=1)
    p = pool.builder.parent
    cut = p.shell_cutoff(p.sites("O"), p.sites("Zr"))
    for c in pool:
        assert sum(any(p.distances[h, y] < cut for y in c.sites("Y")) for h in c.sites("H")) == 6
    plan = Builder(perovskite()).repeat(4).substitute("Zr", "Y", fraction=0.125).compensate(hydration=1).bound("H", to="Y", fraction=0.3).validate()
    assert plan.status == "infeasible" and "2.4 H" in plan.reasons[0] and not plan.suggestions
    exact = Builder(perovskite()).repeat(2).substitute("Zr", "Y", count=2).compensate(hydration=1).bound("H", to="Y", count=0)
    representatives, _, _ = exact.enumerate()
    q = exact.parent
    cut = q.shell_cutoff(q.sites("O"), q.sites("Zr"))
    assert representatives and all(not any(q.distances[h, y] < cut for s, h in o if s == "H" for t, y in o if t == "Y") for o in representatives)


def test_series_moves_one_dopant_through_layers(tmp_path):
    b = slab().substitute("Zr", "Y", count=4, region=Region.layers("Zr", [1, 2, 3, 4])).compensate(hydration=1)
    s = b.series(2, "Y", {f"layer{k}": Region.layers("Zr", [k]) for k in (1, 2, 3, 4)}, seed=3)
    assert len(s) == 2 and s.stopped == "complete"
    for row, sites in zip(s, s.sites):
        assert len(row) == 4
        base = row[0].occupancy - {("Y", sites[0])}
        for config, site in zip(row, sites):
            assert config.occupancy == base | {("Y", site)} and config.protons == row[0].protons
        assert [next(k for k, layer in enumerate(b.parent.layers("Zr"), 1) if site in layer) for site in sites] == [1, 2, 3, 4]
    assert "series" in s.methods()
    folder = s.export(tmp_path / "s")
    again = rerun(folder)
    assert [c.id for _, c in again.named()] == [c.id for _, c in s.named()]
    with pytest.raises(ValueError, match="overlap"):
        b.series(1, "Y", [Region.layers("Zr", [1]), Region.layers("Zr", [1, 2])])


def test_strain_swap_and_hydration_series():
    bb = Builder(perovskite()).repeat(4).substitute("Zr", "Y", fraction=0.125).compensate(hydration=1)
    c = bb.generate(1)[0]
    strained = strain_series(c, [-0.01, 0.02])
    assert list(strained) == ["-1%", "+2%"]
    big = strained["+2%"].atoms()
    assert np.allclose(big.cell.lengths(), c.atoms().cell.lengths() * 1.02)
    h = big.arrays["host_id"][big.arrays["site_id"] < 0]
    oh = np.linalg.norm(big.positions[big.arrays["site_id"] < 0] - strained["+2%"].parent.atoms.positions[h], axis=1)
    assert np.allclose(oh, 0.98, atol=1e-6)
    assert swap_species(c, "Y", "Sc").counts == {"H": 8, "Sc": 8}
    with pytest.raises(ValueError, match="oxidation"):
        swap_species(c, "Y", "Ti")
    hs = hydration_series(bb, c, ["0", "1/2", "1"])
    assert [p[0].counts for p in hs.values()] == [{"V_O": 4, "Y": 8}, {"H": 4, "V_O": 2, "Y": 8}, {"H": 8, "Y": 8}]
    assert all(p[0].sites("Y") == c.sites("Y") for p in hs.values())


def test_proton_and_vacancy_hops(tmp_path):
    b = Builder(perovskite()).repeat(3).substitute("Zr", "Y", count=2).compensate(hydration=1).min_distance("Y", "Y", 5).neighbors_per_atom("H", "Y", min=1)
    c = b.generate(1, seed=2)[0]
    hops = find_hops(c, "H")
    kinds = {h.kind for h in hops}
    assert kinds == {"transfer", "rotation"}
    for hop in hops:
        moved = np.linalg.norm(hop.end.positions - hop.start.positions, axis=1)
        assert np.flatnonzero(moved > 1e-9).tolist() == [hop.atom] and hop.start[hop.atom].symbol == "H"
        o = hop.start.arrays["site_id"].tolist().index(hop.end_site)
        assert abs(np.linalg.norm(hop.end.get_distance(hop.atom, o, mic=True)) - 0.98) < 1e-6
    one = Builder(perovskite()).repeat(2).substitute("Zr", "Y", count=1).compensate(hydration=1).generate(1)[0]
    assert len(find_hops(one, "H", unique=False)) > len(find_hops(one, "H"))
    chosen = hops.select(3)
    assert len({(h.kind, h.environment) for h in chosen}) == 3
    folder = chosen.export(tmp_path / "neb", images=3)
    assert sorted(p.name for p in (folder / "hop_0001").iterdir()) == ["00", "01", "02", "03", "04"]
    assert len(chosen[0].images(3)) == 5
    b2 = Builder(fluorite()).repeat(2).substitute("Zr", "Y", count=2).compensate()
    v = find_hops(b2.generate(1)[0], "V_O")
    assert v and all(h.kind == "vacancy" and h.species == "O" and abs(h.distance_A - 2.55) < 0.01 for h in v)
    with pytest.raises(ValueError):
        find_hops(c, "H", kinds=["jump"])


def test_mirror_boundary_sigma_and_builder(tmp_path):
    assert misorientation((3, 1, 0))[:2] == (5, pytest.approx(36.8699, abs=1e-3))
    assert misorientation((1, 1, 1))[0] == 3 and misorientation((1, 1, 1))[2] == (1, 1, 1)
    found = mirror_boundaries(fluorite(), (3, 1, 0), 8, n=3)
    assert len(found) == 3 and all(f.contact >= 0.85 for f in found)
    assert found[0].atoms.get_chemical_formula() == "O128Zr64"
    b = Builder(fluorite()).grain_boundary((3, 1, 0), 8, repeat_xy=(1, 2))
    assert len(b.parent) == 384 and b.boundary.sigma == 5
    assert set(b.parent.atoms.arrays["part"]) == {"lower", "upper"}
    region = Region.grain_boundaries(4.0)
    assert 0 < len(region.sites(b.parent)) < len(b.parent)
    pool = b.substitute("Zr", "Y", count=8, region=region).compensate(region=region).generate(2, seed=1)
    assert pool[0].counts == {"V_O": 4, "Y": 8}
    assert "sigma 5" in pool.methods()
    assert [c.id for c in rerun(pool.export(tmp_path / "g"))] == [c.id for c in pool]
    assert not inspect_structure(b.parent.atoms).errors


def test_interface_matching_and_defect_check():
    ceo2 = crystal(["Ce", "O"], [(0, 0, 0), (.25, .25, .25)], spacegroup=225, cellpar=[5.41] * 3 + [90] * 3)
    film = Builder(perovskite(4.19)).surface((0, 0, 1), top="BaO", planes=7)
    sub = Builder(ceo2, oxidation_states={"Ce": 4}).surface((0, 0, 1), top="O", planes=9)
    matches = match_interfaces(film, sub, max_area_A2=300)
    assert matches[0].atoms == 276 and matches[0].strain == pytest.approx(0.0208, abs=1e-3)
    assert all(m.strain <= 0.03 + 1e-9 for m in matches)
    assert len({(round(m.area_A2), m.strains) for m in matches}) == len(matches)
    made = matches[0].build(gap_A=2.5, oxidation_states={"Ce": 4})
    atoms = made.parent.atoms
    film_part, sub_part = atoms.arrays["part"] == "film", atoms.arrays["part"] == "substrate"
    assert film_part.sum() + sub_part.sum() == 276 and film_part.sum() % 17 == 0
    assert atoms.positions[film_part, 2].min() - atoms.positions[sub_part, 2].max() == pytest.approx(2.5)
    assert not inspect_structure(atoms, oxidation_states={"Ce": 4}).errors
    rules = lambda x: x.substitute("Zr", "Y", fraction="1/8", region=Region.part("film")).compensate(hydration=1)
    checked = match_interfaces(film, sub, max_area_A2=300, rules=rules, oxidation_states={"Ce": 4})
    assert checked.workable() and checked.workable()[0].atoms == 276
    assert any(m.plan.status == "infeasible" for m in checked)


def test_methods_text_follows_the_recipe(tmp_path):
    b = Builder(perovskite()).repeat(4).substitute("Zr", "Y", fraction=0.125).compensate(hydration=1).min_distance("Y", "Y", 5)
    pool = b.generate(2)
    text = pool.methods()
    assert "4 x 4 x 4 supercell" in text and "12.5 % of the Zr sites were replaced by Y" in text and "8 lattice protons" in text
    assert "charge neutral" in text
    assert "Draft methods text" in (pool.export(tmp_path / "x") / "report.md").read_text()


def test_nanoparticle_and_outer_region():
    b = Builder(fluorite()).nanoparticle(8.0)
    count = b.parent.atoms.symbols.formula.count()
    assert count["O"] == 2 * count["Zr"]
    outer = Region.outer(3.0).sites(b.parent)
    assert 0 < len(outer) < len(b.parent)
    assert b.substitute("Zr", "Y", count=4, region=Region.outer(3.0)).compensate().generate(1)[0].counts == {"V_O": 2, "Y": 4}


def test_amorphous_analysis_and_refinement():
    box = amorphous_box("SiO2", 2.2, 150, seed=1).atoms
    r, g = rdf(box, "Si", "O")
    assert 1.4 < r[g.argmax()] < 1.8
    assert sum(coordination_numbers(box, "Si", "O", 2.0).values()) == 50
    assert len(bond_angles(box, "Si", "O", 2.0)) > 0
    fit = refine_coordination(box, {"Si-O": (4, 2.0), "O-Si": (2, 2.0)}, bond_lengths={"Si-O": 1.62}, steps=8000)
    assert fit.cost_after < fit.cost_before / 2
    four = lambda t: t["Si-O"].get(4, 0)
    assert four(fit.coordination_after) > four(fit.coordination_before)
    assert inspect_structure(fit.atoms).ok
