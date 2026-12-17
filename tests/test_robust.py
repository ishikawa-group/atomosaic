"""Cases that once gave a wrong structure, a misleading message or a half-written folder."""
import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.spacegroup import crystal

from atomosaic import Builder, PlanError, Region, rerun
from conftest import slab

BZO = crystal(["Ba", "Zr", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0)], spacegroup=221, cellpar=[4.2, 4.2, 4.2, 90, 90, 90])


def cell(n=3, **options):
    return Builder(BZO, **options).repeat(n)


def both(n_zr=3, n_ba=3):
    return cell().substitute("Zr", "Y", count=n_zr).substitute("Ba", "Y", count=n_ba)


# -- one dopant on two elements ---------------------------------------------------------
def test_quota_counts_a_dopant_on_every_element():
    assert both().quota("Y", Region.everywhere(), max=3).validate().status == "infeasible"
    half = Region.between(0, 0.4)
    b = both().quota("Y", half, min=2, max=2)
    for c in b.generate(10):
        assert len(set(c.sites("Y")) & half.sites(b.parent)) == 2


def test_neighbour_rules_use_the_shell_of_each_pair_of_elements():
    b = both(4, 4).exclude_neighbors("Y", "Y")
    gaps, symbols = b.parent.distances, b.parent.symbols
    first = {("Zr", "Zr"): 4.2, ("Ba", "Ba"): 4.2, ("Ba", "Zr"): 4.2 * 3 ** 0.5 / 2}
    for c in b.generate(10):
        ids = c.sites("Y")
        for k, i in enumerate(ids):
            for j in ids[k + 1:]:
                assert gaps[i, j] > first[tuple(sorted((symbols[i], symbols[j])))] + 0.01
    exact = both(2, 2).neighbor_pairs("Y", "Y", count=3)
    for c in exact.generate(5):
        ids = c.sites("Y")
        assert sum(gaps[i, j] < first[tuple(sorted((symbols[i], symbols[j])))] + 0.01 for k, i in enumerate(ids) for j in ids[k + 1:]) == 3


def test_pairs_move_within_one_element():
    b = both()
    low, high = Region.between(0, 0.1), Region.between(0.6, 0.7)  # only Ba planes
    for pair in b.pairs(3, "Y", low, high, match=False):
        assert pair.host == "Ba" and {b.parent.symbols[i] for i in (pair.start_site, pair.end_site)} == {"Ba"}


def test_sqs_refuses_a_dopant_on_two_elements():
    with pytest.raises(ValueError, match="replaces several elements"):
        both().generate_sqs(1, shells=1)


# -- cells ----------------------------------------------------------------------------------
def test_slab_is_not_stacked_and_bad_repeats_are_refused():
    with pytest.raises(ValueError, match="third number must be 1"):
        slab((1, 1), planes=4).repeat((1, 1, 2))
    for wrong in ((0, 1, 1), (-1, 1, 1), (1.5, 1, 1), (2, 2)):
        with pytest.raises(ValueError):
            Builder(BZO).repeat(wrong)


def test_periodic_image_is_found_in_a_skewed_cell():
    pt = Builder(bulk("Pt", a=4.0, cubic=True))
    skewed = pt.repeat([[4, 0, 0], [11, 1, 0], [0, 0, 4]])  # contains the translation (-1, 1, 0)
    assert skewed.parent.shortest_translation == pytest.approx(4.0 * 2 ** 0.5)
    with pytest.raises(PlanError, match="periodic image"):
        skewed.substitute("Pt", "Ni", count=1).min_distance("Ni", "Ni", 6.0).validate()


# -- numbers ---------------------------------------------------------------------------------
def test_numbers_must_be_whole():
    for wrong in (2.5, -1, "2", True):
        with pytest.raises(ValueError, match="count must"):
            cell(2).substitute("Zr", "Y", count=wrong)
        with pytest.raises(ValueError, match="count must"):
            cell(2).vacancies(wrong)
    b = cell(2).substitute("Zr", "Y", count=np.int64(1))
    for options in ({"max": 1.5}, {"min": 2, "max": 1}, {"min": -1}):
        with pytest.raises(ValueError, match="min|max"):
            b.quota("Y", Region.everywhere(), **options)
        with pytest.raises(ValueError, match="min|max"):
            b.neighbor_pairs("Y", "Y", **options)
    with pytest.raises(ValueError, match="n must be at least 1"):
        b.generate(0)
    with pytest.raises(ValueError, match="oxidation state of Fe must be a whole number"):
        cell(2, oxidation_states={"Fe": 2.5})


def test_a_rounded_third_is_explained():
    text = str(cell(3).substitute("Zr", "Y", fraction=1 / 3).validate())
    assert "write '1/3' in quotes" in text and "3333333333333333/" not in text
    assert cell(3).substitute("Zr", "Y", fraction="1/3").validate().defect_counts == {"Y": 9}


# -- files -----------------------------------------------------------------------------------
def test_export_belongs_to_the_moment_of_generation(tmp_path):
    b = cell(2).substitute("Zr", "Y", count=2)
    pool = b.generate(2)
    b.quota("Y", Region.everywhere(), max=1)  # impossible, but later
    pool.export(tmp_path / "out")
    assert [c.id for c in rerun(tmp_path / "out")] == [c.id for c in pool]


def test_refused_export_leaves_no_folder(tmp_path):
    pool = cell(2).substitute("Zr", "Y", count=2).generate(1)
    for options in ({"fixed": Region.depth(0, 3)}, {"format": "cif"}, {"rattle_A": -1}, {"format": "lammps", "type_order": ["Y"]}, {"type_order": ["Y"]}):
        with pytest.raises(ValueError):
            pool.export(tmp_path / "out", **options)
        assert not (tmp_path / "out").exists()


def test_recipe_can_only_make_structures(tmp_path):
    cell(2).substitute("Zr", "Y", count=2).generate(1).export(tmp_path / "out")
    path = tmp_path / "out/recipe.json"
    path.write_text(path.read_text().replace('"call": "generate"', '"call": "export"'))
    with pytest.raises(ValueError, match="not a way to make structures"):
        rerun(path)


# -- relaxation -----------------------------------------------------------------------------
def platinum():
    return Builder(bulk("Pt", cubic=True)).surface((1, 1, 1), top="Pt", planes=3, repeat_xy=(2, 2))


def test_wrong_relaxation_options_are_errors_not_failed_structures():
    pool = platinum().substitute("Pt", "Ni", count=1).generate(1)
    with pytest.raises(TypeError, match="fmaxx"):
        pool.relax(EMT(), fmaxx=0.1)
    with pytest.raises(ValueError, match="no Cu"):
        pool.relax(EMT(), fixed=Region.layers("Cu", [1]))


def test_selection_sees_where_adsorbates_sit():
    from atomosaic.relax import _surroundings
    done = platinum().adsorb("O", "Pt", count=1, site="hollow").generate(2).relax(EMT(), steps=1, fmax=100)
    assert len(done.select(2, energy_window_eV=10)) >= 1
    a, b = (_surroundings(r) for r in done.results.values())  # fcc and hcp hollow
    assert np.abs(a - b).max() > 0.1
