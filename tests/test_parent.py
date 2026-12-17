"""M1: reading structures, layers and regions."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from ase.io import read, write

from atomosaic import Builder, Parent, Region
from conftest import perovskite, slab

PROTOTYPE = Path(__file__).parents[1] / "examples/bzy_surface_pair/build.py"


def test_sixty_sites_from_an_external_poscar(tmp_path, bzy_slab):
    write(tmp_path / "POSCAR", bzy_slab.parent.atoms, format="vasp")
    parent = Parent.from_file(tmp_path / "POSCAR", surface=True)
    chosen = Region.layers("Zr", [1, 2, 3]).sites(parent)
    assert len(chosen) == 60
    assert [len(x) for x in parent.layers("Zr")] == [20] * 6
    depth = parent.depth("top")[sorted(chosen)]
    assert np.allclose(np.unique(depth.round(3)), [2.1, 6.3, 10.5])


def test_layers_agree_with_the_original_prototype(tmp_path):
    """The stand-alone prototype wrote its own layer list; compare positions, not IDs."""
    spec = importlib.util.spec_from_file_location("prototype", PROTOTYPE)
    prototype = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prototype)
    prototype.build(5, 4, "0.20", "0.50", 42, tmp_path)
    record = json.loads((tmp_path / "manifest.json").read_text())
    atoms = read(tmp_path / "POSCAR_A_L1")
    ids = record["models"]["A_L1"]["poscar_site_ids"]
    atoms.symbols[atoms.symbols == "Y"] = "Zr"
    layers = Parent(atoms[[a.symbol != "H" for a in atoms]], surface=True).layers("Zr")
    assert [sorted(ids[i] for i in layer) for layer in layers] == [sorted(x) for x in record["B_layers"]]


def test_bottom_side_counts_the_other_way(bzy_slab):
    p = bzy_slab.parent
    assert p.layers("Zr", "bottom") == p.layers("Zr", "top")[::-1]


def test_slab_split_by_the_cell_boundary_is_joined(bzy_slab):
    moved = bzy_slab.parent.atoms.copy()
    moved.positions[:, 2] += 25
    moved.pbc = True
    moved.wrap()
    parent = Parent(moved, surface=True)
    assert parent.layers("Zr") == bzy_slab.parent.layers("Zr")
    assert np.ptp(parent.heights) == pytest.approx(np.ptp(bzy_slab.parent.heights))


def test_rumpled_layers_stay_together(bzy_slab):
    atoms = bzy_slab.parent.atoms.copy()
    atoms.positions += np.random.default_rng(0).uniform(-0.15, 0.15, atoms.positions.shape)
    assert Parent(atoms, surface=True).layers("Zr") == bzy_slab.parent.layers("Zr")


def test_bulk_is_not_accepted_as_a_surface():
    with pytest.raises(ValueError, match="widest empty gap"):
        Parent(perovskite().repeat(3), surface=True)
    with pytest.raises(ValueError, match="surface=True"):
        Parent(perovskite()).layers("Zr")


def test_regions_combine(bzy_slab):
    p = bzy_slab.parent
    first, deep = Region.layers("Zr", [1]), Region.depth(0, 3)
    assert (first & deep).sites(p) == first.sites(p)
    assert (first | Region.layers("Zr", [2])).sites(p) == Region.layers("Zr", [1, 2]).sites(p)
    assert len((~first).sites(p)) == len(p) - 20
    with pytest.raises(ValueError, match="layers 1 to 6"):
        Region.layers("Zr", [7]).sites(p)
    with pytest.raises(ValueError, match="layers 1 to 6"):
        Region.layers("Zr", [0]).sites(p)


def test_plane_region_wraps_around_a_periodic_bicrystal():
    p = Parent(perovskite().repeat((2, 2, 6)))
    heights = p.heights[sorted(Region.near_plane(0.0, 2.2).sites(p))]
    assert {round(h, 1) for h in heights} == {0.0, 2.1, round(p.period - 2.1, 1)}


@pytest.mark.parametrize("miller,top", [((0, 0, 1), "BaO"), ((0, 0, 1), "ZrO2"), ((1, 1, 0), "O2"), ((1, 1, 1), "BaO3")])
def test_cut_surfaces_have_the_requested_top(miller, top):
    from ase.formula import Formula
    atoms = Builder(perovskite()).surface(miller, top=top, planes=6).parent.atoms
    z = atoms.positions[:, 2]
    upper = [a.symbol for a in atoms if a.position[2] > z.max() - 0.3]
    assert Formula.from_list(upper).reduce()[0] == Formula(top).reduce()[0]
    assert len(np.unique(z.round(1))) == 6


def test_missing_termination_lists_the_choices():
    with pytest.raises(ValueError, match="Planes found"):
        Builder(perovskite()).surface((0, 0, 1), top="Zr", planes=4)
    assert len(slab((3, 3)).parent) == 270
