"""A spring calculator with known targets stands in for a real potential."""
import numpy as np
import pytest
from ase.calculators.calculator import Calculator, all_changes

from atomosaic import Region, group_same, relax, relax_pair
from conftest import slab

L = lambda *i: Region.layers("Zr", i)


class Springs(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, target, offset=0.0):
        super().__init__()
        self.target, self.offset = target, offset

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        d = self.atoms.positions - self.target
        self.results = {"energy": (d ** 2).sum() + self.offset, "forces": -2 * d}


@pytest.fixture(scope="module")
def pair():
    b = slab((3, 3)).substitute("Zr", "Y", count=8, region=L(1, 2, 3)).compensate(hydration=0.5)
    return b.pairs(1, "Y", L(3), L(1))[0]


def test_unchanged_structure_is_intact(pair):
    r = relax(pair.start, Springs(pair.start.atoms().positions))
    assert r.converged and r.intact and r.max_shift < 1e-9


def test_proton_hop_and_displaced_site_are_reported(pair):
    atoms = pair.start.atoms()
    site, host = atoms.arrays["site_id"], atoms.arrays["host_id"]
    target = atoms.positions.copy()
    proton = np.flatnonzero(site < 0)[0]
    goal = next(i for i in np.flatnonzero(atoms.numbers == 8) if site[i] not in host[site < 0])
    target[proton] = target[goal] + [0, 0, 0.5]
    cation = np.flatnonzero(atoms.numbers == 56)[0]
    target[cation] += [0, 1.5, 0]
    r = relax(pair.start, Springs(target), fmax=0.01)
    assert r.converged and not r.intact
    assert r.moved_protons == {int(host[proton]): int(site[goal])} and r.displaced_sites == [int(site[cation])]


def test_fixed_region_and_unconverged_run(pair):
    target = pair.start.atoms().positions + [0, 0, 0.5]
    deep = Region.depth(12, 99)
    r = relax(pair.start, Springs(target), fixed=deep)
    still = np.isin(r.atoms.arrays["site_id"], sorted(deep.sites(pair.start.parent)))
    assert np.allclose(r.atoms.positions[still], pair.start.atoms().positions[still]) and still.any()
    both = relax_pair(pair, Springs(target), steps=1)
    assert not both.start.converged and both.energy_difference is None


def test_results_that_merge_are_grouped(pair):
    base = pair.start.atoms().positions
    same = [relax(pair.start, Springs(base)) for _ in range(2)]
    other = relax(pair.start, Springs(base, offset=1.0))
    moved = relax(pair.end, Springs(base))
    assert group_same([same[0], other, same[1], moved]) == [[0, 2], [1], [3]]


def test_relaxed_set_is_exported_and_selected(tmp_path):
    import json
    from ase.io import read

    class Depth(Calculator):  # energy depends only on how deep Y sits; nothing moves
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            if (self.atoms.symbols == "Y").sum() != 4:
                raise RuntimeError("not trained")
            self.results = {"energy": -0.01 * self.atoms.positions[self.atoms.symbols == "Y", 2].sum(), "forces": np.zeros((len(self.atoms), 3))}

    pool = slab((3, 3)).substitute("Zr", "Y", count=4).compensate(hydration=0.5).generate(8, seed=3)
    done = pool.relax(Depth(), fmax=0.1)
    assert len(done) == 8 and not done.failed and len(done.groups()) == 8
    few = done.select(3)
    energies = {k: r.energy for k, r in done.results.items()}
    assert len(few) == 3 and min(energies, key=energies.get) == next(iter(few.results))
    assert len(done.select(50, energy_window_eV=1e-9)) == 1
    few.export(tmp_path / "chosen")
    rows = [json.loads(x) for x in open(tmp_path / "chosen" / "manifest.jsonl")]
    assert [r["name"] for r in rows] == list(few.results) and all(r["energy_eV"] == energies[r["name"]] for r in rows)
    assert len(read(tmp_path / "chosen" / rows[0]["file"])) == len(few.results[rows[0]["name"]].atoms)
    assert "No energy was calculated" not in (tmp_path / "chosen" / "report.md").read_text()
    other = slab((3, 3)).substitute("Zr", "Y", count=8).generate(2).relax(Depth())
    assert len(other) == 0 and len(other.failed) == 2 and "not trained" in str(other.failed)
