"""Pairs of structures that differ by the position of one dopant."""
from __future__ import annotations

from dataclasses import dataclass, field

from .configuration import Configuration
from .export import export_pairs


def environment(occupancy, near: dict, site: int) -> dict[str, int]:
    """Number of neighbours around one site. ``near`` maps a label to a species and a neighbour table."""
    return {label: sum(1 for s, other in occupancy if s == species and other != site and table[site, other])
            for label, (species, table) in near.items()}


@dataclass(frozen=True)
class Pair:
    start: Configuration
    end: Configuration
    species: str
    host: str
    start_site: int
    end_site: int
    start_neighbors: dict[str, int]
    end_neighbors: dict[str, int]

    def difference(self) -> dict[int, tuple[str, str]]:
        """Sites whose element differs, found by comparing the finished structures."""
        a, b = self.start.atoms(), self.end.atoms()
        if (a.arrays["site_id"] != b.arrays["site_id"]).any() or (a.positions != b.positions).any():
            raise AssertionError("The two structures do not share their coordinates.")
        return {int(a.arrays["site_id"][k]): (a[k].symbol, b[k].symbol) for k in range(len(a)) if a[k].symbol != b[k].symbol}


@dataclass
class PairSet:
    builder: object = field(repr=False)
    plan: object = field(repr=False)
    pairs: list[Pair] = field(repr=False)
    requested: int
    seed: int
    stopped: str
    matched: list[str]
    rejected: dict[str, int]
    steps: list[dict] = field(default_factory=list, repr=False)  # the recipe, for recipe.json
    calls: list[dict] = field(default_factory=list, repr=False)

    def __len__(self) -> int:
        return len(self.pairs)

    def __iter__(self):
        return iter(self.pairs)

    def __getitem__(self, k) -> Pair:
        return self.pairs[k]

    def named(self) -> list[tuple[str, Configuration]]:
        return [(f"pair_{k:04d}_{part}", getattr(p, part)) for k, p in enumerate(self, 1) for part in ("start", "end")]

    def methods(self, versions: bool = True) -> str:
        """A draft paragraph for the methods section of a paper; see ``methods_text``. Edit it before you use it."""
        from .methods_text import methods_text
        return methods_text(self, versions)

    def relax(self, calculator, **options):
        """Relax both members of every pair; see ``relax_all``."""
        from .relax import relax_all
        return relax_all(self, calculator, **options)

    def export(self, folder, format: str = "extxyz", fixed=None, rattle_A: float = 0.0, type_order=None):
        """Write both members of every pair; see ``Pool.export``."""
        return export_pairs(self, folder, format, fixed, rattle_A, type_order)
