"""Regions choose which sites may be changed. Combine them with ``&``, ``|`` and ``~``."""
from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from .parent import Parent


class Region:
    def __init__(self, select: Callable[[Parent], Iterable[int]], text: str, spec=None):
        self._select, self.text = select, text
        self.spec = spec  # how to make this region again; None for a region with its own function

    @classmethod
    def from_spec(cls, spec, text: str = "") -> Region:
        """Make a region again from its saved description."""
        if spec is None:
            raise ValueError(f"The region {text!r} uses its own Python function, which a recipe cannot store.")
        kind, values = spec
        parts = [cls.from_spec(v, text) for v in values] if kind in ("and", "or", "not") else values
        if kind == "and":
            return parts[0] & parts[1]
        if kind == "or":
            return parts[0] | parts[1]
        return ~parts[0] if kind == "not" else getattr(cls, kind)(*values)

    def sites(self, parent: Parent) -> frozenset[int]:
        return frozenset(int(i) for i in self._select(parent))

    def __repr__(self) -> str:
        return f"Region({self.text})"

    def __and__(self, other: Region) -> Region:
        return Region(lambda p: self.sites(p) & other.sites(p), f"({self.text} and {other.text})", _join("and", self, other))

    def __or__(self, other: Region) -> Region:
        return Region(lambda p: self.sites(p) | other.sites(p), f"({self.text} or {other.text})", _join("or", self, other))

    def __invert__(self) -> Region:
        return Region(lambda p: set(range(len(p))) - self.sites(p), f"not {self.text}", _join("not", self))

    @classmethod
    def everywhere(cls) -> Region:
        return cls(lambda p: range(len(p)), "everywhere", ["everywhere", []])

    @classmethod
    def ids(cls, ids: Iterable[int]) -> Region:
        chosen = sorted({int(i) for i in ids})

        def select(parent: Parent):
            if chosen and not (chosen[0] >= 0 and chosen[-1] < len(parent)):
                raise ValueError(f"Site IDs must be between 0 and {len(parent) - 1}.")
            return chosen

        return cls(select, f"{len(chosen)} listed sites", ["ids", [chosen]])

    @classmethod
    def layers(cls, element: str, indices: Iterable[int], side: str = "top", tolerance: float = 0.8) -> Region:
        """Numbered layers of one element. Index 1 is the outermost layer of that side."""
        wanted = sorted({int(i) for i in indices})

        def select(parent: Parent):
            found = parent.layers(element, side, tolerance)
            if not wanted or wanted[0] < 1 or wanted[-1] > len(found):
                raise ValueError(f"The slab has {element} layers 1 to {len(found)}; requested {wanted}.")
            return [i for k in wanted for i in found[k - 1]]

        return cls(select, f"{element} layers {wanted} from the {side}", ["layers", [element, wanted, side, tolerance]])

    @classmethod
    def depth(cls, low: float, high: float, side: str = "top") -> Region:
        """Sites between two depths (angstrom) below the outermost atom of a side."""
        return cls(lambda p: np.flatnonzero((p.depth(side) >= low - 1e-6) & (p.depth(side) <= high + 1e-6)),
                   f"depth {low:g}-{high:g} A from the {side}", ["depth", [low, high, side]])

    @classmethod
    def near_plane(cls, fraction: float, width: float) -> Region:
        """Sites within ``width`` angstrom of a plane parallel to the a-b plane.

        ``fraction`` is the plane position along the third cell vector (0 to 1).
        Use it for an imported interface or grain boundary. A periodic bicrystal
        has two boundaries, so each one has to be chosen explicitly.
        """
        def select(parent: Parent):
            offset = parent.heights - fraction * parent.period
            if not parent.surface:
                offset = (offset + parent.period / 2) % parent.period - parent.period / 2
            return np.flatnonzero(np.abs(offset) <= width + 1e-6)

        return cls(select, f"within {width:g} A of the plane at {fraction:g}", ["near_plane", [fraction, width]])

    @classmethod
    def grain_boundaries(cls, width: float) -> Region:
        """Sites within ``width`` angstrom of either boundary of a bicrystal made with ``Builder.grain_boundary`` (at 0 and 0.5)."""
        both = cls.near_plane(0.0, width) | cls.near_plane(0.5, width)
        return cls(both._select, f"within {width:g} A of a grain boundary", ["grain_boundaries", [width]])

    @classmethod
    def outer(cls, depth_A: float) -> Region:
        """For a particle or cluster: sites within ``depth_A`` of the outermost atom, measured from the centre of the atoms."""
        def select(parent: Parent):
            solid = parent.symbols != "X"
            centre = parent.atoms.positions[solid].mean(axis=0)
            r = np.linalg.norm(parent.atoms.positions - centre, axis=1)
            return np.flatnonzero(r >= r[solid].max() - depth_A - 1e-6)

        return cls(select, f"within {depth_A:g} A of the outside", ["outer", [depth_A]])

    @classmethod
    def between(cls, low: float, high: float) -> Region:
        """Sites between two positions along the third cell vector, given as fractions from 0 to 1.

        Use it to choose one grain or one side of an interface. With ``low`` > ``high`` the region
        goes across the cell boundary.
        """
        def select(parent: Parent):
            f = parent.heights / parent.period
            if not parent.surface:
                f = np.round(f, 6) % 1.0
            inside = (f >= low - 1e-6) & (f <= high + 1e-6) if low <= high else (f >= low - 1e-6) | (f <= high + 1e-6)
            return np.flatnonzero(inside)

        return cls(select, f"between {low:g} and {high:g} along c", ["between", [low, high]])

    @classmethod
    def around(cls, ids: Iterable[int], radius: float) -> Region:
        """Sites within ``radius`` angstrom of any of the listed sites, including these sites."""
        chosen = cls.ids(ids)

        def select(parent: Parent):
            centres = sorted(chosen.sites(parent))
            return np.flatnonzero((parent.distances[centres] <= radius + 1e-6).any(axis=0)) if centres else []

        return cls(select, f"within {radius:g} A of {chosen.text}", ["around", [chosen.spec[1][0], radius]])

    @classmethod
    def part(cls, name: str) -> Region:
        """The 'crystal' or 'amorphous' part of a structure made with ``add_amorphous_layer``."""
        def select(parent: Parent):
            labels = parent.atoms.arrays.get("part")
            if labels is None or name not in labels:
                raise ValueError(f"The structure has no part called {name!r}.")
            return np.flatnonzero(labels == name)

        return cls(select, f"the {name} part", ["part", [name]])

    @classmethod
    def coordination(cls, element: str, neighbor: str, cutoff: float, low: int, high: int | None = None) -> Region:
        """Sites of ``element`` with ``low`` to ``high`` atoms of ``neighbor`` within ``cutoff`` angstrom.

        Useful in amorphous structures, where layers and neighbour shells are not defined.
        """
        high = low if high is None else high

        def select(parent: Parent):
            own, other = sorted(parent.sites(element)), sorted(parent.sites(neighbor))
            close = parent.distances[np.ix_(own, other)]
            count = ((close < cutoff) & (close > 1e-3)).sum(axis=1)
            return [i for i, n in zip(own, count) if low <= n <= high]

        return cls(select, f"{element} with {low}-{high} {neighbor} within {cutoff:g} A", ["coordination", [element, neighbor, cutoff, low, high]])


def _join(kind: str, *regions: Region):
    return None if any(r.spec is None for r in regions) else [kind, [r.spec for r in regions]]
