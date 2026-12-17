"""The 3D structures shown in the manual. conf.py makes them each time the manual is built."""
from __future__ import annotations

import warnings
from pathlib import Path

from ase.calculators.emt import EMT

from atomosaic import Builder, Region, view

INPUT = Path(__file__).resolve().parents[2] / "examples" / "structures"
L = Region.layers


def oxide(planes=8, xy=(3, 3), top="BaO"):
    return Builder.from_file(INPUT / "BaZrO3.cif").surface((0, 0, 1), top=top, planes=planes, repeat_xy=xy)


def steps():
    b = Builder.from_file(INPUT / "BaZrO3.cif").repeat((1, 1, 2)).surface((0, 0, 1), top="ZrO2", planes=8, repeat_xy=(3, 3))
    return b.substitute("Zr", "Y", count=8, region=L("Zr", [1, 2, 3])).compensate(hydration=0.5).pairs(1, "Y", L("Zr", [3]), L("Zr", [1]), seed=1)[0]


def doped():
    return Builder.from_file(INPUT / "BaZrO3.cif").repeat(3).substitute("Zr", "Y", count=8).compensate(hydration=0.5).generate(3, seed=1)


def interstitial():
    b = Builder.from_file(INPUT / "CeO2.cif", oxidation_states={"Ce": 4}).repeat(2).add_empty_sites(min_distance_A=2.2)
    return [b, b.interstitials("O", 2).vacancies(2, element="O").min_distance("O", "V_O", 4.0).generate(1, seed=1)]


def surface():
    return Builder.from_file(INPUT / "CeO2.cif", oxidation_states={"Ce": 4}).surface((1, 1, 1), top="O", termination=2, planes=9, repeat_xy=(2, 2))


def water():
    b = oxide(top="ZrO2").substitute("Zr", "Y", count=2, region=L("Zr", [1])).compensate()
    return b.adsorb("H2O", on="Y", count=1, split_water=True).generate(1, seed=1)


def boundary():
    middle = Region.near_plane(0.5, 5.0)
    b = Builder.from_file(INPUT / "ZrO2_bicrystal.extxyz").substitute("Zr", "Y", count=8, region=middle)
    return b.compensate(region=middle).min_distance("V_O", "V_O", 3.0).generate(1, seed=7)


def coated():
    crystal = Region.part("crystal")
    b = oxide().add_amorphous_layer("SiO2", thickness_A=10, density_g_cm3=2.2, seed=42)
    return b.substitute("Zr", "Y", count=4, region=crystal).compensate(region=crystal).generate(1)


def pair():
    b = oxide(planes=12).substitute("Zr", "Y", count=6, region=L("Zr", [1, 2, 3])).compensate(hydration=1)
    return b.pairs(1, "Y", L("Zr", [3]), L("Zr", [1]), seed=2)[0]


def relaxed():
    b = Builder.from_file(INPUT / "Pt.cif").surface((1, 1, 1), top="Pt", planes=5, repeat_xy=(2, 2)).substitute("Pt", "Ni", count=4)
    return b.generate(1, seed=1).relax(EMT(), fixed=Region.depth(0, 3, side="bottom"))


SCENES = {"steps": steps, "doped": doped, "interstitial": interstitial, "surface": surface, "water": water, "boundary": boundary,
          "coated": coated, "pair": pair, "relaxed": relaxed}


def make_all(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, scene in SCENES.items():
            view(scene(), path=folder / f"{name}.html", open_browser=False, history=name == "steps")


if __name__ == "__main__":
    make_all(Path(__file__).resolve().parent / "_static" / "3d")
