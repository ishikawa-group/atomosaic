"""Draw the figures in docs/figures from live package output. Needs matplotlib."""
from pathlib import Path
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.io import write
from ase.spacegroup import crystal
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from atomosaic import Builder, Region
from make_ysz_bicrystal import bicrystal

OUT = Path(__file__).parents[1] / "docs" / "figures"
BLUE, ORANGE, GREY, INK = "#1C3177", "#F28C28", "#CBD3E3", "#16213F"
SIZE = {"H": 8, "O": 10, "Si": 22, "Zr": 34, "Y": 34, "Ba": 46}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "svg.fonttype": "none"})
bulk = crystal(["Ba", "Zr", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0)], spacegroup=221, cellpar=[4.2] * 3 + [90] * 3)


def slab(xy=(5, 4)):
    return Builder(bulk).surface((0, 0, 1), top="BaO", planes=12, repeat_xy=xy)


def save(fig, name):
    for kind in ("svg", "png"):
        fig.savefig(OUT / f"{name}.{kind}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def workflow():
    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    ax.set(xlim=(0, 100), ylim=(0, 34))
    ax.axis("off")
    boxes = [(1, 19, "Parent structure\nsite IDs, layers"), (21, 19, "Regions and rules\nsites, counts, distances"), (41, 19, "Check\nwhole numbers, conflicts"),
             (61, 19, "Solve\nrandom, then CP-SAT"), (81, 19, "Symmetry\none copy per orbit"), (1, 3, "Amorphous filling\nbox or layer"),
             (81, 3, "Matched pairs\nsame neighbours"), (61, 3, "Export and viewer\nfiles, site records"), (41, 3, "Relaxation\noptional, any ASE code")]
    for x, y, text in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 17, 11, boxstyle="round,pad=0,rounding_size=1.5", fc="#EEF1F8", ec=BLUE, lw=1))
        head, rest = text.split("\n")
        ax.text(x + 8.5, y + 7.3, head, ha="center", va="center", weight="bold", size=6.4)
        ax.text(x + 8.5, y + 3.5, rest, ha="center", va="center", size=5.4)
    arrow = dict(arrowstyle="-|>", color=INK, lw=1)
    for a, b in [((18, 24.5), (21, 24.5)), ((38, 24.5), (41, 24.5)), ((58, 24.5), (61, 24.5)), ((78, 24.5), (81, 24.5)), ((9.5, 14), (9.5, 19)),
                 ((89.5, 19), (89.5, 14)), ((83, 19), (76, 14)), ((81, 8.5), (78, 8.5)), ((61, 8.5), (58, 8.5))]:
        ax.annotate("", b, a, arrowprops=arrow)
    save(fig, "fig1_workflow")


def side_view(ax, builder, region, element, title):
    parent = builder.parent
    chosen = region.sites(parent) & parent.sites(element)
    x, z = parent.atoms.positions[:, 0], parent.heights
    for symbol in sorted(set(parent.symbols), key=lambda s: -SIZE[s]):
        k = parent.symbols == symbol
        ax.scatter(x[k], z[k], s=SIZE[symbol] * .45, c=GREY, lw=0)
    k = sorted(chosen)
    ax.scatter(x[k], z[k], s=SIZE[element] * .7, c=ORANGE, ec=INK, lw=.4)
    ax.set_title(title, size=8.5)
    ax.set_aspect("equal")
    ax.axis("off")


def regions():
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 3.4), gridspec_kw={"wspace": .12})
    side_view(axes[0], Builder(bulk).repeat((4, 4, 5)), Region.everywhere(), "Zr", "Bulk\nall Zr")
    side_view(axes[1], slab(), Region.layers("Zr", [1, 2, 3]), "Zr", "Surface\nZr layers 1 to 3")
    with tempfile.TemporaryDirectory() as folder:
        write(f"{folder}/gb.extxyz", bicrystal()[0])
        side_view(axes[2], Builder.from_file(f"{folder}/gb.extxyz"), Region.near_plane(.5, 5), "Zr", "Grain boundary\nZr within 5 Å of the middle")
    coated = slab().add_amorphous_layer("SiO2", 12, 2.2, seed=42)
    side_view(axes[3], coated, Region.part("amorphous"), "Si", "Amorphous layer\nSi in the layer")
    save(fig, "fig2_regions")


def layer_map(ax, parent, layer, config, title, marks=()):
    xy = parent.atoms.positions[layer][:, :2]
    y = set(config.sites("Y")) if config else set()
    ax.scatter(*xy.T, s=95, c=[ORANGE if i in y else GREY for i in layer], ec=INK, lw=.5)
    for i in set(marks) & set(layer):
        ax.scatter(*parent.atoms.positions[i][:2], s=230, fc="none", ec=BLUE, lw=1.8)
    ax.set_title(title, size=8)
    ax.set_aspect("equal")
    ax.margins(.16)
    ax.axis("off")


def conflict():
    fig, axes = plt.subplots(2, 3, figsize=(5.2, 4.2), gridspec_kw={"hspace": .55})
    for row, xy in zip(axes, ((3, 3), (5, 4))):
        b = slab(xy).substitute("Zr", "Y", fraction=.2, region=Region.layers("Zr", [1, 2, 3])).compensate(hydration=.5).exclude_neighbors("V_O", "V_O")
        plan = b.validate()
        config = b.generate(1, seed=42)[0] if plan.status == "feasible" else None
        for k, ax in enumerate(row):
            layer_map(ax, b.parent, b.parent.layers("Zr")[k], config, f"Zr layer {k + 1}")
        d = plan.defect_counts
        note = (f"feasible, {d['Y']} Y, {d['V_O']} vacancies, {d['H']} H" if config
                else f"infeasible, 5.4 Y requested; nearest workable: {' or '.join(map(str, plan.suggestions))} Y")
        assert config or "5.4" in plan.reasons[0]
        row[1].text(.5, 1.32, f"{xy[0]} × {xy[1]} slab, 20% Y: {note}", transform=row[1].transAxes, ha="center", weight="bold", size=8.5)
    save(fig, "fig3_whole_numbers")


def pair():
    L = lambda *i: Region.layers("Zr", i)
    b = slab().substitute("Zr", "Y", fraction=.2, region=L(1, 2, 3)).compensate(hydration=.5).exclude_neighbors("V_O", "V_O")
    p = b.pairs(1, "Y", L(3), L(1), seed=42)[0]
    fig, axes = plt.subplots(2, 3, figsize=(5.6, 3.9), gridspec_kw={"hspace": .5})
    for row, (name, config) in zip(axes, (("Start", p.start), ("End", p.end))):
        for k, ax in enumerate(row):
            layer_map(ax, b.parent, b.parent.layers("Zr")[k], config, f"{name}, Zr layer {k + 1}", (p.start_site, p.end_site))
    n = p.start_neighbors
    fig.text(.5, .03, f"Orange: Y. Rings: the two sites that differ. The moved Y has {n['Y']} Y, {n['V_O']} vacancy and {n['H']} H neighbours\n"
             "at both places, and every other atom is unchanged.", ha="center", va="top", size=8)
    save(fig, "fig4_matched_pair")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (workflow, regions, conflict, pair):
        draw()
