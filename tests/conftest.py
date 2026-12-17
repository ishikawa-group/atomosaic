import pytest
from ase.spacegroup import crystal

from atomosaic import Builder


def perovskite(a=4.2):
    return crystal(["Ba", "Zr", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0)], spacegroup=221, cellpar=[a] * 3 + [90] * 3)


def fluorite(a=5.1):
    return crystal(["Zr", "O"], [(0, 0, 0), (.25, .25, .25)], spacegroup=225, cellpar=[a] * 3 + [90] * 3)


def slab(xy=(5, 4), planes=12):
    return Builder(perovskite()).surface((0, 0, 1), top="BaO", planes=planes, repeat_xy=xy)


@pytest.fixture
def bzy_slab():
    return slab()
