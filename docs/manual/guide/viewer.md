# Viewer

From the command line:

```bash
atomosaic view structure.extxyz
```

From Python, `view` accepts every stage of the work:

| Object | What you see |
|---|---|
| a `Builder` | every step so far: bulk, supercell, surface, amorphous layer |
| a structure or a pool | the finished defects |
| a pair | both members, with the moved dopant marked |
| a relaxed structure, pair or set | before and after relaxation, with energy and largest shift |
| an MD run from `read_run` | up to 100 of its frames |
| a file or an ASE object | the structure; a trajectory file shows up to 100 of its frames |

Pass `history=True` to see the whole way from the bulk crystal to the result on one page:

```python
from ase.calculators.emt import EMT
from atomosaic import Builder, view

slab = Builder.from_file("Pt.cif").surface((1, 1, 1), top="Pt", planes=4, repeat_xy=(2, 2))
page = view(slab, path="steps.html", open_browser=False)          # check the slab before you dope it

pool = slab.substitute("Pt", "Ni", count=3).generate(1)
done = pool.relax(EMT())
page = view(done, path="all.html", open_browser=False, history=True)
```

The page is one file that works without internet. You can send it to someone. You can also drop an XYZ file on it.

| Action | How |
|---|---|
| go to the next or previous structure | **Next**, **Back**, or the arrow keys |
| play all structures or frames | **Play**, or drag the slider below it (three or more) |
| rotate, zoom, shift | drag, scroll, Shift-drag |
| inspect an atom | click it: element, site ID and nearest neighbours |
| measure | Shift-click two atoms for a distance, three for an angle |
| move an atom | choose **Move atoms** and drag it in the screen plane, or type coordinates |
| undo | **Undo**, or Ctrl/Cmd-Z |
| hide | elements, the crystal or amorphous part, or a height range |
| save | **Save XYZ**, or **Save image** for a PNG at four times the screen size |

- Contacts that are too short are marked in red.
- Dashed circles are vacancies.
- Orange rings mark sites whose element differs from the structure named in the text: the perfect parent, or the first member of a pair.
- **Boundary atoms** repeats atoms that lie on the edge of the cell. It is on in small cells. The copies are not saved.
- Hiding does not change the saved file. A changed structure is saved as `..._edited` and has `edited_in_viewer=T` in its header.
  It may no longer obey the rules of the recipe.

- **Polyhedra** shows the anions around each small cation. It is on in small cells.
- **Colours**: *Clear* keeps common dopants and hosts apart. *VESTA* and *Jmol* are the colours of these programs. In the VESTA
  colours Ba and Zr are both green.

Bonds and close contacts are searched only in structures of moderate size.
