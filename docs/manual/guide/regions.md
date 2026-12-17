# Regions

A region chooses sites. Without one, a rule applies everywhere.

| Region | Sites |
|---|---|
| `Region.layers("Zr", [1, 2])` | the two outermost Zr layers; `side="bottom"` for the other face |
| `Region.depth(0, 6)` | between 0 and 6 Å below the outermost atom |
| `Region.near_plane(0.5, 5.0)` | within 5 Å of a plane at half the third cell vector |
| `Region.between(0.1, 0.4)` | between two heights along the third cell vector, such as one grain |
| `Region.around([12], 4.0)` | within 4 Å of site 12 |
| `Region.coordination("Zr", "O", 2.5, 0, 5)` | Zr with at most five O within 2.5 Å |
| `Region.part("crystal")` | the crystal, or `"amorphous"`, part of a coated slab |
| `Region.ids([0, 7, 12])` | listed site IDs |
| `Region.everywhere()` | all sites |

Combine them with `&` (both), `|` (either) and `~` (not):

```python
from atomosaic import Builder, Region

slab = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="BaO", planes=12, repeat_xy=(3, 3))
both_faces = Region.layers("Zr", [1]) | Region.layers("Zr", [1], side="bottom")
inside = ~both_faces & Region.depth(0, 12)
for region in (both_faces, inside):
    print(region, len(region.sites(slab.parent) & slab.parent.sites("Zr")), "Zr sites")
```

```text
Region((Zr layers [1] from the top or Zr layers [1] from the bottom)) 18 Zr sites
Region((not (Zr layers [1] from the top or Zr layers [1] from the bottom) and depth 0-12 A from the top)) 18 Zr sites
```

Two heights belong to different layers when they differ by more than 0.8 Å. Use `tolerance` in `Region.layers` for a
strongly buckled surface. Look at the result with `slab.parent.layers("Zr")`.

Layers and depths always refer to the parent, also after relaxation.
