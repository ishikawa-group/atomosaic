# Tutorials

Complete scripts are in the `examples` folder. Each takes a few seconds.

| Script | Topic |
|---|---|
| `bzy_bulk.py` | one Y arrangement in bulk BaZrO₃ at three hydration levels |
| `bzy_surface.py` | Y in chosen layers of BaZrO₃(001), matched pairs, a SiO₂ layer |
| `make_ysz_bicrystal.py`, `ysz_grain_boundary.py` | Y and vacancies at one of two grain boundaries |
| `other_materials.py` | CeO₂, TiO₂, GaN, Pt–Ni and LiNiO₂ |
| `surface_tools.py` | terminations, turned cells, equal faces, adsorbates, fixed layers |

```bash
python examples/bzy_bulk.py results_bulk
python examples/bzy_surface.py results_surface
python examples/make_ysz_bicrystal.py ysz_bicrystal.extxyz
python examples/ysz_grain_boundary.py ysz_bicrystal.extxyz results_boundary
python examples/other_materials.py
python examples/surface_tools.py results_surface_tools
```
