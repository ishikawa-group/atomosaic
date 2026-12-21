<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo/logo_dark.svg">
  <img src="docs/logo/logo.svg" alt="AtoMosaic" height="90">
</picture>

*From order to disorder, atom by atom.*

AtoMosaic builds defect structures for atomistic simulation: doped crystals, surfaces, grain boundaries, interfaces, particles and disordered layers.
You choose which sites may change and which rules must hold. It returns structures that obey them, or tells you which rules conflict.

Manual: <https://ishikawa-group.github.io/atomosaic/>

## Install

```bash
pip install .
```

Python 3.10 or newer.

## Example

```python
from atomosaic import Builder, Region, view

slab = Builder.from_file("BaZrO3.cif").surface((0, 0, 1), top="BaO", planes=12, repeat_xy=(5, 4))
slab.substitute("Zr", "Y", fraction=0.20, region=Region.layers("Zr", [1, 2, 3]))
slab.compensate(hydration=0.5)               # oxygen vacancies and protons balance the charge
slab.exclude_neighbors("V_O", "V_O")

print(slab.validate())                       # counts, charge, and reasons if it cannot work
pool = slab.generate(100, seed=42)
pool.export("pool", format="vasp")           # or extxyz, gpumd, lammps
view(pool[0], history=True)                  # from the bulk crystal to the result, in the browser
```

Or build structures by clicking, and save them as POSCAR:

```bash
atomosaic design
```

## Features

| Step | What you can do |
|---|---|
| **1. Build** | CIF files with partial occupancy, optimal supercells, strain, surfaces without a dipole, mirror (symmetric tilt) grain boundaries, film-on-substrate interfaces by lattice matching, nanoparticles, amorphous layers with a coordination fit; any other boundary read from a file |
| **2. Add defects** | dopants, vacancies, protons, interstitials and adsorbates, with charge balance and rules for regions, distances, clustering and defect complexes; supercells chosen from the rules |
| **3. Generate** | sets of different structures, special quasirandom structures, matched pairs and series with one dopant in several places, strain, element and hydration series, migration steps for NEB |
| **4. Use** | structure checks, offline 3D viewer, VASP, GPUMD and LAMMPS files, a draft methods text, a permanent ID for every site |

The structures are unrelaxed starting points, not a thermodynamic ensemble.

## Manual

The [manual](docs/manual/index.md) explains every function with tested examples. Build the web version, which has 3D structures:

```bash
pip install ".[docs]"
sh docs/manual/build_site.sh
```

Then open `docs/_build/site/index.html`. Complete scripts are in [examples](docs/manual/tutorials.md).

This is version 0.1.0. The [changelog](CHANGELOG.md) lists what it contains; the tools added last are tested on small examples only.

## Citation

There is no paper about AtoMosaic yet. For now, please cite our work on proton diffusion in Y-doped BaZrO3:

> L. Yang and A. Ishikawa, "Comparing Neural-Network Potential Workflows for Proton Diffusion in Y-Doped BaZrO3",
> *ACS Omega* (2026). [10.1021/acsomega.6c04355](https://doi.org/10.1021/acsomega.6c04355)

```bibtex
@article{Yang2026BZYNNP,
  author  = {Yang, Long and Ishikawa, Atsushi},
  title   = {Comparing Neural-Network Potential Workflows for Proton Diffusion in Y-Doped {BaZrO$_3$}},
  journal = {ACS Omega},
  year    = {2026},
  doi     = {10.1021/acsomega.6c04355}
}
```

Please also give the link to this repository and the version you used.

## Licence

MIT, see [LICENSE](LICENSE).
