# Changelog

## 0.1.0

First release.

- **Build:** CIF files with partial occupancy, supercells with far periodic images, strain, surfaces without a dipole,
  amorphous layers.
- **Add defects:** dopants, vacancies, protons, interstitials and adsorbates, with charge balance. Rules cover regions,
  distances and clustering.
- **Generate:** sets of different structures, special quasirandom structures and matched pairs. Recipes can be run again to
  give the same structures.
- **Local environments:** reading structures back onto lattice sites, smaller cells that keep a local environment, and
  transfer of an environment to another host.
- **Use the results:** offline 3D viewer, a design page in the browser, VASP, GPUMD and LAMMPS files, and relaxation helpers.

Added shortly before the release. These tools are tested on small examples only, not yet in research use:

- `inspect_structure` and `atomosaic inspect`, which check any structure for common mistakes.
- `cell_options`, which chooses supercells in which the rules give whole numbers of defects.
- `bound`, a rule for the share of defects next to another species (defect complexes).
- `series`, `strain_series`, `swap_species` and `hydration_series`, which make series that change one thing at a time.
- `find_hops`, which finds migration steps of protons, vacancies and interstitials and writes VASP NEB folders.
- `grain_boundary` and `mirror_boundaries`, which build mirror (symmetric tilt) grain boundaries.
- `match_interfaces`, which matches a film to a substrate and can check defect rules for every match.
- `nanoparticle`, `Region.outer`, `rdf`, `coordination_numbers`, `bond_angles` and `refine_coordination`.
- `methods()`, a draft methods text, which is also written into `report.md`.
