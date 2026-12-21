# Python API

Everything here can be imported from `atomosaic`, unless stated otherwise.

## Builder

```{eval-rst}
.. autoclass:: atomosaic.Builder
   :members:
```

## Region

```{eval-rst}
.. autoclass:: atomosaic.Region
   :members:
```

## Parent

```{eval-rst}
.. autoclass:: atomosaic.Parent
   :members: sites, depth, layers, shell_cutoff
```

## Results

```{eval-rst}
.. autoclass:: atomosaic.Plan
.. autoexception:: atomosaic.PlanError
.. autoclass:: atomosaic.Configuration
   :members: id, counts, sites, atoms
.. autoclass:: atomosaic.Pool
   :members: most_random, orientations, electrostatic_energies, lowest_electrostatic, methods, relax, export
.. autoclass:: atomosaic.Pair
   :members: difference
.. autoclass:: atomosaic.PairSet
   :members: methods, relax, export
```

## Supercells and slabs

```{eval-rst}
.. autoclass:: atomosaic.Supercell
.. autoclass:: atomosaic.FlatSlab
```

## Saved recipes and MD runs

```{eval-rst}
.. autofunction:: atomosaic.rebuild
.. autofunction:: atomosaic.rerun
.. autofunction:: atomosaic.read_run
.. autoclass:: atomosaic.Run
   :members: proton_hosts
```

## Amorphous structures

```{eval-rst}
.. autofunction:: atomosaic.amorphous_box
.. autofunction:: atomosaic.coat
.. autoclass:: atomosaic.Filling
.. autoexception:: atomosaic.PackingError
```

```{eval-rst}
.. autofunction:: atomosaic.refine_coordination
.. autoclass:: atomosaic.Refined
.. autofunction:: atomosaic.rdf
.. autofunction:: atomosaic.coordination_numbers
.. autofunction:: atomosaic.bond_angles
.. autofunction:: atomosaic.nanoparticle
```

## Boundaries and interfaces

```{eval-rst}
.. autofunction:: atomosaic.mirror_boundaries
.. autoclass:: atomosaic.Bicrystal
.. autofunction:: atomosaic.match_interfaces
.. autoclass:: atomosaic.Match
   :members: build, check
.. autoclass:: atomosaic.Matches
   :members: workable
```

## Cells, series and migration

```{eval-rst}
.. autoclass:: atomosaic.CellOption
.. autoclass:: atomosaic.CellOptions
   :members: workable, best
.. autoclass:: atomosaic.Series
   :members: table, methods, export
.. autofunction:: atomosaic.strain_series
.. autofunction:: atomosaic.swap_species
.. autofunction:: atomosaic.hydration_series
.. autofunction:: atomosaic.find_hops
.. autoclass:: atomosaic.Hop
   :members: images
.. autoclass:: atomosaic.Hops
   :members: select, export
```

## Checking and reporting

```{eval-rst}
.. autofunction:: atomosaic.inspect_structure
.. autoclass:: atomosaic.Report
   :members: ok, errors, warnings, export
.. autofunction:: atomosaic.methods_text
```

## Local environments

Import these from `atomosaic.environments`.

```{eval-rst}
.. autofunction:: atomosaic.environments.identify
.. autoclass:: atomosaic.environments.Identified
.. autofunction:: atomosaic.environments.reduce_cell
.. autoclass:: atomosaic.environments.Reduction
   :members: comparison, export
.. autoclass:: atomosaic.environments.Reduced
.. autofunction:: atomosaic.environments.transfer
.. autoclass:: atomosaic.environments.Transferred
```

## Relaxation

```{eval-rst}
.. autofunction:: atomosaic.relax
.. autofunction:: atomosaic.relax_pair
.. autofunction:: atomosaic.relax_all
.. autofunction:: atomosaic.group_same
.. autoclass:: atomosaic.Relaxed
   :members: intact
.. autoclass:: atomosaic.RelaxedPair
   :members: energy_difference
.. autoclass:: atomosaic.RelaxedSet
   :members: groups, select, export
```

## Viewer and design page

```{eval-rst}
.. autofunction:: atomosaic.view
.. autofunction:: atomosaic.design
```
