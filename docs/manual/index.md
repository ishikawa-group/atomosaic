# AtoMosaic

*From order to disorder, atom by atom.*

AtoMosaic builds defect structures for atomistic simulation: doped crystals, surfaces, grain
boundaries and disordered layers. You say which sites may change and which rules must hold. It returns
structures that obey them, or tells you which rules conflict.

:::{note}
This manual describes the development version 0.1.0. Names may still change.
:::

```{structure} steps
From the bulk crystal to a pair of doped surfaces. Drag to rotate, and use **Next** to go through the steps.
```

## Where to start

Want to click instead of writing code? Use the [design page](guide/design.md).

New here? Read [Installation](install.md) and the [Quick start](quickstart.md), then follow the [complete example](example.md).

| Step | Pages |
|---|---|
| **1. Build the structure** | [Files and supercells](guide/structures.md), [surfaces](guide/surfaces.md), [grain boundaries](guide/interfaces.md), [amorphous layers](guide/amorphous.md) |
| **2. Add defects** | [Regions](guide/regions.md), [doping](guide/doping.md), [charge balance](guide/charge.md), [interstitials](guide/interstitials.md), [adsorbates](guide/adsorbates.md), [placement rules](guide/rules.md) |
| **3. Generate** | [Sets of structures](guide/generate.md), [random alloys](guide/rules.md#special-quasirandom-structures), [matched pairs](guide/pairs.md), [smaller cells and other hosts](guide/environments.md) |
| **4. Use the results** | [Viewer](guide/viewer.md), [export](guide/export.md), [GPUMD and LAMMPS](guide/md.md), [relaxation](guide/relaxation.md), [run a recipe again](guide/rerun.md) |
| **Look something up** | [Python API](api.md), [command line](cli.md), [troubleshooting](troubleshooting.md) |

## What it does not do

AtoMosaic makes **starting structures**. It calculates no energies by itself, and a set of structures is
not a thermodynamic ensemble. Relax the structures, and check the method you relax them with, before
you draw conclusions from them.

```{toctree}
:hidden:
:caption: Getting started

install
quickstart
guide/design
example
concepts
```

```{toctree}
:hidden:
:caption: 1. Build the structure

guide/structures
guide/surfaces
guide/interfaces
guide/amorphous
```

```{toctree}
:hidden:
:caption: 2. Add defects

guide/regions
guide/doping
guide/charge
guide/interstitials
guide/adsorbates
guide/rules
```

```{toctree}
:hidden:
:caption: 3. Generate

guide/generate
guide/pairs
guide/environments
```

```{toctree}
:hidden:
:caption: 4. Use the results

guide/viewer
guide/export
guide/md
guide/relaxation
guide/rerun
```

```{toctree}
:hidden:
:caption: Reference

tutorials
cli
api
methods
troubleshooting
```
