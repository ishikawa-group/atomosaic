# Design

How AtoMosaic is built, and what it leaves to other programs. The [manual](manual/index.md) explains how to use it.

## Scope

AtoMosaic makes and checks starting structures. You give a parent structure, the sites that may change and the rules. You get
structures that obey them, or the rules that conflict.

| Included | Left to other programs |
|---|---|
| bulk, surfaces, grain boundaries, amorphous layers | search for lattice matches and surface reconstructions |
| dopants, vacancies, protons, interstitials, adsorbates | electronic defects and changing valence |
| smaller cells with the same local surroundings, defects moved to another host | proof that a smaller cell gives the same energies |
| export, and reading back relaxed structures and MD runs | DFT settings, job submission, MD |
| relaxation with a calculator that the user supplies | training and testing of interatomic potentials |

A grain boundary is supplied by the user; AtoMosaic puts defects into it. An amorphous part is a random first guess, not a glass.

No interatomic potential is a dependency. `relax()` accepts any ASE calculator.

### What may be added

The core question is: **where do the atoms sit in the starting structure?** A new feature belongs here only if all four are true:

1. It builds or checks a starting structure: crystal, surface, interface, amorphous part, or the defects in them.
2. It needs no energies or forces to give its answer.
3. It works for any material. A rule for one material goes into an example, not into the package.
4. It can be tested against a known count, distance, charge or published structure.

Rules are limited to four kinds: **number** (exact counts and charge), **place** (regions and layers), **distance** (neighbours and
shortest distances) and **symmetry** (equal faces, no repeated structures). A new wish should first be written with these.
Anything else is done by the user: make many structures, then select them in Python.

## Principles

1. **Every site keeps its ID**, through doping, export, relaxation and MD.
2. **Numbers are exact.** A fraction that does not give whole atoms is refused, never rounded silently.
3. **"Not found" is not "impossible".** Only the exact solver may say that no structure exists.
4. **The real number is reported.** A pool with fewer structures than requested says why, and is never filled with copies.
5. **Everything can be repeated.** Each export holds its recipe, seed, package versions and starting structure.

## Modules

| Step | Modules in `src/atomosaic` |
|---|---|
| user interface | `builder` |
| parent structure | `parent`, `regions`, `supercell`, `surface`, `amorphous`, `occupancy`, `voids` |
| rules and placement | `chemistry`, `solver`, `protons`, `sampling`, `symmetry`, `sqs`, `adsorbates` |
| results | `configuration`, `pairs`, `electrostatics`, `export`, `recipe` |
| local environments | `environments` (`identify`, `lattice`, `reduce`, `transfer`) |
| after the calculation | `relax`, `md` |
| viewer | `view`, `viewer.html` |
| design page | `design`, `design.html` |

The design page contains no science of its own. It turns clicks into `Builder` calls and shows the answer, so a new feature goes
into `Builder` first, with its tests, and may then get a button. The page also writes these calls as a script, and a test checks
that the script gives the same structures.

Nothing depends on one material. Crystal types are one table in `design`, and every other material comes from a file.

The algorithms are described under [How it works](manual/methods.md).
