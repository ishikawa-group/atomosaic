# How it works

**Counting.** Fractions are turned into exact whole numbers first. Most mistakes are found here, before any atom is placed.

**Placing.** Species are put on random allowed sites, and blocked neighbours are removed from the choice after each step. For a
given number of neighbouring pairs, single defects are then moved at random until the number fits.

**Random alloys.** For `generate_sqs`, one dopant at a time is moved or exchanged with another one, and the Warren–Cowley parameters are
updated. Simulated annealing decides which moves are kept. Moves that break a rule are refused.

**Solving.** When random placement fails, the rules are passed to the CP-SAT solver of OR-Tools. Every species on every
allowed site is a yes/no variable. The solver either finds an arrangement or proves that none exists. For an impossible recipe,
rules are removed one at a time to find a smallest conflict.

**O–H bonds.** Directions are first picked at random. If this fails often, the 26 directions of every proton join the solver, so that it
finds only arrangements with room, or proves that there are none.

**Symmetry.** spglib finds the operations of the parent. Those that change a region, or exchange the faces of a slab, are
dropped. Each structure is compared through all its symmetry copies.

**Pairs.** For each random background, all moves from the start to the end region are tried in random order. The first one
with equal neighbours that breaks no rule is taken.

**Smaller cells.** The shortest repeats of the host are found first. Every cell made of whole repeats is then tried, from small to large, oblique
ones included. A cell is refused when two kept sites with different content would become one. The rest is copied from the original, cut
out at every possible place. If changes are allowed, the solver alters as few of these sites as possible.

**Transfer.** Three neighbours of the source are laid on three neighbours of the target. The fit is improved with all sites in the radius,
and each site gets one partner. Mirror images are left out.

**Checks.** The tests compare small cells with a brute-force count, recompute charge, composition and distances from the
finished atoms, and read exported files back.

## Limits

- Sampling is random but not uniform.
- Charges are formal. Electrons, holes and ions that change valence are not handled.
- Interstitial sites and adsorbate positions come from geometry only. Surface reconstructions are not searched for.
- Structures of up to 7,700 atoms were tried. Memory grows with the square of the number of atoms.

## Speed

Three structures of a doped BaZrO₃ slab took about 2 s for 1,900 atoms, 9 s for 4,300 and 27 s for 7,700 on a laptop.

When rules are loose, placing atoms at random and discarding bad structures is faster. AtoMosaic is useful when rules are strict
or cannot be met. Timings are in `docs/benchmark.md`.

**Cells from the rules.** For every size the supercell with the farthest images is found as for `supercells()`. The rules are
applied to it again and the defects are counted; only cells with whole numbers are kept.

**Bound defects.** For every possible site of the bound species, a yes/no variable says whether it is occupied and has a
partner within reach. The solver keeps the number of such sites at the requested value.

**Series.** As for pairs, but the dopant must find a matching site in every region on the same background.

**Migration.** Proton transfers end on the other oxygen with the O-H bond pointing back to where the proton came from; rotations
use the same 26 directions as the placement. Steps are compared through the elements and the distances of all atoms within 4.5 A
of the middle of the path.

**Mirror boundaries.** The upper grain is the lower grain mirrored along the normal. For a grid of in-plane shifts, the closest
contact across both boundaries is computed for every gap, and the smallest gap that keeps all contacts above the limit is taken.
Sigma is h² + k² + l² divided by two until it is odd; the misorientation is the smallest angle among the cubic symmetry copies.

**Lattice matching.** Every supercell of the substrate surface cell up to the area limit is reduced (Gauss reduction). Film lattice
vectors of nearly the same lengths are paired, and the deformation that takes them onto the substrate cell gives the principal
strains (singular values) and the turn.

**Coordination fit.** One atom at a time is moved at random. A move is kept if it lowers the squared deviation of the coordination
numbers (and of the bond lengths, if given), or with the Metropolis probability while the temperature falls linearly to zero.

