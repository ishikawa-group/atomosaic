# Troubleshooting

**"... is 5.4 Y, not a whole number"**
: The fraction does not fit the number of sites. Use a suggested count or a larger cell. With hydration the number of Y must also
  allow whole numbers of vacancies and protons.

**"these rules cannot all hold: ..."**
: This is proved, not a time limit. Relax one of the named rules or use a larger cell.

**"the cell is too small, because Y meets its own periodic image"**
: The neighbour rule reaches across the whole cell. Use a larger cell.

**"Neighbour shells overlap" or "too small to separate neighbour shell"**
: Use `min_distance`, or `angstrom=` in `neighbor_pairs`.

**"2 different O planes. Choose one with termination=..."**
: Print `terminations(miller)` and choose. See [Surfaces](guide/surfaces.md).

**"This is a primitive cell ..."**
: Miller indices normally refer to the conventional cell. Call `conventional()` before `surface()`.

**"State the oxidation state of Fe"**
: Pass `oxidation_states={"Fe": 3}` to `Builder` or `from_file`.

**"surface=True, but the widest empty gap ..."**
: The file has less than 5 Å of vacuum along the third cell vector, or the vacuum is along another one.

**"No operation exchanges the two faces"**
: `equal_faces()` needs a slab with equal faces and regions on both sides.

**"no room for the adsorbates"**
: The chosen element is covered, or the surface is full. Use an element of the outermost plane or fewer molecules.

**Fewer structures than requested**
: Read `pool.stopped`. Often no others exist, or only equivalent copies.

**"... is not empty. Choose a new folder"**
: Export never overwrites. Use a new folder name.

**The simulation treats my slab as periodic in three directions**
: POSCAR cannot store this. Set it again in the next program.

## Report a problem

Open an issue with the smallest recipe that shows it, the full error message and the output of `pip list`.
