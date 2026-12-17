# Basic ideas

**Parent.** The perfect structure you start from. Its atoms are numbered from 0, and this number is the permanent
**site ID**. A vacancy keeps its ID, and every exported atom can be traced back to it.

**Species.** A dopant is called by its symbol, a vacancy by `V_` and the element (`V_O`, `V_Mg`), and a lattice
proton by `H`. Adsorbates have a star in the counts, such as `H2O*`.

**Region.** A choice of sites, such as "Zr layers 1 to 3". Every rule can be limited to a region.

**Recipe.** The steps you call on a `Builder`. Structure steps (`repeat`, `surface`, `add_amorphous_layer`) come first
and return a new builder. Rules (`substitute`, `compensate`, `exclude_neighbors` ...) come after and change the builder
in place. They also return it, so calls can be chained.

**Plan.** The answer of `validate()`. The status is one of three:

| Status | Meaning |
|---|---|
| `feasible` | at least one arrangement exists |
| `infeasible` | it was proved that none exists; the reasons name the conflict |
| `unknown` | the time limit was reached; nothing was proved |

**Configuration.** One finished structure. `atoms()` gives an ASE object, `sites("Y")` the site IDs, `counts` the
number of each defect and `id` a short code that is the same for the same structure.

**Pool.** The result of `generate()`. It also says how many structures were requested, how many were found, and why it
stopped. Structures are never copied to reach the requested number.

## Units and conventions

- Distances are in Å, energies in eV and densities in g/cm³.
- Fractions are exact: `0.2` means one fifth. You can also write `"1/8"`.
- Layers count from 1 at the outermost layer of the chosen side. Site IDs count from 0.
- Charges are formal, relative to the perfect crystal.
- The same recipe, seed and package versions give the same structures.
