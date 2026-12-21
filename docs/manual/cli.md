# Command line

The command line opens the design page, shows and checks structures, and runs saved recipes again.

## design

```text
atomosaic design [--slab] [--port PORT] [--no-open] [file]
```

| Argument | Meaning |
|---|---|
| `file` | CIF, POSCAR or XYZ file to start from; it can also be opened on the page |
| `--slab` | the file is a slab, so its third direction is not periodic |
| `--port` | port on this computer; the default is any free port |
| `--no-open` | print the address without opening the browser |

See [Design page](guide/design.md).

## view

```text
atomosaic view [-o OUTPUT] [--no-open] [files ...]
```

| Argument | Meaning |
|---|---|
| `files` | one or more files in any ASE format; without a file an empty viewer opens |
| `-o`, `--output` | save the page here instead of a temporary folder |
| `--no-open` | write the page without opening the browser |

```bash
atomosaic view start.extxyz end.extxyz
atomosaic view POSCAR -o look.html --no-open
```

## inspect

```text
atomosaic inspect [--slab | --bulk] [--end END] [--state EL=Q ...] [-o OUTPUT] file
```

| Argument | Meaning |
|---|---|
| `file` | any format ASE can read |
| `--slab`, `--bulk` | say whether it is a slab; without them a gap of more than 5 A makes it one |
| `--end` | final structure of a migration step, to check the two ends of a NEB |
| `--state` | an oxidation state, such as `--state Ce=4`; may be repeated |
| `-o`, `--output` | also save the report as `.json`, `.md` or `.html` |

The exit status is 0 without errors and 2 with errors, so it can stop a script. See [Check a structure](guide/inspect.md).

## run

```text
atomosaic run recipe.json -o OUTPUT [--format {extxyz,vasp,gpumd,lammps}]
```

`recipe.json` can also be the export folder that contains it. See [Run a recipe again](guide/rerun.md).
