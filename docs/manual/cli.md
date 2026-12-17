# Command line

The command line opens the design page, shows structures and runs saved recipes again.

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

## run

```text
atomosaic run recipe.json -o OUTPUT [--format {extxyz,vasp,gpumd,lammps}]
```

`recipe.json` can also be the export folder that contains it. See [Run a recipe again](guide/rerun.md).
