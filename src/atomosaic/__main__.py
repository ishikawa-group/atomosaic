"""Command line: ``atomosaic design``, ``atomosaic view structure.xyz``, ``atomosaic inspect POSCAR`` and ``atomosaic run recipe.json -o folder``."""
import argparse
import sys

from .design import design
from .inspector import inspect_structure
from .recipe import load, rerun
from .view import view


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="atomosaic")
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("view", help="show structures in the browser")
    show.add_argument("files", nargs="*", help="any format ASE can read; with no file an empty viewer opens")
    show.add_argument("-o", "--output", help="save the page here")
    show.add_argument("--no-open", action="store_true", help="write the page without opening it")
    again = commands.add_parser("run", help="generate the structures of a saved recipe again")
    again.add_argument("recipe", help="recipe.json, or the export folder that contains it")
    again.add_argument("-o", "--output", required=True, help="new folder for the structures")
    again.add_argument("--format", default="extxyz", choices=["extxyz", "vasp", "gpumd", "lammps"])
    make = commands.add_parser("design", help="build structures by clicking, in the browser")
    make.add_argument("file", nargs="?", help="CIF, POSCAR or XYZ file to start from")
    make.add_argument("--slab", action="store_true", help="the file is a slab, so its third direction is not periodic")
    make.add_argument("--port", type=int, default=0, help="the default is any free port")
    make.add_argument("--no-open", action="store_true", help="print the address without opening it")
    check = commands.add_parser("inspect", help="check a structure for overlaps, charge, coordination, vacuum and more")
    check.add_argument("file", help="any format ASE can read")
    check.add_argument("--slab", action="store_true", help="the file is a slab (found from the vacuum if not given)")
    check.add_argument("--bulk", action="store_true", help="the file is not a slab, even if it has a gap")
    check.add_argument("--end", help="final structure of a migration, to check the two ends of a NEB")
    check.add_argument("--state", action="append", default=[], metavar="EL=Q", help="oxidation state, such as Ce=4; may be repeated")
    check.add_argument("-o", "--output", help="also save the report as .json, .md or .html")
    args = parser.parse_args(argv)
    try:
        if args.command == "view":
            print(view(*args.files, path=args.output, open_browser=not args.no_open))
        elif args.command == "inspect":
            states = {k: int(v) for k, v in (x.split("=") for x in args.state)}
            report = inspect_structure(args.file, surface=True if args.slab else False if args.bulk else None, oxidation_states=states, end=args.end)
            print(report)
            if args.output:
                print(report.export(args.output))
            return 0 if report.ok else 2
        elif args.command == "design":
            design(args.file, surface=args.slab, port=args.port, open_browser=not args.no_open)
        else:
            result = rerun(args.recipe)
            print(result.export(args.output, format=args.format))
            same = [c.id for _, c in result.named()] == load(args.recipe)["ids"]
            print(f"{len(result)} made; " + ("identical to the saved ones" if same else "NOT identical to the saved ones"))
    except Exception as error:  # file readers raise many different types
        print(f"atomosaic: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
