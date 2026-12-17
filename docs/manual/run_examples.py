"""Run every python block of the manual and compare or refresh the printed output.

    python docs/manual/run_examples.py            check
    python docs/manual/run_examples.py --update   write the real output into the pages

The blocks of one page run in order and share their variables. A ``text`` block
right after a python block is its expected output.
"""
import contextlib
import io
import os
import re
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRUCTURES = HERE.parents[1] / "examples" / "structures"
BLOCK = re.compile(r"```python\n(.*?)```\n(\n```text\n(.*?)```\n)?", re.S)


def run_page(page: Path) -> tuple[str, list[str]]:
    """The page with real output filled in, and the blocks whose output differs."""
    space, differs, before = {"__name__": "manual"}, [], os.getcwd()

    def run(match):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(compile(match[1], f"{page.name}", "exec"), space)
        text = "\n".join(line.rstrip() for line in printed.getvalue().rstrip().splitlines())
        if (match[3] or "").rstrip() != text:
            differs.append(f"{page.name}:\n{match[1]}--- expected\n{match[3]}--- printed\n{text}\n")
        return f"```python\n{match[1]}```\n" + (f"\n```text\n{text}\n```\n" if text else "")

    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for file in STRUCTURES.iterdir():
            shutil.copy(file, folder)
        os.chdir(folder)
        try:
            return BLOCK.sub(run, page.read_text(encoding="utf-8")), differs
        finally:
            os.chdir(before)


if __name__ == "__main__":
    bad = []
    for page in sorted(HERE.rglob("*.md")):
        text, differs = run_page(page)
        if "--update" in sys.argv:
            page.write_text(text, encoding="utf-8")
        else:
            bad += differs
    print("\n".join(bad) or "All examples ran" + (" and the pages were updated." if "--update" in sys.argv else " and printed what the manual shows."))
    sys.exit(bool(bad))
