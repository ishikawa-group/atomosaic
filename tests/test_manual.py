"""Every python block of the manual must run and print what the page shows."""
import sys
from pathlib import Path

import pytest

MANUAL = Path(__file__).parents[1] / "docs" / "manual"
if not MANUAL.exists():
    pytest.skip("the manual is not here", allow_module_level=True)
sys.path.insert(0, str(MANUAL))
from run_examples import run_page


@pytest.mark.parametrize("page", sorted(p.relative_to(MANUAL).as_posix() for p in MANUAL.rglob("*.md")))
def test_page(page):
    _, differs = run_page(MANUAL / page)
    assert not differs, "\n".join(differs)
