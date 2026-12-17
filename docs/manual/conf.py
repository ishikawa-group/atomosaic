"""Sphinx settings. Build with: sphinx-build -W docs/manual docs/_build/html"""
from importlib.metadata import version as installed

project = "AtoMosaic"
author = "Long Yang"
release = version = installed("atomosaic")
extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx.ext.napoleon"]
myst_enable_extensions = ["colon_fence", "dollarmath"]
myst_heading_anchors = 3
autodoc_member_order = "bysource"
autodoc_typehints = "none"
html_theme = "sphinx_book_theme"
html_title = "AtoMosaic"
html_favicon = "_static/icon.svg"
html_static_path = ["_static"]
html_copy_source = html_show_sourcelink = False
html_css_files = ["custom.css"]
html_theme_options = {"logo": {"image_light": "_static/logo.svg", "image_dark": "_static/logo_dark.svg"}, "show_toc_level": 2,
                      "footer_content_items": []}

# -- 3D structures ----------------------------------------------------------------
import sys
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import Directive

sys.path.insert(0, str(Path(__file__).parent))
from scenes import SCENES, make_all


class Structure(Directive):
    """``{structure} name``: a structure from scenes.py that can be turned in the page. The content is the caption."""
    required_arguments, has_content = 1, True

    def run(self):
        name = self.arguments[0]
        if name not in SCENES:
            raise self.error(f"scenes.py has no structure called {name!r}.")
        page = "../" * self.state.document.settings.env.docname.count("/") + f"_static/3d/{name}.html#embed"
        caption = nodes.paragraph(classes=["structure-caption"])
        self.state.nested_parse(self.content, self.content_offset, caption)
        return [nodes.raw("", f'<iframe class="structure" src="{page}" loading="lazy" title="3D structure: {name}"></iframe>', format="html"),
                *caption.children]


def setup(app):
    app.add_directive("structure", Structure)
    app.connect("builder-inited", lambda app: make_all(Path(__file__).parent / "_static" / "3d"))
