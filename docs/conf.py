"""Sphinx configuration of the documentation site (build command: docs/contributing.md)."""

import os
import sys
from pathlib import Path

# The API page documents this checkout. `import rustytree` does not load the
# Rust extension, so the docs need no compiled package and no mock of it.
sys.path.insert(0, str(Path(__file__).parents[1] / "python"))

project = "rustytree"
author = "The rustytree developers"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
]
exclude_patterns = ["_build"]

# Give headings the anchors GitHub gives them, so `getting-started.md#inputs` works in both.
myst_heading_anchors = 4

# Docstrings put plain names in single backticks.
default_role = "code"
# Keep signatures short: the keyword table of api.md and the docstrings give the types.
autodoc_typehints = "none"
# A method without a docstring would show the one xarray gives backend authors.
autodoc_inherit_docstrings = False

html_theme = "pydata_sphinx_theme"
html_title = "rustytree"
# The address of the published page, for search engines; set on Read the Docs only.
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")
# Only the user guide (usage.md) has pages below it; the others would show an empty left sidebar.
html_sidebars = {
    page: []
    for page in [
        "index",
        "getting-started",
        "performance",
        "api",
        "changelog",
        "architecture",
        "contributing",
        "release-process",
    ]
}
html_theme_options = {
    "logo": {
        "image_light": "../assets/logo-banner-light.png",
        "image_dark": "../assets/logo-banner-dark.png",
        "alt_text": "rustytree",
    },
    "github_url": "https://github.com/aladinor/rustytree",
    # The top bar holds the first pages of index.md's toctrees; the rest go under "More".
    "header_links_before_dropdown": 4,
}
