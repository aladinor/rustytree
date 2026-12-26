"""Sphinx configuration of the documentation site (build command: docs/contributing.md)."""

import logging
import os
import sys
from pathlib import Path

from sphinx.locale import __

# The API page documents this checkout. `import rustytree` does not load the
# Rust extension, so the docs need no compiled package and no mock of it.
sys.path.insert(0, str(Path(__file__).parents[1] / "python"))

project = "rustytree"
author = "The rustytree developers"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
    "sphinx_design",
]
exclude_patterns = ["_build"]

# `:::` fences, for the cards and tabs of sphinx-design.
myst_enable_extensions = ["colon_fence"]

# Give headings the anchors GitHub gives them, so `getting-started.md#inputs` works in both.
myst_heading_anchors = 4

# Docstrings put plain names in single backticks.
default_role = "code"
# Keep signatures short: the keyword table of api.md and the docstrings give the types.
autodoc_typehints = "none"
# A method without a docstring would show the one xarray gives backend authors.
autodoc_inherit_docstrings = False

# Names from other projects link to their documentation.
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "xarray": ("https://docs.xarray.dev/en/stable", None),
    "icechunk": ("https://icechunk.io/en/stable", None),
}
# Seconds to wait for each inventory.
intersphinx_timeout = 30


def _keep_build_without_inventory(record):
    """Log an inventory that cannot be fetched as information, not as a warning.

    The build treats warnings as errors, and this one has no type that
    ``suppress_warnings`` could name. Without the inventory, the names that
    would link to that project are plain text.
    """
    # Sphinx translates the message to the console's language, so compare the translation.
    unreachable = __("failed to reach any of the inventories with the following issues:\n%s")
    if str(record.msg) == str(unreachable):
        record.levelno, record.levelname = logging.INFO, "INFO"
    return True


logging.getLogger("sphinx.sphinx.ext.intersphinx").addFilter(_keep_build_without_inventory)

html_theme = "pydata_sphinx_theme"
html_title = "rustytree"


# assets/logo.png centred in a 180 x 180 square, so that no browser stretches it.
html_favicon = "../assets/favicon.png"
# The source of each page, for the "Edit on GitHub" link. changelog.md only
# includes CHANGELOG.md, so its link goes to that file.
html_context = {
    "edit_page_provider_name": "GitHub",
    "edit_page_url_template": (
        "https://github.com/AtmoScale/rustytree/edit/main/"
        "{{ 'CHANGELOG.md' if file_name == 'changelog.md' else doc_path ~ file_name }}"
    ),
    "doc_path": "docs",
}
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
    "github_url": "https://github.com/AtmoScale/rustytree",
    "use_edit_page_button": True,
    # The top bar holds the first pages of index.md's toctrees; the rest go under "More".
    "header_links_before_dropdown": 4,
}
