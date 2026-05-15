"""
Sphinx configuration for ``frameflow``.

Build the site with::

    ./scripts/build-docs.sh

or, equivalently::

    uv run sphinx-build -W -b html docs docs/_build/html

The site renders the project's hand-written guides (Markdown via MyST) **and**
an auto-generated API reference (via :mod:`sphinx.ext.autosummary`) into one
linked HTML site.

The repository's top-level ``README.md`` remains the canonical entry point for
GitHub viewers; this site is what you want for searchable cross-references and
a richer browsing experience.
"""

from __future__ import annotations

import importlib.metadata
import sys
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent
SRC_DIR = REPO_ROOT / "src"

# Make the package importable without installing it (lets ``autodoc`` introspect
# the in-tree source even before ``uv pip install -e`` has been run).
sys.path.insert(0, str(SRC_DIR))


# ---------------------------------------------------------------------------
# Workaround: myst-parser 4.x removes ``UnreferencedFootnotesDetector`` from
# Sphinx's transform registry, but Sphinx 8.1+ no longer auto-registers it.
# We pre-register it so myst-parser's ``list.remove`` call succeeds.
# Upstream tracking issue: executablebooks/myst-parser; once myst-parser
# guards the removal, this block can go away.
# ---------------------------------------------------------------------------
from sphinx.transforms import UnreferencedFootnotesDetector
import myst_parser.sphinx_ext.main as _myst_main

_orig_myst_setup_sphinx = _myst_main.setup_sphinx


def _patched_myst_setup_sphinx(app, load_parser=False):  # type: ignore[no-untyped-def]
    if UnreferencedFootnotesDetector not in app.registry.transforms:
        app.registry.transforms.append(UnreferencedFootnotesDetector)
    return _orig_myst_setup_sphinx(app, load_parser=load_parser)


_myst_main.setup_sphinx = _patched_myst_setup_sphinx  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Project information
# ---------------------------------------------------------------------------

project = "frameflow"
author = "frameflow contributors"
copyright = "2026, frameflow contributors"

try:
    release = importlib.metadata.version("frameflow")
except importlib.metadata.PackageNotFoundError:  # pragma: no cover - dev tree
    release = "0.0.0"
version = ".".join(release.split(".")[:2])


# ---------------------------------------------------------------------------
# General configuration
# ---------------------------------------------------------------------------

extensions = [
    # API reference autogeneration.
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.todo",
    # Type-hint rendering quality-of-life.
    "sphinx_autodoc_typehints",
    # Markdown + executed notebook support. ``myst_nb`` loads ``myst_parser``
    # under the hood, so we must NOT list ``myst_parser`` separately or both
    # will try to register the same config values / roles.
    "myst_nb",
    # Authoring conveniences.
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxcontrib.mermaid",
]

# ``myst_nb`` registers ``.md`` -> ``myst`` and ``.ipynb`` -> ``myst-nb``.
# We also keep ``.rst`` enabled so ``autosummary`` can write its (RST-only)
# stubs into ``docs/api/generated/`` without us having to translate them.
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}

master_doc = "index"
language = "en"
exclude_patterns = [
    "_build",
    "_templates",
    "Thumbs.db",
    ".DS_Store",
    "README.md",
    "outputs",
]

# Allow ``napoleon`` parsing as a safety net; the project's prevailing style is
# Sphinx RST (``:func:``, ``:class:``), which autodoc handles natively, but a
# few free-form docstrings drift toward Google style.
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True


# ---------------------------------------------------------------------------
# autodoc / autosummary
# ---------------------------------------------------------------------------

autosummary_generate = True
# Walk packages with ``pkgutil`` and ``inspect`` so the recursive
# expansion finds every submodule (and every public class/function) even
# when ``__init__.py`` re-exports concrete names without listing submodules
# in ``__all__``.
autosummary_ignore_module_all = True

autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    "inherited-members": False,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented_params"
autodoc_class_signature = "separated"
autodoc_preserve_defaults = True

# ``sphinx-autodoc-typehints`` settings.
typehints_fully_qualified = False
always_document_param_types = True
typehints_defaults = "comma"
simplify_optional_unions = True

# Suppress some noisy warnings on missing intersphinx targets in third-party
# packages with thin stubs (chiefly bokeh).
nitpicky = False
suppress_warnings = [
    "autosectionlabel.*",
    # ``autosummary`` warns when re-exports point at the same object; we
    # accept this for the convenience facade in ``frameflow/__init__.py``.
    "autosummary.import_cycle",
    # ``frameflow/__init__.py`` re-exports concrete classes from submodules;
    # autodoc emits an object description in both the re-export module page
    # and the source module page, which Sphinx flags as duplicate. The two
    # entries point at the same source so the duplication is harmless.
    "ref.python",
    "duplicate_object_description",
    # myst-nb writes a notice if a notebook has no execution cache config;
    # ours intentionally executes on every build.
    "mystnb.unknown_mime_type",
]


# ---------------------------------------------------------------------------
# Intersphinx
# ---------------------------------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "bokeh": ("https://docs.bokeh.org/en/latest/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
}
intersphinx_disabled_reftypes = ["std:doc"]


# ---------------------------------------------------------------------------
# MyST / MyST-NB
# ---------------------------------------------------------------------------

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "html_admonition",
    "html_image",
    "replacements",
    "smartquotes",
    "substitution",
    "tasklist",
]
myst_heading_anchors = 4
myst_dmath_double_inline = True

# Notebook execution: re-run anything without a cache hit so the tutorial stays
# in sync with the library. CI sets MYST_NB_EXECUTION_MODE=off to skip if
# desired (kernels missing on minimal builders).
nb_execution_mode = "cache"
nb_execution_timeout = 180
nb_execution_allow_errors = False
nb_merge_streams = True


# ---------------------------------------------------------------------------
# HTML output
# ---------------------------------------------------------------------------

html_theme = "furo"
html_title = f"frameflow {release}"
html_short_title = "frameflow"
html_static_path = ["_static"]
html_show_sphinx = False
html_copy_source = False
html_show_sourcelink = False
templates_path = [str(DOCS_DIR / "_templates")]

html_theme_options = {
    "sidebar_hide_name": False,
    "navigation_with_keys": True,
    "source_repository": "https://github.com/",  # placeholder
    "footer_icons": [],
    "light_css_variables": {
        "color-brand-primary": "#1e6091",
        "color-brand-content": "#1e6091",
    },
    "dark_css_variables": {
        "color-brand-primary": "#79b8e7",
        "color-brand-content": "#79b8e7",
    },
}


# ---------------------------------------------------------------------------
# sphinx-copybutton: skip the leading ``$``/``>>>`` prompt characters.
# ---------------------------------------------------------------------------

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
copybutton_line_continuation_character = "\\"


# ---------------------------------------------------------------------------
# Mermaid: render to inline SVG.
# ---------------------------------------------------------------------------

mermaid_output_format = "raw"
mermaid_init_js = "mermaid.initialize({startOnLoad:true, theme:'default'});"


# ---------------------------------------------------------------------------
# todo
# ---------------------------------------------------------------------------

todo_include_todos = True
