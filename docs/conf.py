# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.

import os
import sys

sys.path.insert(0, os.path.abspath(".."))


# -- Project information -----------------------------------------------------

project = "ƒVDB Reality Capture"
copyright = "Contributors to the OpenVDB Project"
author = "Contributors to the OpenVDB Project"

# -- Stable release metadata ---------------------------------------------------
# The fvdb-core release that the installation examples target, and the PyTorch,
# CUDA and Python versions its wheels were built for. Same layout as fvdb-core's
# docs/conf.py, so fvdb-core's devtools/update-doc-versions.sh maintains it:
# start-release.sh snapshots it on the release branch from fvdb-core's
# .github/versions.json, and finish-release.sh checks it before tagging.
fvdb_core_stable_version = "0.7.0"
fvdb_core_stable_torch_version = "2.14.1"
fvdb_core_stable_cuda_versions = ["13.0", "13.2"]
fvdb_core_stable_python_range = "3.10 - 3.15"

version = fvdb_core_stable_version
release = fvdb_core_stable_version

_stable_torch_short = "".join(fvdb_core_stable_torch_version.split(".")[:2])

_subs = [
    f".. |fvdb_core_stable_version| replace:: {fvdb_core_stable_version}",
    f".. |stable_torch_full_version| replace:: {fvdb_core_stable_torch_version}",
    f".. |stable_python_range| replace:: {fvdb_core_stable_python_range}",
    f".. |stable_cuda_versions| replace:: {', '.join(fvdb_core_stable_cuda_versions)}",
]
for _cv in fvdb_core_stable_cuda_versions:
    _tag = f"cu{_cv.replace('.', '')}"
    _subs.append(f".. |stable_{_tag}_ver| replace:: {_cv}")
    _subs.append(
        f".. |fvdb_core_stable_version_{_tag}| replace:: {fvdb_core_stable_version}+pt{_stable_torch_short}.{_tag}"
    )
rst_prolog = "\n".join(_subs) + "\n"


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "myst_parser",
]

# fvdb is mocked during the docs build; resolve references to it against its published docs.
intersphinx_mapping = {"fvdb": ("https://fvdb-core.readthedocs.io/latest/", None)}

myst_enable_extensions = [
    "amsmath",
    "attrs_inline",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "html_admonition",
    "html_image",
    "linkify",
    "replacements",
    "smartquotes",
    "strikethrough",
    "substitution",
    "tasklist",
]

# Fix return-type in google-style docstrings
napoleon_custom_sections = [("Returns", "params_style")]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

source_suffix = [".rst", ".md"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "wip"]

autodoc_default_options = {"undoc-members": "forward, extra_repr"}

# Mock compiled / GPU / heavy dependencies so Sphinx can introspect the
# Python API on build hosts that lack CUDA (e.g. Read the Docs).
#
# Everything that is pure-Python or installs cleanly from PyPI is pip-installed
# via docs/requirements.txt instead of mocked. Mocked modules become
# sphinx _MockObject instances, which do NOT support PEP 604 unions
# ("Foo | None" -> TypeError: unsupported operand type(s) for |: 'Foo' and
# 'NoneType'); installing the real package avoids that class of failure.
autodoc_mock_imports = [
    "_fvdb_cpp",
    "dlnr_lite",
    "fvdb",
    "open_clip",
    "pxr",
    "pye57",
    "sam2",
]

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_rtd_theme"
html_theme_options = {"analytics_id": "G-60P7VJJ09C"}  # Google Analytics ID

html_context = {
    "display_github": True,
    "github_user": "openvdb",
    "github_repo": "fvdb-reality-capture",
    "github_version": "main",
    "conf_py_path": "/docs/",
}

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = [
    "tutorials/radiance_field_and_mesh_reconstruction_files",
    "tutorials/sensor_data_loading_and_manipulation_files",
    "_static",
]
html_css_files = [
    "css/custom.css",
]

myst_heading_anchors = 3

# -- Custom hooks ------------------------------------------------------------


def process_signature(app, what, name, obj, options, signature, return_annotation):
    if signature is not None:
        signature = signature.replace("fvdb::", "fvdb.")

    if return_annotation is not None:
        return_annotation = return_annotation.replace("fvdb::", "fvdb.")

    return signature, return_annotation


def setup(app):
    app.connect("autodoc-process-signature", process_signature)
