# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import sys
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import musrbeamsteer

project = 'musrbeamsteer'
copyright = f'{date.today().year}, {musrbeamsteer.__author__}'
author = musrbeamsteer.__author__
release = musrbeamsteer.__version__

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
    "sphinx.ext.apidoc",
    "myst_parser",
]

templates_path = ['_templates']
exclude_patterns = []

apidoc_modules = [
    {
        "path": "../../musrbeamsteer",
        "destination": "api",
        "exclude_patterns": ["../../musrbeamsteer/bluesky_v1/tests"],
    }
]

autodoc_typehints = 'both'
autodoc_typehints_format = 'fully-qualified'
autodoc_mock_imports = ["genie_python", "mantid"]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
