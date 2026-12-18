"""Bridge existing scene imports and process settings to ManimStudio."""

import importlib
import importlib.abc
import importlib.util
import os
import sys


class _LegacyFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Load a legacy submodule once, under its canonical name.

    Replacing the alias in sys.modules at exec time preserves the canonical
    module's spec. Leave __main__ to runpy for python -m maniml.
    """

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("maniml.") and fullname != "maniml.__main__":
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def exec_module(self, module):
        name = module.__name__
        sys.modules[name] = importlib.import_module("manims" + name[len("maniml"):])


def install():
    for key, value in list(os.environ.items()):
        if key.startswith("MANIML_"):
            os.environ.setdefault("MANIMS_" + key[len("MANIML_"):], value)

    # The desktop shell bundles only manims. Scenes in its engine need
    # the old import name even without the standalone shim in the wheel.
    sys.modules.setdefault("maniml", sys.modules["manims"])
    if not any(isinstance(finder, _LegacyFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _LegacyFinder())
