"""What the app knows about scene files, with no server anywhere in sight.

Pure functions over the filesystem: which classes in a file are scenes
(by AST, so opening the landing page never executes user code), and the
recents list that *is* the landing page. Both the app and the viewer's
scene picker need these, and neither should have to import the app's
subprocess and relay machinery to get them.
"""

from __future__ import annotations

import ast
import json
import os

from manimcanvas.scene.source_map import (
    SourceMapError, _flat_declaration, is_scene_decorator)


def recents_path() -> str:
    """Where the recents list lives: named outright by MANIMS_RECENTS_PATH,
    else inside MANIMS_CONFIG_DIR (the folder the Claerbout shell gives its
    engine for everything it keeps; removing that folder returns the app to
    its first launch), else the home-folder file a terminal's `manimcanvas app`
    has always used."""
    named = os.environ.get("MANIMS_RECENTS_PATH")
    if named:
        return named
    config_dir = os.environ.get("MANIMS_CONFIG_DIR")
    if config_dir:
        return os.path.join(config_dir, "recents.json")
    path = os.path.expanduser("~/.manimcanvas_recents.json")
    legacy = os.path.expanduser("~/.maniml_recents.json")
    return legacy if not os.path.exists(path) and os.path.isfile(legacy) else path


RECENTS_PATH = recents_path()
RECENTS_MAX = 12


def find_scene_classes(path: str) -> list[str]:
    """Scene classes in a file via AST — no import, no side effects.
    Heuristic: a class whose base names end with 'Scene', or a top-level
    function decorated with one (a function scene, scene/function_scene.py).
    A flat scene file (docs/flat_cells_plan.md) is one scene, the file's."""
    try:
        with open(path) as f:
            tree = ast.parse(f.read())
    except (OSError, SyntaxError):
        return []
    try:
        flat = _flat_declaration(tree, path)
    except SourceMapError:
        flat = True   # declared, and wrongly: opening it says what is wrong
    if flat:
        # A flat scene file is one scene, named after the file
        return [os.path.splitext(os.path.basename(path))[0]]
    scenes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node in tree.body:
            if any(is_scene_decorator(d) for d in node.decorator_list):
                scenes.append(node.name)
            continue
        if not isinstance(node, ast.ClassDef):
            continue
        if any(is_scene_decorator(base) for base in node.bases):
            scenes.append(node.name)
    return scenes


def load_recents() -> list[str]:
    try:
        with open(RECENTS_PATH) as f:
            recents = json.load(f)
        return [p for p in recents if isinstance(p, str)]
    except (OSError, ValueError):
        return []


def remember_recent(path: str) -> None:
    recents = [p for p in load_recents() if p != path]
    recents.insert(0, path)
    try:
        with open(RECENTS_PATH, "w") as f:
            json.dump(recents[:RECENTS_MAX], f)
    except OSError:
        pass
