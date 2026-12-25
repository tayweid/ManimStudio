"""AST-based mapping of a scene file's construct() body into animation units.

An *animation unit* is a run of consecutive top-level statements in
construct() ending with a *boundary statement*: one containing a call
that saves a checkpoint. Every ``.play(...)`` is a boundary — each play
saves a full checkpoint, which is what makes per-play navigation and
reverse morphing work. In a *pause-anchored* file (one that calls
``self.pause()`` or CE's ``self.next_section()`` anywhere — see
``pause_anchored``) pause statements are boundaries too, and their units
carry ``is_pause=True``: a pause's checkpoint is a *pausepoint*, the
authored stop that RIGHT/LEFT and a presentation move between, while the
play checkpoints between pauses are interior states that run through.
Statements after the last boundary form a trailing unit with
``has_stop=False`` (e.g. a final ``self.wait()``).

A *function scene* (scene/function_scene.py) is a top-level function
decorated with a scene class (``@Scene``, ``@ThreeDScene``): its body is
read exactly as a construct() body is, and its verbs are bare calls, so
``play(...)``, ``pause()`` and ``next_section()`` are boundaries spelled
without ``self.``, and the function's one parameter, if it has one,
stands for the scene as ``self`` does.

A *flat scene* is a whole file (docs/flat_cells_plan.md): it calls a
scene class at module level, ``Scene()`` or ``s = ThreeDScene()``, and its
module body is the scene's body. Its ``# %%`` cells (the percent format,
as Knuth reads it) are authored stops: a cell that calls a scene verb ends
at a pausepoint, exactly as if ``pause()`` were its last statement, so a
flat file is always pause-anchored. Plays stay boundaries inside a cell,
and a cell that draws nothing (one that loads data) is no stop: its
statements run with the next cell that does.

The checkpoint system executes one unit at a time, so a boundary call
inside a for-loop or if-block re-executes with its full enclosing
statement instead of a truncated text snippet.
"""

from __future__ import annotations

import ast
import bisect
import io
import re
import tokenize
from dataclasses import dataclass
from itertools import zip_longest

from manimcanvas.scene.function_scene import VERBS


class SourceMapError(Exception):
    """Raised when a scene file cannot be mapped into animation units."""


@dataclass
class AnimationUnit:
    index: int        # 0-based position within construct()
    start_line: int   # 1-based first line of the unit's first statement
    end_line: int     # 1-based last line of the unit's last statement
    has_stop: bool    # False only for a trailing unit with no boundary call
    source: str       # exec-ready source for this unit
    stops: int = 1    # boundary calls written in the unit's source
    loops: bool = False   # at least one of them sits inside a loop
    is_pause: bool = False  # the boundary is a pause: its checkpoint is a pausepoint

    @property
    def indeterminate(self) -> bool:
        """Whether the unit's pausepoint count is knowable before it runs.

        A loop's trip count usually isn't known statically, and only one arm
        of an if/else runs, so in both cases the written stop calls are not a
        count of the checkpoints the unit will produce. A viewer's timeline
        can say so instead of drawing a number it made up.
        """
        return self.loops or self.stops > 1


PAUSE_NAMES = ('pause', 'next_section')
SCENE_RECEIVERS = frozenset({'self'})


def is_scene_decorator(node: ast.AST) -> bool:
    """Whether a decorator makes its function a function scene: a scene class
    used bare, ``@Scene`` or ``@manimcanvas.ThreeDScene``, by the rule
    library.find_scene_classes has always used for base classes (the
    name ends with "Scene")."""
    name = getattr(node, 'id', getattr(node, 'attr', None))
    return isinstance(name, str) and name.endswith('Scene')


def _function_scenes(tree: ast.Module) -> list[ast.FunctionDef]:
    """The module's function scenes, in file order."""
    return [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(is_scene_decorator(d) for d in node.decorator_list)
    ]


def _animation_modules(tree: ast.Module) -> set[str]:
    """Names explicitly bound to the public animation module in this file."""
    names = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name in ("manimcanvas.animation", "manim.animation"):
                    names.add(alias.asname or alias.name)
        elif (isinstance(stmt, ast.ImportFrom) and not stmt.level
              and stmt.module in ("manimcanvas", "manim")):
            for alias in stmt.names:
                if alias.name == "animation":
                    names.add(alias.asname or alias.name)
    return names


def _receiver_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return None


def _scene_receivers(tree: ast.Module) -> frozenset:
    """A pause may use self, a scene parameter or an animation import."""
    handles = _animation_modules(tree)
    for scene in _function_scenes(tree):
        parameters = scene.args.posonlyargs + scene.args.args
        if parameters:
            handles.add(parameters[0].arg)
    return SCENE_RECEIVERS | handles



@dataclass(frozen=True)
class FlatScene:
    """A flat file's declaration: the module-level call of a scene class."""
    base: str            # the class called: "Scene", "ThreeDScene"
    handle: str | None   # the name it is assigned to, in `s = Scene()`
    lineno: int          # 1-based line of the statement
    end_lineno: int
    col_offset: int      # the statement's span on those lines, in UTF-8 bytes
    end_col_offset: int


def _scene_call(stmt: ast.stmt):
    """(class name, handle) when this statement is a scene class called on
    its own, ``Scene()``, or assigned to one name, ``s = Scene()``."""
    handle = None
    if isinstance(stmt, ast.Assign):
        if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            return None
        handle = stmt.targets[0].id
    elif not isinstance(stmt, ast.Expr):
        return None
    call = stmt.value
    if not isinstance(call, ast.Call) or not is_scene_decorator(call.func):
        return None
    return call, handle


def _flat_declaration(tree: ast.Module, filename: str = "<scene>") -> FlatScene | None:
    """The flat-scene declaration of a parsed file, or None for a file of
    class and function scenes.

    A call of a class the file itself defines is ordinary code (a CE file
    that builds its own scene at the bottom), not a declaration. A file
    that declares a flat scene and also holds class or function scenes is
    refused: which one it means is not guessed.
    """
    defined = {
        node.name for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }
    found = []
    for stmt in tree.body:
        match = _scene_call(stmt)
        if match is None:
            continue
        call, handle = match
        name = getattr(call.func, 'id', None)
        if (isinstance(call.func, ast.Attribute)
                and _receiver_name(call.func.value) in _animation_modules(tree)):
            name = call.func.attr
        if name is None:
            raise SourceMapError(
                f"{filename}:{stmt.lineno}: a flat scene names its class "
                f"bare, as in ThreeDScene(), or through an explicit manimcanvas.animation import")
        if name in defined:
            continue
        found.append((stmt, call, name, handle))
    if not found:
        return None
    if len(found) > 1:
        raise SourceMapError(
            f"{filename}:{found[1][0].lineno}: a flat scene file declares its "
            f"scene once (line {found[0][0].lineno} already does)")
    stmt, call, name, handle = found[0]
    others = [
        node.name for node in tree.body
        if (isinstance(node, ast.ClassDef)
            and any(is_scene_decorator(base) for base in node.bases))
        or (isinstance(node, ast.FunctionDef)
            and any(is_scene_decorator(d) for d in node.decorator_list))
    ]
    if others:
        raise SourceMapError(
            f"{filename}:{stmt.lineno}: {name}() at the top level makes the "
            f"whole file one scene, but the file also defines "
            f"{', '.join(others)}. Keep one or the other.")
    if call.args or call.keywords:
        raise SourceMapError(
            f"{filename}:{stmt.lineno}: a flat scene's {name}() takes no "
            f"arguments")
    return FlatScene(name, handle, stmt.lineno, stmt.end_lineno,
                     stmt.col_offset, stmt.end_col_offset)


def flat_scene(source: str, filename: str = "<scene>") -> FlatScene | None:
    """A file's flat-scene declaration, or None when the file is not flat.

    Raises SourceMapError for a declaration that cannot stand (twice, with
    arguments, beside class or function scenes) and propagates SyntaxError.
    """
    return _flat_declaration(ast.parse(source, filename), filename)


# A cell's mark, as Knuth's percent format has it (python/knuth/percent.py):
# "# %%", with "#%%" tolerated. What follows on the line (a title, a run
# number, "[markdown]") is not the engine's to read here.
CELL_MARK = re.compile(r"^# ?%%")


def cell_starts(source: str) -> list[int]:
    """The 1-based lines that open a cell, in order.

    Found by tokenizing: the syntax tree drops comments, and a search of
    the text would take a mark written inside a string for a cell.
    """
    starts = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if (token.type == tokenize.COMMENT and token.start[1] == 0
                    and CELL_MARK.match(token.string)):
                starts.append(token.start[0])
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass   # a file that does not tokenize does not parse either
    return starts


def _calls_a_verb(node: ast.AST, receivers: frozenset) -> bool:
    """Whether this statement itself draws: calls a scene verb bare, or on
    the scene. A verb inside a def does not run here, and one inside a
    helper the statement calls is not seen, as a helper's play is not a
    boundary."""
    stack = [node]
    while stack:
        sub = stack.pop()
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(sub, ast.Call):
            func = sub.func
            if isinstance(func, ast.Name) and func.id in VERBS:
                return True
            if (isinstance(func, ast.Attribute) and func.attr in VERBS
                    and _receiver_name(func.value) in receivers):
                return True
        stack.extend(ast.iter_child_nodes(sub))
    return False


def _is_pause_statement(stmt: ast.stmt, receivers: frozenset) -> bool:
    return isinstance(stmt, ast.Expr) and _is_pause_call(stmt.value, receivers)


def _flat_lines(source: str, flat: FlatScene) -> list[str]:
    """The file's lines as the engine executes them: the declaration does
    not build a second scene. `s = Scene()` binds the name to the scene
    that is running, and a bare `Scene()` is a statement with nothing left
    to do."""
    lines = source.splitlines()
    replacement = f"{flat.handle} = self" if flat.handle else "pass"
    first = lines[flat.lineno - 1].encode()
    last = lines[flat.end_lineno - 1].encode()
    lines[flat.lineno - 1] = (
        first[:flat.col_offset].decode() + replacement
        + last[flat.end_col_offset:].decode())
    for index in range(flat.lineno, flat.end_lineno):
        lines[index] = ""
    return lines


def _flat_source(lines: list[str], start_line: int, end_line: int,
                 pause: bool = False, only_pause: bool = False) -> str:
    """Exec-ready source for a line range of a module body, at the line
    numbers it has in the file. A cell's closing pause goes on the scene
    itself, which every unit's namespace names `self`."""
    block = [] if only_pause else lines[start_line - 1:end_line]
    if pause or only_pause:
        block = block + ["self.pause()"]
    lead = '\n' * ((end_line if only_pause else start_line) - 1)
    return lead + '\n'.join(block)


def _flat_units(source: str, tree: ast.Module, flat: FlatScene) -> list[AnimationUnit]:
    """A flat file's module body as animation units (the module docstring
    says what a cell is to them)."""
    receivers = _scene_receivers(tree) | ({flat.handle} if flat.handle else set())
    lines = _flat_lines(source, flat)
    starts = cell_starts(source)

    def cell_of(stmt):
        return bisect.bisect_right(starts, stmt.lineno)

    units: list[AnimationUnit] = []
    pending_start: int | None = None
    draws = False
    body = tree.body
    for position, stmt in enumerate(body):
        if pending_start is None:
            pending_start = stmt.lineno
        draws = draws or _calls_a_verb(stmt, receivers)
        stops = _count_stops(stmt, True, receivers)
        if stops:
            units.append(AnimationUnit(
                index=len(units),
                start_line=pending_start,
                end_line=stmt.end_lineno,
                has_stop=True,
                source=_flat_source(lines, pending_start, stmt.end_lineno),
                stops=stops,
                loops=_stop_in_loop(stmt, True, receivers),
                is_pause=_count_pauses(stmt, receivers) > 0,
            ))
            pending_start = None

        last_of_cell = (position + 1 == len(body)
                        or cell_of(body[position + 1]) != cell_of(stmt))
        if not last_of_cell:
            continue
        if draws and not _is_pause_statement(stmt, receivers):
            # The cell's end is its pausepoint. After a play it is a unit
            # of its own, as a `pause()` written there would be; otherwise
            # it closes the statements still waiting for a boundary.
            start = pending_start if pending_start is not None else stmt.end_lineno
            units.append(AnimationUnit(
                index=len(units),
                start_line=start,
                end_line=stmt.end_lineno,
                has_stop=True,
                source=_flat_source(lines, start, stmt.end_lineno, pause=True,
                                    only_pause=pending_start is None),
                stops=1,
                is_pause=True,
            ))
            pending_start = None
        draws = False

    if pending_start is not None:
        end = body[-1].end_lineno
        units.append(AnimationUnit(
            index=len(units),
            start_line=pending_start,
            end_line=end,
            has_stop=False,
            source=_flat_source(lines, pending_start, end),
            stops=0,
        ))
    return units


def unit_code(unit: AnimationUnit) -> str:
    """What a unit executes, with its comments, blank lines and line
    numbers left out: two units with the same code are the same to a
    reload, whatever a cell's mark or its stored output says."""
    return ast.dump(ast.parse(unit.source))


def first_changed_unit(old: list[AnimationUnit], new: list[AnimationUnit]) -> int | None:
    """The index of the first unit whose code differs between two maps of
    a file, or None when every unit's code is the same."""
    for index, (before, after) in enumerate(zip(old, new)):
        if unit_code(before) != unit_code(after):
            return index
    if len(old) != len(new):
        return min(len(old), len(new))
    return None


def outside_body(source: str, units: list[AnimationUnit]) -> tuple[list[str], list[str]]:
    """The lines above a class or function scene's body and the lines below
    it. No unit runs them: only loading the file again brings a change to
    them in."""
    lines = source.splitlines()
    return lines[:units[0].start_line - 1], lines[units[-1].end_line:]


def first_edited_unit(old_source: str, old: list[AnimationUnit],
                      new_source: str, new: list[AnimationUnit]) -> int | None:
    """The index of the first unit an edit inside the body reaches, or None
    when no line changed.

    By line, comments included, where a flat file's units are compared by
    their code (first_changed_unit). The unit is looked for in both
    versions: a line taken off the end of a loop was in the old one only.
    """
    lines = zip_longest(old_source.splitlines(), new_source.splitlines())
    line = next((n for n, (a, b) in enumerate(lines, 1) if a != b), None)
    if line is None:
        return None
    return min(next((u.index for u in units if u.end_line >= line), len(units))
               for units in (old, new))


def _is_pause_call(node: ast.AST, receivers: frozenset = SCENE_RECEIVERS) -> bool:
    """Whether this node is a ``self.pause()`` / ``self.next_section()`` call,
    or a function scene's bare ``pause()`` / ``next_section()``.

    Accept the scene, the explicitly imported animation module or a bare
    verb, so that a scene about, say, a media player calling
    ``player.pause()`` cannot silently flip the whole file into
    pause-anchored mode.
    """
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in PAUSE_NAMES
    return (isinstance(func, ast.Attribute) and func.attr in PAUSE_NAMES
            and _receiver_name(func.value) in receivers)


def _is_stop_call(node: ast.AST, pause_mode: bool,
                  receivers: frozenset = SCENE_RECEIVERS) -> bool:
    """Whether this node is a call that saves a checkpoint.

    Every ``.play(...)`` is one — the loose attribute match it has always
    had; a false positive costs one extra unit boundary, nothing more —
    and so is a function scene's bare ``play(...)``. In pause-anchored mode
    pauses are checkpoint boundaries too.
    """
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr == 'play':
        return True
    if isinstance(func, ast.Name) and func.id == 'play':
        return True
    return pause_mode and _is_pause_call(node, receivers)


def _count_stops(node: ast.AST, pause_mode: bool,
                 receivers: frozenset = SCENE_RECEIVERS) -> int:
    """Stop calls that *run* when this statement executes.

    A stop written inside a nested ``def``/``lambda`` does not fire at
    definition time -- it fires wherever the helper is later called -- so it
    must not make the ``def`` statement a unit boundary. (Otherwise the def
    becomes a unit that saves no checkpoint, and the stepper stalls.)
    """
    count = 0
    stack = [node]
    while stack:
        sub = stack.pop()
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue   # the statement itself may be the def: nothing in it runs now
        if _is_stop_call(sub, pause_mode, receivers):
            count += 1
        stack.extend(ast.iter_child_nodes(sub))
    return count


def _stop_in_loop(node: ast.AST, pause_mode: bool,
                  receivers: frozenset = SCENE_RECEIVERS) -> bool:
    """Whether any stop call in this statement sits inside a loop.

    ``ast.walk`` yields the statement itself, so a ``for`` loop that is the
    unit's whole statement is caught along with nested ones.
    """
    return any(
        isinstance(sub, (ast.For, ast.AsyncFor, ast.While))
        and _count_stops(sub, pause_mode, receivers) > 0
        for sub in ast.walk(node)
    )


def _tree_uses_pauses(tree: ast.Module, receivers: frozenset | None = None) -> bool:
    """Whether the file calls self.pause()/self.next_section() anywhere
    (or a function scene's spelling of either).

    The whole module is scanned, not just construct(): a pause inside a
    helper fires at runtime all the same, and must put the file in
    pause-anchored mode even though it adds no unit boundary.
    """
    if receivers is None:
        receivers = _scene_receivers(tree)
    return any(_is_pause_call(node, receivers) for node in ast.walk(tree))


def _count_pauses(node: ast.AST, receivers: frozenset = SCENE_RECEIVERS) -> int:
    """Pause calls that run when this statement executes (def/lambda
    bodies excluded, same as _count_stops)."""
    count = 0
    stack = [node]
    while stack:
        sub = stack.pop()
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if _is_pause_call(sub, receivers):
            count += 1
        stack.extend(ast.iter_child_nodes(sub))
    return count


def pause_anchored(source: str) -> bool:
    """Whether this scene source authors its own pausepoints.

    Propagates SyntaxError if the file doesn't parse, the same way
    build_units does.
    """
    tree = ast.parse(source)
    if _flat_declaration(tree) is not None:
        return True   # a flat file's cells are its pauses
    return _tree_uses_pauses(tree)


def _find_construct(tree: ast.Module, scene_name: str | None) -> ast.FunctionDef:
    """The function whose body is the scene: a class's construct(), or a
    function scene itself, whose body stands where construct()'s would."""
    functions = set(map(id, _function_scenes(tree)))
    candidates = []
    for node in tree.body:
        if id(node) in functions:
            candidates.append((node.name, node))
            continue
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if item.name == 'construct':
                    candidates.append((node.name, item))
    for class_name, fn in candidates:
        if class_name == scene_name:
            return fn
    if scene_name is None and candidates:
        return candidates[0][1]
    if candidates:
        available = ', '.join(name for name, _ in candidates)
        raise SourceMapError(
            f"No construct() found for scene '{scene_name}' "
            f"(classes with construct: {available})"
        )
    raise SourceMapError("No class with a construct() method (or @Scene function) found")


def _unit_source(lines: list[str], start_line: int, end_line: int) -> str:
    """Build exec-ready source for a line range of construct()'s body.

    The block keeps its original indentation and is wrapped in
    ``if True:`` so it compiles at column zero. This avoids dedent
    pitfalls with multi-line strings that are indented less than the
    surrounding code.

    Blank lines above the wrapper put the block back at the line number it
    has in the file. The unit is compiled with the real filename, so without
    them a traceback reports a line counted from the top of the *unit* while
    Python reads the source at that line from the *file* — and blames some
    unrelated statement near the top of it, usually an import.
    """
    block = '\n'.join(lines[start_line - 1:end_line])
    # The wrapper takes the line above the block; the padding takes the rest.
    lead = '\n' * (start_line - 2) if start_line >= 2 else ''
    return lead + 'if True:\n' + block


def build_units(source: str, scene_name: str | None = None) -> list[AnimationUnit]:
    """Map a scene file's construct() body (or a function scene's, or a
    flat file's module body) into animation units.

    Raises SourceMapError if the file has no matching construct(), and
    propagates SyntaxError if the file doesn't parse.
    """
    tree = ast.parse(source)
    flat = _flat_declaration(tree)
    if flat is not None:
        # One file, one scene: whatever it is called, this is its body
        return _flat_units(source, tree, flat)
    receivers = _scene_receivers(tree)
    pause_mode = _tree_uses_pauses(tree, receivers)
    construct = _find_construct(tree, scene_name)
    lines = source.splitlines()

    units: list[AnimationUnit] = []
    pending_start: int | None = None
    for stmt in construct.body:
        if pending_start is None:
            pending_start = stmt.lineno
        stops = _count_stops(stmt, pause_mode, receivers)
        if stops:
            units.append(AnimationUnit(
                index=len(units),
                start_line=pending_start,
                end_line=stmt.end_lineno,
                has_stop=True,
                source=_unit_source(lines, pending_start, stmt.end_lineno),
                stops=stops,
                loops=_stop_in_loop(stmt, pause_mode, receivers),
                is_pause=pause_mode and _count_pauses(stmt, receivers) > 0,
            ))
            pending_start = None

    if pending_start is not None:
        end = construct.body[-1].end_lineno
        units.append(AnimationUnit(
            index=len(units),
            start_line=pending_start,
            end_line=end,
            has_stop=False,
            source=_unit_source(lines, pending_start, end),
            stops=0,
        ))
    return units


def chip_unit_for(unit_index, units, pause_anchored_mode) -> int | None:
    """Map a checkpoint's source unit to the chip that stands for it.

    Plain files: the unit itself (every checkpoint is a stop). In a
    pause-anchored file a chip is a *pausepoint*, so a play checkpoint maps
    forward to the pause unit that ends its stretch; plays after the last
    pause keep their own unit. Checkpoint 0 (unit -1) is always its own
    Start chip. Shared by the live rail (WebViewer) and the present bundle
    so the two always agree.
    """
    if unit_index is None or unit_index < 0:
        return unit_index
    if not pause_anchored_mode:
        return unit_index
    for unit in units or []:
        if unit.index >= unit_index and unit.is_pause:
            return unit.index
    return unit_index


def next_stop_unit(
    units: list[AnimationUnit],
    after_unit_index: int | None = None,
    after_line: int | None = None,
) -> AnimationUnit | None:
    """Find the next unit containing a stop call.

    Prefers unit-index anchoring (robust to line shifts); falls back to
    line-number anchoring for checkpoints created before a source map
    existed.
    """
    for unit in units:
        if not unit.has_stop:
            continue
        if after_unit_index is not None:
            if unit.index > after_unit_index:
                return unit
        elif after_line is None or unit.end_line > after_line:
            return unit
    return None


def unit_for_line(units: list[AnimationUnit], line: int) -> AnimationUnit | None:
    """Return the unit whose line range contains the given line."""
    for unit in units:
        if unit.start_line <= line <= unit.end_line:
            return unit
    return None
