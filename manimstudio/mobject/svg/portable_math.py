"""Typeset portable equations with the bundled MathJax TeX and SVG components."""

from functools import lru_cache
from importlib.resources import files
import re
from threading import local
from xml.etree import ElementTree as ET

import svgelements as se

from manimstudio.utils.color import int_to_hex

# MathJax is a JavaScript program, so it needs an engine. Desktop Python
# brings one, QuickJS. Browser Python (Pyodide) already runs inside one and
# has no build of QuickJS, so there the same program runs in the page's own.
try:
    from quickjs import Context, JSException
except ModuleNotFoundError as exc:
    if exc.name not in {"quickjs", "_quickjs"}:
        raise
    try:
        from pyodide.code import run_js
        from pyodide.ffi import JsException as JSException
    except ModuleNotFoundError:
        raise ImportError(
            "Equations drawn without TeX need QuickJS (the quickjs-ng "
            "package). Reinstall manimstudio to restore it."
        ) from exc
    Context = None


# A QuickJS context belongs to its creating thread. Keep the interpreter out of
# mobjects, scene checkpoints, and processes that only use the Studio toolchain.
_thread = local()


def _mathjax(content: str, display: bool) -> str:
    if not hasattr(_thread, "render"):
        bundle = files("manimstudio").joinpath("fonts", "mathjax", "tex-svg.js")
        program = bundle.read_text(encoding="utf-8")
        if Context is None:
            _thread.render = run_js(program)
        else:
            context = Context()
            context.set_memory_limit(128 * 1024**2)
            _thread.render = context.eval(program)
    # Only the packaged program is evaluated. TeX is always a string argument.
    try:
        return str(_thread.render(content, display))
    except JSException as exc:
        reason = str(exc).splitlines()[0]
        raise ValueError(
            f"Invalid or unsupported portable LaTeX. {reason} "
            "Check the formula or use Studio with a full LaTeX installation."
        ) from exc


def label_command(label: int, flag: int, attrs: dict) -> str:
    """Carry StringMobject selection IDs through MathJax as scoped colors."""
    return r"{\color{" + int_to_hex(label) + "}" if flag > 0 else "}"


def _mixed_text(content: str) -> str:
    r"""Wrap prose in \text groups, preserving labels across $...$ boundaries."""
    if content == r"\quad":  # Tex's empty input
        return content
    parts = re.split(r"(?<!\\)\$", content)
    if len(parts) % 2 == 0 or any(not part for part in parts[1:-1]):
        raise ValueError("Use paired $...$ in portable Tex or MathTex for display math.")
    for index in range(0, len(parts), 2):
        # Braces and our label commands must stay outside the text runs.
        runs = re.split(r"(\\color\{#[\da-fA-F]{6}\}|[{}])", parts[index])
        for i in range(0, len(runs), 2):
            if not runs[i]:
                continue
            if command := re.search(r"\\(?![$%&#_])\w*", runs[i]):
                raise ValueError(
                    f"Portable Tex does not support {command[0]} in prose. "
                    "Use $...$ for inline math or Studio with LaTeX for typesetting."
                )
            # MathJax recognizes an escaped dollar in text, but would draw
            # the backslash literally before these other punctuation marks.
            text = re.sub(r"\\([%&#_])", r"\1", runs[i])
            runs[i] = r"\text{" + text + "}"
        parts[index] = "".join(runs)
    return "".join(parts)


def _array_rule(node: ET.Element) -> None:
    """Make the rule a filled path. The SVG importer drops CSS stroke widths."""
    x1, y1, x2, y2 = (float(node.attrib[k]) for k in ("x1", "y1", "x2", "y2"))
    if x1 != x2 and y1 != y2:
        raise ValueError("Portable LaTeX only supports axis-aligned array rules.")
    # MathJax's mjx-solid table style uses 70 units per 1000-unit em.
    width = float(node.get("stroke-width", 70))
    node.clear()
    node.tag = "rect"
    node.attrib.update(
        x=str(min(x1, x2) - (width / 2 if x1 == x2 else 0)),
        y=str(min(y1, y2) - (width / 2 if y1 == y2 else 0)),
        width=str(abs(x2 - x1) or width), height=str(abs(y2 - y1) or width),
    )


def _extender(node: ET.Element) -> None:
    """Fit a stretchy glyph's connector to its nested SVG viewport.

    MathJax clips a deliberately oversized bar. The path importer doesn't
    clip, so an overline would otherwise stick out on both sides of its text.
    """
    path = node[0]
    left, bottom, right, top = se.Path(path.attrib["d"]).bbox()
    x, y, width, height = (float(node.attrib[k]) for k in ("x", "y", "width", "height"))
    vx, vy, _, _ = map(float, node.attrib["viewBox"].split())
    if vx:
        scale = width / (right - left)
        transform = f"translate({x - scale * left},{y - vy}) scale({scale},1)"
    else:
        scale = height / (top - bottom)
        transform = f"translate({x - vx},{y - scale * bottom}) scale(1,{scale})"
    path.set("transform", transform)
    node.tag = "g"
    node.attrib.clear()


def _normalize(node: ET.Element, fill: str = "#000000") -> None:
    """Resolve inherited label colors and preserve Studio's Write order."""
    node.tag = node.tag.split("}")[-1]
    if node.tag == "text" or "data-mjx-error" in node.attrib:
        raise ValueError("Missing portable math glyph or command. Use Studio with LaTeX.")
    if node.get("fill", "currentColor") != "currentColor":
        fill = node.attrib["fill"]
    if node.tag == "line":
        _array_rule(node)
    if node.tag == "svg" and len(node) == 1 and node[0].tag.endswith("}path"):
        _extender(node)
    if node.tag == "path":
        # SVG fills implicitly close each contour. VMobject needs an explicit
        # close before the next move or Write can leave holes open (o, O, p).
        node.set("d", re.sub(r"(?<=\d)M", "ZM", node.attrib["d"]))
    if node.tag in ("path", "rect"):
        node.set("fill", fill)
        return

    # Move only complete, already positioned groups. MathJax draws rules last.
    kind = node.get("data-mml-node")
    if kind in ("mfrac", "msqrt", "mroot") and len(node) >= 2 and node[-1].tag.endswith("rect"):
        node[-2], node[-1] = node[-1], node[-2]
    # Grouping a sum to color it can turn its limits into side scripts.
    # Match msubsup's base, upper, lower order while transferring labels.
    if kind == "munderover":
        node[1], node[2] = node[2], node[1]
    for child in node:
        _normalize(child, fill)


def _render(content: str, math_mode: bool) -> ET.Element:
    if not math_mode:
        content = _mixed_text(content)
    elif re.search(r"(?<!\\)\$", content):
        raise ValueError("Pass math directly to MathTex without dollar signs.")
    elif r"\begin" not in content and re.search(r"(?<!\\)&", content):
        # Studio's MathTex supplies the outer alignment environment.
        content = r"\begin{aligned}" + content + r"\end{aligned}"
    # Matrix uses the TeX horizontal ellipsis alias.
    content = re.sub(r"\\hdots\b", r"\\ldots", content)
    svg = ET.fromstring(_mathjax(content, math_mode))
    _normalize(svg)
    # MathJax uses 1000 units per em. Tex expects a 10 pt base size.
    result = ET.Element("svg")
    group = ET.SubElement(result, "g", transform="scale(0.01)")
    group.extend(svg)
    return result


@lru_cache(maxsize=128)
def portable_tex_to_svg(source: str, labelled: str, *, math_mode: bool) -> str:
    svg = _render(source, math_mode)
    if labelled != source:
        # Grouping for selection can change spacing or script placement.
        # Keep the unmarked geometry and copy just the glyph and rule IDs.
        try:
            marked = _render(labelled, math_mode)
        except ValueError as exc:
            raise ValueError("Select complete LaTeX terms, including command arguments.") from exc
        targets = [n for n in svg.iter() if n.tag in ("path", "rect")]
        labels = [n for n in marked.iter() if n.tag in ("path", "rect")]
        if len(targets) != len(labels) or any(
            a.tag != b.tag or a.get("data-c") != b.get("data-c")
            for a, b in zip(targets, labels)
        ):
            raise ValueError("Select complete LaTeX terms, including command arguments.")
        for target, label in zip(targets, labels):
            target.set("fill", label.attrib["fill"])
    # Studio writes accents and upper limits before their base.
    for node in svg.iter():
        if node.get("data-mml-node") in ("mover", "munderover"):
            node[0], node[1] = node[1], node[0]
    return ET.tostring(svg, encoding="unicode")
