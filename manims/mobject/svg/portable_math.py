"""LaTeX math subset rendered to mobject paths without a TeX installation."""

from functools import lru_cache
import re
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

import svgelements as se
import ziamath

from manims.utils.color import int_to_hex


def label_command(label: int, flag: int, attrs: dict) -> str:
    """Carry StringMobject selection IDs through the MathML layout."""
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
            text = re.sub(r"\\([$%&#_])", r"\1", runs[i])
            runs[i] = r"\text{" + escape(text) + "}"
        parts[index] = "".join(runs)
    return "".join(parts)


def _normalize_glyphs(svg: ET.Element) -> str:
    """Expand ZiaMath's SVG 2 symbols locally, leaving its global config alone.

    The SVG importer otherwise draws the definitions as extra glyphs. ZiaFont
    scales each glyph uniformly. Use the viewBox height for precision even for
    very narrow characters and spaces with zero ink width.
    """
    # A quadratic whose control coincides with either endpoint traces a
    # straight line. On winding reversal it can look like VMobject's
    # subpath separator, splitting a closed glyph into open contours.
    for path in svg.iter("path"):
        outline = se.Path(path.attrib["d"])
        for index, segment in enumerate(outline):
            if isinstance(segment, se.QuadraticBezier) and segment.control in (
                segment.start, segment.end
            ):
                outline[index] = se.Line(segment.start, segment.end)
        path.set("d", outline.d())

    for group in svg.iter():
        symbols = {s.attrib["id"]: s for s in group.findall("symbol")}
        for symbol in symbols.values():
            group.remove(symbol)
        for use in group.findall("use"):
            attrs = use.attrib
            symbol = symbols[attrs.pop("href").removeprefix("#")]
            left, top, _, height = map(float, symbol.attrib["viewBox"].split())
            scale = float(attrs.pop("height")) / height
            x = float(attrs.pop("x")) - scale * left
            y = float(attrs.pop("y")) - scale * top
            attrs.pop("width")
            use.tag = "g"
            use.set("transform", f"matrix({scale} 0 0 {scale} {x} {y})")
            use.extend(symbol)
    return ET.tostring(svg, encoding="unicode")


def _render(content: str, math_mode: bool) -> ET.Element:
    """Produce geometry at the 10 pt base size expected by Tex's scaling."""
    if not math_mode:
        content = _mixed_text(content)
    elif re.search(r"(?<!\\)\$", content):
        raise ValueError("Pass math directly to MathTex without dollar signs.")
    # The converter silently discards unknown environments.
    for env in re.findall(r"\\begin\{([^}]+)\}", content):
        if env not in {
            "align", "align*", "aligned", "array", "cases", "smallmatrix",
            "matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix",
        }:
            raise ValueError(f"The {env} environment requires Studio with LaTeX.")
    # Matrix uses the TeX horizontal ellipsis alias.
    content = re.sub(r"\\hdots\b", r"\\ldots", content)
    try:
        equation = ziamath.Latex(content, size=10, inline=not math_mode, color="black")
        svg = equation.svgxml()
    except Exception as exc:
        # latex2mathml uses separate exception types for each parse error.
        raise ValueError(
            "Invalid or unsupported portable math. Check the formula or use "
            "Studio with a full LaTeX installation."
        ) from exc
    # latex2mathml passes unknown macros through as literal identifiers.
    if command := re.search(r"\\[a-zA-Z]+", equation.mathmlstr()):
        raise ValueError(
            f"Portable math does not support {command[0]}. "
            "Use Studio with a full LaTeX installation for additional commands."
        )
    return svg


@lru_cache(maxsize=128)
def portable_tex_to_svg(source: str, labelled: str, *, math_mode: bool) -> str:
    svg = _render(source, math_mode)
    if labelled != source:
        # Color grouping creates extra MathML rows that can shift subscripts
        # and resize operators. Keep the original geometry and take only the
        # labels of the painted elements (glyphs and rules) in drawing order.
        marked = _render(labelled, math_mode)
        targets = svg.findall(".//*[@fill]")
        labels = marked.findall(".//*[@fill]")
        if [e.tag for e in targets] != [e.tag for e in labels]:
            raise ValueError("Portable math selection changed the formula. Isolate complete terms.")
        for target, label in zip(targets, labels):
            target.set("fill", label.attrib["fill"])
    return _normalize_glyphs(svg)
