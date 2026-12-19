"""LaTeX math subset rendered to mobject paths without a TeX installation."""

from functools import lru_cache
import re
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

import svgelements as se
import ziamath
from ziamath.drawable import VLine
from ziamath.tex import tex2mml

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


def _equation(content: str, math_mode: bool) -> ziamath.Math:
    """Use TeX's smaller operators inside fractions and matrix cells."""
    if r"\tag{" in content:  # ZiaMath handles equation numbering before conversion.
        return ziamath.Latex(content, size=10, inline=not math_mode, color="black")
    math = ET.fromstring(tex2mml(content, inline=not math_mode))
    math.set("mathcolor", "black")
    for fraction in math.findall(".//{*}mfrac"):
        for term in fraction:
            term.attrib.setdefault("displaystyle", "false")
    for operator in math.findall(".//{*}mo"):
        if operator.text in {"∑", "∏", "∐"}:
            # Size by display style, not by the height of neighboring terms.
            operator.attrib.setdefault("stretchy", "false")
    for table in math.findall(".//{*}mtable"):
        # Aligned equations already specify their own display style and gaps.
        table.attrib.setdefault("displaystyle", "false")
        table.attrib.setdefault("columnspacing", "10")  # one em at size 10
        table.attrib.setdefault("rowspacing", "0.5em")
    return ziamath.Math(math, size=10)


def _array_rules(table) -> None:
    """ZiaMath lays out the cells but ignores MathML's columnlines."""
    cells = iter(zip(table.nodes, table.nodexy))
    columns = [[] for _ in range(max(map(len, table.element)))]
    for row in table.element:
        for i in range(len(row)):
            cell, (x, _) = next(cells)
            columns[i].extend((x + cell.bbox.xmin, x + cell.bbox.xmax))
    thickness = table.units_to_points(table.font.math.consts.fractionRuleThickness)
    for i, rule in enumerate(table.element.get("columnlines").split()):
        if rule == "solid":
            x = (max(columns[i]) + min(columns[i + 1])) / 2
            height = table.bbox.ymax - table.bbox.ymin
            table.nodes.append(VLine(height, thickness, table.style))
            table.nodexy.append((x, -table.bbox.ymax))


def _prepare_drawing(node) -> None:
    """Match TeX's writing order after layout, keeping each glyph's position."""
    for child in node.nodes:
        _prepare_drawing(child)
    if node.mtag == "mtable" and node.element.get("columnlines"):
        _array_rules(node)
    # Draw the rule before the denominator/radicand, the accent before its
    # base, and the upper script before the lower one.
    # This also gives msubsup the same order as munderover when a color
    # label around a sum changes how the converter represents its limits.
    if node.mtag in {"mfrac", "msqrt", "mroot", "mover", "msubsup"}:
        for items in (node.nodes, node.nodexy):
            items[-2], items[-1] = items[-1], items[-2]


def _render(content: str, math_mode: bool) -> ET.Element:
    """Produce geometry at the 10 pt base size expected by Tex's scaling."""
    if not math_mode:
        content = _mixed_text(content)
    elif re.search(r"(?<!\\)\$", content):
        raise ValueError("Pass math directly to MathTex without dollar signs.")
    elif r"\begin" not in content and re.search(r"(?<!\\)&", content):
        # Studio's MathTex supplies the outer alignment environment.
        content = r"\begin{aligned}" + content + r"\end{aligned}"
    for columns in re.findall(r"\\begin\{array\}\{([^}]*)\}", content):
        # The converter confuses outer rules with internal separators.
        if "|" in columns and not re.fullmatch(r"[lcr]+(?:\|[lcr]+)+", columns):
            raise ValueError(
                "Portable arrays support single internal | rules. "
                "Use Studio with LaTeX for other rules."
            )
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
        equation = _equation(content, math_mode)
        _prepare_drawing(equation.node)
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
        try:
            marked = _render(labelled, math_mode)
        except ValueError as exc:
            raise ValueError("Select complete LaTeX terms, including command arguments.") from exc
        targets = svg.findall(".//*[@fill]")
        labels = marked.findall(".//*[@fill]")
        if [e.tag for e in targets] != [e.tag for e in labels]:
            raise ValueError("Portable math selection changed the formula. Isolate complete terms.")
        for target, label in zip(targets, labels):
            target.set("fill", label.attrib["fill"])
    return _normalize_glyphs(svg)
