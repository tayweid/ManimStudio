"""Turn simple left-to-right spans into one outline per glyph.

StringMobject has already resolved selectors and encoded their labels as
colors. Keep those labels through the normal SVG importer, just like Pango.
Font objects and pens stay outside mobjects and their checkpoint copies.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.resources import files
from io import BytesIO
from math import floor
import unicodedata
from xml.etree import ElementTree as ET

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont


class _Face:
    def __init__(self, data: bytes):
        font = TTFont(BytesIO(data))
        self.cmap = font.getBestCmap()
        self.glyphs = font.getGlyphSet()
        self.units = font["head"].unitsPerEm
        self.height = font["hhea"].ascent - font["hhea"].descent
        self.kern = font["kern"].kernTables[0].kernTable if "kern" in font else {}

    @lru_cache(maxsize=2048)
    def outline(self, name: str) -> str:
        pen = SVGPathPen(self.glyphs)
        self.glyphs[name].draw(pen)
        return pen.getCommands()


@lru_cache
def _bundled(name: str) -> _Face:
    return _Face(files("manims").joinpath("fonts", name).read_bytes())


def _face(family: str, weight: str, style: str) -> _Face:
    bold = int(weight) >= 600 if weight.isdigit() else weight in {
        "semibold", "bold", "ultrabold", "heavy", "ultraheavy",
    }
    italic = style in ("italic", "oblique")
    variant = "Bold" if bold else "Regular"
    if family in ("times new roman", "times", "serif", "tinos"):
        if italic:
            variant = "BoldItalic" if bold else "Italic"
        name = f"Tinos-{variant}.ttf"
    elif family in ("consolas", "monospace", "go mono"):
        name = f"GoMono-{variant}{'-Italic' if italic else ''}.ttf"
    else:
        raise ValueError(
            f"Portable text has no font {family!r}. Use Tinos or Go Mono, "
            "or use Studio with Pango for system fonts."
        )
    return _bundled(name)


@lru_cache(maxsize=1)
def _math_face() -> _Face:
    # The math dependency ships this font. Only open it for missing symbols.
    return _Face(files("ziamath.fonts").joinpath("STIXTwoMath-Regular.ttf").read_bytes())


@dataclass(frozen=True)
class _Style:
    family: str = "tinos"
    weight: str = "normal"
    style: str = "normal"
    em: float = 64
    fill: str = "#000000"
    shift: float = 0

    def span(self, attrs: dict[str, str]) -> _Style:
        unsupported = attrs.keys() - {
            "font_family", "font_weight", "weight", "font_style", "style",
            "font_size", "size", "foreground", "color", "fgcolor",
            "line_height", "font_features", "font_scale", "baseline_shift",
        }
        if unsupported:
            raise ValueError(f"These text attributes require Pango: {sorted(unsupported)}")
        size = attrs.get("font_size", attrs.get("size"))
        em = self.em
        if size in ("larger", "smaller"):
            em *= 1.2 if size == "larger" else 1 / 1.2
        elif size is not None:
            # Pango font sizes are 1024ths of a point. The SVG plane uses 96 dpi.
            em = float(size) / 1024 * 96 / 72
        shift = self.shift
        if attrs.get("baseline_shift") in ("subscript", "superscript"):
            shift += em * (0.2 if attrs["baseline_shift"] == "subscript" else -0.4)
            em *= 0.7
        return replace(
            self, em=em, shift=shift,
            family=attrs.get("font_family", self.family).casefold(),
            weight=attrs.get("font_weight", attrs.get("weight", self.weight)).casefold(),
            style=attrs.get("font_style", attrs.get("style", self.style)).casefold(),
            fill=attrs.get("foreground", attrs.get("color", attrs.get("fgcolor", self.fill))),
        )


def _runs(node: ET.Element, parent: _Style):
    if node.tag != "span":
        raise ValueError(f"Markup tag {node.tag!r} requires Pango")
    style = parent.span(node.attrib)
    if node.text:
        yield node.text, style
    for child in node:
        yield from _runs(child, style)
        if child.tail:
            yield child.tail, style


def _lines(root: ET.Element):
    line = []
    for text, style in _runs(root, _Style()):
        face = _face(style.family, style.weight, style.style)
        for char in unicodedata.normalize("NFC", text):
            if char == "\n":
                yield line
                line = []
                continue
            if char == "\t":
                line.extend([(face, face.cmap[ord(" ")], style)] * (8 - len(line) % 8))
                continue
            if unicodedata.bidirectional(char) in ("R", "AL", "AN") or unicodedata.combining(char):
                raise ValueError(f"Shaping {char!r} requires Pango. Use MathTex for math accents.")
            actual = face if ord(char) in face.cmap else _math_face()
            if ord(char) not in actual.cmap:
                raise ValueError(f"No portable glyph for {char!r} (U+{ord(char):04X}). Try Studio with Pango.")
            line.append((actual, actual.cmap[ord(char)], style))
    yield line


@lru_cache(maxsize=128)
def text_to_svg(content: str, alignment: str, justify: bool, indent: float,
                line_width: float | None) -> str:
    if justify or indent or line_width is not None:
        raise ValueError("Wrapping, indentation and justification require Pango. Use explicit newlines.")
    try:
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid text markup: {exc}") from exc
    base = _Style().span(root.attrib)
    face = _face(base.family, base.weight, base.style)
    leading = base.em * face.height / face.units * float(root.get("line_height", 1))
    anchor = {"LEFT": 0, "CENTER": 0.5, "RIGHT": 1}[alignment.upper()]
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg")
    for row, line in enumerate(_lines(root)):
        group = ET.SubElement(svg, "g")
        x = 0
        for i, (face, name, style) in enumerate(line):
            scale = style.em / face.units
            path = face.outline(name)
            if path:
                ET.SubElement(
                    group, "path", d=path, fill=style.fill,
                    transform=f"matrix({scale} 0 0 {-scale} {x} {style.shift})",
                )
            advance = face.glyphs[name].width
            if i + 1 < len(line):
                following, glyph, other = line[i + 1]
                if following is face and style.em == other.em:
                    advance += face.kern.get((name, glyph), 0)
            # Like Pango's pixel-rounded layout, round each adjusted advance.
            x += floor(advance * scale + 0.5)
        group.set("transform", f"translate({-anchor * x} {row * leading})")
    return ET.tostring(svg, encoding="unicode")
