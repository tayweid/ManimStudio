"""The words on a plot: its ticks, its titles and what a variable is called.

Plot labels inherit the same typography as any other Text mobject, and
this is the one module of the package that makes any.
"""

from __future__ import annotations

import re

from manimcanvas.plotting.data import _text

TOGETHER = "\u00a0"         # a space no line is broken at
TICK_SIZE = 20
TITLE_SIZE = 26
HEADING_SIZE = 30
TICK_COLOR = "#BBBBBB"
TITLE_COLOR = "#EEEEEE"


def label(text: str, font_size: float = TICK_SIZE, **options):
    """A piece of text as a mobject of glyph outlines."""
    from manimcanvas.mobject.svg.text_mobject import Text

    return Text(str(text).replace(TOGETHER, " "), font_size=font_size, **options)


def lines_of(text: str, width: float, font_size: float = TICK_SIZE, **options):
    """`text` broken at its spaces into centred lines no wider than
    `width` where it can be, and shrunk (to six tenths at most) where a
    word alone is wider."""
    from manimcanvas.constants import DOWN
    from manimcanvas.mobject.types.vectorized_mobject import VGroup

    whole = label(text, font_size, **options)
    whole.last_row = str(text)
    if whole.get_width() <= width or width <= 0:
        return whole
    words = str(text).split(" ")
    if len(words) > 1:
        rows, row = [], words[0]
        for word in words[1:]:
            if label(f"{row} {word}", font_size, **options).get_width() <= width:
                row = f"{row} {word}"
            else:
                rows.append(row)
                row = word
        rows.append(row)
        whole = VGroup(*(label(r, font_size, **options) for r in rows))
        whole.arrange(DOWN, buff=0.08)
        whole.last_row = row
    if whole.get_width() > width:
        whole.scale(max(width / whole.get_width(), 0.6))
    return whole


def hang(word, font_size: float = TICK_SIZE) -> float:
    """How far the last row of a `lines_of` hangs below the line it is
    written on, so words side by side can stand on one line."""
    row = word.last_row
    if not set(row) & set("gjpqyQ,;()[]{}|/_"):
        return 0.0
    made = label(f"{row} x", font_size)
    return float(made[-1].get_bottom()[1] - made.get_bottom()[1])


# Numbers

def number(value: float, step: float) -> str:
    """A tick value written with as many decimals as its step needs."""
    decimals = 0
    while decimals < 6 and abs(step * 10 ** decimals - round(step * 10 ** decimals)) > 1e-9:
        decimals += 1
    text = f"{value:.{decimals}f}"
    return "0" if float(text) == 0 else _minus(text)


def _minus(text: str) -> str:
    return text.replace("-", "−")


def tick_labels(values, step: float) -> list[str]:
    """The numbers along an axis, written alike: thousands with commas
    from ten thousand up, millions and billions by their letter, and
    very small steps as powers of ten."""
    largest = max((abs(float(v)) for v in values), default=0.0)
    for size, letter in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if largest >= size and step >= size / 1000:
            written = [number(v / size, step / size) for v in values]
            return [text if text == "0" else text + letter for text in written]
    if largest >= 10_000 and step >= 1:
        return [_minus(f"{round(float(v)):,}") for v in values]
    if 0 < step < 1e-4:
        written = [f"{float(v):.6g}" for v in values]
        return ["0" if float(text) == 0 else _minus(text) for text in written]
    return [number(v, step) for v in values]


def log_labels(values) -> list[str]:
    """The numbers along a logarithmic axis, each at its own size."""
    commas = max(values, default=0) >= 10_000
    written = []
    for value in values:
        for size, letter in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
            if value >= size:
                written.append(f"{value / size:g}{letter}")
                break
        else:
            written.append(f"{value:,.0f}" if commas and value >= 1000 else f"{value:.6g}")
    return written


def short(value: float, digits: int = 3) -> str:
    """A number for a sentence: three significant digits, and commas."""
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        return str(value)
    if value == 0:
        return "0"
    if abs(value) >= 1000:
        return _minus(f"{value:,.0f}")
    text = f"{value:.{digits}g}"
    if "e" in text:
        mantissa, power = text.split("e")
        text = f"{mantissa}e{int(power)}"
    return _minus(text)


def share(value: float) -> str:
    """A share as a percentage, to a tenth when it is small."""
    percent = 100 * float(value)
    if 0 < percent < 0.1:
        return "<0.1%"
    return f"{percent:.1f}%" if percent < 10 else f"{percent:.0f}%"


def p_value(p: float) -> str:
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


# Names

_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_POWER = re.compile(r"\s*(?:\*\*|\^)\s*(\d+)")


def _unwrapped(text: str, name: str) -> str:
    """`text` without the call to `name` round it: I(x ** 2) is x ** 2."""
    if not (text.startswith(name + "(") and text.endswith(")")):
        return text
    depth = 0
    for place, character in enumerate(text):
        depth += (character == "(") - (character == ")")
        if depth == 0 and place > len(name):
            return text[len(name) + 1:-1].strip() if place == len(text) - 1 else text
    return text


def _pieces(text: str, separator: str) -> list[str]:
    """`text` cut at `separator` outside brackets and quotes."""
    pieces, depth, quote, start = [], 0, "", 0
    for place, character in enumerate(text):
        if quote:
            quote = "" if character == quote else quote
        elif character in "'\"":
            quote = character
        elif character in "([":
            depth += 1
        elif character in ")]":
            depth -= 1
        elif character == separator and depth == 0:
            pieces.append(text[start:place])
            start = place + 1
    return pieces + [text[start:]]


# A column's name: quoted, as Q("years of school") has it, or bare
_COLUMN = re.compile(r"""\bQ\(\s*(['"])(.+?)\1\s*\)|[^\W\d][\w.]*""")
_NUMPY = re.compile(r"\b(?:np|numpy)\.(?=\w+\()")


def _named(text: str) -> str:
    """The column of ``C(column)`` or ``C(column, Treatment(1))``."""
    return _pieces(_unwrapped(text, "C"), ",")[0].strip()


class Names:
    """What a plot calls its variables and their levels: the names the
    user gave, and the table's own otherwise. Only what is drawn is
    renamed; formulas and keys go by the table's names."""

    def __init__(self, labels: dict | None = None, levels: dict | None = None):
        self.labels = {str(k): str(v) for k, v in (labels or {}).items()}
        self.levels: dict[str, dict] = {}
        self.orders: dict[str, list[str]] = {}
        for name, given in {str(k): v for k, v in (levels or {}).items()}.items():
            if isinstance(given, dict):
                self.levels[name] = {_text(k): str(v) for k, v in given.items()}
            else:
                self.orders[name] = [_text(v) for v in given]

    def of(self, name: str) -> str:
        """A variable, or an expression of some, as the plot writes it."""
        text = " ".join(str(name).split())
        if text in self.labels:
            return self.labels[text]
        text = _unwrapped(_NUMPY.sub("", text), "I")
        if _unwrapped(text, "C") != text:
            text = _named(text)
        text = _COLUMN.sub(lambda m: self.labels.get(m.group(2) or m.group(0),
                                                     m.group(2) or m.group(0)), text)
        return _POWER.sub(lambda m: m.group(1).translate(_SUPERSCRIPT), text)

    def said(self, name: str, level) -> str:
        """A level in a sentence: "nj = 1" where it is only a number."""
        return f"{self.of(name)} = {level}".replace(" ", TOGETHER) if re.fullmatch(
            r"[−-]?[\d.,]+", str(level)) else str(level)

    def level(self, name: str, level) -> str:
        level = _text(level)
        written = re.sub(r"^-(?=[\d.]+$)", "−", level)
        return self.levels.get(name, {}).get(level, written)

    def terms(self, right: str) -> str:
        """The right side of a model's formula, in the plot's names:
        ``MALE * EDU + I(AGE ** 2)`` is "MALE × EDU + AGE²"."""
        written = []
        for term in _pieces(str(right), "+"):
            pieces = [part for part in re.split(r"(?<!\*)\*(?!\*)|:", term)] \
                if "(" not in term else [term]
            written.append(" × ".join(self.of(p.strip()) for p in pieces))
        return " + ".join(written)

    def coefficient(self, name: str) -> str:
        """A coefficient as the plot writes it: ``C(reg)[T.north]:EDU``
        is "reg: north × EDU"."""
        text = " ".join(str(name).split())
        if text in self.labels:
            return self.labels[text]
        written = []
        for piece in _pieces(text, ":"):
            piece = piece.strip()
            match = re.fullmatch(r"(.*)\[(?:T\.|S\.)?(.*)\]", piece)
            if match:
                factor = match.group(1)
                quoted = _COLUMN.fullmatch(_named(factor))
                raw = quoted.group(2) or quoted.group(0) if quoted else _named(factor)
                level = re.sub(r"^(-?\d+)\.0$", r"\1", match.group(2))
                written.append(f"{self.of(factor)}: {self.level(raw, level)}")
            else:
                written.append(self.of(piece))
        return " × ".join(written)
