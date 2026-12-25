"""The plot formula, after flexplot: ``y ~ x + g | w``.

``y ~ x`` puts ``x`` on the axis, ``+ g`` adds a second variable (colour,
and one line per group), ``| w`` splits into panels, and ``y ~ 1`` is the
distribution of ``y`` alone. The grammar is this small on purpose, so it
is parsed here and no formula library is a dependency. A name with a space
or a sign in it is written ``Q("years of school")``, as statsmodels has
it, or between backquotes; alone on its side of ``~`` it needs neither.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NAME = re.compile(r"^[^\W\d][\w.]*$")
QUOTED = re.compile(r"""^(?:Q\(\s*(['"])(.+)\1\s*\)|`(.+)`)$""")


class FormulaError(ValueError):
    """Raised for a formula the plot cannot read."""


@dataclass(frozen=True)
class Formula:
    outcome: str
    predictors: tuple[str, ...] = ()   # the axis variable first
    panels: tuple[str, ...] = ()
    text: str = ""


def _pieces(text: str, separators: str) -> list[str]:
    """`text` cut at `separators` outside brackets and quotes."""
    pieces, depth, start, quote = [], 0, 0, ""
    for place, character in enumerate(text):
        if quote:
            quote = "" if character == quote else quote
        elif character in "'\"`":
            quote = character
        elif character in "([":
            depth += 1
        elif character in ")]":
            depth -= 1
        elif depth == 0 and character in separators:
            pieces.append(text[start:place])
            start = place + 1
    return [piece.strip() for piece in pieces + [text[start:]]]


def _variable(text: str, formula: str, what: str = "a variable", columns=()) -> str:
    """A column's name, or an expression of one such as ``log(gdp)``."""
    if NAME.match(text) or text in columns:
        return text
    quoted = QUOTED.match(text)
    if quoted:
        return quoted.group(2) or quoted.group(3)
    from manimcanvas.plotting.model import Factor, ModelError

    if text.startswith("C("):
        # C(region, Treatment("south")): a picture has no use for the coding
        text = f"C({_pieces(text[2:-1], ',')[0]})"
    try:
        Factor(text, formula)
    except ModelError:
        raise FormulaError(
            f"{formula!r}: {text!r} is not a column name ({what} is a name, an expression "
            f"such as log(x), or Q(\"a name\") where the name has a space or a sign)") from None
    return text


def _names(part: str, formula: str, what: str, columns=()) -> tuple[str, ...]:
    # ``a * b`` shows what ``a + b`` does: each group has a line of its
    # own, so an interaction is there to be seen or not
    if part in columns:
        return (part,)
    return tuple(_variable(name, formula, what, columns) for name in _pieces(part, "+*")
                 if name != "1")


def parse_right(right: str, formula: str, columns=()) -> tuple[tuple, tuple]:
    """(predictors, panels) of what follows ``~``."""
    parts = _pieces(right, "|")
    if len(parts) > 2:
        raise FormulaError(f"{formula!r}: one | splits into panels")
    predictors, panels = parts[0], parts[1] if len(parts) > 1 else ""
    if not predictors:
        raise FormulaError(f"{formula!r}: nothing after ~ (write 1 for the outcome alone)")
    return (() if predictors == "1" else _names(predictors, formula, "a predictor", columns),
            _names(panels, formula, "a panel", columns) if panels else ())


def parse(formula: str, columns=()) -> Formula:
    """Read ``y ~ x + g | w`` into its parts; `columns` are the names the
    data has, for those that are not words."""
    if not isinstance(formula, str) or formula.count("~") != 1:
        raise FormulaError(
            f"{formula!r}: a formula is an outcome, ~, and what to plot it "
            f"against, as in 'wage ~ educ'")
    left, right = (side.strip() for side in formula.split("~"))
    predictors, panels = parse_right(right, formula, columns)
    return Formula(outcome=_variable(left, formula, "the outcome", columns),
                   predictors=predictors,
                   panels=panels, text=" ".join(formula.split()))
