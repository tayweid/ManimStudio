"""The plot formula, after flexplot: ``y ~ x + g | w``.

``y ~ x`` puts ``x`` on the axis, ``+ g`` adds a second variable (colour,
and one line per group), ``| w`` splits into panels, and ``y ~ 1`` is the
distribution of ``y`` alone. The grammar is this small on purpose, so it
is parsed here and no formula library is a dependency.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


class FormulaError(ValueError):
    """Raised for a formula the plot cannot read."""


@dataclass(frozen=True)
class Formula:
    outcome: str
    predictors: tuple[str, ...] = ()   # the axis variable first
    panels: tuple[str, ...] = ()
    text: str = ""


def _names(part: str, formula: str, what: str) -> tuple[str, ...]:
    names = tuple(name.strip() for name in part.split("+"))
    for name in names:
        if not NAME.match(name):
            raise FormulaError(
                f"{formula!r}: {name!r} is not a column name ({what} are "
                f"names joined by +)")
    return names


def parse(formula: str) -> Formula:
    """Read ``y ~ x + g | w`` into its parts."""
    if not isinstance(formula, str) or formula.count("~") != 1:
        raise FormulaError(
            f"{formula!r}: a formula is an outcome, ~, and what to plot it "
            f"against, as in 'wage ~ educ'")
    left, right = (side.strip() for side in formula.split("~"))
    if not NAME.match(left):
        raise FormulaError(f"{formula!r}: {left!r} is not a column name")
    if right.count("|") > 1:
        raise FormulaError(f"{formula!r}: one | splits into panels")
    predictors, _, panels = (part.strip() for part in right.partition("|"))
    if not predictors:
        raise FormulaError(f"{formula!r}: nothing after ~ (write 1 for the outcome alone)")
    return Formula(
        outcome=left,
        predictors=() if predictors == "1" else _names(predictors, formula, "predictors"),
        panels=_names(panels, formula, "panels") if panels else (),
        text=" ".join(formula.split()),
    )
