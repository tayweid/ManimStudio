"""Models a plot can draw.

A plot draws any fitted model that can predict from a table: an object
with ``predict(table)``, which is what a statsmodels formula result is,
or a plain function of a table. ``plot("y ~ x + g", data, model=m)`` asks
it for the outcome along the plotted variables, the others held still,
and draws what it says over the data (flexplot's compare.fits).

``lm`` is the one fitter that lives here: least squares with numpy alone,
by a formula that has interactions, so a model with one can be fitted
and drawn where nothing else is installed.

    m = lm("wage ~ educ * union + tenure", df)
    plot(m)                              # the plot's formula chosen for you
    plot("wage ~ educ + union", df, model=m)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from manimstudio.plotting.data import column, is_numeric, missing
from manimstudio.plotting.stats import LeastSquares, least_squares

NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


class ModelError(ValueError):
    """Raised for a model formula that cannot be read or fitted."""


def model_terms(formula: str):
    """(outcome, terms, intercept) of a model formula. A term is a tuple
    of column names: one name is a main effect, several an interaction.
    ``a * b`` is ``a + b + a:b``; ``1`` and ``0`` (or ``- 1``) say whether
    there is an intercept."""
    if not isinstance(formula, str) or formula.count("~") != 1:
        raise ModelError(f"{formula!r}: a model formula is 'outcome ~ terms'")
    left, right = (side.strip() for side in formula.split("~"))
    if not NAME.match(left):
        raise ModelError(f"{formula!r}: {left!r} is not a column name")
    intercept = True
    right = re.sub(r"-\s*1\b", "+ 0", right)
    terms: list[tuple[str, ...]] = []

    def add(term):
        term = tuple(dict.fromkeys(term))
        if term not in terms:
            terms.append(term)

    for piece in (p.strip() for p in right.split("+")):
        if piece == "1":
            continue
        if piece == "0":
            intercept = False
            continue
        if not piece:
            raise ModelError(f"{formula!r}: an empty term")
        factors = [[n.strip() for n in factor.split(":")] for factor in piece.split("*")]
        for factor in factors:
            for name in factor:
                if not NAME.match(name):
                    raise ModelError(
                        f"{formula!r}: {name!r} is not a column name (terms are "
                        f"names joined by +, : and *)")
        # a * b * c: every product of one or more of the factors
        expanded = [()]
        for factor in factors:
            expanded = expanded + [tuple(done) + tuple(factor) for done in expanded]
        for term in sorted((t for t in expanded if t), key=len):
            add(term)
    return left, terms, intercept


@dataclass
class LinearModel:
    """A least-squares model fitted by `lm`."""
    formula: str
    outcome: str
    terms: list
    intercept: bool
    levels: dict            # each categorical predictor's levels, the first the baseline
    names: list             # the coefficients' names, in order
    fit: LeastSquares
    data: object = field(repr=False, default=None)

    @property
    def predictors(self) -> list[str]:
        return list(dict.fromkeys(name for term in self.terms for name in term))

    @property
    def coefficients(self) -> dict:
        return dict(zip(self.names, self.fit.coefficients.tolist()))

    def _columns(self, table, name: str):
        """(labels, arrays) one predictor contributes: itself if numeric,
        an indicator for each level past the first if categorical."""
        values = column(table, name)
        if name not in self.levels:
            return [name], [values.astype(float)]
        labels = np.array([str(v) for v in values.tolist()], dtype=object)
        levels = self.levels[name]
        unknown = sorted(set(labels.tolist()) - set(levels))
        if unknown:
            raise ModelError(
                f"{name!r} has a level the model was not fitted with: {unknown[0]!r}")
        return ([f"{name}[{level}]" for level in levels[1:]],
                [(labels == level).astype(float) for level in levels[1:]])

    def design(self, table):
        """(names, matrix): the design matrix of a table."""
        n = len(column(table, self.predictors[0])) if self.predictors else len(table)
        names, columns = [], []
        if self.intercept:
            names.append("(Intercept)")
            columns.append(np.ones(n))
        for term in self.terms:
            parts = [(["" ], [np.ones(n)])]
            for name in term:
                labels, arrays = self._columns(table, name)
                parts = [([f"{a}:{b}" if a else b for a in done_labels for b in labels],
                          [x * y for x in done_arrays for y in arrays])
                         for done_labels, done_arrays in parts]
            names.extend(parts[0][0])
            columns.extend(parts[0][1])
        return names, (np.column_stack(columns) if columns else np.zeros((n, 0)))

    def predict(self, table) -> np.ndarray:
        return self.fit.predict(self.design(table)[1])

    def mean_interval(self, table, level: float = 0.95):
        return self.fit.mean_interval(self.design(table)[1], level)


def lm(formula: str, data) -> LinearModel:
    """Least squares by a formula: ``y ~ a + b``, ``a:b`` for an
    interaction, ``a * b`` for both with it. A column of text, or of
    booleans, is categorical, coded as indicators against its first level
    in sorted order. Rows missing any value used are left out."""
    outcome, terms, intercept = model_terms(formula)
    predictors = list(dict.fromkeys(name for term in terms for name in term))
    y = column(data, outcome)
    if not is_numeric(y):
        raise ModelError(f"{outcome!r} is not numeric: lm fits a numeric outcome")
    keep = ~missing(y.astype(float))
    levels = {}
    columns = {outcome: y}
    for name in predictors:
        values = column(data, name)
        columns[name] = values
        if is_numeric(values) and values.dtype.kind != "b":
            keep &= ~missing(values.astype(float))
        else:
            keep &= ~missing(values)
    kept = {name: values[keep] for name, values in columns.items()}
    for name in predictors:
        values = kept[name]
        if not is_numeric(values) or values.dtype.kind == "b":
            levels[name] = sorted({str(v) for v in values.tolist()})
    model = LinearModel(" ".join(formula.split()), outcome, terms, intercept,
                        levels, [], None, data)
    names, design = model.design(kept)
    if design.shape[1] == 0:
        raise ModelError(f"{formula!r}: nothing to fit")
    if len(design) <= np.linalg.matrix_rank(design):
        raise ModelError(f"{formula!r}: no more rows than coefficients")
    model.names = names
    model.fit = least_squares(design, kept[outcome].astype(float))
    return model


def predictor(model):
    """What a plot calls to ask a model for predictions from a table."""
    if hasattr(model, "predict"):
        return model.predict
    if callable(model):
        return model
    raise TypeError(
        f"{type(model).__name__} cannot predict: a model a plot draws has "
        f"predict(table), or is a function of a table")
