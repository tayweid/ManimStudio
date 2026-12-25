"""lm: least squares by a formula, with numpy alone.

    m = lm("wage ~ educ * union + tenure", df)
    m = lm("log(wage) ~ educ + age + I(age ** 2)", df, cov_type="HC2")
    plot(m)                              # the picture chosen for you
    m.coefficients["educ"], m.standard_errors["educ"], m.rsquared

It is the one fitter that lives here, so a model can be fitted and drawn
where nothing else is installed. A model fitted elsewhere is drawn, not
refitted: manimcanvas/plotting/fitted.py reads it.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from manimcanvas.plotting.data import (
    category_labels, column, is_numeric, level_order, missing, need_table)
from manimcanvas.plotting.stats import (
    LeastSquares, least_squares, total_variation, two_sided_p, unique)

NAME = re.compile(r"^[^\W\d][\w.]*$")
QUOTED = re.compile(r"""^Q\(\s*(['"])([^'"]+)\1\s*\)$""")
BACKQUOTED = re.compile(r"`([^`]+)`")

COVARIANCES = ("nonrobust", "HC0", "HC1", "HC2", "HC3")


class ModelError(ValueError):
    """Raised for a model formula that cannot be read or fitted."""


# Expressions: what a term may be beside a column's name

FUNCTIONS = {
    "I": lambda x: x, "log": np.log, "log10": np.log10, "log2": np.log2,
    "log1p": np.log1p, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs,
}
_OPERATORS = {
    ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
    ast.Div: np.divide, ast.Pow: np.power, ast.BitXor: np.power,   # R writes ^
}
_COMPARISONS = {
    ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Lt: np.less,
    ast.LtE: np.less_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal,
}


def _function_name(node) -> str | None:
    """The function a call names, `log` and `np.log` alike."""
    if isinstance(node, ast.Name):
        return node.id
    if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
            and node.value.id in ("np", "numpy")):
        return node.attr
    return None


def _column_named(node) -> str | None:
    """The column a name, or ``Q("a name")``, stands for."""
    if isinstance(node, ast.Name):
        return node.id
    if (isinstance(node, ast.Call) and _function_name(node.func) == "Q" and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
        return node.args[0].value
    return None


class Factor:
    """One factor of a term: a column by its name, ``C(column)`` for a
    column taken as categories, or an expression of columns such as
    ``log(wage)`` or ``I(age ** 2)``. The expressions are arithmetic and
    the functions in FUNCTIONS, read as a tree and never executed. A
    comparison, ``I(age > 65)``, is a category of two levels, no and yes,
    as a column of true and false is."""

    def __init__(self, text: str, formula: str):
        self.text = text = text.strip()
        self.tree = None
        self.forced = self.compares = False
        if NAME.match(text) or QUOTED.match(text):
            self.columns = (text if NAME.match(text) else QUOTED.match(text).group(2),)
            return
        refuse = ModelError(
            f"{formula!r}: {text!r} is not a term this reads (a column's name, "
            f"Q(\"a name\") where it has a space or a sign, C(name), or an expression such as "
            f"log(x) or I(x ** 2))")
        try:
            tree = ast.parse(text, mode="eval").body
        except SyntaxError:
            raise refuse from None
        if not isinstance(tree, ast.Call):
            raise refuse
        if _function_name(tree.func) == "C":
            name = _column_named(tree.args[0]) if len(tree.args) == 1 else None
            if name is None or tree.keywords:
                raise refuse
            self.columns, self.forced = (name,), True
            return
        names: list[str] = []
        self._check(tree, names, refuse)
        if not names:
            raise refuse
        self.tree, self.columns = tree, tuple(dict.fromkeys(names))
        self.compares = _function_name(tree.func) == "I" and isinstance(tree.args[0], ast.Compare)

    def _check(self, node, names, refuse):
        if _column_named(node) is not None:
            names.append(_column_named(node))
        elif isinstance(node, ast.Call):
            if (_function_name(node.func) not in FUNCTIONS or len(node.args) != 1
                    or node.keywords):
                raise refuse
            self._check(node.args[0], names, refuse)
        elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            self._check(node.left, names, refuse)
            self._check(node.right, names, refuse)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            self._check(node.operand, names, refuse)
        elif (isinstance(node, ast.Compare) and len(node.ops) == 1
              and type(node.ops[0]) in _COMPARISONS):
            self._check(node.left, names, refuse)
            self._check(node.comparators[0], names, refuse)
        elif not (isinstance(node, ast.Constant) and isinstance(node.value, (int, float))):
            raise refuse

    def _evaluate(self, node, table):
        name = _column_named(node)
        if name is not None:
            values = column(table, name)
            if not is_numeric(values):
                raise ModelError(f"{self.text!r}: {name!r} is not numeric")
            return values.astype(float)
        if isinstance(node, ast.Call):
            return FUNCTIONS[_function_name(node.func)](self._evaluate(node.args[0], table))
        if isinstance(node, ast.BinOp):
            return _OPERATORS[type(node.op)](self._evaluate(node.left, table),
                                             self._evaluate(node.right, table))
        if isinstance(node, ast.UnaryOp):
            value = self._evaluate(node.operand, table)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Compare):
            return _COMPARISONS[type(node.ops[0])](
                self._evaluate(node.left, table), self._evaluate(node.comparators[0], table))
        return float(node.value)

    def values(self, table) -> np.ndarray:
        if self.tree is None:
            return column(table, self.columns[0])
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(self._evaluate(self.tree, table), dtype=float)


def _split(text: str, separators: str) -> list[str]:
    """`text` cut at `separators` outside parentheses and quotes, a minus
    kept with what it takes away. ``**`` is not two stars: outside
    parentheses it is left in the piece, which then says it is not a
    term."""
    pieces, depth, start, i, quote = [], 0, 0, 0, ""
    while i < len(text):
        character = text[i]
        if quote:
            quote = "" if character == quote else quote
        elif character in "'\"":
            quote = character
        elif character in "([":
            depth += 1
        elif character in ")]":
            depth -= 1
        elif depth == 0 and text.startswith("**", i):
            i += 2
            continue
        elif depth == 0 and character in separators:
            pieces.append(text[start:i])
            start = i + (character != "-")
        i += 1
    pieces.append(text[start:])
    return [piece.strip() for piece in pieces]


def model_terms(formula: str):
    """(outcome, terms, intercept) of a model formula. A term is a tuple
    of factors as written: one is a main effect, several an interaction.
    ``a * b`` is ``a + b + a:b``; ``1`` and ``0`` (or ``- 1``) say whether
    there is an intercept."""
    left, terms, intercept = _written_terms(formula)
    # Every main effect before any interaction: what a term's columns are
    # depends on the terms before it, and this is patsy's order and R's
    return left, sorted(terms, key=len), intercept


def _written_terms(formula: str):
    """`model_terms`, the terms in the order they are written."""
    if not isinstance(formula, str) or formula.count("~") != 1:
        raise ModelError(f"{formula!r}: a model formula is 'outcome ~ terms'")
    left, right = (side.strip() for side in formula.split("~"))
    Factor(left, formula)
    intercept = True
    terms: list[tuple[str, ...]] = []

    def add(term):
        term = tuple(dict.fromkeys(term))
        if not any(set(term) == set(done) for done in terms):
            terms.append(term)

    pieces = _split(right, "+-")
    for piece in pieces[1:] if not pieces[0] and pieces[1:2] != [""] else pieces:
        if piece == "1":
            continue
        if piece == "0" or re.fullmatch(r"-\s*1", piece):
            intercept = False
            continue
        if piece.startswith("-"):
            raise ModelError(f"{formula!r}: only the intercept is taken out, by - 1: leave "
                             f"{piece[1:].strip()!r} out instead")
        if not piece:
            raise ModelError(f"{formula!r}: an empty term")
        factors = [_split(factor, ":") for factor in _split(piece, "*")]
        for factor in factors:
            for name in factor:
                Factor(name, formula)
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
    outcome: str            # as the formula writes it, log(wage) too
    terms: list             # tuples of factors, main effects first
    intercept: bool
    levels: dict            # each categorical column's levels, the first the baseline
    names: list             # the coefficients' names, in order
    fit: LeastSquares
    data: object = field(repr=False, default=None)
    rows: np.ndarray = field(repr=False, default=None)   # the rows of data it used
    y: np.ndarray = field(repr=False, default=None)      # the outcome in those rows
    x: np.ndarray = field(repr=False, default=None)      # the design matrix there
    cov_type: str = "nonrobust"
    spans: list = field(repr=False, default_factory=list)   # each term's columns
    written: list = field(repr=False, default_factory=list)  # the terms as the formula has them

    @property
    def predictors(self) -> list[str]:
        """The columns the terms read, in the formula's order."""
        return list(dict.fromkeys(
            name for term in self.written or self.terms for factor in term
            for name in Factor(factor, self.formula).columns))

    @property
    def coefficients(self) -> dict:
        return dict(zip(self.names, self.fit.coefficients.tolist()))

    @property
    def standard_errors(self) -> dict:
        return dict(zip(self.names, np.sqrt(np.diag(self.fit.covariance)).tolist()))

    @property
    def p_values(self) -> dict:
        errors = self.standard_errors
        return {name: two_sided_p(value / errors[name] if errors[name] else np.inf,
                                  self.fit.reference_df)
                for name, value in self.coefficients.items()}

    @property
    def fitted(self) -> np.ndarray:
        return self.fit.predict(self.x)

    @property
    def residuals(self) -> np.ndarray:
        return self.y - self.fitted

    @property
    def rsquared(self) -> float:
        """The share of the outcome's variation the model explains: about
        its mean, or about zero in a model with no constant in it."""
        total = total_variation(self.x, self.y)
        return 1.0 - float(self.residuals @ self.residuals) / total if total else float("nan")

    def _columns(self, table, factor: Factor, full: bool):
        """(labels, arrays) one factor contributes: itself if numeric, an
        indicator for each level if categorical, past the first unless
        `full`."""
        values = factor.values(table)
        name = factor.columns[0]
        if factor.compares and full:
            yes = np.asarray(values, dtype=float)
            return [f"{factor.text}[{level}]" for level in (False, True)], [1.0 - yes, yes]
        if factor.tree is not None or name not in self.levels:
            return [factor.text], [np.asarray(values, dtype=float)]
        labels, _ = category_labels(values)
        levels = self.levels[name]
        unknown = sorted(set(labels.tolist()) - set(levels))
        if unknown:
            raise ModelError(
                f"{name!r} has a level the model was not fitted with: {unknown[0]!r}")
        used = levels if full else levels[1:]
        return ([f"{name}[{level}]" for level in used],
                [(labels == level).astype(float) for level in used])

    def design(self, table):
        """(names, matrix): the design matrix of a table."""
        names, matrix, _ = self._design(table)
        return names, matrix

    def _design(self, table):
        """The design with the slice of columns each term made."""
        n = _length(table)
        names, columns, spans = [], [], []
        if self.intercept:
            names.append("(Intercept)")
            columns.append(np.ones(n))
        said = {frozenset(): {frozenset()}} if self.intercept else {}
        for term in self.terms:
            start = len(names)
            factors = {text: Factor(text, self.formula) for text in term}
            words = [t for t, f in factors.items() if f.compares
                     or f.tree is None and f.columns[0] in self.levels]
            numbers = frozenset(term) - set(words)
            for coding in _codings(words, said.setdefault(numbers, set())):
                labels, arrays = [""], [np.ones(n)]
                for text in term:
                    if text in words and text not in coding:
                        continue
                    more, made = self._columns(table, factors[text], coding.get(text, False))
                    labels = [f"{a}:{b}" if a else b for a in labels for b in more]
                    arrays = [x * y for x in arrays for y in made]
                names.extend(labels)
                columns.extend(arrays)
            spans.append(slice(start, len(names)))
        return names, (np.column_stack(columns) if columns else np.zeros((n, 0))), spans

    def predict(self, table) -> np.ndarray:
        return self.fit.predict(self.design(table)[1])

    def mean_interval(self, table, level: float = 0.95):
        """The interval for the fitted mean at each row of a table."""
        return self.fit.mean_interval(self.design(table)[1], level)

    def prediction_interval(self, table, level: float = 0.95):
        """The interval for one new observation at each row of a table."""
        return self.fit.prediction_interval(self.design(table)[1], level)


def _codings(words: list, said: set) -> list[dict]:
    """How a term's categories are coded so that its columns say only what
    no term before it has: {category: in full} for each block of columns.
    A category stands against its first level where the term without it is
    in the model, and in full where it is not, so ``y ~ x:g`` has a slope
    for every level and ``y ~ 0 + g + h`` a mean for every g alone. This is
    patsy's way (its contrasts.py), so the coefficients are statsmodels'."""
    pieces = [frozenset((w, False) for w in chosen) for size in range(len(words) + 1)
              for chosen in combinations(words, size)]
    pieces = [piece for piece in pieces if frozenset(w for w, _ in piece) not in said]
    said.update(frozenset(w for w, _ in piece) for piece in pieces)
    merged = True
    while merged:
        merged = False
        for i, short in enumerate(pieces):
            for j in range(i + 1, len(pieces)):
                more = pieces[j] - short
                if len(more) == 1 and short < pieces[j]:
                    pieces[i] = short | {(next(iter(more))[0], True)}
                    del pieces[j]
                    merged = True
                    break
            if merged:
                break
    return [dict(piece) for piece in pieces]


def _length(table) -> int:
    if hasattr(table, "columns") and hasattr(table, "iloc"):
        return len(table)
    if hasattr(table, "keys"):
        return max((len(np.atleast_1d(table[key])) for key in table.keys()), default=0)
    return len(table)


def lm(formula: str, data, cov_type: str = "nonrobust") -> LinearModel:
    """Least squares by a formula: ``y ~ a + b``, ``a:b`` for an
    interaction, ``a * b`` for both with it.

    A term is a column's name, an expression of columns (``log(x)``,
    ``I(x ** 2)``), or ``C(x)`` for a number taken as categories. A
    column of text, or of booleans, is categorical: indicators against its
    first level, in sorted order or in the order a pandas Categorical
    gives. Rows missing any value used are left out.

    `cov_type` is the standard errors': "nonrobust", or "HC0" to "HC3"
    for errors robust to unequal variance, which are read against the
    normal distribution as statsmodels reads them.
    """
    if cov_type not in COVARIANCES:
        raise ModelError(f"cov_type is one of {', '.join(COVARIANCES)}, not {cov_type!r}")
    need_table(data)
    if isinstance(formula, str):
        formula = BACKQUOTED.sub(lambda m: f'Q("{m.group(1)}")', formula)
    outcome, terms, intercept = model_terms(formula)
    left = Factor(outcome, formula)
    y = left.values(data)
    if not is_numeric(y) or left.forced:
        raise ModelError(f"{outcome!r} is not numeric: lm fits a numeric outcome")
    y = y.astype(float)
    keep = np.isfinite(y)
    levels: dict = {}
    factors = {text: Factor(text, formula) for term in terms for text in term}
    columns = {}
    for factor in factors.values():
        values = factor.values(data)
        numeric = is_numeric(values) and values.dtype.kind != "b" and not factor.forced
        if len(values) != len(y):
            raise ModelError(f"{formula!r}: {factor.text!r} has {len(values)} values and "
                             f"{outcome!r} has {len(y)}")
        keep &= np.isfinite(values.astype(float)) if numeric else ~missing(values)
        for name in factor.columns:
            columns[name] = column(data, name)
        if not numeric:
            levels[factor.columns[0]] = None
    rows = np.flatnonzero(keep)
    if len(rows) == 0:
        raise ModelError(f"{formula!r}: no rows have every value")
    kept = {name: values[rows] for name, values in columns.items()}
    for name in levels:
        levels[name] = level_order(data, name, rows)
    # An intercept alone reads no column, and its design still needs a length
    table = kept or {outcome: y[rows]}
    model = LinearModel(" ".join(formula.split()), outcome, terms, intercept, levels, [],
                        None, data, rows, y[rows], None, cov_type,
                        written=_written_terms(formula)[1])
    names, design, model.spans = model._design(table)
    if design.shape[1] == 0:
        raise ModelError(f"{formula!r}: nothing to fit")
    model.names, model.x = names, design
    model.fit = least_squares(design, y[rows], cov_type)
    if model.fit.df <= 0:
        many = [name for name, given in levels.items() if 2 * len(given) > len(rows)]
        raise ModelError(f"{formula!r}: no more rows than coefficients" + (
            f" ({many[0]!r} is taken as {len(levels[many[0]])} categories)" if many else ""))
    empty = [name for name, given in zip(names, design.any(axis=0)) if not given]
    if empty:
        raise ModelError(f"{formula!r}: no row is {empty[0]}, so it has no coefficient")
    alone = unique(design)
    if not alone.all():
        raise ModelError(
            f"{formula!r}: {', '.join(n for n, a in zip(names, alone) if not a)} say the same "
            f"thing between them, so none has a coefficient of its own: leave one out")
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
