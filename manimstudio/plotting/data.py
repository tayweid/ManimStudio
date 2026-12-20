"""The table a plot reads, and the variables it finds in it.

Anything that gives a column by ``data[name]`` is a table: a pandas
DataFrame, a dict of arrays, a numpy structured array. pandas is never
imported. A column is numeric or categorical by flexplot's rules
(github.com/dustinfife/flexplot, read 2026-11-28): text is categorical, a
number with fewer than five distinct values is treated as ordered
categories, and a number put in the colour or panel slot of a formula is
cut into equal-count bins labelled "low-high".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# A numeric column with fewer distinct values than this is categories
FEW_VALUES = 5


def column_names(data) -> list[str]:
    """The names of a table's columns, or [] when it cannot say."""
    if hasattr(data, "columns"):
        return [str(name) for name in data.columns]
    if hasattr(data, "keys"):
        return [str(name) for name in data.keys()]
    names = getattr(getattr(data, "dtype", None), "names", None)
    return list(names) if names else []


def column(data, name: str) -> np.ndarray:
    """A column of a table by its name."""
    try:
        values = data[name]
    except (KeyError, IndexError, ValueError, TypeError):
        available = column_names(data)
        listing = f" (it has {', '.join(available)})" if available else ""
        raise KeyError(f"the data has no column {name!r}{listing}") from None
    return np.asarray(values)


def like(data, columns: dict):
    """A table of `columns` in the shape of `data`, for a model's
    predict(): a DataFrame where the data was one (a formula-built model
    wants its own kind of table back), else the dict itself."""
    if hasattr(data, "columns") and hasattr(data, "iloc"):
        try:
            return type(data)(columns)
        except Exception:
            pass
    return columns


def is_numeric(values: np.ndarray) -> bool:
    return values.dtype.kind in "biuf"


def missing(values: np.ndarray) -> np.ndarray:
    """Which entries of a column hold no value."""
    if values.dtype.kind == "f":
        return ~np.isfinite(values)
    if values.dtype.kind in "biu":
        return np.zeros(len(values), dtype=bool)
    return np.array([
        v is None or (isinstance(v, float) and v != v) for v in values.tolist()
    ], dtype=bool)


def _break_text(value: float) -> str:
    """A bin's end, rounded by its size as flexplot rounds it: one decimal
    from 1 up, and one more for each power of ten below."""
    magnitude = abs(value)
    decimals = 1
    while decimals < 6 and 0 < magnitude < 10.0 ** (1 - decimals):
        decimals += 1
    text = f"{value:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    text = "0" if text in ("-0", "") else text
    return f"({text})" if value < 0 else text


@dataclass
class Variable:
    """One column in the role a plot gives it.

    A numeric variable has `values`. A categorical one has `levels`, the
    labels in the order they are drawn, and `codes`, each row's index
    into them. A binned variable is categorical, and keeps what it was
    cut from: `values`, the bin `edges`, and each bin's mean in
    `centres`, which is the value a model is asked to predict at.
    """
    name: str
    values: np.ndarray | None = None
    levels: list | None = None
    codes: np.ndarray | None = None
    edges: np.ndarray | None = None
    centres: np.ndarray | None = None
    ordered: bool = False

    @property
    def categorical(self) -> bool:
        return self.levels is not None

    @property
    def binned(self) -> bool:
        return self.edges is not None

    def take(self, rows: np.ndarray) -> "Variable":
        pick = lambda a: None if a is None else a[rows]
        return Variable(self.name, pick(self.values), self.levels, pick(self.codes),
                        self.edges, self.centres, self.ordered)

    def level_values(self) -> list:
        """What each level stands for when a model predicts at it: the
        level itself, or a bin's mean."""
        if self.binned:
            return [float(c) for c in self.centres]
        return list(self.levels)


def variable(data, name: str) -> Variable:
    """A column as a plot reads it, before any binning."""
    values = column(data, name)
    if values.ndim != 1:
        raise ValueError(f"{name!r} is not a column: it has {values.ndim} dimensions")
    if is_numeric(values):
        values = values.astype(float)
        distinct = np.unique(values[np.isfinite(values)])
        if len(distinct) >= FEW_VALUES:
            return Variable(name, values=values)
        # A handful of numbers (a 0/1 flag, a count of rooms) is categories
        levels = [v.item() if float(v) != int(v) else int(v) for v in distinct]
        codes = np.full(len(values), -1)
        for index, level in enumerate(distinct):
            codes[values == level] = index
        return Variable(name, values=values, levels=levels, codes=codes, ordered=True)
    gone = missing(values)
    labels = np.array([str(v) for v in values.tolist()], dtype=object)
    levels = sorted(set(labels[~gone].tolist()))
    lookup = {level: index for index, level in enumerate(levels)}
    codes = np.array([-1 if g else lookup[label] for label, g in zip(labels, gone)])
    return Variable(name, levels=levels, codes=codes)


def binned(var: Variable, bins: int = 3) -> Variable:
    """A numeric variable cut into `bins` groups of equal count, each
    labelled "low-high"; a categorical one is returned as it is."""
    if var.categorical:
        return var
    values = var.values
    finite = np.isfinite(values)
    edges = np.unique(np.quantile(values[finite], np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        edges = np.array([edges[0], edges[0]])
    count = max(len(edges) - 1, 1)
    codes = np.full(len(values), -1)
    # Each bin holds its upper edge and the lowest its lower too, as R's
    # cut(..., include.lowest=TRUE) has it
    codes[finite] = np.clip(np.searchsorted(edges, values[finite], side="left") - 1,
                            0, count - 1)
    levels = [f"{_break_text(edges[i])}-{_break_text(edges[i + 1])}" for i in range(count)]
    centres = np.array([
        values[codes == i].mean() if (codes == i).any() else 0.5 * (edges[i] + edges[i + 1])
        for i in range(count)])
    return Variable(var.name, values=values, levels=levels, codes=codes,
                    edges=edges, centres=centres, ordered=True)


def reorder(var: Variable, order) -> Variable:
    """A categorical variable with its levels drawn in another order."""
    order = list(order)
    position = np.empty(len(order), dtype=int)
    position[order] = np.arange(len(order))
    codes = np.where(var.codes >= 0, position[np.clip(var.codes, 0, None)], -1)
    centres = None if var.centres is None else var.centres[order]
    return Variable(var.name, var.values, [var.levels[i] for i in order], codes,
                    var.edges, centres, var.ordered)
