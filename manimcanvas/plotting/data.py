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

import datetime
import re
from dataclasses import dataclass, replace
from numbers import Number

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


def _plain(values: np.ndarray) -> np.ndarray:
    """An object column that only holds numbers and gaps, as pandas's
    nullable types arrive, as floats with nan for the gaps."""
    if values.dtype.kind != "O" or values.ndim != 1:
        return values
    present = [v for v in values.tolist() if not _is_gap(v)]
    if present and all(isinstance(v, Number) and not isinstance(v, bool) for v in present):
        return np.array([np.nan if _is_gap(v) else float(v) for v in values.tolist()])
    return values


def need_table(data) -> None:
    """Say what is wrong with something that is not a table."""
    if isinstance(data, str):
        raise TypeError(f"the data is the text {data[:40]!r}: read the file first, as "
                        f"pandas.read_csv does")
    if isinstance(data, (list, tuple)):
        raise TypeError("the data is a list: a table gives each column by its name, as a "
                        "DataFrame or a dict of columns does (pandas.DataFrame(rows))")
    if not hasattr(data, "__getitem__") or type(data).__name__.endswith("GroupBy"):
        raise TypeError(f"the data is a {type(data).__name__}, which is not a table of columns")


def _dates(values):
    """The same column with its dates as numpy keeps them: a time zone's
    own clock, a period's start, Python's dates."""
    kind = type(getattr(values, "dtype", None)).__name__
    if kind in ("DatetimeTZDtype", "PeriodDtype"):
        values = getattr(values, "dt", values)
        return (values.tz_localize(None) if kind == "DatetimeTZDtype"
                else values.to_timestamp())
    if isinstance(values, (list, tuple)) or getattr(values, "dtype", None) == object:
        present = [v for v in values if not _is_gap(v)]
        if present and all(isinstance(v, datetime.date) and getattr(v, "tzinfo", None) is None
                           for v in present):
            return np.array([None if _is_gap(v) else v for v in values], dtype="datetime64[s]")
    return values


def column(data, name: str) -> np.ndarray:
    """A column of a table by its name."""
    try:
        values = data[name]
    except Exception:       # each library of tables has an error of its own
        # A year for a name, in a table of a column for each
        same = [key for key in getattr(data, "columns", data if isinstance(data, dict) else ())
                if str(key) == name]
        if name in same:
            raise               # it is there, and something else is wrong
        if len(same) != 1:
            available = [own if own == own.strip() else repr(own) for own in column_names(data)]
            listing = f" (it has {', '.join(available)})" if available else ""
            raise KeyError(f"the data has no column {name!r}{listing}") from None
        values = data[same[0]]
    values = np.asarray(_dates(values))
    if values.ndim != 1:
        raise ValueError(f"{name!r} is one value, not a column" if values.ndim == 0 else
                         f"{name!r} is not a column: the data has {values.shape[-1]} of that "
                         f"name, or it has {values.ndim} dimensions")
    if values.dtype.kind == "m":
        gaps = np.isnat(values)
        values = values.astype("timedelta64[s]").astype(float) / 86400.0
        values[gaps] = np.nan
    return _plain(values)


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


def _is_gap(value) -> bool:
    """None, nan, and pandas's NA and NaT."""
    if value is None or type(value).__name__ in ("NAType", "NaTType"):
        return True
    return isinstance(value, float) and value != value


def missing(values: np.ndarray) -> np.ndarray:
    """Which entries of a column hold no value."""
    if values.dtype.kind == "f":
        return ~np.isfinite(values)
    if values.dtype.kind in "biu":
        return np.zeros(len(values), dtype=bool)
    if values.dtype.kind in "mM":
        return np.isnat(values)
    return np.array([_is_gap(v) for v in values.tolist()], dtype=bool)


def _text(value) -> str:
    """A level's name: a whole number without its decimal point, so 1 and
    1.0 are one level."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def category_labels(values):
    """(labels, gaps) of a column taken as categories."""
    values = np.asarray(values)
    gaps = missing(values)
    if values.dtype.kind == "M":
        whole = (values[~gaps] == values[~gaps].astype("datetime64[D]")).all()
        values = values.astype("datetime64[D]" if whole else "datetime64[s]").astype(str)
    labels = np.empty(len(values), dtype=object)
    labels[:] = [_text(v) for v in values.tolist()]
    return labels, gaps


def _categories(data, name: str):
    """The order a pandas Categorical gives its levels, or None."""
    try:
        categories = getattr(getattr(data[name], "dtype", None), "categories", None)
    except (KeyError, IndexError, ValueError, TypeError):
        return None
    return None if categories is None else [_text(v) for v in list(categories)]


# Words that have an order of their own, which the alphabet gets wrong
SEQUENCES = [text.split() for text in (
    "before during after", "pre post", "low medium high", "low middle high", "low mid high",
    "small medium large", "first second third fourth fifth", "never sometimes often always",
    "january february march april may june july august september october november december",
    "jan feb mar apr may jun jul aug sep oct nov dec",
    "monday tuesday wednesday thursday friday saturday sunday", "mon tue wed thu fri sat sun")]


MONTHS = SEQUENCES[-3]
_QUARTER = re.compile(r"(\d{4})\W?q([1-4])|q([1-4])\W?(\d{4})")
_MONTH = re.compile(rf"({'|'.join(MONTHS)})[a-z]*\W*(\d{{4}}|\d{{2}})")
_LESS, _MORE = r"<|≤|under|below|less than|up to", r">|≥|over|above|more than"
_NUMBERED = re.compile(rf"({_LESS})?({_MORE})?\s*\$?(-?[\d,]*\.?\d+)(?!\d)")
_DATE = re.compile(r"(\d{4})-(\d{2})(-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?)?")


def _place(word: str):
    """Where a level that says a number or a time stands: 2019Q2, Mar
    2020, 25-34, under 18. None where it says neither."""
    match = _QUARTER.fullmatch(word)
    if match:
        year, quarter, other, later = match.groups()
        return (int(year or later), int(quarter or other))
    match = _MONTH.fullmatch(word)
    if match:
        year = int(match.group(2))
        return (year + (0 if year > 99 else 1900 if year > 50 else 2000),
                MONTHS.index(match.group(1)))
    match = _DATE.fullmatch(word)
    if match:
        return (int(match.group(1)), int(match.group(2)), word)
    match = _NUMBERED.match(word)
    if match:
        less, more, number = match.groups()
        return (float(number.replace(",", "")), bool(more) - bool(less), word)
    return None


def spoken_order(levels) -> list[int] | None:
    """The places of text levels in the order they are said in, before
    then after, January then February, 18-24 then 25-34, or None where
    they have none."""
    words = [str(level).strip().lower() for level in levels]
    if len(set(words)) < len(words) or len(words) < 2:
        return None
    for sequence in SEQUENCES:
        if set(words) <= set(sequence):
            return sorted(range(len(words)), key=lambda i: sequence.index(words[i]))
    places = [_place(word) for word in words]
    if None in places or len({len(place) for place in places}) > 1:
        return None
    return sorted(range(len(words)), key=lambda i: places[i])


def _written_dates(levels) -> bool:
    """Whether text levels are dates as a file writes them: 2020-03-01 or
    2020-03, but not the school years 2019-20 and 2020-21."""
    found = [_DATE.fullmatch(str(level).strip()) for level in levels]
    return (all(found) and all(1 <= int(m.group(2)) <= 12 for m in found)
            and not all(m.group(3) is None and int(m.group(2)) == (int(m.group(1)) + 1) % 100
                        for m in found))


def level_order(data, name: str, rows=None) -> list[str]:
    """A column's levels as text, those present in `rows`: a pandas
    Categorical's own order, numbers by size, anything else sorted."""
    values = column(data, name)
    if rows is not None:
        values = values[rows]
    labels, gaps = category_labels(values)
    present = set(labels[~gaps].tolist())
    given = _categories(data, name)
    if given is not None:
        return [level for level in given if level in present]
    if is_numeric(values):
        return [_text(v) for v in np.unique(values[~gaps]).tolist()]
    if values.dtype.kind == "O":
        # Things with an order of their own, intervals and tuples too
        kept = [v for v, gap in zip(values.tolist(), gaps) if not gap]
        if kept and not isinstance(kept[0], str):
            try:
                return list(dict.fromkeys(_text(v) for v in sorted(kept)))
            except TypeError:
                pass
    return sorted(present)


def _break_text(value: float) -> str:
    """A bin's end, rounded by its size as flexplot rounds it: one decimal
    from 1 up, and one more for each power of ten below."""
    magnitude = abs(value)
    if 0 < magnitude < 1e-4:
        return f"({value:.2g})" if value < 0 else f"{value:.2g}"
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

    A numeric variable has `values`; a date is one, counted in days. A
    categorical one has `levels`, the labels in the order they are drawn,
    `codes`, each row's index into them, and `raw`, what the table holds
    for each level, which is what a model is asked about. A binned
    variable is categorical, and keeps what it was cut from: `values`, the
    bin `edges`, and each bin's mean in `centres`, which is the value a
    model is asked to predict at.

    An expression of a column, ``log(gdp)``, has the column's name in
    `source`, which is what a model is asked by, and where it is a plain
    logarithm its `base`, by which an axis can write what was logged.
    """
    name: str
    values: np.ndarray | None = None
    levels: list | None = None
    codes: np.ndarray | None = None
    edges: np.ndarray | None = None
    centres: np.ndarray | None = None
    ordered: bool = False
    raw: list | None = None
    dates: bool = False
    source: str | None = None
    base: float | None = None

    @property
    def column(self) -> str:
        """The table's column a model reads this by."""
        return self.source or self.name

    @property
    def categorical(self) -> bool:
        return self.levels is not None

    @property
    def binned(self) -> bool:
        return self.centres is not None

    @property
    def present(self) -> np.ndarray:
        """Which rows have a value."""
        return self.codes >= 0 if self.categorical else np.isfinite(self.values)

    def take(self, rows: np.ndarray) -> "Variable":
        pick = lambda a: None if a is None else a[rows]
        return replace(self, values=pick(self.values), codes=pick(self.codes))

    def level_values(self) -> list:
        """What each level stands for when a model predicts at it: the
        level as the table holds it, or a bin's mean."""
        if self.binned:
            return [float(c) for c in self.centres]
        return list(self.raw if self.raw is not None else self.levels)


def variable(data, name: str, numeric: bool = False) -> Variable:
    """A column as a plot reads it, before any binning. `numeric` keeps a
    number a number however few values it takes, as an outcome on the
    vertical axis is."""
    values = column(data, name)
    if values.dtype.kind in "OUT":
        # Dates that a file was read without saying were dates
        labels, gaps = category_labels(values)
        distinct = np.unique(labels[~gaps].astype(str))
        if len(distinct) >= FEW_VALUES and _written_dates(distinct):
            values = np.full(len(labels), "NaT", dtype="datetime64[s]")
            values[~gaps] = [np.datetime64(str(v).strip()).astype("datetime64[s]")
                             for v in labels[~gaps]]
    if values.dtype.kind == "M":
        days = values.astype("datetime64[s]").astype(float) / 86400.0
        days[np.isnat(values)] = np.nan
        return Variable(name, values=days, dates=True)
    if is_numeric(values) and values.dtype.kind != "b":
        original = values
        values = values.astype(float)
        finite = values[np.isfinite(values)]
        distinct = np.unique(finite)
        whole = (distinct == np.round(distinct)).all()
        if (numeric or len(distinct) >= FEW_VALUES
                # Two or three measurements are not two or three categories
                or not whole and len(values) < 5 * len(distinct)
                or len(distinct) > 2 and len(finite) == len(distinct)):
            return Variable(name, values=values)
        # A handful of numbers (a 0/1 flag, a count of rooms) is categories
        levels = [v.item() if float(v) != int(v) else int(v) for v in distinct]
        codes = np.full(len(values), -1)
        for index, level in enumerate(distinct):
            codes[values == level] = index
        raw = [original.dtype.type(level) for level in distinct]
        return Variable(name, values=values, levels=levels, codes=codes, ordered=True, raw=raw)
    labels, gaps = category_labels(values)
    levels = level_order(data, name)
    _not_numbers(name, levels)
    lookup = {level: index for index, level in enumerate(levels)}
    codes = np.array([-1 if g else lookup.get(label, -1) for label, g in zip(labels, gaps)],
                     dtype=int)
    first = {}
    for value, label in zip(values.tolist(), labels.tolist()):
        first.setdefault(label, value)
    given = _categories(data, name) is not None or values.dtype.kind == "b"
    var = Variable(name, levels=levels, codes=codes, ordered=given,
                   raw=[first[level] for level in levels])
    return var if given else spoken(var)


def _not_numbers(name: str, levels) -> None:
    """Refuse a column of numbers that arrived as text: as categories it
    would be sorted by the outcome and look like a trend."""
    if len(levels) <= 12:
        return
    strange = []
    for level in levels:
        try:
            float(level.replace(",", "").strip("$% "))
        except ValueError:
            strange.append(level)
    if len(strange) <= 0.2 * len(levels):
        raise ValueError(
            f"{name!r} holds numbers written as text" + (
                f" (and {', '.join(map(repr, strange[:3]))})" if strange else "")
            + f": make them numbers first, as pandas.to_numeric does, or write C({name}) if "
              f"they are only names")


def as_categories(data, name: str, levels=None) -> Variable:
    """A column taken as categories whatever it holds, as ``C(x)`` takes
    it, in the order of `levels` where given."""
    values = column(data, name)
    labels, gaps = category_labels(values)
    order = list(levels) if levels is not None else level_order(data, name)
    lookup = {level: index for index, level in enumerate(order)}
    codes = np.array([-1 if g else lookup.get(label, -1) for label, g in zip(labels, gaps)],
                     dtype=int)
    first = {}
    for value, label in zip(values, labels.tolist()):
        first.setdefault(label, value)
    return Variable(name, levels=order, codes=codes, ordered=True,
                    raw=[first.get(level, level) for level in order])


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
    whole = (values[finite] == np.round(values[finite])).all()
    levels = []
    for i in range(count):
        low, high = edges[i], edges[i + 1]
        if (whole or var.dates) and (codes == i).any():
            # Whole numbers are named by the ones in the bin: 9-12, 13-16
            low, high = values[codes == i].min(), values[codes == i].max()
        if var.dates:
            low, high = (str(np.datetime64(int(v), "D")) for v in (low, high))
            levels.append(low if low == high else f"{low} to {high}")
            continue
        low, high = _break_text(low), _break_text(high)
        levels.append(low if low == high else
                      f"{low} to {high}" if "-" in low + high else f"{low}-{high}")
    centres = np.array([
        values[codes == i].mean() if (codes == i).any() else 0.5 * (edges[i] + edges[i + 1])
        for i in range(count)])
    return replace(var, levels=levels, codes=codes, edges=edges, centres=centres,
                   ordered=True, raw=None)


def at_values(var: Variable, values, labels=None) -> Variable:
    """A numeric variable shown at chosen values in place of bins, each
    row with the value it is nearest to: a model is asked at exactly
    these, and the points are coloured by them."""
    if var.categorical:
        return var
    centres = np.sort(np.asarray(values, dtype=float))
    finite = np.isfinite(var.values)
    codes = np.full(len(var.values), -1)
    codes[finite] = np.abs(var.values[finite][:, None] - centres[None, :]).argmin(axis=1)
    names = list(labels) if labels is not None else [_break_text(c) for c in centres]
    return replace(var, levels=names, codes=codes, centres=centres, ordered=True, raw=None)


def spoken(var: Variable) -> Variable:
    """A categorical variable with its words in the order they are said."""
    order = spoken_order(var.levels) if var.categorical and not var.binned else None
    return var if order is None else replace(reorder(var, order), ordered=True)


def reorder(var: Variable, order) -> Variable:
    """A categorical variable with its levels drawn in another order."""
    order = list(order)
    position = np.empty(len(order), dtype=int)
    position[order] = np.arange(len(order))
    pick = lambda items: None if items is None else [items[i] for i in order]
    return replace(
        var, levels=pick(var.levels), raw=pick(var.raw),
        codes=np.where(var.codes >= 0, position[np.clip(var.codes, 0, None)], -1),
        centres=None if var.centres is None else var.centres[order])
