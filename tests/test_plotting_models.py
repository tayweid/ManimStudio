"""plot() of a fitted model: every kind of picture, and the numbers in it
(manimcanvas/plotting/checks.py and fitted.py, docs/model_plots_plan.md).

The numbers were made by statsmodels 0.14 on the 36 workers below and are
written here, so the checks run where it is not installed; where it is,
TestStatsmodels reads its own results and holds them to `lm`'s:

    uv run --with statsmodels python -m unittest tests.test_plotting_models
"""

import unittest
import warnings

import numpy as np

from manimcanvas.plotting import lm, plot
from manimcanvas.plotting.checks import _own_variance, choose, f_test, nested
from manimcanvas.plotting.fitted import ReadError, read

try:
    import pandas as pd
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
except ImportError:     # neither is a dependency, of the package or of its tests
    smf = None

REGIONS = {"n": "north", "s": "south", "w": "west"}
WORKERS = {
    "wage": [30.3, 26.0, 40.6, 37.3, 23.9, 25.9, 25.5, 28.5, 32.3, 30.2, 32.6, 25.6, 34.8, 25.9,
             34.9, 31.1, 24.4, 34.7, 28.3, 37.9, 35.0, 24.8, 32.8, 27.4, 37.1, 26.4, 28.1, 26.9,
             23.4, 31.2, 32.5, 21.6, 36.4, 28.4, 28.3, 42.2],
    "educ": [14, 10, 18, 18, 8, 10, 10, 9, 14, 11, 13, 10, 18, 15, 15, 9, 9, 17, 11, 17, 16, 8,
             13, 13, 13, 9, 15, 10, 11, 12, 11, 12, 17, 13, 16, 18],
    "sex": [0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1,
            0, 1, 1, 0, 1, 0, 0, 1],
    "age": [63, 62, 55, 41, 25, 56, 57, 53, 45, 62, 35, 23, 63, 60, 50, 42, 63, 40, 62, 50, 63,
            47, 34, 39, 47, 33, 25, 61, 55, 56, 41, 24, 61, 38, 25, 54],
}
WORKERS = {name: np.array(values) for name, values in WORKERS.items()}
WORKERS["region"] = np.array([REGIONS[c] for c in "wnnwsnssnsnnsnwwswnwwsswwssswwwnwnsw"])
WORKERS["high"] = (WORKERS["wage"] > np.median(WORKERS["wage"])).astype(int)

FULL = "wage ~ educ * sex + C(region) + age + I(age ** 2)"
SMALL = "wage ~ educ * sex"

# statsmodels' for FULL, by coefficient, the errors in the same order
ESTIMATES = {
    "(Intercept)": -6.8206905158, "region[south]": -0.0388575126,
    "region[west]": 0.4841671164, "educ": 1.1414381716, "sex": 3.3945593941,
    "educ:sex": 0.0200147968, "age": 0.9087633672, "I(age ** 2)": -0.0095081059}
ERRORS = {
    "nonrobust": [6.410395295, 1.053741215, 1.087690523, 0.213367056, 3.622216334, 0.270675411,
                  0.265345560, 0.002944159630],
    "HC1": [5.585915988, 1.060975051, 1.218460594, 0.208277855, 3.581789296, 0.269366857,
            0.193952767, 0.002074286757],
    "HC3": [6.861150008, 1.252378221, 1.383669201, 0.259426356, 4.273137913, 0.325019533,
            0.238089230, 0.002532748581]}
R2, R2_SMALL = 0.8378661568802104, 0.7282309713705156
# The fitted mean and its 95% interval at (educ, sex), the rest averaged
AVERAGED = {(8, 0): (22.587329317, 19.999415634, 25.175242999),
            (18, 1): (37.756536769, 35.642305485, 39.870768053)}


def at(panel, mob):
    """Where a mark's centre is, in the axes' own numbers."""
    return panel.axes.p2c(mob.get_center())


def ends(panel, line):
    return [np.array(panel.axes.p2c(p)) for p in (line.get_points()[0], line.get_points()[-1])]


def words(label):
    """What a label says."""
    return " ".join(word.string for word in label.get_family()
                    if isinstance(getattr(word, "string", None), str))


def slope(panel, line):
    (x0, y0), (x1, y1) = ends(panel, line)
    return (y1 - y0) / (x1 - x0)


def by_key(group):
    return {mob.key: mob for mob in group}


def by_row(points):
    return {point.key[1]: point for point in points}


class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full, cls.small = lm(FULL, WORKERS), lm(SMALL, WORKERS)
        cls.read = read(cls.full)


class TestNumbers(Models):
    def test_least_squares_is_statsmodels(self):
        for name, value in ESTIMATES.items():
            self.assertAlmostEqual(self.full.coefficients[name], value, places=7, msg=name)
        self.assertAlmostEqual(self.read.rsquared, R2, places=10)
        for kind, errors in ERRORS.items():
            fitted = read(lm(FULL, WORKERS, cov_type=kind))
            found = dict(zip(fitted.names, np.sqrt(np.diag(fitted.covariance))))
            for name, error in zip(ESTIMATES, errors, strict=True):
                self.assertAlmostEqual(found[name] / error, 1, places=7, msg=(kind, name))

    def test_a_line_is_averaged_over_the_sample(self):
        for (educ, sex), expected in AVERAGED.items():
            line = self.read.line({"educ": np.array([educ]), "sex": np.array([sex])}, 0.95)
            np.testing.assert_allclose([v[0] for v in line], expected, rtol=1e-8)
        # The points it is drawn with keep the outcome's own mean
        ages = self.read.line({"age": WORKERS["age"]}, None)[0]
        self.assertAlmostEqual((ages + self.read.residuals).mean(), WORKERS["wage"].mean(),
                               places=8)

    def test_an_interval_for_one_more_person_is_wider(self):
        shown = {"educ": np.array([8]), "sex": np.array([0])}
        centre, low, high = self.read.line(shown, 0.95, new=True)
        self.assertAlmostEqual(high[0] - centre[0], 5.410036345, places=6)

    def test_the_f_test_of_what_a_model_adds(self):
        f, q, df, p = f_test(read(self.small), self.read)
        self.assertEqual((q, df), (4, 28))
        self.assertAlmostEqual(f, 4.733412122975763, places=8)
        self.assertAlmostEqual(p, 0.004809598987641972, places=10)
        robust = read(lm(FULL, WORKERS, cov_type="HC1"))
        f, _, _, p = f_test(read(self.small), robust)
        self.assertAlmostEqual(f, 6.0401838490149, places=7)
        self.assertAlmostEqual(p, 0.001234749709923079, places=9)

    def test_models_are_compared_on_the_rows_they_share(self):
        """Age missing for some: the smaller model is fitted again without
        them, or the F compares sums of squares of different people."""
        holes = {name: values.astype(float) if values.dtype.kind in "if" else values
                 for name, values in WORKERS.items()}
        holes["age"] = holes["age"].copy()
        holes["age"][:6] = np.nan
        small, full = (read(lm(f, holes)) for f in (SMALL, FULL))
        self.assertEqual((len(small.rows), len(full.rows)), (36, 30))
        (_, one), (_, two) = nested([("small", small), ("full", full)])
        self.assertEqual((len(one.rows), len(two.rows)), (30, 30))
        rest = {name: values[6:] for name, values in WORKERS.items()}
        alone = f_test(read(lm(SMALL, rest)), read(lm(FULL, rest)))
        np.testing.assert_allclose(f_test(one, two), alone, rtol=1e-7)
        with self.assertRaisesRegex(ValueError, "not inside"):
            nested([("a", read(lm("wage ~ age", WORKERS))), ("b", read(self.small))])


class TestChoosing(Models):
    def chosen(self, formula):
        return choose(read(lm(formula, WORKERS)))

    def test_the_picture_follows_the_variables(self):
        self.assertEqual(self.chosen("wage ~ 1"), ((), ()))
        self.assertEqual(self.chosen("wage ~ educ"), (("educ",), ()))
        self.assertEqual(self.chosen("wage ~ sex"), (("sex",), ()))
        # The number is on the axis whichever comes first
        self.assertEqual(self.chosen("wage ~ sex + educ"), (("educ", "sex"), ()))
        self.assertEqual(self.chosen("wage ~ region * sex"), (("region", "sex"), ()))
        # Only an interaction earns a panel
        self.assertEqual(self.chosen("wage ~ educ + sex + region"), (("educ", "sex"), ()))
        self.assertEqual(self.chosen("wage ~ educ * region + sex"), (("educ", "region"), ()))
        self.assertEqual(self.chosen("wage ~ educ * region * sex"),
                         (("educ", "region"), ("sex",)))

    def test_the_parts_no_term_joins(self):
        self.assertEqual(self.read.parts(), [["educ", "sex"], ["region"], ["age"]])

    def test_a_log_in_the_model_is_a_log_axis(self):
        p = plot(lm("wage ~ log(age)", WORKERS))
        self.assertEqual(p.formula.predictors, ("log(age)",))
        x = p.line.get_points()[:, 0]
        y = p.line.get_points()[:, 1]
        bend = y - np.interp(x, [x[0], x[-1]], [y[0], y[-1]])
        self.assertLess(np.abs(bend).max(), 1e-4)    # straight on that axis


class TestTheModelOverItsData(Models):
    def test_points_are_adjusted_for_what_is_not_shown(self):
        """A point stands at the line plus its own residual."""
        p = plot(self.full)
        self.assertEqual(p.formula.predictors, ("educ", "sex"))
        points = by_row(p.points)
        self.assertEqual(len(points), 36)
        for row in (0, 7, 35):
            line = self.read.line({"educ": WORKERS["educ"][[row]],
                                   "sex": WORKERS["sex"][[row]]}, None)[0][0]
            self.assertAlmostEqual(at(p, points[row])[1], line + self.read.residuals[row],
                                   places=3)
        # Nothing hidden: the points are the data
        raw = by_row(plot(self.small).points)
        self.assertAlmostEqual(at(plot(self.small), raw[0])[1], WORKERS["wage"][0], places=3)

    def test_two_groups_and_the_gap_between_them(self):
        m = lm("wage ~ sex", WORKERS)
        p = plot(m, levels={"sex": {0: "women", 1: "men"}})
        self.assertEqual([c.key[1] for c in p.centres], [0, 1])
        heights = [at(p, c)[1] for c in p.centres]
        self.assertAlmostEqual(heights[1] - heights[0], m.coefficients["sex"], places=3)
        self.assertEqual(len(p.gaps), 1)

    def test_difference_in_differences(self):
        late = {**WORKERS, "after": (WORKERS["age"] > 50).astype(int)}
        m = lm("wage ~ sex * after", late)
        p = plot(m)
        self.assertEqual(p.formula.predictors, ("after", "sex"))
        gap = p.gaps[0]
        top, bottom = (p.axes.p2c(v)[1] for v in (gap.get_top(), gap.get_bottom()))
        self.assertAlmostEqual(top - bottom, abs(m.coefficients["sex:after"]), delta=0.02)

    def test_a_gap_is_read_where_it_is_asked_for(self):
        p = plot(self.full, gap=12)
        gap = p.gaps[0]
        top, bottom = (p.axes.p2c(v)[1] for v in (gap.get_top(), gap.get_bottom()))
        self.assertAlmostEqual(top - bottom, 3.3945593941 + 12 * 0.0200147968, delta=0.02)

    def test_at_holds_a_variable_at_a_value(self):
        p = plot(self.full, "educ", at={"sex": 1})
        first = ends(p, p.line)[0]
        expected = self.read.line({"educ": np.array([8]), "sex": np.array([1])}, None)[0][0]
        self.assertAlmostEqual(first[1], expected, places=3)

    def test_the_mean_alone(self):
        p = plot(lm("wage ~ 1", WORKERS), zero=True)
        self.assertAlmostEqual(ends(p, p.line)[0][1], WORKERS["wage"].mean(), places=3)

    def test_several_models_on_one_scatter(self):
        p = plot({"line": lm("wage ~ age", WORKERS),
                  "curve": lm("wage ~ age + I(age ** 2)", WORKERS)})
        self.assertEqual(len(p.lines), 2)
        self.assertEqual({entry.key[1] for entry in p.legend} & {"line", "curve"},
                         {"line", "curve"})
        with self.assertRaisesRegex(ValueError, "different outcomes"):
            plot([lm("wage ~ age", WORKERS), lm("educ ~ age", WORKERS)])

    def test_what_a_model_does_not_use_is_said(self):
        with self.assertRaisesRegex(ValueError, "does not use age.*kind='residuals'"):
            plot(self.small, "age")

    def test_the_equation(self):
        m = lm("wage ~ educ", WORKERS)
        written, plain = plot(m, equation=True), plot(m)
        self.assertGreater(written.labels.get_height(), plain.labels.get_height())


class TestAfterTheControls(Models):
    def test_partial_draws_each_piece(self):
        p = plot(self.full, kind="partial")
        self.assertEqual(len(p.panels), 3)
        age = p.panels[2]
        self.assertEqual(len(age.lines), 2)     # the model and a loess of the points

    def test_an_added_variables_slope_is_its_coefficient(self):
        p = plot(self.full, "region[west]", kind="added")
        self.assertAlmostEqual(slope(p, p.line), ESTIMATES["region[west]"], places=3)
        # and its distances are the full model's residuals
        points = by_row(p.points)
        (x0, y0), _ = ends(p, p.line)
        for row in (3, 20):
            x, y = at(p, points[row])[:2]
            self.assertAlmostEqual(y - y0 - ESTIMATES["region[west]"] * (x - x0),
                                   self.read.residuals[row], places=2)

    def test_added_terms_together(self):
        p = plot([self.small, self.full], kind="added")
        self.assertAlmostEqual(slope(p, p.line), 1.0, places=4)

    def test_before_and_after_the_controls(self):
        m = lm("wage ~ sex + educ", WORKERS)
        p = plot(m, "sex", kind="controls")
        gaps = [at(panel, panel.centres[1])[1] - at(panel, panel.centres[0])[1]
                for panel in p.panels]
        self.assertAlmostEqual(gaps[0], lm("wage ~ sex", WORKERS).coefficients["sex"], places=3)
        self.assertAlmostEqual(gaps[1], m.coefficients["sex"], places=3)
        # One scale, so what moved is what the controls did
        self.assertEqual(*[tuple(panel.axes.y_range[:2]) for panel in p.panels])

    def test_an_effect_along_another_variable(self):
        p = plot(self.full, "sex | educ", kind="effect")
        self.assertAlmostEqual(slope(p, p.line), ESTIMATES["educ:sex"], places=3)
        self.assertAlmostEqual(ends(p, p.line)[0][1],
                               ESTIMATES["sex"] + 8 * ESTIMATES["educ:sex"], places=3)


class TestJudging(Models):
    def test_residuals_against_what_the_model_left_out(self):
        p = plot(self.small, "age", kind="residuals")
        points = by_row(p.points)
        self.assertAlmostEqual(at(p, points[5])[1], read(self.small).residuals[5], places=3)

    def test_quantiles_of_the_standardized_residuals(self):
        p = plot(self.full, kind="qq")
        points = by_row(p.points)
        for row, value in enumerate([0.5673976332, 0.7874683534, 0.9994255572, 0.9705317668]):
            self.assertAlmostEqual(at(p, points[row])[1], value, places=3)

    def test_the_four_checks(self):
        self.assertEqual(len(plot(self.full, kind="diagnostics").panels), 4)
        self.assertEqual(len(plot(lm("wage ~ 1", WORKERS), kind="diagnostics").panels), 2)

    def test_a_lag_never_crosses_a_gap_or_a_unit(self):
        rng = np.random.default_rng(0)
        table = {"unit": np.repeat(["a", "b", "c"], 6), "x": rng.normal(size=18),
                 "year": np.tile([2001, 2002, 2003, 2005, 2006, 2007], 3),
                 "y": rng.normal(size=18)}
        p = plot(lm("y ~ x", table), kind="lag", unit="unit", time="year")
        # Five steps a unit but the one from 2003 to 2005
        self.assertEqual(sorted(by_row(p.points)),
                         [row for row in range(18) if row % 6 not in (0, 3)])
        with self.assertRaisesRegex(ValueError, "needs time="):
            plot(lm("y ~ x", table), kind="lag", unit="unit")

    def test_coefficients_and_their_intervals(self):
        p = plot(self.full, "educ", kind="coefficients")
        centres = {c.key[1]: at(p, c)[0] for c in p.centres}
        self.assertAlmostEqual(centres["educ"], ESTIMATES["educ"], places=3)
        several = plot({"one": self.small, "two": self.full}, kind="coefficients")
        self.assertGreater(len(several.centres), 6)

    def test_a_test_on_its_null_distribution(self):
        m = lm("wage ~ sex", WORKERS)
        p = plot(m, kind="test")
        observed = by_key(p.rules)["rule", "observed"]
        fitted = read(m)
        t = m.coefficients["sex"] / np.sqrt(fitted.covariance[1, 1])
        self.assertAlmostEqual(at(p, observed)[0], t, places=3)
        self.assertIn("4.73", plot([self.small, self.full], kind="test").description)

    def test_what_each_model_explains(self):
        p = plot({"a": self.small, "b": self.full}, kind="variation")
        self.assertIn(f"{R2_SMALL:.4f}", p.description)
        self.assertIn(f"{R2:.4f}", p.description)

    def test_the_mean_is_where_the_squares_are_least(self):
        p = plot(lm("wage ~ 1", WORKERS), kind="mse")
        lowest = min(p.line.get_points(), key=lambda point: point[1])
        self.assertAlmostEqual(p.axes.p2c(lowest)[0], WORKERS["wage"].mean(), delta=0.3)


class TestWhatCouldMislead(Models):
    """Pictures that once said something the model did not."""

    def test_a_hidden_variable_that_interacts_is_averaged_row_by_row(self):
        """The slope drawn is the slope at the mean of what it changes
        with, however lopsided that is."""
        rng = np.random.default_rng(0)
        x = rng.uniform(8, 20, 400)
        z = np.where(rng.uniform(size=400) < 0.8, 0, rng.lognormal(1, 0.5, 400))
        m = lm("y ~ x * z", {"x": x, "z": z, "y": 1 + x / 10 + z * x / 20 + rng.normal(size=400)})
        p = plot(m, "x")
        b = m.coefficients
        self.assertAlmostEqual(slope(p.panels[0], p.line), b["x"] + b["x:z"] * z.mean(), places=5)
        self.assertIn("its slope differs", words(p.labels.title))

    def test_a_table_changed_since_the_fit_is_noticed(self):
        data = {name: values.copy() for name, values in WORKERS.items()}
        m = lm("wage ~ educ", data)
        plot(m)
        data["educ"][:] = data["educ"][::-1].copy()
        with self.assertRaisesRegex(ReadError, "changed"):
            plot(m)

    def test_a_model_of_another_outcome_is_not_drawn_over_this_one(self):
        with self.assertRaisesRegex(ValueError, r"predicts log\(wage\).*shows wage"):
            plot("wage ~ educ", WORKERS, model=lm("log(wage) ~ educ", WORKERS))

    def test_one_row_says_nothing_of_its_groups_spread(self):
        data = dict(WORKERS, region=WORKERS["region"].copy())
        data["region"][0] = "alone"
        p = plot(lm("wage ~ region", data, cov_type="HC3"))
        levels = {w.key[1] for w in p.whiskers}
        self.assertEqual(levels, {"north", "south", "west"})
        self.assertEqual(len(p.centres), 4)

    def test_a_slope_within_many_groups_is_drawn_within_them(self):
        firm = np.arange(36) % 12
        data = dict(WORKERS, firm=np.array([f"f{i}" for i in firm]))
        m = lm("wage ~ educ + firm", data)
        p = plot(m)
        self.assertAlmostEqual(slope(p.panels[0], p.line), m.coefficients["educ"], places=5)
        own = lambda v: v - np.array([v[firm == i].mean() for i in firm]) + v.mean()
        first = next(dot for dot in p.points if dot.key == ("point", 0))
        np.testing.assert_allclose(at(p, first)[:2],
                                   [own(data["educ"].astype(float))[0], own(data["wage"])[0]],
                                   atol=1e-4)
        self.assertIn("within firm", words(p.labels.x_title))
        # Named, it is the ordinary picture
        self.assertNotIn("within", words(plot(m, "educ").labels.x_title))

    def test_each_period_against_the_one_before(self):
        rng = np.random.default_rng(0)
        time = np.tile(np.arange(-3, 4), 30)
        y = np.where(time >= 0, time + 1.0, 0) + rng.normal(size=210)
        m = lm("y ~ C(time)", {"time": time, "y": y})
        p = plot(m, kind="effect")
        heights = [at(p, dot)[1] for dot in p.centres]
        means = np.array([y[time == t].mean() for t in range(-3, 4)])
        np.testing.assert_allclose(heights, means - means[0], atol=1e-4)
        self.assertEqual(len(p.whiskers), 6)       # and none at the baseline

    def test_every_variable_at_once(self):
        p = plot(lm("wage ~ educ + sex + age", WORKERS), kind="effect")
        self.assertEqual(len(p.centres), 3)

    def test_an_f_test_of_the_whole_model(self):
        m = lm("wage ~ educ + age", WORKERS)
        r = read(m).rsquared
        f = (r / 2) / ((1 - r) / 33)
        self.assertIn(f"F = {f:.1f}", plot(m, kind="test").description.replace("F = 0", "F ="))

    def test_a_missing_row_is_a_gap_in_time(self):
        data = {"y": np.arange(12.0) % 5, "x": np.arange(12.0)}
        data["y"][6] = np.nan
        p = plot(lm("y ~ x", data), kind="lag")
        self.assertEqual({dot.key[1] for dot in p.points}, set(range(1, 12)) - {6, 7})

    def test_times_that_are_words_need_an_order(self):
        data = dict(WORKERS, when=WORKERS["region"])
        with self.assertRaisesRegex(ValueError, "text with no order"):
            plot(lm("wage ~ educ", data), kind="lag", time="when")

    def test_what_a_variable_is_held_at(self):
        m = lm(FULL, WORKERS)
        with self.assertRaisesRegex(ValueError, "is on the axis"):
            plot(m, "educ", at={"educ": 12})
        with self.assertRaisesRegex(ValueError, "the model has no 'tenure'"):
            plot(m, "educ", at={"tenure": 1})
        p = plot(lm("wage ~ educ * age", WORKERS), "educ + age", at={"age": [30, 60]})
        self.assertEqual(len(p.lines), 2)

    def test_nothing_to_judge(self):
        flat = dict(WORKERS, wage=np.full(36, 5.0))
        for kind in ("test", "variation"):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                plot(lm("wage ~ educ", flat), kind=kind)
        with self.assertRaisesRegex(ValueError, "nothing is controlled for"):
            plot(lm("wage ~ 1", WORKERS), kind="controls")


def _stores(firms=40, seed=0):
    """Two waves of stores in two states, the treated ones up by three."""
    rng = np.random.default_rng(seed)
    firm = np.repeat(np.arange(firms), 2)
    after = np.tile([0, 1], firms)
    nj = (firm % 2 == 0).astype(int)
    fte = 20 + rng.normal(0, 4, firms)[firm] - 2 * nj + 3 * nj * after + rng.normal(size=2 * firms)
    return {"firm": np.array([f"f{i:02d}" for i in firm]), "after": after, "nj": nj, "fte": fte,
            "x": rng.normal(size=2 * firms)}


class TestWhatTheRowsDecide(Models):
    """What a model's rows leave open is not drawn as if they said it."""

    def test_points_far_off_do_not_flatten_what_is_compared(self):
        data = _stores()
        data["fte"][3] = 400.0
        p = plot(lm("fte ~ nj * after", data))
        self.assertEqual(len(p.points), 79)
        self.assertIn("1 far point not drawn", words(p.labels.title))

    def test_a_row_alone_costs_the_others_no_interval(self):
        rng = np.random.default_rng(0)
        data = {"x": rng.normal(size=200), "one": np.zeros(200, int)}
        data["one"][3] = 1
        data["y"] = data["x"] + rng.normal(size=200)
        for kind in ("HC1", "HC3"):
            m = lm("y ~ x + one", data, cov_type=kind)
            self.assertIsNotNone(plot(m, "x").band)
            p = plot(m, "one")
            self.assertEqual(len(p.whiskers), 1)
            self.assertIn("rests on one row", words(p.labels.title))

    def test_an_effect_that_bends_is_the_mean_of_the_rows_slopes(self):
        x, fitted = WORKERS["age"], read(lm("wage ~ age + I(age ** 2)", WORKERS))
        b = dict(zip(fitted.names, fitted.estimates))
        found = fitted.change("age", None, {})[0][0]
        self.assertAlmostEqual(found, (b["age"] + 2 * b["I(age ** 2)"] * x).mean(), delta=1e-4)
        # A step has no slope: the change over one more, half on each side
        step = read(lm("wage ~ I(age > 45)", WORKERS))
        here = ((x + 0.5 > 45) * 1.0 - (x - 0.5 > 45)).mean()
        self.assertAlmostEqual(step.change("age", None, {})[0][0], here * step.estimates[1],
                               places=8)

    def test_errors_of_few_clusters_test_no_more_terms_than_that(self):
        data = _stores(8)
        m = lm("fte ~ x + after", data)
        fitted = read(m)
        fitted.covariance = np.outer(fitted.estimates, fitted.estimates)     # of rank one
        from manimcanvas.plotting.checks import _block_test, Untestable
        with self.assertRaisesRegex(Untestable, "cannot test 2 terms"):
            _block_test(fitted, [1, 2])

    def test_a_mean_for_each_category_is_tested_as_one_mean(self):
        """Without a constant the claim is still that they are the same,
        and not that each is nothing."""
        with_one, without = (plot(lm(f, WORKERS), kind="test").description
                             for f in ("wage ~ region", "wage ~ 0 + region"))
        self.assertEqual(with_one, without)

    def test_one_level_is_nothing_to_show(self):
        data = dict(WORKERS, region=np.full(36, "north"))
        with self.assertRaisesRegex(ValueError, "one level|takes one value|has 1 level"):
            plot(lm("wage ~ educ + region", data), "region", kind="effect")
        with self.assertRaisesRegex(ValueError, "has no variable"):
            plot(lm("wage ~ 1", data), kind="effect")


class TestWhereASlopeIsNotOne(Models):
    """A number's effect where its term jumps, and the rest a second
    reading of these pictures turned up."""

    def setUp(self):
        rng = np.random.default_rng(1)
        n = 600
        self.rng, self.n = rng, n
        self.d = {"educ": rng.integers(8, 19, n), "kids": rng.poisson(1.2, n),
                  "x": rng.normal(size=n), "h": rng.integers(0, 2, n),
                  "g": rng.choice(["u", "v", "w"], n), "rate": rng.beta(2, 8, n) + 0.005}

    def effect(self, formula, name, **columns):
        table = {**self.d, **columns}
        return float(read(lm(formula, table)).change(name, None, {})[0][0])

    def test_a_threshold_is_crossed_by_who_one_more_takes_over_it(self):
        d = self.d
        wage = 5 + 0.8 * d["educ"] + 3.0 * (d["educ"] >= 16)
        # Half of one more either way ends on it from 16 and from nowhere
        # else, but where the highest looks only down
        found = self.effect("y ~ educ + I(educ >= 16)", "educ", y=wage)
        self.assertAlmostEqual(found, 0.8 + 3.0 * (d["educ"] == 16).mean(), places=6)
        only = -1.0 * (d["kids"] > 0)
        self.assertAlmostEqual(self.effect("y ~ I(kids > 0)", "kids", y=only),
                               -(d["kids"] == 0).mean(), places=9)
        # A root starts straight up at none: no slope there, but one more is
        self.assertLess(abs(self.effect("y ~ sqrt(kids)", "kids", y=np.sqrt(d["kids"]))), 1.0)

    def test_a_smooth_term_keeps_its_slope(self):
        d = self.d
        for formula, y, slope_ in (
                ("y ~ educ + I(educ ** 2)", d["educ"] ** 2.0, 2 * d["educ"].mean()),
                ("y ~ log(rate)", np.log(d["rate"]), (1 / d["rate"]).mean())):
            with self.subTest(formula=formula):
                self.assertAlmostEqual(self.effect(
                    formula, "educ" if "educ" in formula else "rate", y=y) / slope_, 1, places=3)

    def test_a_curve_steep_at_none_is_read_closely(self):
        rng = np.random.default_rng(3)
        sold = np.where(rng.uniform(size=1000) < 0.4, 0, np.round(rng.lognormal(12, 1.5, 1000)))
        more = (np.log1p(sold + 1) - np.log1p(sold)).mean()
        table = {"sold": sold, "y": np.log(sold + 1)}
        got = read(lm("y ~ log(sold + 1)", table)).change("sold", None, {})[0][0]
        self.assertTrue(more < got < 1.5 * more)
        # A straight line in billions is straight, zeros and all
        sold = sold * 1e8
        m = lm("y ~ sold", {"sold": sold, "y": 70 + sold / 1e13 + rng.normal(size=1000)})
        self.assertAlmostEqual(read(m).change("sold", None, {})[0][0] / m.coefficients["sold"], 1)
        self.assertEqual(len(plot(m, kind="effect").centres), 1)
        # and one so large that half of one more is lost in the arithmetic
        large = rng.lognormal(33, 1, 1000)
        got = read(lm("y ~ log(v)", {"v": large, "y": np.log(large)})).change("v", None, {})[0][0]
        self.assertAlmostEqual(got / (1 / large).mean(), 1, places=5)

    def test_a_comparison_of_two_columns(self):
        rng = np.random.default_rng(3)
        d = {"educ": rng.integers(8, 19, 800), "mother": rng.integers(4, 19, 800)}
        d["y"] = 0.8 * d["educ"] + 2.0 * (d["educ"] > d["mother"])
        for first in (4, 12):
            order = np.argsort(~((d["mother"] == first) & (d["educ"] > first)), kind="stable")
            m = read(lm("y ~ educ + I(educ > mother)", {n: v[order] for n, v in d.items()}))
            self.assertAlmostEqual(m.change("educ", None, {})[0][0], 0.9, delta=0.05)

    def test_the_first_row_does_not_decide_an_effect(self):
        d = dict(self.d, y=2 - 1.5 * self.d["h"] * np.log(self.d["rate"]) + self.d["x"])
        found = []
        for first in (0, 1):
            order = np.argsort(d["h"] != first, kind="stable")
            table = {name: v[order] for name, v in d.items()}
            found.append(read(lm("y ~ h + h:log(rate)", table)).change("rate", None, {})[0][0])
        self.assertAlmostEqual(found[0], found[1], places=8)

    def test_lm_codes_as_patsy_does(self):
        d = dict(self.d, y=self.d["x"] + 3 * (self.d["educ"] > 12))
        self.assertEqual(lm("y ~ I(educ > 12) + x - 1", d).names,
                         ["I(educ > 12)[False]", "I(educ > 12)[True]", "x"])
        self.assertEqual(lm("y ~ I(educ > 12) + x", d).names,
                         ["(Intercept)", "I(educ > 12)", "x"])
        self.assertEqual(lm("y ~ h:g + h", d).names, ["(Intercept)", "h", "h:g[v]", "h:g[w]"])

    def test_one_row_has_no_robust_error_and_no_test(self):
        d = dict(self.d, y=self.d["x"] + self.rng.normal(size=self.n))
        d["g"] = d["g"].copy()
        d["g"][0] = "a"             # the first level, so each is against it
        m = lm("y ~ g + x", d, cov_type="HC1")
        found = {c.name: c for c in read(m).coefficients()}
        self.assertTrue(np.isnan(found["g[v]"].low))
        self.assertTrue(np.isfinite(found["x"].low))
        self.assertIn("rests on one row", words(plot(m, kind="coefficients").labels.title))
        with self.assertRaisesRegex(ValueError, "one row"):
            plot(m, "g[v]", kind="test")
        plot(lm("y ~ g + x", d), "g[v]", kind="test")

    def test_shares_of_two_totals_do_not_stack(self):
        d = dict(self.d, y=self.d["x"] + 4.0)
        with self.assertRaisesRegex(ValueError, "do not stack"):
            plot([lm("y ~ x - 1", d), lm("y ~ x", d)], kind="variation")

    def test_where_the_treated_would_have_been_is_on_the_axis(self):
        cell = 2 * self.d["h"] + (self.rng.integers(0, 2, self.n))
        d = {"g": self.d["h"], "post": cell % 2,
             "y": np.array([10.0, 20.0, 20.0, 20.0])[cell] + 0.1 * self.d["x"]}
        for sample in (None, 0):
            p = plot(lm("y ~ g * post", d), sample=sample)
            self.assertGreaterEqual(p.axes.y_range[1], 30 - 0.5)

    def test_points_inside_the_axis_are_drawn(self):
        cell = self.rng.integers(0, 4, self.n)
        d = {"g": cell // 2, "post": cell % 2, "y": self.rng.normal(size=self.n) + (cell == 3)}
        p = plot(lm("y ~ g * post", d))
        low, high = p.axes.y_range[:2]
        inside = ((d["y"] >= low) & (d["y"] <= high)).sum()
        self.assertEqual(len(p.points), inside)

    def test_a_line_follows_the_model_among_the_rows(self):
        gdp = self.rng.lognormal(9, 1.3, self.n)
        m = lm("y ~ log(gdp)", {"gdp": gdp, "y": 4 * np.log(gdp) + self.d["x"]})
        p = plot(m, "gdp")
        line = np.array([p.axes.p2c(q) for q in p.line.get_points()[::2]])
        for at_ in np.quantile(gdp, [0.05, 0.2, 0.5]):
            drawn = np.interp(at_, line[:, 0], line[:, 1])
            self.assertAlmostEqual(drawn, float(read(m).line({"gdp": np.array([at_])})[0][0]),
                                   delta=0.15)

    def test_years_apart_are_not_joined_as_if_side_by_side(self):
        year = self.rng.choice([2000, 2001, 2002, 2010], self.n)
        even = self.rng.choice([2000, 2001, 2002, 2003], self.n)
        for values, joined in ((year, 0), (even, 1)):
            p = plot(lm("y ~ C(year)", {"year": values, "y": 0.5 * values + self.d["x"]}))
            self.assertEqual(len(p.lines or ()), joined)

    def test_an_axis_of_means_is_numbered_between_whole_numbers(self):
        d = dict(self.d, hours=np.round(38 + self.d["h"] + self.d["x"]))
        self.assertGreater(len(plot(lm("hours ~ h", d), sample=0).labels.y_numbers), 2)

    def test_what_the_marks_say_they_are(self):
        d = dict(self.d, y=self.d["x"] + self.d["educ"])
        m = lm("y ~ g + educ", d)
        self.assertIn("new observations", words(plot(m, "g", prediction=True).labels.title))
        self.assertIn("new observations", words(plot(m, "educ", prediction=True).labels.title))
        self.assertNotIn("new observations", words(plot(m, "g").labels.title))
        both = [lm("y ~ educ + h", d), lm("y ~ educ + h + x", d)]
        self.assertIn("h = 1", words(plot(both, "educ", at={"h": 1}).labels.title))
        logs = lm("y ~ log(rate) + x", d)
        self.assertIn("on log(rate)", " ".join(
            words(part) for part in plot(logs, "rate", kind="controls").labels))

    def test_nine_of_many_parts_says_so(self):
        names = [f"x{i}" for i in range(1, 12)]
        d = {name: self.rng.normal(size=80) for name in names + ["y"]}
        m = lm("y ~ " + " + ".join(names), d)
        for kind in ("partial", "added"):
            p = plot(m, kind=kind)
            self.assertIn("first 9 of 11", words(p.labels.title))
            self.assertEqual(len(p.panels), 9)

    def test_an_expression_in_a_colour_is_its_column(self):
        d = dict(self.d, age=self.rng.integers(20, 64, self.n))
        d["y"] = d["educ"] + 10 * np.log(d["age"]) + self.d["x"]
        m = lm("y ~ educ + log(age)", d)
        named, plain = (plot(m, f"educ + {age}") for age in ("log(age)", "age"))
        self.assertEqual(named.to_svg(), plain.to_svg())
        over = plot("y ~ educ + log(age)", d, model=m, at={"age": [25, 60]})
        told = sorted(float(m.predict({"educ": [8], "age": [a]})[0]) for a in (25, 60))
        for line, height in zip(over.lines, told):
            self.assertAlmostEqual(ends(over.panels[0], line)[0][1], height, places=1)

    def test_a_colour_stays_where_the_data_are(self):
        gdp = np.exp(self.rng.normal(9, 1, self.n))
        d = dict(self.d, gdp=gdp, y=self.d["educ"] + np.log(gdp) + self.d["x"])
        m = lm("y ~ educ * log(gdp)", d)
        for p in (plot(m), plot(m, "educ + log(gdp)")):
            self.assertEqual((len(p.lines), len(p.points)), (3, self.n))
            self.assertIn("lowest", words(p.legend))

    def test_names_for_a_few_rows(self):
        who = np.full(self.n, None, dtype=object)
        who[[3, 50, 120, 200]] = ["Ann", "Bob", "Cy", "Di"]
        d = dict(self.d, who=who, y=self.d["educ"] + self.d["x"])
        self.assertEqual(len(plot("y ~ educ", d, point_names="who").notes), 4)

    def test_partial_says_where_it_holds_a_variable(self):
        d = dict(self.d, y=self.d["educ"] * self.d["h"] + self.d["x"])
        p = plot(lm("y ~ educ * h + x", d), kind="partial", at={"educ": 18})
        self.assertIn("at educ = 18", words(p.labels.y_title))

    def test_a_function_has_no_interval_to_name(self):
        d = dict(self.d, y=self.d["h"] + self.d["x"])
        p = plot("y ~ h", d, model=lambda t: np.asarray(t["h"], float))
        self.assertNotIn("interval", words(p.labels.title))

    def test_an_effect_at_a_value_of_its_own_variable(self):
        d = dict(self.d, y=self.d["educ"] ** 2.0)
        p = plot(lm("y ~ educ + I(educ ** 2)", d), kind="effect", at={"educ": 10})
        self.assertAlmostEqual(p.panels[0].axes.p2c(p.centres[0].get_center())[0], 20, places=3)
        with self.assertRaisesRegex(ValueError, "held still"):
            plot(lm("y ~ g", d), kind="effect", at={"g": "u"})
        p = plot(lm("y ~ educ + I(educ ** 2)", d), "educ", kind="effect", at={"educ": 10})
        self.assertAlmostEqual(p.panels[0].axes.p2c(p.centres[0].get_center())[0], 20, places=3)
        m = lm("y ~ educ * g", d)
        with self.assertRaisesRegex(ValueError, "between its levels"):
            plot(m, "g", kind="effect", at={"g": "u"})
        with self.assertRaisesRegex(ValueError, "one value each"):
            plot(m, "g", kind="effect", at={"educ": [10, 12]})

    def test_residuals_pair_only_what_follows(self):
        d = {"firm": np.repeat(["a", "b", "c", None], 20).astype(object),
             "year": np.tile(np.arange(20), 4), "x": self.rng.normal(size=80)}
        d["y"] = d["x"] + self.rng.normal(size=80)
        m = lm("y ~ x", d)
        with self.assertRaisesRegex(ValueError, "unit="):
            plot(m, kind="lag", time="year")
        self.assertIn("57 pairs", plot(m, kind="lag", unit="firm", time="year").description)
        p = plot(m, "x", unit="firm", point_names="firm")
        self.assertEqual(len(p.links), 3)

    def test_options_with_no_use_are_refused(self):
        d = dict(self.d, y=self.d["x"] + self.d["educ"], firm=self.rng.integers(0, 15, self.n))
        m = lm("y ~ educ * g + x", d)
        for given in (lambda: plot(m, "g", means=4), lambda: plot(m, "g", gap=2),
                      lambda: plot(m, "g", identity=True), lambda: plot(m, "educ + x", bins=4),
                      lambda: plot(m, "educ", at={"educ": [10, 12]}),
                      lambda: plot(m, kind="diagnostics", means=4),
                      lambda: plot("y ~ 1", d, unit="g"), lambda: plot("y ~ 1", d, sample=9),
                      lambda: plot("y ~ educ", d, model=lambda t: t["educ"], prediction=True),
                      lambda: plot("y ~ educ", d, model=lambda t: t["educ"], at={"edu": 3})):
            with self.assertRaisesRegex((ValueError, TypeError), r"\w"):
                given()
        for asked, kind in (("educ + x", "mse"), ("g + x | educ", "effect"),
                            ("educ + expr", "coefficients"), ("Educ", "partial"),
                            ("Educ", "controls"), ("y ~ 1", None)):
            with self.subTest(asked=asked, kind=kind), self.assertRaises(ValueError):
                plot(m, asked, kind=kind)
        with self.assertRaisesRegex(ValueError, "takes no variable"):
            plot([lm("y ~ educ", d), m], "educ", kind="test")
        plot(m, "educ", kind="controls", at={"x": 1.0})

    def test_a_name_however_it_is_spelt(self):
        d = dict(self.d, y=self.d["educ"] + self.d["x"])
        m = lm("y ~ educ + I(educ ** 2)", d)
        self.assertEqual(plot(m, "I(educ**2)", kind="test").description,
                         plot(m, "I(educ ** 2)", kind="test").description)
        d["hourly wage"] = d.pop("y")
        m = lm('Q("hourly wage") ~ educ', d)
        plot('Q("hourly wage") ~ educ', d, model=m)
        d["years\nin school"] = d["educ"]
        self.assertEqual(lm("y ~ `years\nin school`", dict(d, y=d["x"])).predictors,
                         ["years\nin school"])
        # One order of levels serves a table that lacks some of them
        order = {"g": ["w", "z", "v", "u"], 2019: {"a": "b"}}
        plot('Q("hourly wage") ~ g', d, levels=order)
        with self.assertRaisesRegex(ValueError, "no level"):
            plot('Q("hourly wage") ~ g', d, levels={"g": ["w", "z"]})

    def test_axes_with_nothing_on_them(self):
        d = dict(self.d, y=self.d["educ"] + self.d["x"])
        self.assertGreater(plot("y ~ educ", d, sample=0, method="none").axes.y_range[1], 15)


class TestAsking(Models):
    """An option a picture has no use for is refused and not passed over."""

    def test_an_option_without_a_use(self):
        m = lm(SMALL, WORKERS)
        for kind, given in (("qq", {"at": {"sex": 1}}), ("variation", {"level": 0.9}),
                            ("test", {"method": "lm"}), ("effect", {"point_names": "region"}),
                            ("added", {"at": {"sex": 1}}), ("residuals", {"time": "age"})):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "no use for"):
                plot(m, kind=kind, **given)
        with self.assertRaisesRegex(ValueError, "takes no variable"):
            plot(m, "educ", kind="qq")
        with self.assertRaisesRegex(ValueError, "no panels"):
            plot(m, "educ | sex", kind="added")

    def test_a_value_no_variable_has(self):
        m = lm("wage ~ educ + region", WORKERS)
        for given, said in (({"region": "east"}, "no level 'east'"), ({"educ": "12"}, "not one"),
                            ({"educ": np.nan}, "not one"), ({"educ": [8, 12]}, "is in neither")):
            with self.subTest(given=given), self.assertRaisesRegex(ValueError, said):
                plot(m, "region" if "educ" in given else "educ", at=given)
        with self.assertRaisesRegex(TypeError, "by its name"):
            plot(m, "educ", at=["region"])
        # What is held still is not what is shown
        self.assertEqual(str(plot(m, at={"educ": 12}).formula.predictors), "('region',)")

    def test_a_name_that_is_not_there(self):
        m = lm(SMALL, WORKERS)
        with self.assertRaisesRegex(ValueError, "the variable here is 'educ'"):
            plot(m, labels={"Educ": "schooling", "sex": "Sex"})
        plot(m, labels={"educ:sex": "both"})
        # One dictionary for every plot of a lecture is no slip
        plot(m, labels={"educ": "Schooling", "gdp": "GDP"}, levels={"after": {0: "before"}})

    def test_a_variable_as_the_formula_writes_it(self):
        m = lm("wage ~ np.log(age) + C(region)", WORKERS)
        for kind in ("controls", "residuals", "effect"):
            plot(m, "np.log(age)", kind=kind)
            plot(m, "C(region)", kind=kind)

    def test_a_table_it_was_not_fitted_to(self):
        early, late = ({n: v[rows] for n, v in WORKERS.items()}
                       for rows in (slice(None, 20), slice(20, None)))
        p = plot("wage ~ educ", late, model=lm("wage ~ educ", early))
        self.assertEqual(len(p.points), 16)
        self.assertAlmostEqual(slope(p.panels[0], p.line),
                               lm("wage ~ educ", early).coefficients["educ"], places=5)
        with self.assertRaisesRegex(ReadError, "not the one"):
            plot(lm("wage ~ educ", early), late)

    def test_two_tables_are_not_compared(self):
        full = {n: v[::-1] for n, v in WORKERS.items()}
        with self.assertRaisesRegex(ValueError, "different outcomes"):
            plot([lm("wage ~ educ", WORKERS), lm("wage ~ educ + age", full)], kind="test")

    def test_years_far_apart_stand_far_apart(self):
        rng = np.random.default_rng(0)
        year = rng.choice([1980, 1990, 2000, 2005, 2006], 300)
        t = rng.integers(0, 2, 300)
        m = lm("y ~ C(year) * t", {"year": year, "t": t, "y": t * year / 500 + rng.normal(size=300)})
        p = plot(m, "t | year", kind="effect")
        np.testing.assert_allclose([at(p, dot)[0] for dot in p.centres],
                                   [1980, 1990, 2000, 2005, 2006], atol=0.01)


class TestReading(Models):
    def test_a_result_fitted_to_arrays(self):
        """What statsmodels' OLS(y, X) leaves, without statsmodels."""
        x = np.column_stack([np.ones(36), WORKERS["educ"], WORKERS["sex"]]).astype(float)
        y = WORKERS["wage"]
        m = lm("wage ~ educ + sex", WORKERS)

        class OLS:
            endog, exog = y, x
            exog_names, endog_names = ["const", "educ", "sex"], "wage"

        class Result:
            model = OLS()
            params = np.array(list(m.coefficients.values()))
            fittedvalues = x @ params
            use_t, df_resid, scale, cov_type = True, 33.0, m.fit.residual_variance, "nonrobust"

            def cov_params(self):
                return m.fit.covariance

            def predict(self, table=None):
                self.assertIsNone(table, "the design is enough")
                return self.fittedvalues

            assertIsNone = staticmethod(self.assertIsNone)

        p = plot(Result())
        self.assertEqual(p.formula.text, "wage ~ educ + sex")
        self.assertEqual(len(p.lines), 2)
        self.assertAlmostEqual(read(Result()).rsquared, read(m).rsquared, places=10)

    def test_what_cannot_be_read_says_why(self):
        rule = lambda table: 2.0 * np.asarray(table["educ"])
        self.assertEqual(len(plot("wage ~ educ", WORKERS, model=rule).lines), 1)
        with self.assertRaisesRegex(ValueError, "chosen with the model first"):
            plot("wage ~ educ", WORKERS, model=rule, kind="residuals")
        with self.assertRaisesRegex(ValueError, "picture of a model"):
            plot("wage ~ educ", WORKERS, kind="partial")
        with self.assertRaisesRegex(ValueError, "one model at a time"):
            plot([self.small, self.full], kind="residuals")


@unittest.skipIf(smf is None, "statsmodels is not installed")
class TestStatsmodels(unittest.TestCase):
    """Its own results, read and drawn."""

    @classmethod
    def setUpClass(cls):
        cls.data = pd.DataFrame(WORKERS)
        cls.data["w"] = 0.5 + (np.arange(36) % 5) / 3

    def test_a_formula_result_reads_as_lm_does(self):
        ours, theirs = read(lm(FULL, WORKERS)), read(smf.ols(FULL, self.data).fit())
        self.assertEqual(theirs.predictors, ours.predictors)
        self.assertEqual(theirs.parts(), ours.parts())
        self.assertEqual(theirs.categorical, ours.categorical)
        self.assertEqual(dict(theirs.baselines), {"region": ["north", "south", "west"]})
        self.assertAlmostEqual(theirs.rsquared, ours.rsquared, places=10)
        shown = {"educ": np.array([8, 13]), "sex": np.array([0, 1])}
        np.testing.assert_allclose(theirs.line(shown, 0.95), ours.line(shown, 0.95), rtol=1e-7)

    def test_every_kind_draws(self):
        m, small = (smf.ols(f, self.data).fit() for f in (FULL, SMALL))
        for kind, asked in (("model", None), ("partial", None), ("added", "age"),
                            ("controls", "sex"), ("residuals", None), ("diagnostics", None),
                            ("qq", None), ("lag", None), ("coefficients", None),
                            ("effect", "sex | educ"), ("test", None), ("mse", "age")):
            with self.subTest(kind=kind):
                self.assertGreater(len(plot(m, asked, kind=kind).get_family()), 20)
        for kind in ("test", "variation", "coefficients", "added"):
            with self.subTest(kind=kind, models=2):
                self.assertGreater(len(plot([small, m], kind=kind).get_family()), 20)

    def test_weights_and_clusters_carry_through(self):
        for made in (lambda f: smf.wls(f, self.data, weights=self.data["w"]).fit(),
                     lambda f: smf.ols(f, self.data).fit(
                         cov_type="cluster", cov_kwds={"groups": self.data["age"] % 7})):
            small, full = made(SMALL), made(FULL)
            self.assertAlmostEqual(read(full).rsquared, full.rsquared, places=9)
            f, q, _, p = f_test(read(small), read(full))
            extra = [i for i, name in enumerate(full.params.index)
                     if name not in small.params.index]
            wald = full.wald_test(np.eye(len(full.params))[extra], use_f=True)
            self.assertAlmostEqual(f / float(np.squeeze(wald.statistic)), 1, places=6)
            self.assertAlmostEqual(p, float(wald.pvalue), places=8)
            again = read(full).without(["age", "region"])
            np.testing.assert_allclose(np.sqrt(np.diag(again.covariance)), small.bse, rtol=1e-6)

    def test_a_logit_on_the_probability_scale(self):
        m = smf.logit("high ~ educ", self.data).fit(disp=0)
        self.assertEqual(read(m).family, "binary")
        found = read(m).line({"educ": np.array([8, 13, 18])}, None)[0]
        np.testing.assert_allclose(found, [0.0951284172, 0.5282229082, 0.9226271185], rtol=1e-6)
        self.assertEqual(plot(m).formula.text, "high ~ educ")
        with self.assertRaisesRegex(ReadError, "least squares"):
            plot(m, kind="added")

    def test_a_line_under_a_link_is_the_mean_of_the_predictions(self):
        """Not the prediction at the means, which is no one's."""
        for made in (smf.logit("high ~ educ + age", self.data),
                     smf.probit("high ~ educ + age", self.data),
                     smf.poisson("wage ~ educ + age", self.data)):
            m = made.fit(disp=0)
            found = read(m).line({"educ": np.array([9.0, 16.0])}, None)[0]
            np.testing.assert_allclose(
                found, [m.predict(self.data.assign(educ=v)).mean() for v in (9, 16)], rtol=1e-6)

    def test_an_effect_under_a_link_is_the_average_marginal_effect(self):
        m = smf.logit("high ~ educ + age", self.data).fit(disp=0)
        theirs = m.get_margeff().summary_frame()
        for name in ("educ", "age"):
            found = [float(v[0]) for v in read(m).change(name, None, {})]
            np.testing.assert_allclose(found, theirs.loc[name].iloc[[0, 4, 5]], rtol=1e-3)

    def test_an_outcome_of_two_words(self):
        """A GLM fits the first word's chance, and the second is drawn."""
        data = self.data.assign(word=np.where(self.data["high"] == 1, "yes", "no"))
        glm = smf.glm("word ~ educ", data, family=sm.families.Binomial()).fit()
        logit = smf.logit("high ~ educ", data).fit(disp=0)
        shown = {"educ": np.array([9.0, 16.0])}
        np.testing.assert_allclose(read(glm).line(shown, 0.95), read(logit).line(shown, 0.95),
                                   rtol=1e-4)

    def test_an_exposure_is_part_of_the_prediction(self):
        m = smf.poisson("wage ~ educ", self.data, exposure=self.data["age"]).fit(disp=0)
        want = [np.mean(self.data["age"] * np.exp(m.params["Intercept"] + m.params["educ"] * v))
                for v in (9.0, 16.0)]
        np.testing.assert_allclose(read(m).line({"educ": np.array([9.0, 16.0])}, None)[0], want,
                                   rtol=1e-6)

    def test_intervals_are_statsmodels(self):
        at_ = pd.DataFrame({"educ": [9.0, 17.0]})
        for name in ("nonrobust", "HC0", "HC1", "HC2", "HC3"):
            for m in (smf.ols("wage ~ educ", self.data).fit(cov_type=name),
                      smf.wls("wage ~ educ", self.data, weights=self.data["w"]).fit(cov_type=name)):
                with self.subTest(name, model=type(m.model).__name__):
                    want = m.get_prediction(at_).conf_int()
                    _, low, high = read(m).line({"educ": at_["educ"].to_numpy()}, 0.95)
                    np.testing.assert_allclose(np.column_stack([low, high]), want, rtol=1e-6)

    def test_a_design_with_its_constant_last(self):
        x = sm.add_constant(self.data[["educ", "age"]], prepend=False)
        smaller = read(sm.OLS(self.data["wage"], x).fit()).without(["age"])
        want = smf.ols("wage ~ educ", self.data).fit()
        got = dict(zip(smaller.names, smaller.estimates))
        self.assertAlmostEqual(got["educ"], want.params["educ"], places=8)
        self.assertAlmostEqual(got["const"], want.params["Intercept"], places=8)

    def test_a_term_the_others_contain_adds_nothing(self):
        """The levels of a group and a number that is one for each group."""
        data = self.data.assign(firm=np.arange(36) % 6)
        data["size"] = np.array([3.0, 1, 4, 1.5, 9, 2.6])[data["firm"]]
        full = smf.ols("wage ~ educ + C(firm) + size", data).fit()
        small = smf.ols("wage ~ educ + size", data).fit()
        f, q, _, p = f_test(read(small), read(full))
        want = full.compare_f_test(small)
        np.testing.assert_allclose([f, q, p], [want[0], want[2], want[1]], rtol=1e-6)

    def test_categories_keep_what_they_are(self):
        for made in (self.data["age"] // 10, pd.cut(self.data["age"], 3),
                     (self.data["age"] // 10).astype(object)):
            data = self.data.assign(group=pd.Series(made).astype("category"))
            m = smf.ols("wage ~ educ + group", data).fit()
            for kind in ("model", "partial"):
                self.assertGreater(len(plot(m, "group", kind=kind).get_family()), 20)

    def test_a_difference_in_differences_within_its_units(self):
        """A state is a sum of its stores, so the pseudo-inverse splits it
        among them any way; what the rows say of it is each group's mean."""
        data = pd.DataFrame(_stores())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")         # the columns say it twice
            m, plain, both = (smf.ols(f, data).fit() for f in (
                "fte ~ nj * after + C(firm)", "fte ~ nj + C(firm)", "fte ~ nj + after + C(firm)"))
        p = plot(m, "after + nj")
        means = data.groupby(["nj", "after"]).fte.mean()
        drawn = [at(p, dot)[1] for dot in p.centres]        # and the one there might have been
        for mean in means:
            self.assertLess(np.abs(np.array(drawn) - mean).min(), 1e-3)
        centre, low, high = read(m).line({"nj": np.array([1]), "after": np.array([1])}, 0.95)
        self.assertAlmostEqual(centre[0], means[1, 1], places=8)
        self.assertTrue(0.1 < high[0] - low[0] < 2.0)
        with self.assertRaisesRegex(ReadError, "not decided"):
            plot(plain, "nj", kind="effect")
        # Every variable at once leaves it out, and says so
        self.assertIn("not decided beside the other terms: nj",
                      words(plot(both, kind="effect").labels.title))

    def test_counts_in_a_row_weigh_as_rows_of_their_own(self):
        """Successes and failures in two columns, and rows given more than
        once by freq_weights, average as the rows they stand for."""
        rng = np.random.default_rng(0)
        wide = pd.DataFrame({"dose": np.repeat(np.arange(6.0), 2), "z": np.tile([0, 1], 6),
                             "killed": rng.integers(1, 20, 12), "survived": rng.integers(1, 20, 12)})
        m = smf.glm("killed + survived ~ dose + z", wide, family=sm.families.Binomial()).fit()
        fitted = read(m)
        at_two = fitted.line({"dose": np.array([2.0])})[0][0]
        each = m.predict(wide.assign(dose=2.0))
        counts = wide.killed + wide.survived
        self.assertAlmostEqual(at_two, np.average(each, weights=counts), places=8)
        long = pd.DataFrame({"y": rng.integers(0, 2, 60), "x": rng.normal(size=60),
                             "z": rng.normal(size=60), "n": rng.integers(1, 5, 60)})
        rows = long.loc[long.index.repeat(long.n)].reset_index(drop=True)
        few, many = (read(smf.glm("y ~ x + z", d, family=sm.families.Binomial(), **more).fit())
                     for d, more in ((long, {"freq_weights": long.n}), (rows, {})))
        shown = {"x": np.array([-1.0, 1.0])}
        np.testing.assert_allclose(few.line(shown, 0.95), many.line(shown, 0.95), rtol=1e-6)

    def test_terms_together_under_a_link(self):
        m = smf.logit("high ~ age + region", self.data).fit(disp=0)
        theirs = m.wald_test(np.eye(4)[[1, 2]], use_f=True, scalar=True)
        self.assertIn(f"F = {float(theirs.statistic):.4g}",
                      plot(m, "region", kind="test").description)
        # Clusters fewer than the terms leave nothing to test all of them by
        m = smf.ols("wage ~ C(age)", self.data).fit(
            cov_type="cluster", cov_kwds={"groups": np.arange(36) % 3})
        with self.assertRaisesRegex(ValueError, "cannot test"):
            plot(m, kind="test")

    def test_residuals_of_a_yes_or_no_against_a_category(self):
        m = smf.logit("high ~ age + region", self.data).fit(disp=0)
        self.assertEqual(len(plot(m, "region", kind="residuals").points), 36)

    def test_a_cube_far_from_zero_keeps_its_interval(self):
        """The powers of ten thousand and a bit are one column but for
        their last digits. The errors asked for survive it."""
        rng = np.random.default_rng(0)
        data = pd.DataFrame({"x": rng.uniform(0, 10, 200), "g": rng.integers(0, 25, 200)})
        data["y"] = data.x + rng.normal(size=200)
        data["far"] = data.x + 1e4
        near, far = (smf.ols(f"y ~ {n} + I({n} ** 2) + I({n} ** 3)", data) for n in ("x", "far"))
        at_ = np.linspace(0, 10, 9)
        for given in ({"cov_type": "HC1"}, {"cov_type": "HC3"},
                      {"cov_type": "cluster", "cov_kwds": {"groups": data.g}},
                      {"cov_type": "HAC", "cov_kwds": {"maxlags": 3}}):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fits = [read(m.fit(**given)) for m in (near, far)]
            widths = [np.subtract(*f.line({f.predictors[0]: at_ + add}, 0.95)[:0:-1])
                      for f, add in zip(fits, (0, 1e4))]
            np.testing.assert_allclose(widths[1], widths[0], rtol=0.35)

    def test_an_empty_cell_is_left_out_and_said(self):
        rng = np.random.default_rng(1)
        d = pd.DataFrame({"g": rng.choice(["u", "v", "w"], 300), "h": rng.integers(0, 2, 300),
                          "y": rng.normal(size=300)})
        m = smf.ols("y ~ g * h", d[(d.g != "u") | (d.h == 0)]).fit()
        for kind in (None, "partial"):
            self.assertEqual(len(plot(m, kind=kind).centres), 5)
        self.assertIn("no mean for", words(plot(m).labels.title))

    def test_lm_and_statsmodels_open_on_the_same_picture(self):
        rng = np.random.default_rng(1)
        d = pd.DataFrame({"x": rng.normal(size=300), "z": rng.normal(size=300),
                          "g": rng.choice(["u", "v", "w"], 300), "h": rng.integers(0, 2, 300)})
        d["y"] = d.x + rng.normal(size=300)
        for right in ("x:g + z", "z + x:g", "g:h + x", "x * g + z", "g * h", "x:z + g"):
            with self.subTest(right=right):
                ours, theirs = (plot(m) for m in (lm(f"y ~ {right}", d),
                                                  smf.ols(f"y ~ {right}", d).fit()))
                self.assertEqual(ours.description, theirs.description)

    def test_the_residuals_of_a_regularized_logit(self):
        self.data["high"] = (self.data.wage > self.data.wage.median()).astype(int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = smf.glm("high ~ educ + age", self.data,
                        family=sm.families.Binomial()).fit_regularized(alpha=0.01)
        self.assertIn("lie between", words(plot(m, kind="residuals").labels.title))

    def test_a_slope_beside_a_level_of_one_row_is_tested(self):
        rng = np.random.default_rng(1)
        d = pd.DataFrame({"g": ["a", *rng.choice(["b", "c", "d"], 199)],
                          "x": rng.normal(size=200)})
        d["y"] = d.x + (d.g == "c") * d.x + rng.normal(size=200)
        found = []
        # The level with one row is the baseline, and then it is not
        for table in (d, d.assign(g=d.g.replace("a", "q"))):
            fits = [smf.ols(f"y ~ {right}", table).fit(cov_type="HC1") for right in ("g + x", "g * x")]
            found.append(plot(fits, kind="test").description.split("F = ")[1][:5])
            with self.assertRaisesRegex(ValueError, "one row"):
                plot(fits[0], "g", kind="test")
        self.assertEqual(found[0], found[1])
        # and a level's own test is refused however many levels share it
        for seed in range(6):
            rng = np.random.default_rng(seed)
            level = np.concatenate([np.repeat(np.delete(np.arange(50), 33), 6), [33]])
            d = pd.DataFrame({"g": level.astype(str), "y": rng.normal(size=295),
                              "x": rng.normal(size=295)})
            with self.assertRaisesRegex(ValueError, "one row"):
                plot(smf.ols("y ~ g + x", d).fit(cov_type="HC1"), "g", kind="test")

    def test_a_scale_by_the_deviance_is_of_a_trial(self):
        rng = np.random.default_rng(0)
        d = pd.DataFrame({"x": rng.normal(size=400), "n": rng.integers(20, 60, 400)})
        chance = 1 / (1 + np.exp(1 - 0.8 * d.x))
        d["a"] = rng.binomial(d.n, rng.beta(20 * chance, 20 * (1 - chance)))
        d["b"] = d.n - d.a
        own = [_own_variance(read(smf.glm("a + b ~ x", d, family=sm.families.Binomial()
                                          ).fit(scale=scale))).mean() for scale in ("X2", "dev")]
        self.assertAlmostEqual(own[0] / own[1], 1, delta=0.35)

    def test_c_of_a_year_keeps_its_years(self):
        rng = np.random.default_rng(0)
        d = pd.DataFrame({"educ": rng.integers(8, 19, 300), "year": rng.integers(2010, 2016, 300)})
        d["wage"] = d.educ + rng.normal(size=300)
        for right in ("educ + year", "educ + C(year)"):
            m = smf.ols(f"wage ~ {right}", d).fit()
            self.assertEqual(len(plot("wage ~ educ + C(year)", d, model=m).lines), 6)
            self.assertEqual(len(plot("wage ~ educ | C(year)", d, model=m).panels), 6)
        some = {"year": [2010, 2013]}
        m = smf.ols("wage ~ educ + year", d).fit()
        self.assertEqual(len(plot("wage ~ educ + C(year)", d, model=m, at=some).lines), 2)
        self.assertEqual(len(plot("wage ~ educ | C(year)", d, model=m, at=some).panels), 2)

    def test_a_log_of_a_difference_has_an_effect(self):
        rng = np.random.default_rng(0)
        d = pd.DataFrame({"age": rng.integers(20, 65, 600), "educ": rng.integers(8, 19, 600)})
        d = d[d.age - d.educ - 6 > 0].reset_index(drop=True)
        d["wage"] = np.log(d.age - d.educ - 6) + rng.normal(size=len(d))
        m = smf.ols("wage ~ educ + np.log(age - educ - 6)", d).fit()
        plot(m, kind="effect")
        self.assertAlmostEqual(read(m).change("age", None, {})[0][0] / (
            m.params.iloc[2] * (1 / (d.age - d.educ - 6)).mean()), 1, places=2)

    def test_what_the_rest_already_says_is_left_out_and_named(self):
        rng = np.random.default_rng(0)
        firm = np.repeat(np.arange(80), 6)
        d = pd.DataFrame({"firm": firm, "size": rng.normal(50, 10, 80)[firm],
                          "x": rng.normal(size=480)})
        d["y"], d["n"] = d.x + 0.05 * d["size"] + rng.normal(size=480), rng.poisson(np.exp(0.3 * d.x))
        both = smf.ols("y ~ size + C(firm) + x", d).fit()
        with self.assertRaisesRegex(ReadError, "take up all"):
            plot("y ~ size", d, model=both)
        p = plot([smf.ols("y ~ size", d).fit(), both], "size")
        self.assertIn("no line for any size in size + firm + x", words(p.labels.title))
        count = smf.glm("n ~ size + C(firm) + x", d, family=sm.families.Poisson()).fit()
        for m in (both, count):
            p = plot(m, kind="partial")
            self.assertEqual(len(p.panels), 1)
            self.assertIn("without size:", words(p.labels.title))
        d["h"] = rng.integers(0, 2, 480)
        p = plot(smf.ols("y ~ size * h + C(firm) + x", d).fit(), kind="partial")
        self.assertIn("without size and h:", words(p.labels.title))

    def test_which_model_has_no_mean(self):
        rng = np.random.default_rng(0)
        d = pd.DataFrame({"g": rng.choice(["N", "S", "W"], 300), "h": rng.integers(0, 2, 300),
                          "y": rng.normal(size=300)})
        d = d[(d.g != "S") | (d.h == 0)]
        p = plot([smf.ols(f"y ~ {right}", d).fit() for right in ("g + h", "g * h")], "g | h")
        self.assertIn("in g × h", words(p.labels.title))

    def test_a_coefficient_others_say_has_no_squared_error(self):
        rng = np.random.default_rng(1)
        d = pd.DataFrame({"firm": np.repeat(np.arange(30), 20), "x": rng.normal(size=600)})
        d["old"], d["y"] = (d.firm < 12).astype(int), d.x + 0.1 * d.firm + rng.normal(size=600)
        m = smf.ols("y ~ old + C(firm) + x", d).fit()
        with self.assertRaisesRegex(ValueError, "already said"):
            plot(m, "old", kind="mse")
        # Left to itself it takes one that is decided
        self.assertLess(max(abs(v) for v in plot(m, kind="mse").axes.x_range[:2]), 100)

    def test_a_scale_and_weights_are_in_the_bounds(self):
        """Dots outside the bounds of a right model are few: a share's own
        scale and its weights count."""
        rng = np.random.default_rng(0)
        x, n = rng.normal(size=3000), rng.integers(5, 40, 3000)
        chance = 1 / (1 + np.exp(-0.5 - x))
        data = pd.DataFrame({"x": x, "n": n,
                             "over": rng.binomial(n, rng.beta(4 * chance, 4 * (1 - chance))) / n,
                             "plain": rng.binomial(n, chance) / n})
        binomial = sm.families.Binomial()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits = [smf.glm("over ~ x", data, family=binomial).fit(scale="X2"),
                    smf.glm("plain ~ x", data, family=binomial, var_weights=data.n).fit(),
                    smf.glm("plain ~ x", data, family=binomial, freq_weights=data.n).fit()]
        for m in fits:
            _, _, bins = np.unique(np.argsort(np.argsort(x)) // 100, return_index=True,
                                   return_inverse=True)
            f = read(m)
            w = np.ones(3000) if f.counts is None else f.counts
            total = np.bincount(bins, w)
            means = np.bincount(bins, w * f.residuals) / total
            reach = 2 * np.sqrt(np.bincount(bins, w * _own_variance(f))) / total
            self.assertLess((np.abs(means) > reach).sum(), 6)
            self.assertGreater((np.abs(means) > 0.4 * reach).sum(), 6)

    def test_a_median_has_no_interval_for_one_more(self):
        with self.assertRaisesRegex(ReadError, "share one variance"):
            plot(smf.quantreg("wage ~ educ", self.data).fit(), prediction=True)

    def test_an_error_read_against_t_still_is_before_the_controls(self):
        m = smf.ols("wage ~ educ + age", self.data[:12]).fit(cov_type="HC3", use_t=True)
        own = smf.ols("wage ~ educ", self.data[:12]).fit(cov_type="HC3", use_t=True)
        spot = pd.DataFrame({"educ": [10.0]})
        found = own.get_prediction(spot).summary_frame().iloc[0]
        np.testing.assert_allclose(
            np.ravel(read(m).only(["educ"]).line({"educ": np.array([10.0])}, 0.95)),
            [found["mean"], found.mean_ci_lower, found.mean_ci_upper], rtol=1e-7)

    def test_models_of_two_outcomes_say_so(self):
        self.data["log"] = np.log(self.data.wage)
        two = [smf.ols(f"{y} ~ educ", self.data).fit() for y in ("wage", "log")]
        for kind in ("coefficients", "effect"):
            p = plot(two, "educ", kind=kind)
            self.assertIn("own outcome", words(p.labels.x_title))

    def test_a_kernel_is_carried_to_a_refit(self):
        """A smaller model fitted here has the errors asked of the larger."""
        for given in ({"maxlags": 2, "kernel": "uniform"}, {"maxlags": 3, "use_correction": True}):
            full, small = (smf.ols(f, self.data).fit(cov_type="HAC", cov_kwds=given)
                           for f in ("wage ~ educ + age", "wage ~ educ"))
            p = plot(full, "educ", kind="controls")
            self.assertIn(f"SE {small.bse['educ']:.2g}"[:7], words(p.labels))

    def test_a_model_these_pictures_do_not_read_still_predicts(self):
        m = smf.ols("wage ~ educ", self.data).fit()

        class Own(type(m.model)):
            def predict(self, params, exog=None):
                return 1 + super().predict(params, exog)

        m.model.__class__ = Own
        with self.assertRaisesRegex(ReadError, "predicts in a way"):
            plot(m)
        self.assertEqual(len(plot("wage ~ educ", self.data, model=m).lines), 1)


if __name__ == "__main__":
    unittest.main()
