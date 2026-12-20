"""plot(): statistical pictures as mobjects, after flexplot
(manimstudio/plotting/, docs/plot_package_plan.md).

The statistics are numpy's alone and held to scipy's numbers here, as
tests/test_trimmed_dependencies.py holds manimstudio's other replacements;
scipy is a development dependency and never the package's.
"""

import unittest

import numpy as np

import manimstudio
from manimstudio import RED, RIGHT, VGroup, VMobject
from manimstudio.plotting import lm, plot
from manimstudio.plotting.data import binned, variable
from manimstudio.plotting.formula import FormulaError, parse
from manimstudio.plotting.labels import number
from manimstudio.plotting.model import ModelError, model_terms
from manimstudio.plotting.plot import column
from manimstudio.plotting.stats import (
    LinearFit, LoessFit, PolynomialFit, fit_curve, fit_line, fit_loess,
    fit_polynomial, least_squares, nice_ticks, spread_of, t_cdf, t_quantile)

try:
    from scipy import stats as scipy_stats
except ImportError:   # CI's --no-dev jobs: the known values below still hold
    scipy_stats = None


def _wages(n=60, seed=3):
    rng = np.random.default_rng(seed)
    educ = rng.uniform(8, 20, n)
    return {"educ": educ, "wage": 2 + 1.4 * educ + rng.normal(0, 3, n)}


def _workers(n=180, seed=1):
    rng = np.random.default_rng(seed)
    educ = rng.uniform(8, 20, n)
    union = rng.choice(["no", "yes"], n)
    region = rng.choice(["East", "South", "West"], n, p=[0.5, 0.3, 0.2])
    tenure = rng.gamma(2, 4, n)
    wage = (4 + 0.9 * educ + np.where(union == "yes", -7 + 0.9 * educ, 0)
            + np.where(region == "West", 4, 0) + 0.2 * tenure + rng.normal(0, 2, n))
    return {"wage": wage, "educ": educ, "union": union, "region": region, "tenure": tenure}


class TestFormula(unittest.TestCase):
    def test_the_parts_of_a_formula(self):
        self.assertEqual(parse("wage ~ educ").predictors, ("educ",))
        full = parse("wage~educ + union | region")
        self.assertEqual((full.outcome, full.predictors, full.panels),
                         ("wage", ("educ", "union"), ("region",)))
        self.assertEqual(full.text, "wage~educ + union | region")
        alone = parse("wage ~ 1")
        self.assertEqual((alone.predictors, alone.panels), ((), ()))

    def test_what_is_not_a_formula_says_why(self):
        for bad in ("wage", "wage ~", "wage ~ educ ~ x", "2x ~ educ",
                    "wage ~ educ | a | b", "wage ~ educ * union"):
            with self.assertRaises(FormulaError, msg=bad):
                parse(bad)


class TestStatistics(unittest.TestCase):
    def test_the_t_distribution_at_tabled_values(self):
        # The two-sided 95% critical values every table prints
        for df, value in ((1, 12.706204736), (2, 4.302652730), (5, 2.570581836),
                          (10, 2.228138852), (30, 2.042272456), (120, 1.979930405)):
            self.assertAlmostEqual(t_quantile(0.975, df), value, places=7)
        self.assertAlmostEqual(t_quantile(0.025, 10), -2.228138852, places=7)
        self.assertEqual(t_quantile(0.5, 7), 0.0)
        self.assertAlmostEqual(t_cdf(0.0, 3), 0.5)
        self.assertAlmostEqual(t_cdf(1.0, 1), 0.75)   # Cauchy

    def test_a_line_through_known_points(self):
        fit = fit_line([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 5.0, 7.0])
        self.assertAlmostEqual(fit.slope, 2.0)
        self.assertAlmostEqual(fit.intercept, 1.0)
        low, high = fit.mean_interval([1.5])
        np.testing.assert_allclose([low[0], high[0]], [4.0, 4.0], atol=1e-9)

    @unittest.skipIf(scipy_stats is None, "scipy is not installed")
    def test_the_t_distribution_is_scipys(self):
        stats = scipy_stats
        for df in (1, 2, 3, 5, 10, 30, 58, 200, 5000):
            for p in (0.6, 0.9, 0.95, 0.975, 0.995, 0.9995, 0.05, 0.001):
                self.assertAlmostEqual(
                    t_quantile(p, df), stats.t.ppf(p, df), delta=1e-8 * max(1, abs(stats.t.ppf(p, df))))
            for t in (-3.0, -0.5, 0.0, 0.7, 2.5):
                self.assertAlmostEqual(t_cdf(t, df), stats.t.cdf(t, df), places=10)

    @unittest.skipIf(scipy_stats is None, "scipy is not installed")
    def test_the_line_and_its_band_are_scipys(self):
        stats = scipy_stats
        data = _wages()
        x, y = data["educ"], data["wage"]
        fit = fit_line(x, y)
        reference = stats.linregress(x, y)
        self.assertAlmostEqual(fit.slope, reference.slope, places=10)
        self.assertAlmostEqual(fit.intercept, reference.intercept, places=10)
        at = np.array([8.0, 14.0, 20.0])
        low, high = fit.mean_interval(at, 0.95)
        n = len(x)
        s = np.sqrt(((y - reference.intercept - reference.slope * x) ** 2).sum() / (n - 2))
        half = stats.t.ppf(0.975, n - 2) * s * np.sqrt(
            1 / n + (at - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
        np.testing.assert_allclose(high - low, 2 * half, rtol=1e-9)

    def test_general_least_squares_is_the_line_where_it_is_one(self):
        data = _wages()
        x, y = data["educ"], data["wage"]
        line = fit_line(x, y)
        general = least_squares(np.column_stack([np.ones(len(x)), x]), y)
        np.testing.assert_allclose(general.coefficients, [line.intercept, line.slope])
        at = np.array([9.0, 15.0])
        np.testing.assert_allclose(
            general.mean_interval(np.column_stack([np.ones(2), at])),
            line.mean_interval(at), rtol=1e-9)

    def test_a_polynomial_is_numpys(self):
        data = _wages()
        x, y = data["educ"], data["wage"]
        for degree in (2, 3):
            fit = fit_polynomial(x, y, degree)
            np.testing.assert_allclose(
                fit.predict(x), np.polyval(np.polyfit(x, y, degree), x), rtol=1e-8)
            low, high = fit.mean_interval([10.0, 14.0])
            self.assertTrue(np.all(high > low))

    def test_loess_is_a_local_quadratic(self):
        rng = np.random.default_rng(0)
        x = np.sort(rng.uniform(0, 10, 80))
        # It reproduces a quadratic exactly, as a local quadratic must
        exact = 3 + 0.5 * x - 0.2 * x ** 2
        np.testing.assert_allclose(fit_loess(x, exact).predict(x), exact, atol=1e-9)
        # And at a point it is the weighted fit about that point, done
        # here the long way: tricube weights out to the 60th nearest of 80
        y = np.sin(x) + rng.normal(0, 0.3, 80)
        x0 = 4.2
        distance = np.abs(x - x0)
        reach = np.sort(distance)[59]
        weight = np.clip(1 - (distance / reach) ** 3, 0, None) ** 3
        coefficients = np.polyfit(x - x0, y, 2, w=np.sqrt(weight))
        self.assertAlmostEqual(fit_loess(x, y).predict([x0])[0], coefficients[-1], places=9)
        low, high = fit_loess(x, y).mean_interval(np.array([0.0, 5.0, 10.0]))
        widths = high - low
        self.assertTrue(np.all(widths > 0))
        self.assertGreater(widths[0], widths[1])   # wider at an end than in the middle

    def test_the_method_names_the_curve(self):
        data = _wages()
        x, y = data["educ"], data["wage"]
        self.assertIsInstance(fit_curve(x, y), LoessFit)
        self.assertIsInstance(fit_curve(x, y, "lm"), LinearFit)
        self.assertEqual(fit_curve(x, y, "quadratic").degree, 2)
        self.assertEqual(fit_curve(x, y, "cubic").degree, 3)
        self.assertIsInstance(fit_curve([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], "loess"), PolynomialFit)
        self.assertIsInstance(fit_curve([1.0, 2.0], [1.0, 2.0], "cubic"), LinearFit)
        self.assertIsNone(fit_curve([1.0, 1.0], [1.0, 2.0]))
        with self.assertRaisesRegex(ValueError, "method is one of"):
            fit_curve(x, y, "spline")

    def test_spread_is_flexplots_three(self):
        values = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
        self.assertEqual(spread_of(values), (3.0, 2.0, 4.0))
        mean, low, high = spread_of(values, "stdev")
        self.assertAlmostEqual(mean, 4.0)
        self.assertAlmostEqual(high - mean, values.std(ddof=1))
        _, low, high = spread_of(values, "sterr")
        self.assertAlmostEqual(high - low, 2 * 1.96 * values.std(ddof=1) / np.sqrt(5))

    def test_ticks_are_round_and_cover_the_data(self):
        self.assertEqual(nice_ticks(8.2, 19.7), (8.0, 20.0, 2.0))
        self.assertEqual(nice_ticks(0.0, 1.0), (0.0, 1.0, 0.2))
        first, last, step = nice_ticks(-3.3, 47.0)
        self.assertLessEqual(first, -3.3)
        self.assertGreaterEqual(last, 47.0)
        self.assertEqual(step, 10.0)
        self.assertEqual(nice_ticks(5.0, 5.0)[2], 0.2)
        self.assertEqual([number(v, 0.2) for v in (0.0, 0.2, 1.0)], ["0", "0.2", "1.0"])
        self.assertEqual(number(20.0, 2.0), "20")


class TestVariables(unittest.TestCase):
    def test_a_column_is_numeric_or_categories(self):
        self.assertFalse(variable({"x": np.arange(10.0)}, "x").categorical)
        flag = variable({"u": [0, 1, 1, 0]}, "u")   # fewer than five values
        self.assertEqual((flag.levels, flag.codes.tolist(), flag.ordered),
                         ([0, 1], [0, 1, 1, 0], True))
        names = variable({"r": ["b", "a", None, "b"]}, "r")
        self.assertEqual((names.levels, names.codes.tolist()), (["a", "b"], [1, 0, -1, 1]))

    def test_a_number_is_cut_into_equal_counts_labelled_low_high(self):
        cut = binned(variable({"a": np.arange(1, 31.0)}, "a"))
        self.assertEqual(cut.levels, ["1-10.7", "10.7-20.3", "20.3-30"])
        self.assertEqual(np.bincount(cut.codes).tolist(), [10, 10, 10])
        np.testing.assert_allclose(cut.centres, [5.5, 15.5, 25.5])
        self.assertEqual(cut.level_values(), [5.5, 15.5, 25.5])
        self.assertEqual(len(binned(variable({"a": np.arange(30.0)}, "a"), 5).levels), 5)
        small = binned(variable({"a": np.linspace(-0.05, 0.4, 40)}, "a"), 2)
        self.assertEqual(small.levels, ["(-0.05)-0.18", "0.18-0.4"])
        names = variable({"r": ["a", "b"]}, "r")
        self.assertIs(binned(names), names)


class TestScatter(unittest.TestCase):
    def setUp(self):
        self.data = _wages()
        self.plot = plot("wage ~ educ", self.data, method="lm")

    def test_it_is_a_group_of_ordinary_mobjects(self):
        p = self.plot
        self.assertIsInstance(p, VGroup)
        self.assertIsInstance(p.axes, manimstudio.Axes)
        self.assertIsInstance(p.line, manimstudio.Line)
        self.assertEqual(len(p.points), 60)
        self.assertTrue(all(isinstance(dot, manimstudio.Dot) for dot in p.points))
        self.assertIsInstance(p.band, VMobject)
        self.assertEqual(len(p.panels), 1)
        self.assertIs(p.panels[0].line, p.line)
        self.assertIsNone(p.legend)
        np.testing.assert_allclose(p.get_center(), 0, atol=1e-6)

    def test_points_sit_where_the_axes_put_the_data(self):
        p = self.plot
        for row in (0, 17, 59):
            expected = p.axes.c2p(self.data["educ"][row], self.data["wage"][row])
            np.testing.assert_allclose(p.points[row].get_center(), expected, atol=1e-6)
        low = self.data["educ"].min()
        np.testing.assert_allclose(
            p.line.get_start(), p.axes.c2p(low, p.fit.predict(low)), atol=1e-6)

    def test_the_default_curve_is_loess_with_its_band(self):
        p = plot("wage ~ educ", self.data)
        self.assertIsInstance(p.fit, LoessFit)
        self.assertNotIsInstance(p.line, manimstudio.Line)
        self.assertIsNotNone(p.band)
        middle = 14.0
        on_curve = p.axes.c2p(middle, p.fit.predict([middle])[0])
        nearest = np.abs(p.line.get_points() - on_curve).sum(axis=1).min()
        self.assertLess(nearest, 0.05)
        self.assertEqual(plot("wage ~ educ", self.data, method="cubic").fit.degree, 3)
        self.assertIsNone(plot("wage ~ educ", self.data, se=False).band)
        self.assertIsNone(plot("wage ~ educ", self.data, level=None).band)

    def test_parts_carry_keys_that_two_plots_share(self):
        p = self.plot
        self.assertEqual(p.line.key, ("line", None))
        self.assertEqual(p.band.key, ("band", None))
        self.assertEqual([dot.key for dot in p.points[:3]],
                         [("point", 0), ("point", 1), ("point", 2)])
        self.assertEqual(p.labels.x_title.key, ("title", "x"))
        other = plot("wage ~ educ", {k: v * 1.0 for k, v in self.data.items()}, width=4)
        self.assertEqual([dot.key for dot in other.points], [dot.key for dot in p.points])

    def test_a_missing_value_drops_the_row_and_keeps_the_rows_number(self):
        data = {k: v.copy() for k, v in self.data.items()}
        data["wage"][1] = np.nan
        p = plot("wage ~ educ", data, method="lm")
        self.assertEqual([dot.key for dot in p.points[:3]],
                         [("point", 0), ("point", 2), ("point", 3)])
        self.assertEqual(p.fit.n, 59)

    def test_it_positions_and_copies_as_a_mobject_does(self):
        p = self.plot
        other = plot("wage ~ educ", self.data, width=3, height=2, level=None)
        other.next_to(p, RIGHT)
        self.assertGreater(other.get_left()[0], p.get_right()[0])
        twin = p.copy()
        self.assertIsNot(twin.line, p.line)
        self.assertTrue(any(twin.line is member for member in twin.get_family()))
        twin.line.set_color(RED)
        self.assertNotEqual(twin.line.get_color(), p.line.get_color())

    def test_it_saves_a_still_that_describes_itself(self):
        svg = self.plot.to_svg()
        self.assertIn("<title>wage ~ educ</title>", svg)
        self.assertIn("Scatter plot of wage against educ, 60 points, with the "
                      "least-squares line wage = ", svg)
        self.assertEqual(self.plot._repr_svg_(),
                         self.plot.to_svg(background=manimstudio.config.background_color))
        self.assertEqual(self.plot.to_svg(), svg)

    def test_any_table_that_gives_a_column_by_name_serves(self):
        table = np.zeros(60, dtype=[("educ", float), ("wage", float)])
        table["educ"], table["wage"] = self.data["educ"], self.data["wage"]
        from_table = plot("wage ~ educ", table, method="lm")
        np.testing.assert_allclose(from_table.line.get_points(), self.plot.line.get_points())
        with self.assertRaisesRegex(KeyError, "no column 'tenure'.*educ, wage"):
            column(self.data, "tenure")

    def test_it_is_manimstudio_plot(self):
        self.assertIs(manimstudio.plot, plot)
        self.assertIs(manimstudio.lm, lm)


class TestTheOtherCases(unittest.TestCase):
    def setUp(self):
        self.data = _workers()

    def test_an_outcome_alone_is_a_histogram(self):
        p = plot("wage ~ 1", self.data)
        self.assertIsNone(p.points)
        counts, edges = np.histogram(self.data["wage"], bins=30)   # 180 distinct values
        self.assertEqual(len(p.bars), int((counts > 0).sum()))
        tallest = max(p.bars, key=lambda bar: bar.get_height())
        self.assertEqual(tallest.key, ("bar", int(np.argmax(counts))))
        self.assertAlmostEqual(tallest.get_top()[1], p.axes.c2p(0, counts.max())[1], places=5)
        self.assertEqual(p.labels.x_title.key, ("title", "x"))
        self.assertIn("Histogram of wage, 180 values", p.description)

    def test_categories_alone_are_counted_most_common_first(self):
        p = plot("region ~ 1", self.data)
        self.assertEqual([bar.key for bar in p.bars],
                         [("bar", "East"), ("bar", "South"), ("bar", "West")])
        heights = [bar.get_height() for bar in p.bars]
        self.assertEqual(heights, sorted(heights, reverse=True))
        flipped = dict(self.data, region=np.where(self.data["region"] == "East", "West", "East"))
        self.assertEqual(plot("region ~ 1", flipped).bars[0].key, ("bar", "West"))

    def test_a_categorical_x_is_jittered_points_medians_and_quartiles(self):
        p = plot("wage ~ region", self.data)
        wage, region = self.data["wage"], self.data["region"]
        medians = {name: np.median(wage[region == name]) for name in ("East", "South", "West")}
        order = sorted(medians, key=lambda name: -medians[name])
        self.assertEqual([centre.key[1] for centre in p.centres], order)
        for place, (centre, whisker) in enumerate(zip(p.centres, p.whiskers), start=1):
            name = centre.key[1]
            np.testing.assert_allclose(
                centre.get_center(), p.axes.c2p(place, medians[name]), atol=1e-6)
            low, high = np.percentile(wage[region == name], [25, 75])
            self.assertAlmostEqual(whisker.get_bottom()[1], p.axes.c2p(place, low)[1], places=5)
            self.assertAlmostEqual(whisker.get_top()[1], p.axes.c2p(place, high)[1], places=5)
        # A point keeps its height and stays within its level's jitter
        unit = p.axes.c2p(2, 0)[0] - p.axes.c2p(1, 0)[0]
        for row in (0, 50, 179):
            centre = p.points[row].get_center()
            self.assertAlmostEqual(centre[1], p.axes.c2p(1, wage[row])[1], places=5)
            place = 1 + order.index(region[row])
            self.assertLessEqual(abs(centre[0] - p.axes.c2p(place, 0)[0]), 0.2 * unit + 1e-6)
        self.assertIsNone(p.lines)
        again = plot("wage ~ region", self.data)
        np.testing.assert_allclose(again.points[7].get_center(), p.points[7].get_center())
        still = plot("wage ~ region", self.data, jitter=False)
        self.assertAlmostEqual(still.points[0].get_center()[0],
                               still.axes.c2p(1 + order.index(region[0]), 0)[0], places=5)
        means = plot("wage ~ region", self.data, spread="sterr")
        self.assertIn("mean and standard error", means.description)

    def test_a_second_variable_is_colour_with_a_curve_for_each(self):
        p = plot("wage ~ educ + union", self.data, method="lm")
        self.assertEqual([line.key for line in p.lines], [("line", "no"), ("line", "yes")])
        self.assertIsNone(p.line)
        self.assertIsNone(p.bands)    # flexplot: no band where there are groups
        self.assertIsNotNone(plot("wage ~ educ + union", self.data, method="lm", se=True).bands)
        self.assertEqual(sorted(p.fits), [("no",), ("yes",)])
        chosen = self.data["union"] == "yes"
        alone = fit_line(self.data["educ"][chosen], self.data["wage"][chosen])
        self.assertAlmostEqual(p.fits[("yes",)].slope, alone.slope)
        colours = {str(dot.get_fill_color()).upper() for dot in p.points}
        self.assertEqual(len(colours), 2)
        self.assertEqual([entry.key for entry in p.legend],
                         [("legend", "title"), ("legend", "no"), ("legend", "yes")])
        self.assertGreater(p.legend.get_left()[0], p.panels.get_right()[0])

    def test_a_numeric_second_variable_is_binned(self):
        p = plot("wage ~ educ + tenure", self.data)
        self.assertEqual(len(p.lines), 3)
        self.assertRegex(p.lines[0].key[1], r"^[\d.]+-[\d.]+$")
        self.assertEqual(len(plot("wage ~ educ + tenure", self.data, bins=2).lines), 2)

    def test_panels_are_columns_then_rows_on_shared_axes(self):
        p = plot("wage ~ educ | region + union", self.data, width=9, height=5)
        self.assertEqual(len(p.panels), 6)
        self.assertIsNone(p.points)    # reach the parts through the panels
        keys = [panel.key for panel in p.panels]
        self.assertEqual(keys[:3], [("panel", "East", "no"), ("panel", "South", "no"),
                                    ("panel", "West", "no")])
        first, beside, below = p.panels[0], p.panels[1], p.panels[3]
        self.assertGreater(beside.axes.get_left()[0], first.axes.get_right()[0])
        self.assertLess(below.axes.get_top()[1], first.axes.get_bottom()[1])
        self.assertAlmostEqual(beside.axes.get_bottom()[1], first.axes.get_bottom()[1], places=5)
        # One scale for all: a value sits at the same height in every panel
        self.assertAlmostEqual(first.axes.c2p(10, 30)[1], beside.axes.c2p(10, 30)[1], places=5)
        self.assertEqual(sum(len(panel.points) for panel in p.panels), 180)
        chosen = (self.data["region"] == "South") & (self.data["union"] == "yes")
        self.assertEqual(len(p.panels[4].points), int(chosen.sum()))
        self.assertEqual(p.panels[4].line.key, ("line", None, "South", "yes"))
        self.assertEqual([strip.key for strip in p.labels.strips],
                         [("strip", "col", "East"), ("strip", "col", "South"),
                          ("strip", "col", "West"), ("strip", "row", "no"),
                          ("strip", "row", "yes")])
        self.assertIn("in panels by region and union", p.description)

    def test_groups_at_a_categorical_x_are_dodged_and_joined(self):
        p = plot("wage ~ region + union", self.data)
        self.assertEqual([line.key for line in p.lines], [("line", "no"), ("line", "yes")])
        self.assertEqual(len(p.centres), 6)
        no, yes = p.centres[0], p.centres[3]
        self.assertEqual((no.key[1], yes.key[1]), (yes.key[1], no.key[1]))
        self.assertLess(no.get_center()[0], yes.get_center()[0])

    def test_what_is_not_built_or_cannot_be_says_so(self):
        with self.assertRaisesRegex(NotImplementedError, "categorical outcome"):
            plot("region ~ educ", self.data)
        with self.assertRaisesRegex(ValueError, "an x and one more"):
            plot("wage ~ educ + union + region", self.data)
        with self.assertRaisesRegex(ValueError, "appears twice"):
            plot("wage ~ educ | educ", self.data)
        with self.assertRaisesRegex(ValueError, "too many panels"):
            plot("wage ~ educ | region", self.data, width=1.5)
        with self.assertRaisesRegex(ValueError, "method is one of"):
            plot("wage ~ educ", self.data, method="spline")
        with self.assertRaisesRegex(TypeError, "needs the data"):
            plot("wage ~ educ")


class TestModels(unittest.TestCase):
    def setUp(self):
        self.data = _workers()
        self.model = lm("wage ~ educ * union + region + tenure", self.data)

    def test_a_formulas_terms(self):
        self.assertEqual(model_terms("y ~ a*b + c - 1"),
                         ("y", [("a",), ("b",), ("a", "b"), ("c",)], False))
        self.assertEqual(model_terms("y ~ a:b")[1], [("a", "b")])
        self.assertEqual(len(model_terms("y ~ a*b*c")[1]), 7)
        for bad in ("y", "y ~ a +", "y ~ a^2", "2 ~ a"):
            with self.assertRaises(ModelError, msg=bad):
                model_terms(bad)

    def test_lm_is_least_squares_on_the_design_it_names(self):
        d = self.data
        yes = (d["union"] == "yes").astype(float)
        design = np.column_stack([
            np.ones(180), d["educ"], yes, d["educ"] * yes,
            d["region"] == "South", d["region"] == "West", d["tenure"]]).astype(float)
        expected = np.linalg.lstsq(design, d["wage"], rcond=None)[0]
        self.assertEqual(self.model.names, [
            "(Intercept)", "educ", "union[yes]", "educ:union[yes]",
            "region[South]", "region[West]", "tenure"])
        np.testing.assert_allclose(list(self.model.coefficients.values()), expected, rtol=1e-8)
        table = {"educ": [10.0, 10.0], "union": ["no", "yes"],
                 "region": ["East", "West"], "tenure": [5.0, 5.0]}
        np.testing.assert_allclose(
            self.model.predict(table),
            [expected[0] + 10 * expected[1] + 5 * expected[6],
             expected[0] + 10 * (expected[1] + expected[3]) + expected[2]
             + expected[5] + 5 * expected[6]])
        with self.assertRaisesRegex(ModelError, "not fitted with"):
            self.model.predict(dict(table, region=["East", "North"]))

    def test_a_models_lines_are_its_predictions_the_rest_held_still(self):
        p = plot("wage ~ educ + union", self.data, model=self.model)
        self.assertEqual([line.key for line in p.lines], [("line", "no"), ("line", "yes")])
        self.assertEqual(p.fits, {})    # no curve of the plot's own
        self.assertIsNone(p.bands)
        d = self.data
        chosen = d["union"] == "yes"
        low = d["educ"][chosen].min()
        # region is held at its first value and tenure at its mean
        held = {"educ": [low], "union": ["yes"], "region": [d["region"][0]],
                "tenure": [d["tenure"].mean()]}
        expected = p.axes.c2p(low, self.model.predict(held)[0])
        np.testing.assert_allclose(p.lines[1].get_points()[0], expected, atol=1e-5)
        # The interaction shows: the two lines have different slopes
        rise = lambda line: line.get_points()[-1][1] - line.get_points()[0][1]
        self.assertGreater(rise(p.lines[1]), rise(p.lines[0]) * 1.3)

    def test_a_binned_variable_is_predicted_at_its_bins_mean(self):
        p = plot("wage ~ educ | tenure", self.data, model=self.model, width=9)
        cut = binned(variable(self.data, "tenure"))
        line = p.panels[2].line
        d = self.data
        in_bin = cut.codes == 2
        low = d["educ"][in_bin].min()
        held = {"educ": [low], "union": [d["union"][0]], "region": [d["region"][0]],
                "tenure": [cut.centres[2]]}
        np.testing.assert_allclose(
            line.get_points()[0], p.panels[2].axes.c2p(low, self.model.predict(held)[0]),
            atol=1e-5)

    def test_any_function_of_a_table_is_a_model(self):
        p = plot("wage ~ educ", self.data, model=lambda table: 2.0 * np.asarray(table["educ"]))
        np.testing.assert_allclose(
            p.line.get_points()[-1], p.axes.c2p(self.data["educ"].max(),
                                                2 * self.data["educ"].max()), atol=1e-5)
        with self.assertRaisesRegex(TypeError, "cannot predict"):
            plot("wage ~ educ", self.data, model=object())

    def test_a_model_at_a_categorical_x_joins_its_predictions(self):
        p = plot("wage ~ region", self.data, model=self.model)
        self.assertEqual(p.line.key, ("line", None))
        self.assertIsNone(p.centres)
        self.assertEqual(len(p.points), 180)

    def test_a_model_alone_chooses_its_plot(self):
        p = plot(self.model, width=9, height=5)
        # Numbers first, then the categories with the most levels: educ on
        # the axis, tenure and region as panels, union as colour
        self.assertEqual(p.formula.text, "wage ~ educ + union | tenure + region")
        self.assertEqual(len(p.panels), 9)
        self.assertEqual(plot(lm("wage ~ educ", self.data)).formula.text, "wage ~ educ")
        self.assertEqual(plot(lm("wage ~ educ + union", self.data)).formula.text,
                         "wage ~ educ | union")
        with self.assertRaisesRegex(TypeError, "names its outcome"):
            plot(lambda table: table["educ"], self.data)


class TestInAScene(unittest.TestCase):
    def test_a_part_animates_by_name_and_is_checkpointed(self):
        from manimstudio import Scene

        scene = Scene(window=None)
        scene.skip_animations = True
        try:
            p = plot("wage ~ educ", _wages(20))
            scene.add(p)
            scene.play(p.line.animate.set_color(RED), run_time=0.05)
            self.assertEqual(str(p.line.get_color()).upper(), str(RED).upper())
            frozen = scene.get_state().mobjects
            self.assertTrue(any(m is p for m in frozen))
        finally:
            scene.camera.release()


if __name__ == "__main__":
    unittest.main()
