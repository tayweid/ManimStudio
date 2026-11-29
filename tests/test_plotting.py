"""plot(): statistical pictures as mobjects (maniml/plotting/,
docs/plot_package_plan.md).

The statistics are numpy's alone and held to scipy's numbers here, as
tests/test_trimmed_dependencies.py holds maniml's other replacements;
scipy is a development dependency and never the package's.
"""

import unittest

import numpy as np

import maniml
from maniml import RED, RIGHT, Scene, VGroup, VMobject
from maniml.plotting import plot
from maniml.plotting.formula import FormulaError, parse
from maniml.plotting.labels import number
from maniml.plotting.plot import column
from maniml.plotting.stats import fit_line, nice_ticks, t_cdf, t_quantile

try:
    from scipy import stats as scipy_stats
except ImportError:   # CI's --no-dev jobs: the known values below still hold
    scipy_stats = None


def _wages(n=60, seed=3):
    rng = np.random.default_rng(seed)
    educ = rng.uniform(8, 20, n)
    return {"educ": educ, "wage": 2 + 1.4 * educ + rng.normal(0, 3, n)}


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


class TestPlot(unittest.TestCase):
    def setUp(self):
        self.data = _wages()
        self.plot = plot("wage ~ educ", self.data)

    def test_it_is_a_group_of_ordinary_mobjects(self):
        p = self.plot
        self.assertIsInstance(p, VGroup)
        self.assertIsInstance(p.axes, maniml.Axes)
        self.assertIsInstance(p.line, maniml.Line)
        self.assertEqual(len(p.points), 60)
        self.assertTrue(all(isinstance(dot, maniml.Dot) for dot in p.points))
        self.assertIsInstance(p.band, VMobject)
        np.testing.assert_allclose(p.get_center(), 0, atol=1e-6)

    def test_points_sit_where_the_axes_put_the_data(self):
        p = self.plot
        for row in (0, 17, 59):
            expected = p.axes.c2p(self.data["educ"][row], self.data["wage"][row])
            np.testing.assert_allclose(p.points[row].get_center(), expected, atol=1e-6)
        fit = p.fit
        low = self.data["educ"].min()
        np.testing.assert_allclose(
            p.line.get_start(), p.axes.c2p(low, fit.predict(low)), atol=1e-6)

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
        p = plot("wage ~ educ", data)
        self.assertEqual([dot.key for dot in p.points[:3]],
                         [("point", 0), ("point", 2), ("point", 3)])
        self.assertEqual(p.fit.n, 59)

    def test_it_positions_and_copies_as_a_mobject_does(self):
        p = self.plot
        other = plot("wage ~ educ", self.data, width=3, height=2, level=None)
        self.assertIsNone(other.band)
        other.next_to(p, RIGHT)
        self.assertGreater(other.get_left()[0], p.get_right()[0])
        twin = p.copy()
        self.assertIsNot(twin.line, p.line)
        self.assertTrue(any(twin.line is member for member in twin.submobjects))
        twin.line.set_color(RED)
        self.assertNotEqual(twin.line.get_color(), p.line.get_color())

    def test_it_saves_a_still_that_describes_itself(self):
        svg = self.plot.to_svg()
        self.assertIn("<title>wage ~ educ</title>", svg)
        self.assertIn("Scatter plot of wage against educ, 60 points", svg)
        self.assertEqual(self.plot._repr_svg_(), svg)

    def test_any_table_that_gives_a_column_by_name_serves(self):
        table = np.zeros(60, dtype=[("educ", float), ("wage", float)])
        table["educ"], table["wage"] = self.data["educ"], self.data["wage"]
        from_table = plot("wage ~ educ", table)
        np.testing.assert_allclose(from_table.line.get_points(), self.plot.line.get_points())
        with self.assertRaisesRegex(KeyError, "no column 'tenure'.*educ, wage"):
            column(self.data, "tenure")

    def test_the_cases_not_built_yet_say_so(self):
        for formula in ("wage ~ 1", "wage ~ educ + union", "wage ~ educ | region"):
            with self.assertRaisesRegex(NotImplementedError, "only 'y ~ x'"):
                plot(formula, self.data)
        with self.assertRaisesRegex(NotImplementedError, "not numeric"):
            plot("wage ~ region", {"wage": [1.0, 2.0], "region": ["a", "b"]})

    def test_it_is_maniml_plot(self):
        self.assertIs(maniml.plot, plot)


class TestInAScene(unittest.TestCase):
    def test_a_part_animates_by_name_and_is_checkpointed(self):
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
