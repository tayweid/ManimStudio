"""Notebook math is vector geometry on the same Tex and MathTex classes."""

import subprocess
import sys
import textwrap
import unittest
from string import ascii_letters, digits
from unittest.mock import patch

import numpy as np

import manimstudio as m
from manimstudio.mobject.svg.text_backend import use_portable_math


class StudioMathTests(unittest.TestCase):
    def test_a_portable_preview_does_not_change_studio_equations(self):
        if use_portable_math():
            self.skipTest("Studio LaTeX tools unavailable")
        source = r"\hat{y}_i=\beta_0+\beta_1 x_i"
        before = m.MathTex(source, isolate=r"\beta_1")
        with m.portable_text():
            preview = m.MathTex(source, isolate=r"\beta_1")
        self.assertTrue(preview._portable_math)
        self.assertFalse(before._portable_math)
        after = m.MathTex(source, isolate=r"\beta_1")
        self.assertFalse(after._portable_math)
        self.assertEqual(before.labels, after.labels)
        np.testing.assert_array_equal(before.get_all_points(), after.get_all_points())
        self.assertEqual(before.to_svg(), after.to_svg())
        # A real LaTeX failure must never silently switch an existing scene's font.
        with patch("manimstudio.mobject.svg.tex_mobject.latex_to_svg",
                   side_effect=ValueError("native failure")):
            with self.assertRaisesRegex(ValueError, "native failure"):
                m.MathTex(source)


class PortableMathTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(m.portable_text())

    def test_regression_equation_preserves_selections_and_colors(self):
        formula = (
            r"\hat{\beta}_1 = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}"
            r"{\sum_i (x_i - \bar{x})^2}"
        )
        equation = m.MathTex(formula, isolate=r"\beta", t2c={"x": m.RED})
        self.assertEqual(equation.get_tex(), formula)
        self.assertEqual(len(equation.get_part_by_tex(r"\beta")), 1)
        xs = equation.get_parts_by_tex("x")
        self.assertEqual(len(xs), 4)
        self.assertTrue(all(len(x) == 1 and x[0].get_color() == m.RED for x in xs))
        self.assertNotEqual(equation.get_part_by_tex(r"\beta")[0].get_color(), m.RED)
        np.testing.assert_array_equal(
            equation.get_all_points(), m.MathTex(formula).get_all_points()
        )
        self.assertIn("<path", equation._repr_svg_())
        self.assertNotIn("<text", equation.to_svg())
        double = equation.copy().scale(2)
        self.assertAlmostEqual(double.width, 2 * equation.width, places=5)

    def test_repeated_glyphs_and_rule_in_writing_order(self):
        fraction = m.MathTex(r"\frac{x}{x}")
        numerator, bar, denominator = fraction
        self.assertGreater(numerator.get_bottom()[1], bar.get_top()[1])
        self.assertLess(denominator.get_top()[1], bar.get_bottom()[1])
        self.assertGreater(bar.width, bar.height)
        self.assertNotIn("<use", fraction.svg_string)
        self.assertNotIn("<symbol", fraction.svg_string)

    def test_mathjax_state_belongs_to_one_equation(self):
        # The JS runtime is reused, the TeX definitions must not be.
        from manimstudio.mobject.svg.portable_math import _mathjax

        red = r"\color{red}x"
        reference = _mathjax(red, True)
        blue = _mathjax(r"\definecolor{red}{rgb}{0,0,1}" + red, True)
        self.assertNotEqual(reference, blue)
        self.assertEqual(_mathjax(red, True), reference)

    def test_stretched_overline_fits_its_contents(self):
        eq = m.MathTex(r"\overline{abcdefg}")
        rule, letters = eq[0], eq[1:]
        self.assertGreater(rule.get_bottom()[1], letters.get_top()[1])
        self.assertLess(abs(rule.width - letters.width), 0.05)

    def test_highlighted_estimate_uses_the_original_accent_and_subscript(self):
        slope = r"\hat{\beta}_1"
        model = r"\hat{y}_i = \hat{\beta}_0 + " + slope + " x_i"
        original = m.MathTex(model)
        color = m.MathTex(model, t2c={slope: m.YELLOW})
        np.testing.assert_array_equal(color.get_all_points(), original.get_all_points())
        parts = color.get_part_by_tex(slope)
        self.assertEqual(len(parts), 3)
        self.assertGreater(parts[0].get_y(), parts[1].get_y())
        self.assertLess(parts[2].get_y(), parts[1].get_y())
        self.assertTrue(all(g.get_color() == m.YELLOW for g in parts))
        self.assertEqual(len(original.get_part_by_tex(slope)), 3)

    def test_fraction_uses_side_limits_and_keeps_display_sums_large(self):
        display = m.MathTex(r"\sum_i x_i")
        fraction = m.MathTex(r"\frac{\sum_i x_i}{n}")
        self.assertGreater(display[0].height, fraction[0].height)
        self.assertLess(display[1].get_top()[1], display[0].get_bottom()[1])
        self.assertGreater(fraction[1].get_x(), fraction[0].get_right()[0])
        self.assertGreater(fraction[1].get_top()[1], fraction[0].get_bottom()[1])

    def test_unisolated_terms_use_original_glyphs_in_drawing_order(self):
        examples = (
            (r"\frac{a}{b}", "a", [0]),
            (r"\hat{y}_i", "y", [1]),
            (r"\sqrt{x}", "x", [2]),
            (r"x_i^2+x_j^3", "i", [2]),
            (r"\sum_{i=1}^n x_i", "i", [2, 6]),
            (r"\sum_{i=1}^n x_i", r"\sum", [1]),
            (r"\sum^n x", r"\sum", [1]),
            (r"\begin{pmatrix}a&b\\ c&d\end{pmatrix}", "a", [1]),
        )
        for formula, key, indices in examples:
            with self.subTest(formula=formula):
                eq = m.MathTex(formula).scale(2).shift(m.LEFT)
                original = eq.get_all_points().copy()
                selected = eq.get_parts_by_tex(key).family_members_with_points()
                self.assertEqual(selected, [eq[i] for i in indices])
                np.testing.assert_array_equal(eq.get_all_points(), original)
                self.assertFalse(any(eq.labels))

    def test_bare_alignment_matches_explicit_aligned(self):
        lines = r"y &= a + b x \\ z &= c"
        bare = m.MathTex(lines)
        explicit = m.MathTex(r"\begin{aligned}" + lines + r"\end{aligned}")
        np.testing.assert_array_equal(bare.get_all_points(), explicit.get_all_points())
        first, second = bare.get_parts_by_tex("=")
        self.assertAlmostEqual(first.get_x(), second.get_x(), places=5)

    def test_augmented_matrix_rule_sits_between_columns(self):
        formula = r"\left[\begin{array}{cc|c}1&22&5\\3&4&6\end{array}\right]"
        eq = m.MathTex(formula, isolate=["22", "5"])
        rule, = [part for part in eq if isinstance(part, m.Rectangle)]
        self.assertLess(eq["22"].get_right()[0], rule.get_left()[0])
        self.assertLess(rule.get_right()[0], eq["5"].get_left()[0])
        self.assertGreater(rule.height, 2 * eq["5"].height)
        # MathJax uses the full array row height, including the cell padding.
        self.assertAlmostEqual(rule.get_y(), eq[0].get_y(), places=5)
        self.assertLess(abs(rule.height - eq[0].height), 0.2 * eq[0].height)
        double = m.MathTex(r"\begin{array}{c||c}x&y\end{array}")
        rules = [part for part in double if isinstance(part, m.Rectangle)]
        self.assertEqual(len(rules), 2)
        self.assertLess(rules[0].get_right()[0], rules[1].get_left()[0])

    def test_winding_reversal_preserves_closed_glyphs(self):
        # Some TeX outlines have an implicit close before an interior contour.
        for cls in (m.MathTex, m.Tex):
            label = cls(ascii_letters + digits)
            for letter, glyph in zip(ascii_letters + digits, label, strict=True):
                with self.subTest(mode=cls.__name__, letter=letter):
                    paths = glyph.get_subpaths()
                    self.assertTrue(paths)
                    for path in paths:
                        np.testing.assert_allclose(path[0], path[-1])

    def test_mixed_inline_math_and_prose(self):
        label = m.Tex("Wage", r"$x_i$", tex_to_color_map={"Wage": m.GREEN})
        self.assertEqual(len(label), 6)
        self.assertEqual(len(label.get_part_by_tex("$x_i$")), 2)
        self.assertEqual(label.get_part_by_tex("Wage")[0].get_color(), m.GREEN)
        self.assertLess(label[-1].width, label[-2].width)
        self.assertLess(label[-1].get_y(), label[-2].get_y())
        self.assertEqual(len(m.Tex(r"\$5 \& 7\%")), 5)
        self.assertEqual(len(m.Tex("")), 0)
        self.assertEqual(len(m.MathTex("")), 0)

    def test_unlabelled_svg_retains_isolated_glyphs(self):
        formula = r"\sqrt{x} + x"
        m.MathTex(formula)  # Cache the unmarked formula first.
        eq = m.MathTex(formula, isolate="x", use_labelled_svg=False)
        self.assertEqual(len(eq.get_parts_by_tex("x")), 2)
        self.assertEqual(len(eq), 5)
        self.assertFalse(any(m.MathTex(formula).labels))

    def test_matrix_brackets_surround_the_entries(self):
        matrix = m.Matrix([[1, 2], [3, 4]])
        left, right = matrix.get_brackets()
        entries = matrix.get_entries()
        self.assertLess(left.get_right()[0], entries.get_left()[0])
        self.assertGreater(right.get_left()[0], entries.get_right()[0])
        self.assertGreater(left.height, entries.height)

    def test_unsupported_input_gets_an_actionable_error(self):
        for kwargs in (
            {"additional_preamble": r"\usepackage{physics}"},
            {"template": "ctex"},
            {"alignment": r"\raggedleft"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "LaTeX"):
                m.MathTex("x", **kwargs)
        for expr in (r"\someunknowncommand{x}", r"\frac{x}", r"\begin{foo}x\end{foo}"):
            with self.subTest(expr=expr), self.assertRaisesRegex(ValueError, "LaTeX"):
                m.MathTex(expr)
        with self.assertRaisesRegex(ValueError, "paired"):
            m.Tex("Cost $x")
        with self.assertRaisesRegex(ValueError, "inline math"):
            m.Tex(r"\beta")
        with self.assertRaisesRegex(ValueError, "complete LaTeX terms"):
            m.MathTex(r"\text{Wage}").get_part_by_tex("Wage")

    def test_no_external_tools_and_lazy_math_import(self):
        script = textwrap.dedent(r"""
            import sys
            from unittest.mock import patch
            import manimstudio as m

            cls = m.MathTex
            assert "quickjs" not in sys.modules
            with patch.dict(sys.modules, {"quickjs": None}), m.portable_text():
                try:
                    cls("x")
                except ImportError as exc:
                    assert "quickjs-ng" in str(exc), str(exc)
                else:
                    raise AssertionError("expected a missing binding hint")
            with patch("subprocess.Popen", side_effect=AssertionError("external tool")):
                with m.portable_text():
                    eq = cls(r"y_i=\beta_0 + \beta_1 x_i + \varepsilon_i")
                    assert "<path" in eq.to_svg()
                with patch("shutil.which", return_value=None):
                    assert "<path" in m.Tex(r"Cost $\sqrt{x}$").to_svg()
            assert "quickjs" in sys.modules
            forbidden = ("manimpango", "manimstudio.animation", "manimstudio.scene", "wgpu", "matplotlib")
            assert not any(name.startswith(forbidden) for name in sys.modules)
        """)
        subprocess.run([sys.executable, "-c", script], check=True, timeout=30)
