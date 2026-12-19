"""Notebook math is vector geometry on the same Tex and MathTex classes."""

import subprocess
import sys
import textwrap
import unittest
from string import ascii_letters, digits

import numpy as np

import manims as m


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

    def test_fraction_geometry_and_svg_symbols(self):
        import ziamath

        # ZiaMath's global SVG mode belongs to the notebook user. In either
        # mode the repeated glyph has to appear exactly twice, plus one bar.
        self.addCleanup(setattr, ziamath.config, "svg2", ziamath.config.svg2)
        for mode, letter in ((True, "x"), (False, "y")):
            with self.subTest(svg2=mode):
                ziamath.config.svg2 = mode
                fraction = m.MathTex(r"\frac{%s}{%s}" % (letter, letter))
                self.assertEqual(ziamath.config.svg2, mode)
                self.assertEqual(len(fraction), 3)
                numerator, denominator, bar = fraction
                self.assertGreater(numerator.get_bottom()[1], bar.get_top()[1])
                self.assertLess(denominator.get_top()[1], bar.get_bottom()[1])
                self.assertGreater(bar.width, bar.height)
                self.assertNotIn("<symbol", fraction.svg_string)

    def test_winding_reversal_preserves_closed_glyphs(self):
        # STIX uses a degenerate quadratic in y, h, i and many other glyphs.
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

    def test_no_external_tools_and_lazy_math_import(self):
        script = textwrap.dedent(r"""
            import sys
            from unittest.mock import patch
            import manims as m

            cls = m.MathTex
            assert "ziamath" not in sys.modules
            with patch("subprocess.Popen", side_effect=AssertionError("external tool")):
                with m.portable_text():
                    eq = cls(r"y_i=\beta_0 + \beta_1 x_i + \varepsilon_i")
                    assert "<path" in eq.to_svg()
                with patch("shutil.which", return_value=None):
                    assert "<path" in m.Tex(r"Cost $\sqrt{x}$").to_svg()
            assert "ziamath" in sys.modules
            forbidden = ("manimpango", "manims.animation", "manims.scene", "wgpu", "matplotlib")
            assert not any(name.startswith(forbidden) for name in sys.modules)
        """)
        subprocess.run([sys.executable, "-c", script], check=True, timeout=30)
