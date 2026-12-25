"""Notebook typography and isolation from the existing Studio defaults."""

from contextvars import Context
from importlib.util import find_spec
import string
import subprocess
import sys
import textwrap
import unittest
from unittest.mock import patch

import numpy as np

import manimcanvas as m
from manimcanvas.mobject.svg.text_backend import use_portable_text
from manimcanvas.mobject.svg.text_mobject import markup_to_svg


class NativeText(unittest.TestCase):
    @unittest.skipUnless(find_spec("manimpango"), "the basic install has no ManimPango")
    def test_two_processes_can_draw_the_same_text(self):
        """Pango writes to a file. It was named by the text, so the first to be
        done removed the other's."""
        import manimpango

        draw = markup_to_svg.__wrapped__.__wrapped__   # past what is kept of it
        native, wanted = manimpango.MarkupUtils.text2svg, draw("one text")
        with patch.object(manimpango.MarkupUtils, "text2svg") as text2svg:
            def meanwhile(**kwargs):
                native(**kwargs)
                text2svg.side_effect = lambda **kwargs: native(**kwargs)
                self.assertEqual(draw("one text"), wanted)

            text2svg.side_effect = meanwhile
            self.assertEqual(draw("one text"), wanted)


class PortableTextTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(m.portable_text())

    def test_outlines_and_holes_survive_the_svg_round_trip(self):
        sample = string.ascii_letters + string.digits + "éñÅΩβσ−×€"
        for font in ("Tinos", "Go Mono"):
            for weight in ("NORMAL", "BOLD"):
                for slant in ("NORMAL", "ITALIC"):
                    with self.subTest(font=font, weight=weight, slant=slant):
                        text = m.Text(sample, font=font, weight=weight, slant=slant)
                        for char, glyph in zip(sample, text, strict=True):
                            paths = glyph.get_subpaths()
                            self.assertTrue(paths, char)
                            for path in paths:
                                np.testing.assert_array_equal(path[0], path[-1], err_msg=char)
                        self.assertEqual(len(text[sample.index("o")].get_subpaths()), 2)
                        self.assertNotIn("<text", text.to_svg())

    def test_accents_escaping_symbols_and_kerning(self):
        self.assertEqual(m.Text("cafe\u0301").to_svg(), m.Text("café").to_svg())
        self.assertEqual(len(m.Text("<&>\"'")), 5)
        self.assertEqual(len(m.Text("β₀ + β₁ × x")), 7)
        # The second character of AV moves left compared to a plain advance.
        pair = m.Text("AV")
        plain = m.Text("AA")
        def advance(text):
            return text[1].get_left()[0] - text[0].get_left()[0]
        self.assertLess(advance(pair), advance(plain) - 0.04)
        self.assertAlmostEqual(m.Text("W", font_size=20).height * 2,
                               m.Text("W", font_size=40).height, places=6)
        self.assertEqual(len(m.Text(" \n ")), 0)

    def test_lines_use_the_configured_alignment_and_spacing(self):
        for alignment, anchor in (("LEFT", 0), ("CENTER", 0.5), ("RIGHT", 1)):
            lines = m.Text("1\n111", alignment=alignment)
            difference = lines[0].get_x() - lines[1].get_x()
            with self.subTest(alignment=alignment):
                self.assertAlmostEqual(difference, (lines[3].get_x() - lines[1].get_x()) * anchor)
        self.assertGreater(m.Text("V\nV", lsh=1).height, m.Text("V\nV").height)

    def test_label_styles_selectors_and_code(self):
        text = m.Text("low & high", t2c={"low": m.RED}, t2w={"high": "BOLD"})
        low = text.get_part_by_text("low")
        self.assertEqual(len(low), 3)
        self.assertTrue(all(g.get_color() == m.RED for g in low))
        self.assertNotEqual(text[-1].get_color(), m.RED)
        markup = m.MarkupText("<b>x</b> <i>x</i> x<sup>2</sup>")
        self.assertEqual(len(markup), 4)
        self.assertLess(markup[-1].height, m.Text("2").height)
        self.assertGreater(markup[-1].get_y(), markup[-2].get_y())
        code = m.Code("iii\nWWW")
        self.assertAlmostEqual(code[2].get_x() - code[0].get_x(),
                               code[5].get_x() - code[3].get_x(), places=6)

    def test_plot_and_number_use_ordinary_mobjects(self):
        plot = m.plot(m.lm("wage ~ years", {"years": range(8), "wage": range(12, 20)}))
        self.assertIsInstance(plot, m.VGroup)
        self.assertTrue(any(isinstance(g, m.Text) for g in plot.labels.get_family()))
        original = plot.to_svg()
        self.assertIn("<path", plot._repr_svg_())
        self.assertEqual(plot.copy().to_svg(), original)
        number = m.DecimalNumber(-10.5, unit=r"^\circ")
        self.assertGreater(number[-1].height, 0)

    def test_brace_preserves_the_cusp_when_stretched(self):
        short = m.Brace(m.Square(side_length=2))
        long = m.Brace(m.Square(side_length=5))
        self.assertAlmostEqual(long.width, 5)
        self.assertAlmostEqual(short.height, long.height)
        self.assertAlmostEqual(short[2].width, long[2].width)

    def test_unsupported_features_do_not_disappear_silently(self):
        with self.assertRaisesRegex(ValueError, "Pango"):
            m.Text("wrap", line_width=1.5)
        with self.assertRaisesRegex(ValueError, "Pango"):
            m.Text("مرحبا")
        with self.assertRaisesRegex(ValueError, "Tinos"):
            m.Text("foo", font="Missing Family")
        with self.assertRaisesRegex(ValueError, "U\\+"):
            m.Text("\U0001F680")


class BackendTests(unittest.TestCase):
    def test_missing_pango_uses_only_the_portable_stack(self):
        script = textwrap.dedent(r"""
            import sys
            from unittest.mock import patch
            sys.modules["manimpango"] = None
            sys.modules["resource"] = None
            import manimcanvas as m
            with patch("subprocess.Popen", side_effect=AssertionError("external tool")):
                p = m.plot("y ~ x", {"x": range(6), "y": range(6)})
                assert "<path" in p._repr_svg_()
                assert "quickjs" not in sys.modules
                assert "<path" in m.MathTex(r"\hat{y} = \beta_0 + \beta_1 x").to_svg()
            forbidden = ("manimcanvas.animation", "manimcanvas.camera", "manimcanvas.scene",
                         "manimcanvas.web", "wgpu", "matplotlib")
            assert not any(mod.startswith(forbidden) for mod in sys.modules)
        """)
        subprocess.run([sys.executable, "-c", script], timeout=30, check=True)

    @unittest.skipUnless(find_spec("manimpango"), "Studio parity needs ManimPango")
    def test_studio_does_not_silently_switch_fonts_or_share_digit_caches(self):
        self.assertFalse(use_portable_text())
        reference = m.Text("Earnings").to_svg()
        native = m.Integer(12)
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with m.portable_text():
                self.assertTrue(use_portable_text())
                self.assertFalse(Context().run(use_portable_text))
                with m.portable_text():
                    portable = m.Integer(12)
                    expected = m.Integer(37).to_svg()
                self.assertTrue(use_portable_text())
                self.assertTrue(portable[0]._portable_text)
                self.assertFalse(native[0]._portable_text)
                raise RuntimeError("stop")
        self.assertFalse(use_portable_text())
        portable.set_value(37)
        self.assertEqual(portable.move_to(m.ORIGIN).to_svg(), expected)
        self.assertEqual(m.Text("Earnings").to_svg(), reference)
        self.assertFalse(m.Integer(37)[0]._portable_text)
        with patch("manimcanvas.mobject.svg.text_mobject.markup_to_svg",
                   side_effect=ValueError("native failure")):
            with self.assertRaisesRegex(ValueError, "native failure"):
                m.Text("No silent fallback")
