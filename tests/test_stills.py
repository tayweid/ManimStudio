"""Stills: mobjects written as SVG with no scene and no renderer
(maniml/stills.py, docs/plot_package_plan.md).

The writer is held to the renderer where the two could part: the path is
the mobject's own points, the stroke width goes through the renderer's
own constant (read here out of the shader), and the order is the
family's z_index order. There is no pixel comparison in the suite: the
development environment has no SVG rasteriser, and one would be a new
dependency.
"""

import ast
import os
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from maniml import (
    BLUE, RED, UP, Circle, Dot, DotCloud, Line, Sphere, Square, Text, VGroup)
from maniml import stills
from maniml.stills import StillError, save_svg, to_svg

REPO_ROOT = Path(__file__).resolve().parents[1]
SVG = "{http://www.w3.org/2000/svg}"


def _parse(svg):
    return ET.fromstring(svg)


def _paths(svg):
    return _parse(svg).findall(f"{SVG}path")


def _numbers(text):
    return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)]


class TestPaths(unittest.TestCase):
    def test_a_path_is_the_mobjects_own_quadratics(self):
        line = Line([-1, 0.5, 0], [2, -1, 0])
        (path,) = _paths(to_svg(line))
        points = line.get_points()
        expected = []
        for point in points:
            expected += [point[0], -point[1]]   # SVG's y runs down
        self.assertEqual(path.get("d").count("Q"), (len(points) - 1) // 2)
        np.testing.assert_allclose(_numbers(path.get("d")), expected, atol=1e-4)
        self.assertEqual(path.get("fill"), "none")

    def test_a_closed_subpath_closes(self):
        (path,) = _paths(to_svg(Circle()))
        self.assertTrue(path.get("d").endswith("Z"))
        self.assertEqual(path.get("d").count("M"), 1)

    def test_each_subpath_starts_its_own(self):
        glyphs = Text("o")   # an outline with a hole: two subpaths, one path
        (path,) = _paths(to_svg(glyphs))
        self.assertEqual(path.get("d").count("M"), 2)
        self.assertEqual(path.get("d").count("Z"), 2)

    def test_stroke_width_is_the_renderers_conversion(self):
        shader = (REPO_ROOT / "maniml/web/static/wgsl/stroke.wgsl").read_text()
        in_shader = float(re.search(
            r"const STROKE_WIDTH_CONVERSION: f32 = ([0-9.]+);", shader).group(1))
        self.assertEqual(stills.STROKE_WIDTH_CONVERSION, in_shader)
        (path,) = _paths(to_svg(Line(stroke_width=6)))
        self.assertAlmostEqual(float(path.get("stroke-width")), 6 * in_shader)

    def test_fill_and_stroke_carry_their_colour_and_opacity(self):
        square = Square(fill_color=BLUE, fill_opacity=0.5,
                        stroke_color=RED, stroke_width=4)
        (path,) = _paths(to_svg(square))
        self.assertEqual(path.get("fill").upper(), str(BLUE).upper())
        self.assertEqual(path.get("fill-opacity"), "0.5")
        self.assertEqual(path.get("stroke").upper(), str(RED).upper())
        self.assertIsNone(path.get("stroke-opacity"))

    def test_what_does_not_show_is_not_written(self):
        hidden = Square(fill_opacity=0, stroke_width=0)
        self.assertEqual(_paths(to_svg(hidden, Line())).__len__(), 1)

    def test_order_is_the_familys_z_index_order(self):
        back = Square(stroke_color=RED)
        front = Square(stroke_color=BLUE)
        strokes = lambda svg: [p.get("stroke").upper() for p in _paths(svg)]
        self.assertEqual(strokes(to_svg(back, front)),
                         [str(RED).upper(), str(BLUE).upper()])
        back.z_index = 2
        self.assertEqual(strokes(to_svg(back, front)),
                         [str(BLUE).upper(), str(RED).upper()])
        inner = VGroup(Square(stroke_color=RED).set_z_index(1), Square(stroke_color=BLUE))
        self.assertEqual(strokes(to_svg(inner)),
                         [str(BLUE).upper(), str(RED).upper()])


class TestPicture(unittest.TestCase):
    def test_the_picture_is_cropped_to_what_is_drawn(self):
        dot = Dot([1, 2, 0], radius=0.5, stroke_width=0)
        root = _parse(to_svg(dot, padding=0.25))
        x, y, width, height = _numbers(root.get("viewBox"))
        np.testing.assert_allclose([x, y, width, height], [0.25, -2.75, 1.5, 1.5], atol=1e-3)
        self.assertAlmostEqual(float(root.get("width")), 1.5 * stills.PIXELS_PER_UNIT, places=2)

    def test_a_frame_is_drawn_about_the_origin(self):
        root = _parse(to_svg(Dot(), frame=(8, 4), background="#102030"))
        np.testing.assert_allclose(_numbers(root.get("viewBox")), [-4, -2, 8, 4])
        self.assertEqual(root.find(f"{SVG}rect").get("fill"), "#102030")

    def test_title_and_description_are_the_svgs_own(self):
        root = _parse(to_svg(Dot(), title="a < b", description="wage & educ"))
        self.assertEqual(root.find(f"{SVG}title").text, "a < b")
        self.assertEqual(root.find(f"{SVG}desc").text, "wage & educ")

    def test_a_dot_cloud_is_circles(self):
        cloud = DotCloud([[0, 0, 0], [1, 1, 0]], radius=0.1, color=RED)
        circles = _parse(to_svg(cloud)).findall(f"{SVG}circle")
        self.assertEqual(len(circles), 2)
        self.assertEqual((circles[1].get("cx"), circles[1].get("cy")), ("1", "-1"))
        self.assertAlmostEqual(float(circles[0].get("r")), 0.1, places=4)

    def test_what_is_not_flat_is_refused_by_name(self):
        with self.assertRaisesRegex(StillError, "is not flat"):
            to_svg(Line([0, 0, 0], [1, 1, 1]))
        with self.assertRaisesRegex(StillError, "cannot draw"):
            to_svg(Sphere())


class TestMobjectMethods(unittest.TestCase):
    def test_a_mobject_saves_and_shows_itself(self):
        group = VGroup(Circle(), Square().shift(UP))
        self.assertEqual(group.to_svg(), to_svg(group))
        self.assertEqual(group._repr_svg_(), to_svg(group))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "figure.svg")
            self.assertEqual(group.save(path), path)
            self.assertEqual(Path(path).read_text(), to_svg(group))
            self.assertEqual(save_svg(path, group, padding=0), path)
            with self.assertRaisesRegex(StillError, "writes .svg"):
                group.save(os.path.join(folder, "figure.png"))

    def test_what_a_still_cannot_draw_keeps_its_repr(self):
        self.assertIsNone(Sphere()._repr_svg_())


class TestImports(unittest.TestCase):
    """The stills and the plots import the object layer only: they are what
    an install without the renderer would run (docs/plot_package_plan.md,
    "Keeping student install open")."""

    ALLOWED = ("maniml.constants", "maniml.mobject", "maniml.utils.color",
               "maniml.plotting", "maniml.stills", "numpy")
    FILES = ["maniml/stills.py"] + sorted(
        str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "maniml/plotting").glob("*.py"))

    def test_only_the_object_layer_is_imported(self):
        import sys

        self.assertGreater(len(self.FILES), 3)
        for name in self.FILES:
            tree = ast.parse((REPO_ROOT / name).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 0, f"{name}: relative import")
                    modules = [node.module]
                else:
                    continue
                for module in modules:
                    top = module.split(".")[0]
                    if top in sys.stdlib_module_names or top == "__future__":
                        continue
                    self.assertTrue(
                        any(module == ok or module.startswith(ok + ".") for ok in self.ALLOWED),
                        f"{name} imports {module}, outside the object layer")

    def test_text_is_made_in_one_place(self):
        for name in self.FILES:
            if name.endswith("plotting/labels.py"):
                continue
            source = (REPO_ROOT / name).read_text()
            self.assertNotIn("text_mobject", source, name)
            self.assertNotIn("manimpango", source, name)


if __name__ == "__main__":
    unittest.main()
