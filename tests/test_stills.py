"""Stills: mobjects written as SVG with no scene and no renderer
(manimstudio/stills.py, docs/plot_package_plan.md).

The writer is held to the renderer where the two could part: the path is
the mobject's own points, the stroke width goes through the renderer's
own constant (read here out of the shader), and the order is the
family's z_index order. TestPixels then draws the same frame both ways,
the still rasterised by resvg (a development dependency, as scipy is for
the statistics) and the renderer's own picture, and holds the two
together.
"""

import ast
import io
import os
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from manimstudio import (
    BLUE, RED, UP, Circle, Dot, DotCloud, Line, Sphere, Square, Text, VGroup)
from manimstudio import stills
from manimstudio.stills import StillError, save_svg, to_svg

try:
    import resvg_py
except ImportError:   # CI's --no-dev jobs
    resvg_py = None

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
        shader = (REPO_ROOT / "manimstudio/web/static/wgsl/stroke.wgsl").read_text()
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


@unittest.skipIf(resvg_py is None, "resvg-py is not installed")
class TestPixels(unittest.TestCase):
    """The still and the renderer's picture of one frame, pixel for pixel.

    The two antialias differently (resvg by coverage, the renderer by 4x
    MSAA and a 2x resolve), so an edge pixel may differ and an interior
    one may not: the frames are held to a small mean difference and to
    few pixels far apart, which a wrong stroke width, a missing fill, a
    flipped axis or a wrong order all break (the second test measures
    the measure).
    """

    WIDTH, HEIGHT = 960, 540
    BACKGROUND = "#1c1c1c"

    def _both(self, *mobjects):
        from PIL import Image

        from manimstudio import FRAME_HEIGHT, FRAME_WIDTH
        from manimstudio.camera.camera import Camera

        camera = Camera(resolution=(self.WIDTH, self.HEIGHT),
                        background_color=self.BACKGROUND)
        try:
            camera.capture(*mobjects)
            rendered = np.asarray(camera.get_image().convert("RGB"), dtype=float)
        finally:
            camera.release()
        svg = to_svg(*mobjects, frame=(FRAME_WIDTH, FRAME_HEIGHT),
                     background=self.BACKGROUND)
        png = bytes(resvg_py.svg_to_bytes(svg_string=svg, width=self.WIDTH))
        # The frame's width is not a round number of units, so the height
        # resvg derives can round up a row
        still = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"),
                           dtype=float)[:self.HEIGHT]
        self.assertEqual(still.shape, rendered.shape)
        return rendered, still

    def _assert_same_picture(self, rendered, still, mean=1.5, far=0.004):
        difference = np.abs(rendered - still).max(axis=2)
        self.assertLess(difference.mean(), mean)
        self.assertLess((difference > 96).mean(), far)

    def test_shapes_strokes_and_fills(self):
        from manimstudio import DOWN, LEFT, RIGHT, YELLOW, Triangle

        shapes = VGroup(
            Circle(stroke_color=RED, stroke_width=8),
            Square(fill_color=BLUE, fill_opacity=0.6, stroke_color=YELLOW,
                   stroke_width=4).shift(3 * LEFT),
            Triangle(fill_color=RED, fill_opacity=1, stroke_width=0).shift(3 * RIGHT),
            Line(4 * LEFT + 2 * DOWN, 4 * RIGHT + 2.5 * DOWN, stroke_width=2),
            VGroup(*(Dot([x, 2.5, 0], radius=0.08) for x in np.linspace(-5, 5, 21))),
        )
        self._assert_same_picture(*self._both(shapes))

    def test_what_is_wrong_is_far_apart(self):
        # The measure itself: a stroke twice as wide is not the same picture
        thin = Circle(stroke_width=8).scale(2)
        rendered, _ = self._both(thin)
        _, wide = self._both(Circle(stroke_width=16).scale(2))
        difference = np.abs(rendered - wide).max(axis=2)
        self.assertGreater((difference > 96).mean(), 0.008)

    def test_order_and_overlap(self):
        from manimstudio import GREEN

        back = Square(fill_color=RED, fill_opacity=1, stroke_width=0).scale(1.5)
        front = Circle(fill_color=GREEN, fill_opacity=1, stroke_width=0).shift(UP)
        translucent = Square(fill_color=BLUE, fill_opacity=0.5, stroke_width=6).shift(0.8 * UP + [1, 0, 0])
        # One family, so the order is the family's: Camera.capture draws
        # its arguments as given, and it is the scene that sorts top-level
        # mobjects by z_index
        group = VGroup(back, front, translucent)
        self._assert_same_picture(*self._both(group))
        before, _ = self._both(group)
        back.z_index = 3
        rendered, still = self._both(group)
        self._assert_same_picture(rendered, still)
        self.assertGreater(np.abs(rendered - before).mean(), 2.0)

    def test_a_plot_with_its_text(self):
        from manimstudio.plotting import plot

        rng = np.random.default_rng(3)
        educ = rng.uniform(8, 20, 80)
        data = {"educ": educ, "wage": 2 + 1.4 * educ + rng.normal(0, 3, 80)}
        self._assert_same_picture(*self._both(plot("wage ~ educ", data)))

    def test_portable_labels_keep_their_geometry_through_write(self):
        import manimstudio as m
        import manimstudio.animation as anim

        with m.portable_text():
            group = VGroup(
                Text("Wages and years of education", font_size=40),
                m.MathTex(r"\hat{y}_i = \beta_0 + \beta_1 x_i", t2c={r"\beta_1": BLUE}),
            ).arrange(m.DOWN)
        svg = group._repr_svg_()
        frame, still = self._both(group)
        self._assert_same_picture(frame, still)
        write = anim.Write(group)
        write.begin()
        write.interpolate(0.5)
        middle, _ = self._both(group)
        self.assertFalse(np.array_equal(middle, frame))
        write.finish()
        final, _ = self._both(group)
        np.testing.assert_array_equal(frame, final)
        self.assertEqual(group._repr_svg_(), svg)


class TestMobjectMethods(unittest.TestCase):
    def test_a_mobject_saves_and_shows_itself(self):
        group = VGroup(Circle(), Square().shift(UP))
        self.assertEqual(group.to_svg(), to_svg(group))
        from manimstudio import config
        self.assertEqual(group._repr_svg_(), to_svg(group, background=config.background_color))
        self.assertIsNotNone(_parse(group._repr_svg_()).find(SVG + "rect"))
        self.assertIsNone(_parse(group.to_svg()).find(SVG + "rect"))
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

    ALLOWED = ("manimstudio.constants", "manimstudio.mobject", "manimstudio.utils.color",
               "manimstudio.plotting", "manimstudio.stills", "numpy")
    FILES = ["manimstudio/stills.py"] + sorted(
        str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "manimstudio/plotting").glob("*.py"))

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
