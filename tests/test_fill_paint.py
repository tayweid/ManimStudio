"""Independent source-space paint checks; no coverage or mesh implementation oracle.

The field is the package's, whatever fills under it: its scenes are drawn here
from a path's curves, and over a mesh of the reference (tests/phase_a) where
the mesh is what must not change with the paint."""

import unittest
import os
from unittest.mock import patch

import numpy as np
from scipy.interpolate import RBFInterpolator

from manimcanvas.constants import BLUE, GREEN, RED
from manimcanvas.mobject.geometry import Circle, RegularPolygon, Square
from manimcanvas.web.fill_paint import (
    MAX_PAINT_SAMPLES, PAINT_EPSILON, TessellationError, TessellationLimitError, build_paint, evaluate_paint,
)
from manimcanvas.web.generated_geometry import serialize_generated_frame
from manimcanvas.web.geometry import GeometryCache, parse_geometry_message, serialize_scene
from manimcanvas.web.triangle_scene import LeafCache, prepare_triangle_frame
from tests import phase_a
from tests.phase_a import requires_lyon
from tests.renderer_fixtures import build_scene

# Writes into public arrays directly to prove the byte comparison sees it:
# the MANIMS_RENDER_CACHE=bytes policy (see tests/test_render_cache_revision.py).
bytes_policy = patch.dict(os.environ, {"MANIMS_RENDER_CACHE": "bytes"})


def shader_paint(words, point):
    """A field's colour at ``point`` as source_paint reads it from the words
    a driver is sent (static/wgsl/paint_field.wgsl), in float64."""
    paint = words.reshape(-1, 4).astype(float)
    local = (point - paint[0, :3]) / paint[0, 3]
    x, y = local @ paint[1, :3], local @ paint[2, :3]
    nodes, values = paint[6::2, :2], paint[7::2]
    squared = ((nodes - (x, y)) ** 2).sum(axis=1)
    if paint[2, 3]:
        weights = 1 / np.maximum(squared, 1e-20)
        return np.clip(weights @ values / weights.sum(), 0, 1)
    weights = .5 * squared * np.log(np.maximum(squared, 1e-20))
    return np.clip(paint[3] + x * paint[4] + y * paint[5] + weights @ values, 0, 1)


class FillPaint(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[-1., -1., 0], [1., -1., 0], [1., 1., 0],
                                [-1., 1., 0], [0., 0., 0]])
        self.colors = np.array([[1., 0, 0, .2], [0, 1., 0, .4], [0, 0, 1., .8],
                                [1., 1., 0, 1.], [.2, .4, .6, .7]])

    def test_affine_field_is_exact_at_interior_and_outside_samples(self):
        colors = np.column_stack((.5 + self.points[:, 0] / 4,
                                  .5 + self.points[:, 1] / 4,
                                  np.full(5, .2), np.full(5, .6)))
        field = build_paint(self.points, colors)
        self.assertEqual(len(field.data), 6)
        probes = np.array([[.25, -.75, 0], [1.5, 1.5, 0], [0, 0, 0], [3, -3, 0]])
        expected = np.column_stack((.5 + probes[:, 0] / 4, .5 + probes[:, 1] / 4,
                                    np.full(4, .2), np.full(4, .6)))
        # The last is far enough out to leave the colours there are.
        np.testing.assert_allclose(evaluate_paint(field, probes), np.clip(expected, 0, 1), atol=2e-7)
        # Colours within a quarter of PAINT_EPSILON of affine are taken for it,
        # and no others: the middle's, off the corners' plane by d, leaves a
        # residual of .8 d.
        for off, words in ((.31 * PAINT_EPSILON, 6), (.32 * PAINT_EPSILON, 16)):
            nearly = colors.copy()
            nearly[4, 2] += off
            field = build_paint(self.points, nearly)
            self.assertEqual(len(field.data), words)
            np.testing.assert_allclose(evaluate_paint(field, self.points), nearly, atol=PAINT_EPSILON / 4)

    def test_nonaffine_matches_independent_scipy_spline(self):
        # The square's coefficients are alike at opposite corners, which would
        # hide a sample taken for the one across from it.
        uneven = self.points.copy()
        uneven[2, :2] = 1.4, .6
        for name, points in (("square", self.points), ("uneven", uneven)):
            with self.subTest(points=name):
                field = build_paint(points, self.colors)
                self.assertEqual(field.data[2, 3], 0)
                probes = np.random.default_rng(91).uniform(-1, 1, (571, 3))
                probes[:, 2] = 0
                reference = RBFInterpolator(points[:, :2], self.colors,
                                            kernel="thin_plate_spline", degree=1)
                np.testing.assert_allclose(evaluate_paint(field, probes),
                                           np.clip(reference(probes[:, :2]), 0, 1), atol=3e-6)
                np.testing.assert_allclose(evaluate_paint(field, points), self.colors,
                                           atol=PAINT_EPSILON)

    def test_a_color_out_of_range_is_the_nearest_there_is(self):
        colors = 3 * self.colors - 1
        np.testing.assert_array_equal(build_paint(self.points, colors).data,
                                      build_paint(self.points, np.clip(colors, 0, 1)).data)

    def test_the_words_say_to_the_shader_what_the_field_is(self):
        affine = np.column_stack((self.points[:, :2] / 4 + .5, np.full((5, 2), .3)))
        spline, affine = build_paint(self.points, self.colors), build_paint(self.points, affine)
        with patch("manimcanvas.web.fill_paint.MAX_SPLINE_SAMPLES", 3):
            positive = build_paint(self.points, self.colors)
        probes = np.random.default_rng(3).uniform(-2, 2, (40, 3))
        for name, field, length in (("affine", affine, 24), ("spline", spline, 64), ("positive", positive, 64)):
            with self.subTest(field=name):
                self.assertEqual(field.wire().shape, (length,))
                np.testing.assert_allclose(evaluate_paint(field, probes),
                                           [shader_paint(field.wire(), probe) for probe in probes], atol=3e-6)

    def test_affine_transform_preserves_paint_under_rigid_motion_and_scale(self):
        from scipy.spatial.transform import Rotation
        transform = Rotation.from_euler("xyz", [17, 43, -21], degrees=True).as_matrix()
        original = build_paint(self.points, self.colors)
        probes = np.array([[.2, -.3, 0], [-.7, .4, 0], [.8, .1, 0]])
        for scale, shift in ((2.7, [3, -2, 1]), (.004, [0, 0, 0])):
            with self.subTest(scale=scale):
                moved = build_paint(self.points @ transform.T * scale + shift, self.colors)
                self.assertEqual(moved.data[2, 3], 0)
                np.testing.assert_allclose(evaluate_paint(original, probes),
                                           evaluate_paint(moved, probes @ transform.T * scale + shift),
                                           atol=3e-6)

    def test_duplicate_positions_have_one_deterministic_mean(self):
        points = np.concatenate((self.points, self.points[:1]))
        colors = np.concatenate((self.colors, [[0., 0, 1., .8]]))
        field = build_paint(points, colors)
        np.testing.assert_allclose(evaluate_paint(field, points[:1]), [[.5, 0, .5, .5]], atol=2e-6)
        order = np.array([5, 3, 1, 4, 0, 2])
        reordered = build_paint(points[order], colors[order])
        np.testing.assert_allclose(evaluate_paint(reordered, points), evaluate_paint(field, points), atol=2e-6)

    def test_positive_fallback_preserves_samples_and_color_range(self):
        with patch("manimcanvas.web.fill_paint.MAX_SPLINE_SAMPLES", 3):
            field = build_paint(self.points, self.colors)
        self.assertEqual(field.data[2, 3], 1)
        with patch("manimcanvas.web.fill_paint.MAX_SPLINE_SAMPLES", 5):
            self.assertEqual(build_paint(self.points, self.colors).data[2, 3], 0, "as many as a spline may have")
        np.testing.assert_allclose(evaluate_paint(field, self.points), self.colors, atol=2e-6)
        probes = np.random.default_rng(4).uniform(-20, 20, (500, 3))
        values = evaluate_paint(field, probes)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue((values >= self.colors.min(axis=0) - 1e-6).all())
        self.assertTrue((values <= self.colors.max(axis=0) + 1e-6).all())

    def test_samples_no_spline_can_carry_are_interpolated_between(self):
        # Two samples a thousandth apart with colours to match nothing ask the
        # spline for coefficients float32 cannot draw with, and points on one
        # line leave it no plane to fit. Either way the samples keep their
        # colours and the rest stays within them.
        crowded = np.concatenate((self.points, self.points[:1] + [1e-3, 0, 0]))
        line = np.column_stack((np.linspace(-1, 1, 5), np.zeros((5, 2))))
        for name, points, colors in (("crowded", crowded, np.concatenate((self.colors, 1 - self.colors[:1]))),
                                     ("one line", line, self.colors)):
            with self.subTest(points=name):
                field = build_paint(points, colors)
                self.assertEqual((field.data[1, 3], field.data[2, 3]), (len(points), 1))
                np.testing.assert_allclose(evaluate_paint(field, points), colors, atol=2e-6)
                values = evaluate_paint(field, np.random.default_rng(4).uniform(-3, 3, (700, 3)))
                self.assertTrue(np.isfinite(values).all())
                self.assertTrue((values >= colors.min(axis=0) - 1e-6).all())
                self.assertTrue((values <= colors.max(axis=0) + 1e-6).all())
        # Nor is the user's path refused where the solve itself fails.
        with patch("manimcanvas.web.fill_paint.np.linalg.solve", side_effect=np.linalg.LinAlgError):
            field = build_paint(self.points, self.colors)
        self.assertEqual((field.data[1, 3], field.data[2, 3]), (5, 1))
        np.testing.assert_allclose(evaluate_paint(field, self.points), self.colors, atol=2e-6)

    def test_up_to_three_points_and_points_in_one_place_have_an_affine_field(self):
        # Three keep their colours in any plane, two along the line between
        # them, and what is all in one place is its colours' mean everywhere.
        corners = np.array([[1., 0, 0], [0, 1, 0], [0, 0, 1]])
        upright = np.array([[-1., 0, 0], [1, 0, 0], [0, 0, 1]])
        for name, points, probes, expected in (
                *((name, points, np.concatenate((points, [points.mean(axis=0)])),
                   [*self.colors[:3], self.colors[:3].mean(axis=0)])
                  for name, points in (("three", corners), ("three seen edge-on", upright))),
                ("two", self.points[:2], [[-1, -1, 0], [0, -1, 0], [1, -1, 0]],
                 [self.colors[0], self.colors[:2].mean(axis=0), self.colors[1]]),
                ("one", self.points[:1], [[-1, -1, 0], [-.9, -1, 0]], self.colors[[0, 0]]),
                ("one place", np.repeat(self.points[:1], 5, axis=0), [[-1, -1, 0], [-.9, -1, 0]],
                 np.tile(self.colors.mean(axis=0), (2, 1)))):
            with self.subTest(points=name):
                field = build_paint(points, self.colors[:len(points)])
                self.assertEqual(len(field.data), 6)
                np.testing.assert_allclose(evaluate_paint(field, probes), expected, atol=2e-6)

    def test_source_and_output_are_immutable_and_invalid_input_is_bounded(self):
        points, colors = self.points.copy(), self.colors.copy()
        field = build_paint(points, colors)
        with self.assertRaises(ValueError):
            field.data.setflags(write=True)
        self.assertIs(field.wire(), field.wire())
        self.assertTrue(np.shares_memory(field.data, field.wire()))
        with self.assertRaises(ValueError):
            field.wire().setflags(write=True)
        np.testing.assert_array_equal(points, self.points)
        np.testing.assert_array_equal(colors, self.colors)
        for p, c in ((points, colors[:1]), (points * np.nan, colors), (points, np.full_like(colors, np.inf)),
                     (points[:, :2], colors), (points, colors[:, :3]), (points[:0], colors[:0])):
            with self.subTest(), self.assertRaises(TessellationError):
                build_paint(p, c)
        with patch("manimcanvas.web.fill_paint.MAX_PAINT_SAMPLES", 4), self.assertRaises(TessellationLimitError):
            build_paint(points, colors)
        with patch("manimcanvas.web.fill_paint.MAX_PAINT_SAMPLES", 5):
            build_paint(points, colors)


class FillPaintScene(unittest.TestCase):
    """A path's paint field as the patch fill carries it, beside the path's
    curves, which travel as records or as its rows."""

    def curves(self, draw):
        return draw.border_sources if draw.rows is None else draw.rows[0]

    @bytes_policy
    def test_paint_refresh_keeps_geometry_and_zoom_preserves_field(self):
        for rows in (False, True):
            with self.subTest(rows=rows):
                shape = Circle(fill_opacity=1, stroke_width=0, fill_border_width=0)
                points = shape.get_points().copy()
                shape.data["fill_rgba"][:, 0] = .5 + .2 * points[:, 0]
                shape.data["fill_rgba"][:, 1] = .5 + .2 * points[:, 1]
                scene, cache, sender = build_scene(shape), LeafCache(), GeometryCache()

                def frame():
                    prepared = prepare_triangle_frame(scene, leaf_cache=cache, patch_rows=rows)
                    draw, = prepared.draws
                    return draw, *parse_geometry_message(
                        serialize_generated_frame(prepared, scene.camera.uniforms, sender))

                before, header, raw = frame()
                self.assertEqual(before.pipeline, "patch")
                named = header["batches"][0]["hash"]
                shape.data["fill_rgba"][:, 3] = .3
                with patch("manimcanvas.web.triangle_scene.build_paint", wraps=build_paint) as builder:
                    after, header, raw = frame()
                self.assertEqual(builder.call_count, 1)
                self.assertFalse(np.array_equal(before.paint, after.paint))
                self.assertEqual((header["batches"][0]["hash"], header["batches"][0]["cached"]), (named, True))
                self.assertFalse(header["object_data"])
                if rows:
                    self.assertIs(before.row_parts[0][0], after.row_parts[0][0])
                else:
                    moved = np.any(before.border_sources != after.border_sources, axis=0)
                    self.assertEqual(np.flatnonzero(moved).tolist(), [43], "the fill's opacity, of a record's words")
                scene.camera.frame.scale(.1)
                with patch("manimcanvas.web.triangle_scene.build_paint", side_effect=AssertionError("rebuilt a field")):
                    closer, header, raw = frame()
                self.assertIs(closer.paint, after.paint)
                self.assertIs(self.curves(closer), self.curves(after))
                self.assertEqual(raw, b"")
                np.testing.assert_array_equal(shape.get_points(), points)

    def test_lighting_uses_fragment_material_without_source_changes(self):
        for rows in (False, True):
            with self.subTest(rows=rows):
                shape = Square(fill_opacity=1, stroke_width=0, fill_border_width=0)
                scene, cache = build_scene(shape), LeafCache()
                with patch("manimcanvas.web.triangle_scene.build_paint",
                           side_effect=AssertionError("a field for one flat colour")):
                    first, = prepare_triangle_frame(scene, leaf_cache=cache, patch_rows=rows).draws
                self.assertIsNone(first.paint)
                shape.set_shading(.2, .3, .4)
                second, = prepare_triangle_frame(scene, leaf_cache=cache, patch_rows=rows).draws
                self.assertEqual(second.pipeline, "patch")
                self.assertEqual(second.uniforms["shading"], [.2, .3, .4])
                self.assertEqual(cache.gpu_border_cache.source_updates, 1, "its curves were read once")
                np.testing.assert_array_equal(self.curves(first), self.curves(second))
                np.testing.assert_array_equal(first.fill_objects, second.fill_objects)
                self.assertEqual(len(second.paint), 24)

    @bytes_policy
    def test_large_nonaffine_paint_reuses_coefficients_and_small_binary_references(self):
        for rows in (False, True):
            with self.subTest(rows=rows):
                shape = RegularPolygon(n=400, radius=2, stroke_width=0, fill_border_width=0)
                shape.set_fill([RED, GREEN, BLUE], opacity=1)
                source = {name: shape.data[name].copy() for name in ("point", "fill_rgba")}
                scene, leaves, sender = build_scene(shape), LeafCache(), GeometryCache()

                def frame():
                    return prepare_triangle_frame(scene, leaf_cache=leaves, patch_rows=rows)

                with patch("manimcanvas.web.triangle_scene.build_paint", wraps=build_paint) as builder:
                    first = frame()
                    header, raw = parse_geometry_message(
                        serialize_generated_frame(first, scene.camera.uniforms, sender))
                    paint = first.draws[0].paint
                    self.assertEqual((paint[7], paint[11]), (800, 1))
                    self.assertEqual(next(iter(header["paint_data"].values()))["nbytes"], paint.nbytes)
                    second = frame()
                    message = serialize_generated_frame(second, scene.camera.uniforms, sender)
                    unchanged, raw = parse_geometry_message(message)
                    self.assertIs(paint, second.draws[0].paint)
                    self.assertEqual(builder.call_count, 1)
                    self.assertLess(len(message), 2048)
                    self.assertEqual(raw, b"")
                    self.assertEqual(unchanged["paint_data"], {})
                    self.assertEqual(unchanged["unsupported"], [])
                    self.assertTrue(any("mode=1, node_count=800" in note
                                        and f"maximum_nodes={MAX_PAINT_SAMPLES}" in note
                                        for note in second.limitations))
                    for name, values in source.items():
                        np.testing.assert_array_equal(shape.data[name], values)
                    # A non-first color changes the field while retaining the
                    # existing curves, proving paint and geometry wire independence.
                    shape.data["fill_rgba"][1, 0] *= .5
                    changed = frame()
                    header, raw = parse_geometry_message(
                        serialize_generated_frame(changed, scene.camera.uniforms, sender))
                    self.assertEqual(builder.call_count, 2)
                    self.assertTrue(header["batches"][0]["cached"])
                    self.assertNotEqual(header["batches"][0]["paint_hash"], unchanged["batches"][0]["paint_hash"])
                    # Rows carry each point's colour, so theirs is sent as well;
                    # their geometry is not.
                    colors = changed.draws[0].row_parts[0][1].nbytes if rows else 0
                    self.assertEqual(len(raw), changed.draws[0].paint.nbytes + colors)
                    self.assertEqual(len(header["program_data"]), int(rows))
                    self.assertFalse(header["border_data"] or header["object_data"])

    def test_large_affine_field_stays_compact_without_idw_limitation(self):
        for rows in (False, True):
            with self.subTest(rows=rows):
                shape = RegularPolygon(n=400, radius=2, fill_opacity=1, stroke_width=0, fill_border_width=0)
                x, y = shape.get_points()[:, :2].T
                shape.data["fill_rgba"] = np.column_stack((.5 + .2 * x, .5 + .2 * y,
                                                           np.full(len(x), .2), np.ones(len(x))))
                frame = prepare_triangle_frame(build_scene(shape), patch_rows=rows)
                self.assertEqual(frame.draws[0].paint.nbytes, 96)
                self.assertEqual(frame.draws[0].paint[7], 0)
                self.assertEqual(frame.limitations, [])


@unittest.skipUnless(os.environ.get("MANIMS_TEST_GPU") == "1", "GPU image comparison not requested")
class FillPaintPixels(unittest.TestCase):
    """The shader that reads the words. The reference's meshes are painted by
    the same one, so a comparison with them cannot show a fault in it."""

    def test_a_pixel_has_the_colour_the_words_give_it(self):
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        driver = WgpuRenderer()
        self.addCleanup(driver.close)
        shape = Circle(radius=3, fill_opacity=1, stroke_width=0, fill_border_width=0)
        x, y = shape.get_points()[:, :2].T / 6
        flat = np.column_stack((.5 + x, .5 + y, .5 - .3 * x + .2 * y, .6 + .3 * x))
        bent = flat + np.column_stack((x * y, 0 * x, -x * y, x * y))
        scene = build_scene(shape, background=(0, 0, 0, 0))
        width, height = scene.camera.frame.get_shape()
        i, j = (axis.ravel() for axis in np.meshgrid(np.arange(0, 384, 7), np.arange(0, 216, 7)))
        probes = np.column_stack(((i + .5) / 384 * width - width / 2, height / 2 - (j + .5) / 216 * height, 0 * i))
        # Away from the samples, which are all on the edge: the positive field
        # comes to a point at each of them, finer than a pixel.
        inside = np.linalg.norm(probes, axis=1) < 2.5
        i, j, probes = i[inside], j[inside], probes[inside]
        self.assertGreater(len(probes), 250)
        for name, colors, most, length, between in (
            ("affine", flat, 512, 24, 0), ("spline", bent, 512, 288, 0), ("positive", bent, 3, 288, 1),
        ):
            with self.subTest(field=name), patch("manimcanvas.web.fill_paint.MAX_SPLINE_SAMPLES", most):
                shape.set_rgba_array(colors, "fill_rgba")
                header, raw = parse_geometry_message(serialize_scene(scene, GeometryCache()))
                where, = header["paint_data"].values()
                words = np.frombuffer(raw, "<f4", where["nbytes"] // 4, where["offset"])
                self.assertEqual((len(words), words[11]), (length, between))
                expected = np.array([shader_paint(words, probe) for probe in probes])
                expected[:, :3] *= expected[:, 3:]
                drawn = np.asarray(driver.render(header, raw), dtype=float)[j, i]
                # Rounded to a byte twice: at each sample, and their mean.
                np.testing.assert_allclose(drawn, 255 * expected, atol=1.5)


@requires_lyon
class FillPaintOverMeshes(unittest.TestCase):
    @bytes_policy
    def test_paint_refresh_reuses_connectivity_and_refinement_preserves_field(self):
        shape = Circle(fill_opacity=1, stroke_width=0, fill_border_width=0)
        points = shape.get_points().copy()
        shape.data["fill_rgba"][:, 0] = .5 + .2 * points[:, 0]
        shape.data["fill_rgba"][:, 1] = .5 + .2 * points[:, 1]
        scene, tessellator, cache = build_scene(shape), phase_a.LyonFillTessellator(), phase_a.TriangleMeshCache()
        def frame():
            return phase_a.prepare_triangle_frame(scene, tessellator, mesh_cache=cache)
        before = frame().draws[0]
        self.assertEqual(before.pipeline, "paint")
        shape.data["fill_rgba"][:, 3] = .3
        with patch("tests.phase_a.triangle_scene._generate_mesh", side_effect=AssertionError("paint rebuilt mesh")):
            after = frame().draws[0]
        self.assertIs(before.indices, after.indices)
        self.assertFalse(np.array_equal(before.paint, after.paint))
        self.assertEqual(cache.stats["paint_updates"], 1)
        scene.camera.frame.scale(.1)
        refined = frame().draws[0]
        self.assertGreater(len(refined.indices), len(after.indices))
        np.testing.assert_array_equal(refined.paint, after.paint)
        np.testing.assert_array_equal(shape.get_points(), points)

    def test_lighting_uses_fragment_material_without_source_or_topology_changes(self):
        shape = Square(fill_opacity=1, stroke_width=0, fill_border_width=0)
        scene, cache, tessellator = build_scene(shape), phase_a.TriangleMeshCache(), phase_a.LyonFillTessellator()
        first = phase_a.prepare_triangle_frame(scene, tessellator, mesh_cache=cache).draws[0]
        shape.set_shading(.2, .3, .4)
        second = phase_a.prepare_triangle_frame(scene, tessellator, mesh_cache=cache).draws[0]
        self.assertEqual(second.pipeline, "paint")
        self.assertEqual(second.uniforms["shading"], [.2, .3, .4])
        self.assertIs(first.indices, second.indices)
        self.assertEqual(len(second.paint), 24)
