"""CPU checks of a scene's leaves as ordered draws: the package's
(manimcanvas.web.triangle_scene), and the fill meshes of the tests' Phase A
(tests/phase_a/triangle_scene.py, ``reference`` below).

Camera tests use a geometric pinhole projection as an independent reference.
Fills are judged by the regions they cover and by source/draw semantics, not
by a specific tessellator's vertex order.
"""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from manimcanvas.web import triangle_scene
from manimcanvas.web.triangle_scene import (
    LeafCache,
    TriangleDraw,
    UnsupportedPrototype,
    coalesce_draws,
    planar_coordinates,
    prepare_triangle_frame,
)
from manimcanvas.constants import BLUE, GREEN, RED, WHITE, YELLOW
from manimcanvas.mobject.geometry import Circle, Square
from manimcanvas.mobject.mobject import Mobject, Point
from manimcanvas.mobject.three_dimensions import Sphere
from manimcanvas.mobject.types.dot_cloud import DotCloud
from manimcanvas.mobject.types.image_mobject import ImageMobject
from manimcanvas.mobject.types.surface import Surface, TexturedSurface
from manimcanvas.mobject.types.vectorized_mobject import VMobject
from manimcanvas.utils.color import color_to_rgb
from manimcanvas.web.geometry import SURFACE_DTYPE
from tests.phase_a import triangle_scene as reference
from tests.phase_a import requires_lyon
from tests.phase_a.triangle_geometry import LyonFillTessellator
from tests.renderer_fixtures import (
    build_scene, closed_contours, concave_quad, get_fixture, renderer_cases,
)

# These tests write into public arrays directly, on purpose, to prove the
# byte comparison sees the edit. That comparison is the MANIMS_RENDER_CACHE=bytes
# policy, and the verify mode of the default revision policy; the revision
# contract itself is covered by tests/test_render_cache_revision.py.
bytes_policy = patch.dict(os.environ, {"MANIMS_RENDER_CACHE": "bytes"})
revision_policy = patch.dict(os.environ, {"MANIMS_RENDER_CACHE": "revision"})


def _camera_pixels(points, camera):
    """Project using camera pose, physical frame dimensions, and focal length."""
    frame = camera.frame
    local = frame.get_orientation().inv().apply(np.asarray(points) - frame.get_center())
    perspective = frame.get_focal_distance() / (frame.get_focal_distance() - local[:, 2])
    fraction = local[:, :2] * perspective[:, None] / [frame.get_width(), frame.get_height()]
    return (fraction * [1, -1] + 0.5) * camera.draw_fbo.size


def _quadratic(points, t):
    t = np.asarray(t)[:, None]
    return (1 - t) ** 2 * points[0] + 2 * (1 - t) * t * points[1] + t ** 2 * points[2]


def _covered(draw, samples):
    """Inclusive geometric coverage; samples can lie on internal mesh edges."""
    triangles = draw.vertices["point"][draw.indices.reshape(-1, 3), :2].astype(float)
    covered = np.zeros(len(samples), dtype=bool)
    for triangle in triangles:
        delta = np.roll(triangle, -1, axis=0) - triangle
        relative = np.asarray(samples)[:, None, :] - triangle
        cross = (delta[None, :, 0] * relative[:, :, 1]
                 - delta[None, :, 1] * relative[:, :, 0])
        # Ignore zero-area triangles: an entirely collapsed triangle must not
        # classify every point along its supporting line as covered.
        ab, ac = triangle[1] - triangle[0], triangle[2] - triangle[0]
        area = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(float(area)) > 1e-10:
            covered |= (cross >= -1e-6).all(axis=1) | (cross <= 1e-6).all(axis=1)
    return covered


def _area(draw):
    triangles = draw.vertices["point"][draw.indices.reshape(-1, 3)].astype(float)
    return float(np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                         triangles[:, 2] - triangles[:, 0]), axis=1).sum() / 2)


def _max_boundary_error(path, draw, camera):
    """Dense exact quadratic samples versus the mesh's projected outer edges."""
    triangles = draw.indices.reshape(-1, 3)
    edges = np.sort(np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]],
                                    triangles[:, [2, 0]])), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    projected = _camera_pixels(draw.vertices["point"], camera)[edges[counts == 1]]
    points = path.get_points()
    samples = np.concatenate([_quadratic(points[index:index + 3], np.linspace(0, 1, 65))
                              for index in range(0, len(points) - 2, 2)])
    samples = _camera_pixels(samples, camera)
    start, delta = projected[:, 0], projected[:, 1] - projected[:, 0]
    nonzero = np.sum(delta * delta, axis=-1) > 1e-18
    start, delta = start[nonzero], delta[nonzero]
    relative = samples[:, None, :] - start
    t = np.clip(np.sum(relative * delta, axis=-1) / np.sum(delta * delta, axis=-1), 0, 1)
    distance = np.linalg.norm(relative - t[..., None] * delta, axis=-1)
    return float(distance.min(axis=1).max())


def _patch_curves(draw):
    """(base, p0, p1, p2) of every curve a patch draw fills, from its records
    or its rows, as patch_fill.wgsl's curve_vertex reads them: a curve whose
    handle sits on its start ends a subpath and draws nothing."""
    if draw.rows is None:
        records = draw.border_sources.astype(float)
        curves = np.stack([records[:, at:at + 3] for at in (9, 0, 12, 24)], axis=1)
    else:
        curves = np.concatenate([np.stack([rows[0:-2:2, 13:16], rows[0:-2:2, 0:3], rows[1:-1:2, 0:3], rows[2::2, 0:3]],
                                          axis=1) for rows in draw.rows]).astype(float)
    return curves[(curves[:, 1] != curves[:, 2]).any(axis=1)]


def _winding(draw, samples):
    """The count patch_fill.wgsl's mark leaves at each world-xy sample: every
    fan triangle (base, p0, p2) that holds it, and every patch triangle
    (p0, p1, p2) that holds it on the curve's side, up or down by the way
    the triangle turns."""
    samples = np.asarray(samples, dtype=float) + [1.7e-5, 2.9e-5]  # Off the edges a fan's triangles share.
    count = np.zeros(len(samples), dtype=int)
    for base, p0, p1, p2 in _patch_curves(draw)[:, :, :2]:
        for (a, b, c), curved in (((base, p0, p2), False), ((p0, p1, p2), True)):
            ab, ac, relative = b - a, c - a, samples - a
            area = ab[0] * ac[1] - ab[1] * ac[0]
            if abs(area) <= 1e-10:
                continue
            at_b = (relative[:, 0] * ac[1] - relative[:, 1] * ac[0]) / area
            at_c = (ab[0] * relative[:, 1] - ab[1] * relative[:, 0]) / area
            inside = (at_b >= 0) & (at_c >= 0) & (at_b + at_c <= 1)
            if curved:  # (0, 0), (1/2, 0) and (1, 1) at the corners; the curve is y = x^2.
                inside &= at_c >= (at_b / 2 + at_c) ** 2
            count += int(np.sign(area)) * inside
    return count


def _fill_area(draw):
    """The area a patch draw's contours enclose in their plane, exactly: a
    curve cuts off its chord two thirds of its own triangle."""
    base, p0, p1, p2 = np.moveaxis(_patch_curves(draw), 1, 0)
    turned = np.cross(p0 - base, p2 - base) + 2 / 3 * np.cross(p1 - p0, p2 - p0)
    return float(np.linalg.norm(turned.sum(axis=0)) / 2)


def _first_rgba(draw):
    """The paint of a fill's or a stroke's first point, wherever the draw
    carries it: its object's rows, a curve record, a stroke instance."""
    filled = draw.fill_objects is not None
    if draw.rows is not None:
        return draw.rows[0][0, 9:13] if filled else draw.rows[0][0, 3:7]
    return draw.border_sources[0, 40:44] if filled else draw.vertices["stroke_rgba"][0]


def _draw_arrays(draw):
    """Every array a draw of the package's hands its consumer."""
    arrays = (draw.vertices, draw.paint, draw.border_sources, draw.fill_objects, draw.net, *(draw.rows or ()),
              *(array for parts in draw.row_parts or () for array in parts))
    return [array for array in arrays if array is not None and array.size]


class TriangleProjectionReuse(unittest.TestCase):
    def test_contour_reuse_requires_exact_points_and_the_same_builtin_rule(self):
        from tests.phase_a.triangle_scene import _MeshSource
        path = Circle()
        first = _MeshSource.read(path).frozen()
        same = _MeshSource.read(path, previous=first)
        self.assertIs(same.points, first.points)
        self.assertIs(same.ends, first.ends)
        path.data["point"][1, 0] += .125  # Deliberately no revision notification.
        changed = _MeshSource.read(path, previous=first)
        self.assertIsNot(changed.points, first.points)
        np.testing.assert_array_equal(changed.points, path.get_points())
        # A custom rule must be evaluated even if the point values match.
        with patch.object(path, "get_subpath_end_indices_from_points",
                          return_value=np.array([2])) as custom:
            overridden = _MeshSource.read(path, previous=changed).frozen()
            _MeshSource.read(path, previous=overridden)
            self.assertEqual(custom.call_count, 2)
        restored = _MeshSource.read(path, previous=overridden)
        np.testing.assert_array_equal(restored.ends,
                                      path.get_subpath_end_indices_from_points(path.get_points()))

    def test_shared_hull_bounds_charge_both_plane_fit_and_flattening(self):
        from types import SimpleNamespace
        from tests.phase_a.triangle_scene import _MeshGeometry, planar_projection_error
        scene = build_scene(resolution=(960, 540))
        points = np.array([[-1.3, -.4, 0], [.2, .7, 0], [1.4, -.3, 0]])
        basis = np.eye(3)[:2]
        bases = np.zeros((2, 3, 3))
        bases[0, :2], bases[1] = basis, np.eye(3)
        for angle in (0, 27, 64):
            for residual in (1e-15, 1e-7):
                scene.camera.frame.reorient(13, angle, 7)
                scene.camera.refresh_uniforms()
                source_points = points + [[0, 0, residual], [0, 0, -residual], [0, 0, 0]]
                source = SimpleNamespace(points=source_points, border_settings=(0, "bevel"))
                geometry = _MeshGeometry(np.empty(0), np.empty(0), points, basis, .001,
                                         residual, np.concatenate([source_points, points]), bases)
                uniforms, resolution = scene.camera.uniforms, scene.camera.draw_fbo.size
                separate = (planar_projection_error(source_points, points, uniforms, resolution)
                            + .001 * reference.projection_scale_bound(points, basis, uniforms, resolution))
                shared = geometry.pixel_error(source, uniforms, resolution)
                self.assertGreaterEqual(shared + 1e-12, separate)
                self.assertLess(shared, separate * 1.00001 + 1e-12)

    def test_projection_scratch_keys_actual_camera_values_and_supports_nested_views(self):
        from tests.phase_a.triangle_scene import _projection_state
        scene = build_scene()
        scene.camera.refresh_uniforms()
        uniforms = {**scene.camera.uniforms, "view": list(scene.camera.uniforms["view"])}
        scratch = {}
        first = _projection_state(uniforms, (960, 540), scratch)
        self.assertIs(_projection_state(uniforms, (960, 540), scratch), first)
        uniforms["view"][12] += .125
        changed = _projection_state(uniforms, (960, 540), scratch)
        self.assertNotEqual(first[0], changed[0])
        uniforms["view"] = np.asarray(uniforms["view"]).reshape(4, 4).tolist()
        nested = _projection_state(uniforms, (960, 540), scratch)
        self.assertEqual(changed[0], nested[0])


class TriangleDrawCoalescing(unittest.TestCase):
    """The rule by which consecutive draws join, the package's and the
    reference's own, whose triangles are indexed."""

    def fill(self, position, *, pipeline="surface", uniforms=None, module=triangle_scene):
        vertices = np.zeros(3, dtype=SURFACE_DTYPE)
        vertices["point"] = [[position, 0, 0], [position + 1, 0, 0], [position, 1, 0]]
        vertices["rgba"] = [position / 10, 0.5, 0.8, 0.4]
        draw = module.TriangleDraw(pipeline, vertices, uniforms or {"shading": [0, 0, 0]}, count=3)
        if module is reference:
            draw.indices = np.array([0, 1, 2], dtype="u4")
        return draw

    def test_merge_preserves_order_and_every_vertex_attribute(self):
        def drawn(draw):
            return draw.vertices[draw.indices] if hasattr(draw, "indices") else draw.vertices

        for module in (triangle_scene, reference):
            with self.subTest(module=module.__name__):
                draws = [self.fill(index, module=module) for index in (3, 1, 2)]
                original = [draw.vertices.copy() for draw in draws]
                combined, = module.coalesce_draws(draws)
                np.testing.assert_array_equal(drawn(combined), np.concatenate([drawn(draw) for draw in draws]))
                self.assertEqual((combined.count, combined.instances), (9, 1))
                combined.vertices["point"][:] = 99
                for draw, before in zip(draws, original):
                    np.testing.assert_array_equal(draw.vertices, before)

    def test_stroke_runs_use_maximum_strip_count_and_preserve_curve_instances(self):
        short = np.zeros(6, dtype=VMobject.data_dtype)
        long = np.zeros(3, dtype=VMobject.data_dtype)
        short["point"] = np.arange(18).reshape(6, 3)
        long["point"] = -np.arange(9).reshape(3, 3)
        for module in (triangle_scene, reference):
            with self.subTest(module=module.__name__):
                draws = [module.TriangleDraw("stroke", short, {}, count=4, instances=2),
                         module.TriangleDraw("stroke", long, {}, count=32, instances=1)]
                combined, = module.coalesce_draws(draws)
                self.assertEqual((combined.count, combined.instances), (32, 3))
                np.testing.assert_array_equal(combined.vertices, np.concatenate([short, long]))

    def test_fill_stroke_depth_uniform_and_partial_ranges_are_order_barriers(self):
        for module in (triangle_scene, reference):
            with self.subTest(module=module.__name__):
                fill = self.fill(0, module=module)
                stroke = module.TriangleDraw("stroke", np.zeros(3, dtype=VMobject.data_dtype), {}, count=4)
                depth = self.fill(1, pipeline="surface_depth", module=module)
                lit = self.fill(2, uniforms={"shading": [0.5, 0, 0]}, module=module)
                partial = self.fill(3, module=module)
                partial.count = 0
                draws = [fill, stroke, fill, depth, lit, fill, partial, fill]
                result = module.coalesce_draws(draws)
                self.assertEqual(len(result), len(draws))
                for actual, expected in zip(result, draws):
                    self.assertIs(actual, expected)

    def test_a_draw_alone_says_which_runs_it_can_join(self):
        triangle, curves = np.zeros(3, dtype=SURFACE_DTYPE), np.zeros(6, dtype=VMobject.data_dtype)
        none, table = np.zeros(0, dtype=SURFACE_DTYPE), np.zeros((1, 8), dtype="<f4")
        fill = {"fill_objects": table, "patch_layout": ((1, 0, 0),)}
        rows, paint, net = {"rows": (np.zeros((3, 17), dtype="<f4"),)}, {"paint": np.zeros(16)}, {"net": table}
        cases = [
            ("triangles", "surface", triangle, {"count": 3}),
            (None, "surface", triangle, {"count": 0}),  # A part of its vertices.
            (None, "surface", triangle[:2], {"count": 2}),  # No whole triangle.
            (None, "surface", triangle, {"count": 3, "instances": 2}),
            *((None, pipeline, triangle, {"count": 3}) for pipeline in ("dot", "image", "texsurface")),
            ("stroke", "stroke", curves, {"count": 4, "instances": 2}),
            (None, "dot", curves, {"count": 4, "instances": 2}),
            (None, "stroke", curves, {"count": 4, "instances": 1}),  # A part of its curves.
            (None, "stroke", curves, {"count": 2, "instances": 2}),  # No triangle of a strip.
            (None, "stroke", curves, {"count": 5, "instances": 2}),  # Half a step of one.
            ("stroke_rows", "stroke", none, rows),
            ("patch", "patch", none, fill),
            ("patch_rows", "patch", none, {**fill, **rows}),
            (None, "patch", none, {**fill, **paint}),  # A paint field is one draw's.
            (None, "patch", none, {**fill, **rows, **paint}),
            ("net", "surface", none, net),
            (None, "surface", none, {**net, "instances": 2}),
            (None, "texsurface", none, net),
        ]
        for expected, pipeline, vertices, fields in cases:
            for suffix in ("", "_depth"):
                with self.subTest(expected=expected, pipeline=pipeline + suffix, vertices=len(vertices),
                                  fields=list(fields)):
                    draw = TriangleDraw(pipeline + suffix, vertices, {}, **fields)
                    self.assertEqual(triangle_scene.run_kind(draw), expected)
                    draw.program = {"kind": "paint"}  # The driver evaluates one program a draw.
                    self.assertIsNone(triangle_scene.run_kind(draw))

    def test_draws_of_one_pipeline_join_only_when_they_carry_the_same_things(self):
        def stroke(**fields):
            return TriangleDraw("stroke", np.zeros(3, dtype=VMobject.data_dtype), {}, count=4, **fields)

        wide = stroke()
        wide.vertices = wide.vertices.astype([(name, "f8", wide.vertices.dtype.fields[name][0].shape)
                                              for name in wide.vertices.dtype.names])
        painted = TriangleDraw("patch", np.zeros(0, dtype=SURFACE_DTYPE), {}, paint=np.zeros(16),
                               program={"kind": "paint"})
        for name, first, second in (
                ("a grid and a net", self.fill(0), TriangleDraw("surface", np.zeros(0, dtype=SURFACE_DTYPE),
                                                                {"shading": [0, 0, 0]}, net=np.zeros((3, 3, 6), "f4"),
                                                                net_shape=(3, 3, 6))),
                ("instances and rows", stroke(), stroke(rows=(np.zeros((3, 17), dtype="<f4"),))),
                ("two vertex layouts", stroke(), wide),
                ("two textures", stroke(textures={"Texture": "a"}), stroke(textures={"Texture": "b"})),
                ("two of no kind", painted, painted)):
            for draws in ([first, second], [second, first]):
                with self.subTest(draws=name):
                    result = coalesce_draws(draws)
                    self.assertEqual([id(draw) for draw in result], [id(draw) for draw in draws])

    def test_a_run_reserves_no_more_than_the_output_bound(self):
        # What a run takes of the driver's one output buffer: the largest
        # reservation among a fill's objects for every curve of them all, a
        # stroke's instances, a net's evaluated vertices. A draw over the
        # bound by itself is drawn, and nothing joins it.
        none, table = np.zeros(0, dtype=SURFACE_DTYPE), np.zeros((1, 8), dtype="<f4")

        def records(curves, capacity):
            return TriangleDraw("patch", none, {}, border_sources=np.zeros((curves, 44), dtype="<f4"),
                                border_capacity=capacity, fill_objects=table, patch_layout=((curves, 0, 0),))

        def rows(curves, capacity):
            return TriangleDraw("patch", none, {}, rows=(np.zeros((2 * curves + 1, 17), dtype="<f4"),),
                                border_capacity=capacity, fill_objects=table, patch_layout=((curves, 0, 0),))

        def stroke(instances):
            return TriangleDraw("stroke", none, {}, rows=(np.zeros((2 * instances + 1, 17), dtype="<f4"),),
                                instances=instances)

        def net(patches, steps):
            return TriangleDraw("surface", none, {}, net=table, net_shape=(2 * patches + 1, 3, 6), net_capacity=steps)

        fills = [[(2, 8), (2, 16)], [(1, 8), (1, 8)], [(4, 16)], [(9, 16)], [(1, 16), (1, 8)], [(3, 8), (1, 8)]]
        for name, make, bound, runs in (
                ("records", records, 64 * 40, fills), ("rows", rows, 64 * 40, fills),
                ("stroke rows", stroke, 4 * 204, [[(2,), (2,)], [(1,), (3,)], [(1,)], [(5,)], [(1,), (1,), (2,)]]),
                ("nets", net, 3 * 9 * 40, [[(1, 2), (2, 2)], [(1, 2)], [(1, 4)], [(4, 2)], [(1, 2), (1, 2), (1, 2)]])):
            with self.subTest(draws=name), patch.object(triangle_scene, "MAX_RUN_OUTPUT_BYTES", bound):
                draws = [make(*sizes) for run in runs for sizes in run]
                joined = coalesce_draws(draws, combine=lambda run, kind, border_cache: [id(draw) for draw in run])
                members = iter(draws)
                self.assertEqual(joined, [[id(next(members)) for _ in run] for run in runs])

    def test_a_run_of_rows_carries_their_split_only_when_every_member_has_it(self):
        # encode_draw splits the rows of a draw that names no parts.
        def stroke(index, parts=True):
            rows = np.full((3, 17), index, dtype="<f4")
            return TriangleDraw("stroke", np.zeros(0, dtype=VMobject.data_dtype), {}, count=4 + 2 * index, rows=(rows,),
                                row_parts=((rows[:, :9], rows[:1, 9:]),) if parts else None)

        whole, bare = [stroke(0), stroke(2), stroke(1)], [stroke(0), stroke(1, parts=False)]
        for draws in (whole, bare):
            joined, = coalesce_draws(draws)
            self.assertEqual([id(rows) for rows in joined.rows], [id(draw.rows[0]) for draw in draws])
            self.assertEqual((joined.count, joined.instances), (max(draw.count for draw in draws), len(draws)))
            self.assertEqual(joined.row_parts, None if draws is bare else tuple(draw.row_parts[0] for draw in draws))

    def test_memoized_kind_and_combine_keep_the_run_rule(self):
        # The retained frame (docs/phase_b4_plan.md) keeps draws across
        # frames and memoizes both halves of coalescing; where a run closes
        # is still decided by coalesce_draws alone.
        stroke = TriangleDraw("stroke", np.zeros(3, dtype=VMobject.data_dtype), {}, count=4)
        draws = [self.fill(0), self.fill(1), stroke, self.fill(2), self.fill(3, pipeline="surface_depth")]
        kinds, runs, held = [], [], {}

        def kind(draw):
            kinds.append(draw)
            return triangle_scene.run_kind(draw)

        def combine(run, run_kind, *, border_cache=None):
            runs.append(list(run))
            key = tuple(map(id, run))
            if key not in held:
                held[key] = triangle_scene.combine_run(run, run_kind, border_cache=border_cache)
            return held[key]

        first = coalesce_draws(draws, kind=kind, combine=combine)
        self.assertEqual([id(draw) for draw in kinds], [id(draw) for draw in draws])
        self.assertEqual([len(run) for run in runs], [2, 1, 1, 1])
        self.assertEqual([id(draw) for run in runs for draw in run], [id(draw) for draw in draws])
        again = coalesce_draws(draws, kind=kind, combine=combine)
        self.assertTrue(all(a is b for a, b in zip(first, again, strict=True)))

        def content(draw):
            return draw.pipeline, draw.count, draw.instances, draw.vertices.tobytes()

        self.assertEqual([content(draw) for draw in first],
                         [content(draw) for draw in coalesce_draws(draws)])


class TriangleSceneCoordinates(unittest.TestCase):
    def test_rotated_plane_roundtrips_without_flattening_world_z(self):
        path = get_fixture("rotated_plane").build().mobjects[0]
        source = path.get_points().copy()
        xy, origin, basis, normal = planar_coordinates(source)
        np.testing.assert_allclose(xy @ basis + origin, source, atol=1e-12)
        np.testing.assert_allclose(basis @ basis.T, np.eye(2), atol=1e-12)
        np.testing.assert_allclose((source - origin) @ normal, 0, atol=1e-12)
        self.assertGreater(np.ptp(source[:, 2]), 0.5)
        np.testing.assert_array_equal(path.get_points(), source)

    def test_projection_matches_camera_pose_and_preserves_fixed_frame(self):
        scene = build_scene(resolution=(768, 432))
        camera = scene.camera
        camera.frame.shift([0.4, -0.3, 0.1]).scale(0.8).reorient(23, 31, -12)
        camera.refresh_uniforms()
        points = np.array([[-1.3, 0.4, 0.2], [0.2, -0.8, 0.7], [1.1, 1.4, -0.3]])
        np.testing.assert_allclose(
            reference.world_to_pixel(points, camera.uniforms, camera.draw_fbo.size),
            _camera_pixels(points, camera), atol=2e-5,
        )
        fixed = {**camera.uniforms, "is_fixed_in_frame": 1.0}
        before = reference.world_to_pixel(points, fixed, camera.draw_fbo.size)
        camera.frame.shift([2, -1, 0]).reorient(-35, 45, 19)
        camera.refresh_uniforms()
        after = reference.world_to_pixel(points, {**camera.uniforms, "is_fixed_in_frame": 1.0},
                                         camera.draw_fbo.size)
        np.testing.assert_array_equal(before, after)

    def test_plane_tolerance_bounds_projected_curve_error(self):
        scene = build_scene(resolution=(768, 432))
        scene.camera.frame.shift([0.3, -0.2, 0]).reorient(28, 39, 7)
        scene.camera.refresh_uniforms()
        # A non-axis-aligned plane viewed through the actual perspective camera.
        basis0 = np.array([[1, 0, 0], [0, np.cos(0.7), np.sin(0.7)]])
        points = np.array([[-1.4, -0.4], [0.2, 1.8], [1.1, -0.3]]) @ basis0
        xy, origin, basis, _ = planar_coordinates(points)
        pixel_tolerance = 0.25
        tolerance = reference.plane_tolerance(points, basis, scene.camera.uniforms,
                                              scene.camera.draw_fbo.size, pixel_tolerance)
        second_difference = np.linalg.norm(xy[0] - 2 * xy[1] + xy[2])
        segments = max(1, int(np.ceil(np.sqrt(second_difference / (4 * tolerance)))))
        ts = np.linspace(0, 1, 2049)
        left = np.minimum(np.floor(ts * segments).astype(int), segments - 1)
        fraction = ts * segments - left
        chord = ((1 - fraction[:, None]) * _quadratic(xy, left / segments)
                 + fraction[:, None] * _quadratic(xy, (left + 1) / segments))
        exact_pixels = _camera_pixels(_quadratic(points, ts), scene.camera)
        chord_pixels = _camera_pixels(chord @ basis + origin, scene.camera)
        error = np.linalg.norm(exact_pixels - chord_pixels, axis=1)
        self.assertLessEqual(float(error.max()), pixel_tolerance + 1e-6)

    def test_nonplanar_and_singular_inputs_are_explicitly_rejected(self):
        with self.assertRaisesRegex(UnsupportedPrototype, "nonplanar"):
            planar_coordinates(np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]))
        scene = build_scene()
        scene.camera.refresh_uniforms()
        points = np.array([[0., 0, 2 * scene.camera.frame.get_focal_distance()]])
        with self.assertRaisesRegex(UnsupportedPrototype, "singularity"):
            reference.world_to_pixel(points, scene.camera.uniforms, scene.camera.draw_fbo.size)

    def test_a_patch_fill_is_refused_where_no_plane_fits_it(self):
        # It takes nothing from the fit but the refusal, so points of one z
        # skip the fit, and are still held to being finite.
        level = np.array([[0., 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
        turn = np.array([[1, 0, 0], [0, np.cos(0.7), np.sin(0.7)], [0, -np.sin(0.7), np.cos(0.7)]])
        for name, points, message in (
                ("level", level, None), ("tilted", level @ turn, None), ("two points", level[:2], None),
                ("bent", level + [[0, 0, 0], [0, 0, 0], [0, 0, 1], [0, 0, 0]], "nonplanar"),
                ("bent a little", level + [[0, 0, 0], [0, 0, 0], [0, 0, 2e-5], [0, 0, 0]], "nonplanar"),
                ("bent by rounding", level + [[0, 0, 0], [0, 0, 0], [0, 0, 2e-7], [0, 0, 0]], None),
                ("small, bent by as much", level * [1e-3, 1e-3, 1] + [[0, 0, 0], [0, 0, 0], [0, 0, 2e-7], [0, 0, 0]],
                 None),
                ("level, not finite", np.where(level == 0, np.nan, level), "nonfinite"),
                ("infinitely high", np.where([False, False, True], np.inf, level), "nonfinite")):
            for refuse in (planar_coordinates, triangle_scene._refuse_nonplanar):
                with self.subTest(points=name, by=refuse.__name__):
                    if message is None:
                        refuse(points)
                    else:
                        with self.assertRaisesRegex(UnsupportedPrototype, message):
                            refuse(points)


class TriangleSceneCapabilityGate(unittest.TestCase):
    def test_invalid_quality_is_rejected_even_without_fills_or_with_a_cache(self):
        for tolerance in (0, -1, np.inf, np.nan):
            with self.subTest(tolerance=tolerance):
                generator = Mock()
                with self.assertRaisesRegex(ValueError, "finite and positive"):
                    reference.prepare_triangle_frame(build_scene(), generator,
                                                     pixel_tolerance=tolerance,
                                                     mesh_cache=reference.TriangleMeshCache())
                generator.tessellate.assert_not_called()

    def test_cache_limits_and_refinement_factor_are_explicit(self):
        for kwargs in ({"max_bytes": -1}, {"max_entries": 1.5}, {"max_entries": True},
                       {"refinement_factor": 0}, {"refinement_factor": 1.1},
                       {"refinement_factor": np.nan}):
            with self.subTest(options=kwargs), self.assertRaises(ValueError):
                reference.TriangleMeshCache(**kwargs)

    def test_leaf_cache_limit_is_explicit(self):
        for limit in (-1, 1.5, True, None):
            with self.subTest(max_bytes=limit), self.assertRaises(ValueError):
                LeafCache(max_bytes=limit)

    def test_diagnostic_candidates_cannot_bypass_paint_and_border_contracts(self):
        for name, message in (("gradient_curve", "per-point fill"),
                              ("fill_border_wide", "fill-border")):
            with self.subTest(fixture=name):
                tessellator = Mock()
                with self.assertRaisesRegex(UnsupportedPrototype, message):
                    reference.prepare_triangle_frame(get_fixture(name).build(), tessellator, fill_builder=Mock())
                tessellator.tessellate.assert_not_called()

    def test_diagnostic_candidate_without_material_support_rejects_lighting(self):
        path = Square(fill_opacity=1, stroke_width=0)
        path.set_shading(0.2, 0.3, 0.4)
        tessellator = Mock()
        with self.assertRaises(UnsupportedPrototype):
            reference.prepare_triangle_frame(build_scene(path), tessellator, fill_builder=Mock())
        tessellator.tessellate.assert_not_called()


class TriangleSceneDraws(unittest.TestCase):
    """What the package hands the drivers for a scene's leaves, a path as its
    curve records and as its rows (MANIMS_PATCH_SOURCE)."""

    def test_a_frame_has_the_cameras_size_background_and_samples(self):
        for samples, expected in ((0, 1), (4, 4)):
            with self.subTest(samples=samples):
                scene = build_scene(Square(fill_opacity=1), resolution=(64, 36), samples=samples,
                                    background=(.1, .2, .3, .4))
                scene.camera.frame.scale(.5)
                frame = prepare_triangle_frame(scene)
                self.assertEqual((frame.resolution, frame.background, frame.samples, frame.supersample),
                                 ((64, 36), (.1, .2, .3, .4), expected, 1))
                # The camera as it stands, not as its uniforms were last read.
                self.assertEqual({draw.uniforms["frame_scale"] for draw in frame.draws}, {.5})

    def test_disappearing_fill_covers_nothing(self):
        for points in (np.empty((0, 3)), np.zeros((1, 3)), np.zeros((5, 3))):
            for rows in (False, True):
                with self.subTest(source_points=len(points), rows=rows):
                    path = VMobject(fill_opacity=1, stroke_width=0, fill_border_width=4)
                    path.set_points(points)
                    frame = prepare_triangle_frame(build_scene(path), patch_rows=rows)
                    # Five equal points are two curves with no triangle and
                    # no border strip to draw; fewer are no curve at all.
                    self.assertEqual([draw.patch_layout for draw in frame.draws],
                                     [((2, 0, 0),)] if len(points) == 5 else [])
                    for draw in frame.draws:
                        self.assertEqual(len(_patch_curves(draw)), 0)
                    self.assertEqual(frame.limitations, [])

    def test_source_frame_corpus_prepares_and_matches_coverage_probes(self):
        for case in renderer_cases():
            for rows in (False, True):
                with self.subTest(fixture=case.name, rows=rows):
                    frame = prepare_triangle_frame(case.build(), patch_rows=rows)
                    # Only the paint no plane fits is noted, for what it costs.
                    self.assertEqual([note.split(" (")[0] for note in frame.limitations],
                                     ["non-affine fill paint uses inverse-distance interpolation"]
                                     if case.name == "gradient_curve" else [])
                    self.assertTrue(frame.draws)
                    for draw in frame.draws:
                        if draw.pipeline.startswith("patch"):
                            self.assertEqual((draw.rows is None, draw.border_sources is None), (not rows, rows))
                        for array in _draw_arrays(draw):
                            fields = [array[name] for name in array.dtype.names] if array.dtype.names else [array]
                            self.assertTrue(all(np.isfinite(field).all() for field in fields))
                    if case.probes:
                        fill, = frame.draws
                        np.testing.assert_array_equal(_winding(fill, [probe.point for probe in case.probes]) != 0,
                                                      [probe.covered for probe in case.probes])

    def test_preparation_and_draw_edits_do_not_mutate_source_points_or_styles(self):
        columns = ("point", "fill_rgba", "stroke_rgba", "stroke_width", "fill_border_width")
        for rows in (False, True):
            with self.subTest(rows=rows):
                scene = get_fixture("stroke_behind_overlap").build()
                snapshots = [{name: mob.data[name].copy() for name in columns} for mob in scene.mobjects]
                cache = LeafCache()
                frame = prepare_triangle_frame(scene, leaf_cache=cache, patch_rows=rows)
                before = [[array.tobytes() for array in _draw_arrays(draw)] for draw in frame.draws]
                for draw in frame.draws:
                    for array in _draw_arrays(draw):
                        if array.flags.writeable:
                            array[...] = 0
                        else:  # The cache holds it too: nothing can write to it.
                            with self.assertRaises(ValueError):
                                array.flags.writeable = True
                for mob, snapshot in zip(scene.mobjects, snapshots):
                    for name in columns:
                        np.testing.assert_array_equal(mob.data[name], snapshot[name])
                again = prepare_triangle_frame(scene, leaf_cache=cache, patch_rows=rows)
                self.assertEqual([[array.tobytes() for array in _draw_arrays(draw)] for draw in again.draws], before)
                self.assertEqual(frame.source_bytes, sum(mob.data.nbytes for mob in scene.mobjects))

    def test_a_path_that_shows_nothing_is_neither_read_nor_drawn(self):
        for style in ({"stroke_width": 0}, {"stroke_width": 0, "stroke_opacity": 1},
                      {"stroke_width": 4, "stroke_opacity": 0}):
            for rows in (False, True):
                with self.subTest(rows=rows, **style):
                    path = Square(fill_opacity=0, fill_border_width=2, **style)
                    frame = prepare_triangle_frame(build_scene(path), patch_rows=rows)
                    self.assertEqual(frame.draws, [])
                    self.assertEqual(frame.cache_stats["gpu_border_source_updates"], 0)

    def test_a_strokes_strip_follows_its_largest_curve_and_the_zoom(self):
        # Two strip vertices a step: two steps, and one more for each
        # hundredth of a unit, at zoom 1, in the square root of the area of
        # the curve's triangle (.05 here), up to 32 in all.
        path = VMobject(fill_opacity=0, stroke_width=4)
        path.set_points([[0, 0, 0], [.1, 0, 0], [.1, .05, 0], [.2, .1, 0], [.3, .15, 0]])
        line = VMobject(fill_opacity=0, stroke_width=4)
        line.set_points([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
        for depth in (False, True):
            path.depth_test = line.depth_test = depth
            for zoom, count in ((1, 14), (.5, 24), (.01, 64), (100, 4)):
                for rows in (False, True):
                    with self.subTest(depth=depth, zoom=zoom, rows=rows):
                        scene = build_scene(path, line)
                        scene.camera.frame.scale(zoom)
                        frame = prepare_triangle_frame(scene, patch_rows=rows, coalesce=False)
                        pipeline = "stroke_depth" if depth else "stroke"
                        self.assertEqual([(draw.pipeline, draw.count, draw.instances) for draw in frame.draws],
                                         [(pipeline, count, 2), (pipeline, 4, 1)])
                        joined, = prepare_triangle_frame(scene, patch_rows=rows).draws
                        self.assertEqual((joined.pipeline, joined.count, joined.instances), (pipeline, count, 3))

    def test_authored_fill_stroke_order_z_index_and_depth_survive_preparation(self):
        raised = Square(fill_color=RED, fill_opacity=1, stroke_color=BLUE,
                        stroke_width=8, z_index=5)
        behind = Circle(fill_color=GREEN, fill_opacity=1, stroke_color=YELLOW,
                        stroke_width=8, stroke_behind=True)
        depth = Square(fill_color=WHITE, fill_opacity=1, stroke_width=0, depth_test=True)
        expected = [("stroke", YELLOW), ("patch", GREEN), ("patch_depth", WHITE),
                    ("patch", RED), ("stroke", BLUE)]
        for rows in (False, True):
            with self.subTest(rows=rows):
                frame = prepare_triangle_frame(build_scene(raised, behind, depth), patch_rows=rows)
                self.assertEqual(len(frame.draws), len(expected))
                for draw, (pipeline, color) in zip(frame.draws, expected):
                    self.assertEqual(draw.pipeline, pipeline)
                    np.testing.assert_allclose(_first_rgba(draw)[:3], color_to_rgb(color), atol=1e-7)

    def test_rotated_fill_retains_plane_area_and_mixed_depth_overlay(self):
        for rows in (False, True):
            with self.subTest(rows=rows):
                fill, = prepare_triangle_frame(get_fixture("rotated_plane").build(), patch_rows=rows).draws
                self.assertAlmostEqual(_fill_area(fill), 2.4 ** 2, places=5)
                self.assertGreater(np.ptp(_patch_curves(fill)[:, 1, 2]), 0.5)
                mixed = prepare_triangle_frame(get_fixture("mixed_depth").build(), patch_rows=rows, coalesce=False)
                self.assertEqual([draw.pipeline for draw in mixed.draws], ["patch_depth", "patch_depth", "patch"])
                self.assertEqual(mixed.draws[-1].uniforms["is_fixed_in_frame"], 1.0)

    def test_source_morph_refills_the_concave_outline(self):
        probes = [(-1.5, 1.5), (-1 / 3, 1 / 3)]
        for rows in (False, True):
            with self.subTest(rows=rows):
                path, cache = concave_quad(0), LeafCache()
                scene = build_scene(path)
                original_points = path.get_points().copy()
                first, = prepare_triangle_frame(scene, leaf_cache=cache, patch_rows=rows).draws
                path.set_points(concave_quad(1).get_points().copy())
                self.assertEqual(path.get_points().shape, original_points.shape)
                last, = prepare_triangle_frame(scene, leaf_cache=cache, patch_rows=rows).draws
                self.assertAlmostEqual(_fill_area(first), 16, places=5)
                self.assertAlmostEqual(_fill_area(last), 4, places=5)
                np.testing.assert_array_equal(_winding(first, probes) != 0, [True, True])
                np.testing.assert_array_equal(_winding(last, probes) != 0, [True, False])

    def test_primitives_draw_their_own_rows_through_their_own_pipelines(self):
        with TemporaryDirectory() as directory:
            filename = Path(directory) / "sample.png"
            Image.new("RGBA", (3, 2), (31, 95, 181, 173)).save(filename)
            sheet = {"u_range": (-1, 1), "v_range": (-1, 1), "resolution": (3, 3)}
            shapes = [DotCloud([[0, 0, 0], [1, 0, 0], [2, 0, 0]]), ImageMobject(str(filename), height=1),
                      Surface(**sheet), TexturedSurface(Surface(**sheet), str(filename))]
            for depth in (False, True):
                with self.subTest(depth=depth):
                    for shape in shapes:
                        shape.depth_test = depth
                    frame = prepare_triangle_frame(build_scene(*shapes))
                    suffix = "_depth" if depth else ""
                    # A dot is four strip vertices an instance; the rest are
                    # triangles, a surface's from its two by two cells.
                    self.assertEqual([(draw.pipeline, draw.count, draw.instances) for draw in frame.draws],
                                     [("dot" + suffix, 4, 3), ("image" + suffix, 6, 1),
                                      ("surface" + suffix, 24, 1), ("texsurface" + suffix, 24, 1)])
                    for shape, draw in zip(shapes, frame.draws):
                        rows = shape.get_shader_data()
                        self.assertEqual(draw.vertices.tobytes(), rows.tobytes())
                        self.assertFalse(np.shares_memory(draw.vertices, rows))
                    self.assertEqual(frame.source_bytes, sum(draw.vertices.nbytes for draw in frame.draws))
                    # Image and textured surface name the one file they share.
                    (key, payload), = frame.texture_data.items()
                    self.assertEqual(payload, filename.read_bytes())
                    self.assertEqual([draw.textures for draw in frame.draws],
                                     [{}, {"Texture": key}, {}, {"LightTexture": key, "DarkTexture": key}])

    def test_a_surface_left_no_triangles_draws_nothing(self):
        surface = Surface(resolution=(3, 3))
        with patch.object(surface, "get_shader_data", return_value=surface.get_shader_data()[:0]):
            self.assertEqual(prepare_triangle_frame(build_scene(surface)).draws, [])

    def test_what_cannot_be_drawn_is_refused(self):
        with self.assertRaisesRegex(UnsupportedPrototype, "Point awaits primitive integration"):
            prepare_triangle_frame(build_scene(Square(), Point()))

        def square(field, row, value):
            shape = Square(fill_opacity=1, stroke_width=0)
            shape.data[field][row] = value
            return shape

        for rows in (False, True):
            for shape, error, message in (
                    (square("point", 2, [1, 1, 1]), UnsupportedPrototype, "nonplanar"),
                    (square("point", 2, np.nan), ValueError, "must be finite"),
                    (square("fill_border_width", 2, -1), ValueError, "widths must be nonnegative")):
                with self.subTest(rows=rows, refused=message), np.errstate(invalid="ignore"), \
                        self.assertRaisesRegex(error, message):
                    prepare_triangle_frame(build_scene(shape), patch_rows=rows)


class TriangleSceneLeafCache(unittest.TestCase):
    """What the package keeps of a scene's paths from frame to frame, their
    curve records or their rows."""

    def setUp(self):
        self.scene = get_fixture("curved_fill").build()
        self.path = self.scene.mobjects[0]

    def prepare(self, cache, rows, **kwargs):
        return prepare_triangle_frame(self.scene, leaf_cache=cache, patch_rows=rows, **kwargs)

    def test_retained_bytes_and_lifetime_are_bounded(self):
        for rows in (False, True):
            with self.subTest(rows=rows):
                self.scene = build_scene(self.path)
                cache = LeafCache()
                first = self.prepare(cache, rows)
                size = first.cache_stats["retained_bytes"]
                self.assertGreater(size, self.path.data.nbytes)  # Its own copy of the rows, and what it made of them.
                # The run a fill is drawn as is assembled once.
                again = self.prepare(cache, rows)
                self.assertEqual((again.cache_stats["gpu_border_assemblies"],
                                  again.cache_stats["gpu_border_source_updates"]), (1, 1))
                cache.clear()
                self.assertEqual(cache.gpu_border_cache.nbytes, 0)
                self.assertEqual(self.prepare(cache, rows).cache_stats["gpu_border_source_updates"], 2)
                # Room for one path of two: what is let go is read again, and
                # every frame is drawn whole.
                cache = LeafCache(max_bytes=size)
                self.scene = build_scene(self.path, self.path.copy())
                for updates in (2, 4):
                    bounded = self.prepare(cache, rows)
                    self.assertEqual(bounded.cache_stats["gpu_border_source_updates"], updates)
                    self.assertGreater(bounded.cache_stats["retained_bytes"], 0)
                    self.assertLessEqual(bounded.cache_stats["retained_bytes"], size)
                    self.assertAlmostEqual(_fill_area(bounded.draws[0]), 2 * _fill_area(first.draws[0]), places=5)
                cache = LeafCache()
                self.assertGreater(self.prepare(cache, rows).cache_stats["retained_bytes"], size)
                self.assertTrue(cache.knows(self.path))
                self.scene = build_scene()
                self.assertEqual(self.prepare(cache, rows).cache_stats["retained_bytes"], 0)
                self.assertFalse(cache.knows(self.path))

    def test_a_surfaces_net_is_read_once_and_goes_with_it(self):
        surface, cache = Surface(resolution=(5, 5)), LeafCache()
        for drawn, updates in (([surface], 1), ([surface], 1), ([surface, surface.copy()], 2), ([], 2)):
            self.scene = build_scene(*drawn)
            frame = self.prepare(cache, True, net_surfaces=True, coalesce=False)
            self.assertEqual([draw.net.nbytes for draw in frame.draws], [surface.data.nbytes] * len(drawn))
            self.assertEqual(frame.cache_stats["gpu_net_updates"], updates)
            self.assertEqual(frame.source_bytes, surface.data.nbytes * len(drawn))
            self.assertEqual(frame.cache_stats["retained_gpu_net_bytes"] > 0, bool(drawn))

    def test_retained_arrays_cannot_be_changed_by_frame_consumers(self):
        self.path.set_style(fill_border_width=4)
        gradient, = get_fixture("gradient_curve").build().mobjects
        self.scene = build_scene(self.path, gradient, Surface(resolution=(5, 5)))
        for rows in (False, True):
            with self.subTest(rows=rows):
                cache = LeafCache()
                frame, again = (self.prepare(cache, rows, net_surfaces=True) for _ in range(2))
                self.assertEqual([draw.pipeline for draw in frame.draws], ["patch", "patch", "surface_depth"])
                self.assertIsNotNone(frame.draws[1].paint)
                for draw, held in zip(frame.draws, again.draws):
                    arrays = _draw_arrays(draw)
                    self.assertTrue(arrays)
                    for array, kept in zip(arrays, _draw_arrays(held), strict=True):
                        self.assertIs(kept, array)
                        with self.assertRaises(ValueError):
                            array.setflags(write=True)
                        with self.assertRaises(ValueError):
                            array[:] = 0

    @bytes_policy
    def test_only_changed_paths_are_read_again_and_contour_changes_keep_holes(self):
        for rows in (False, True):
            with self.subTest(rows=rows):
                other = get_fixture("annulus_hole").build().mobjects[0]
                self.scene, cache = build_scene(self.path, other), LeafCache()
                first = self.prepare(cache, rows, coalesce=False)
                self.assertEqual(first.cache_stats["gpu_border_source_updates"], 2)
                original = other.get_points().copy()
                other.data["point"][:, :2] *= 0.9  # Deliberately no revision notification.
                frame = self.prepare(cache, rows, coalesce=False)
                self.assertEqual(frame.cache_stats["gpu_border_source_updates"], 3)
                for before, after in zip(_draw_arrays(first.draws[0]), _draw_arrays(frame.draws[0]), strict=True):
                    self.assertIs(after, before)
                self.assertAlmostEqual(_fill_area(frame.draws[1]), 0.81 * _fill_area(first.draws[1]), places=5)
                np.testing.assert_array_equal(_winding(frame.draws[1], [(0, 0), (0.75, 0)]) != 0, [False, True])
                other.set_points(original[:len(original) // 2])  # The outer contour alone.
                updated = self.prepare(cache, rows, coalesce=False)
                self.assertEqual(updated.cache_stats["gpu_border_source_updates"], 4)
                np.testing.assert_array_equal(_winding(updated.draws[1], [(0, 0), (0.75, 0)]) != 0, [True, True])

    @bytes_policy
    def test_a_repaint_does_not_hide_a_move(self):
        for rows in (False, True):
            with self.subTest(rows=rows):
                cache, moved = LeafCache(), self.path.copy()
                self.scene = build_scene(moved)
                before, = self.prepare(cache, rows).draws
                moved.data["fill_rgba"][:, 3] = .25  # Deliberately no revision notification.
                moved.data["point"][:, 0] += .125
                after, = self.prepare(cache, rows).draws
                self.assertEqual(_first_rgba(after)[3], .25)
                np.testing.assert_allclose(_patch_curves(after), _patch_curves(before) + [.125, 0, 0], atol=1e-6)

    def test_a_paths_rows_are_expanded_only_for_what_it_shows(self):
        # Three a curve, once for a fill's records and once for a stroke's
        # instances. Rows are sent as they are: the driver gathers them
        # (row_finalize.wgsl).
        gather = Mobject.get_shader_data
        for opacity, width, shown in ((1, 0, ["patch"]), (0, 4, ["stroke"]), (1, 4, ["patch", "stroke"])):
            for rows in (False, True):
                with self.subTest(shown=shown, rows=rows), \
                        patch.object(Mobject, "get_shader_data", autospec=True, side_effect=gather) as gathered:
                    self.scene = build_scene(Circle(fill_opacity=opacity, stroke_width=width))
                    self.assertEqual([draw.pipeline for draw in self.prepare(LeafCache(), rows).draws], shown)
                    self.assertEqual(gathered.call_count, 0 if rows else len(shown))

    @revision_policy
    def test_a_kept_reading_stands_for_the_frame_and_the_revision_it_is_kept_at(self):
        # For the retained frame (docs/phase_b4_plan.md), which keeps a path's
        # draws without reading it: read_at says a read would be handed back,
        # held which one this frame used, keep that it is used again.
        cache, path, equal = LeafCache(), self.path, self.path.copy()

        def state(mobject):
            return cache.knows(mobject), cache.read_at(mobject), cache.held(mobject)

        cache.begin_frame()
        self.assertEqual(state(path), (False, False, None))
        self.assertIsNone(cache.keep(path))
        classes = cache.classify(path)
        self.assertEqual(state(path), (True, True, classes))
        cache.finish_frame()
        cache.begin_frame()
        self.assertEqual(state(path), (True, True, None))
        self.assertIs(cache.keep(path), classes)
        self.assertEqual(state(path), (True, True, classes))
        # Its revision moves: kept as it is, it is still the older one's, and
        # at the new one, whose rows the caller compared, it is handed back.
        path.note_changed_data()
        self.assertIs(cache.keep(path), classes)
        self.assertFalse(cache.read_at(path))
        self.assertIs(cache.keep(path, revision=path.revision), classes)
        self.assertTrue(cache.read_at(path))
        self.assertIs(cache.classify(path), classes)
        # An equal path takes what was read of this one.
        self.assertEqual(state(equal), (False, False, None))
        cache.adopt(equal, classes)
        self.assertEqual(state(equal), (True, True, classes))
        with bytes_policy:  # Every read reads.
            cache.begin_frame()
            self.assertEqual(state(path), (True, False, None))

    def test_what_a_path_shows_is_not_told_by_the_address_it_took_over(self):
        hidden = VMobject(fill_opacity=0, stroke_width=0).set_points(self.path.get_points())
        for rows in (False, True):
            with self.subTest(rows=rows):
                cache = LeafCache()
                self.scene = build_scene(hidden)
                self.assertEqual(self.prepare(cache, rows).draws, [])
                # The state an id reuse leaves: the hidden path is gone and
                # Python gave this one its address.
                owner, _, classes, frame = cache._classes.pop(id(hidden))
                cache._classes[id(self.path)] = (owner, self.path.revision, classes, frame)
                self.assertFalse(cache.knows(self.path))
                self.scene = build_scene(self.path)
                self.assertEqual([draw.pipeline for draw in self.prepare(cache, rows).draws], ["patch"])

    def test_a_refused_outline_never_draws_the_one_before_it(self):
        flat = self.path.get_points().copy()
        bent = flat.copy()
        bent[2, 2] += 0.5
        for rows in (False, True):
            with self.subTest(rows=rows):
                cache = LeafCache()
                first, = self.prepare(cache, rows).draws
                self.path.set_points(bent)
                for attempt in range(2):
                    with self.subTest(attempt=attempt), self.assertRaisesRegex(UnsupportedPrototype, "nonplanar"):
                        self.prepare(cache, rows)
                self.path.set_points(flat)
                again, = self.prepare(cache, rows).draws
                np.testing.assert_array_equal(_patch_curves(again), _patch_curves(first))

    @bytes_policy
    def test_float64_paint_overflow_is_refused_cached_or_not(self):
        for rows in (False, True):
            with self.subTest(rows=rows):
                self.scene = get_fixture("curved_fill").build()
                self.path, = self.scene.mobjects
                cache = LeafCache()
                first, = self.prepare(cache, rows).draws
                preserved = [array.tobytes() for array in _draw_arrays(first)]
                self.path.data = self.path.data.astype(np.dtype([
                    (name, "f8", self.path.data.dtype.fields[name][0].shape)
                    for name in self.path.data.dtype.names]))
                self.path.data["fill_rgba"][:, 0] = 1e300
                self.assertTrue(np.isfinite(self.path.data["fill_rgba"]).all())
                source = self.path.data.tobytes()
                for held in (cache, cache, LeafCache()):
                    with np.errstate(over="ignore"), self.assertRaisesRegex(
                            ValueError, "paint must be four finite float32 values"):
                        self.prepare(held, rows)
                self.assertEqual(self.path.data.tobytes(), source)
                self.assertEqual([array.tobytes() for array in _draw_arrays(first)], preserved)
                self.path.data["fill_rgba"][:, 0] = .25
                painted, = self.prepare(cache, rows).draws
                self.assertEqual(_first_rgba(painted)[0], .25)
                np.testing.assert_array_equal(_patch_curves(painted), _patch_curves(first))

    def test_translucent_painted_shaded_and_depth_fills_keep_their_own_stencil_count(self):
        def pair(kind):
            shapes = [Square(fill_color=RED, fill_opacity=1, stroke_width=0, fill_border_width=20).shift([x, 0, 0])
                      for x in (-.5, .5)]
            for shape in shapes:
                if kind == "translucent":
                    shape.data["fill_rgba"][:, 3] = .999
                elif kind == "painted":
                    shape.data["fill_rgba"][0] = [0, 0, 1, 1]
                elif kind == "fading":  # A gradient of its opacity alone.
                    shape.data["fill_rgba"][0, 3] = .5
                elif kind == "shaded":
                    shape.uniforms["shading"] = [.2, 0, 0]
                elif kind == "depth":
                    shape.depth_test = True
            return build_scene(*shapes)

        # (pipeline, painted, the group of each object) per draw: objects of
        # one group are counted together, and only opaque painter fills of one
        # colour may be. A paint field is one draw's.
        for kind, expected in (("opaque", [("patch", False, [0, 0])]),
                               ("translucent", [("patch", False, [0, 1])]),
                               ("depth", [("patch_depth", False, [0, 1])]),
                               ("painted", [("patch", True, [0])] * 2),
                               ("fading", [("patch", True, [0])] * 2),
                               ("shaded", [("patch", True, [0])] * 2)):
            for rows in (False, True):
                with self.subTest(kind=kind, rows=rows):
                    draws = prepare_triangle_frame(pair(kind), patch_rows=rows).draws
                    self.assertEqual([(draw.pipeline, draw.paint is not None,
                                       [group for _, _, group in draw.patch_layout]) for draw in draws], expected)
                    self.assertTrue(all(bordered for draw in draws for _, bordered, _ in draw.patch_layout))


class TriangleScenePrograms(unittest.TestCase):
    """The leaves drawn as the program an animation left on them, over its
    endpoints' rows, and those it cannot stand for, drawn from their own."""

    @staticmethod
    def blended(shape, target, alpha=.5):
        """``shape`` part of the way to ``target``, as Transform leaves it:
        the blend pending, its own rows unwritten."""
        shape.align_data_and_family(target)
        assert shape.blend_program(shape.copy(), target, alpha, defer=True)
        return shape

    def test_a_program_is_drawn_as_the_rows_it_stands_for_would_be(self):
        for draws, style in ((2, {}), (2, {"depth_test": True}), (2, {"stroke_behind": True}),
                             (2, {"depth_test": True, "stroke_behind": True}),
                             (1, {"stroke_width": 0}), (1, {"fill_opacity": 0}),
                             (1, {"fill_opacity": 0, "depth_test": True})):  # A stroke that lies on no fill.
            with self.subTest(**style):
                shape = self.blended(Circle(**{"fill_opacity": .6, "stroke_width": 6, **style}),
                                     Square(**{"fill_opacity": .9, "stroke_width": 10, **style}))
                scene = build_scene(shape)
                program = prepare_triangle_frame(scene, programs=True)
                self.assertFalse(shape._program["materialized"], "the frame read the rows")
                rows = prepare_triangle_frame(scene)
                for frame, drawn in ((program, True), (rows, False)):
                    self.assertEqual([draw.program is not None for draw in frame.draws], [drawn] * draws)
                self.assertEqual([(draw.pipeline, draw.instances, draw.uniforms) for draw in program.draws],
                                 [(draw.pipeline, draw.instances, draw.uniforms) for draw in rows.draws])
                sources = program.draws[0].program["sources"]
                self.assertEqual(program.source_bytes, sum(source.nbytes for source in sources))

    def test_a_program_that_cannot_stand_for_the_rows_gives_way_to_them(self):
        def shaded(shape):
            shape.uniforms["shading"] = [.2, 0, 0]

        def painted(shape, opacity=.5):
            for end in shape._program["sources"]:
                end.set_fill([RED, BLUE], opacity=opacity)

        def painted_unseen(shape):  # A stroke's instances never read the fill.
            painted(shape, opacity=0)

        def longer(shape):
            shape._program["sources"] = tuple(end.copy().insert_n_curves(4) for end in shape._program["sources"])

        def without_a_curve(shape):
            for path in (shape, *shape._program["sources"]):
                path._data = path._data[:1]

        for change, drawn in ((shaded, []), (painted, []), (longer, []), (without_a_curve, []),
                              (painted_unseen, ["stroke"])):
            with self.subTest(change.__name__):
                shape = self.blended(Circle(fill_opacity=.6, stroke_width=6), Square(fill_opacity=.9, stroke_width=10))
                change(shape)
                program, rows = (prepare_triangle_frame(build_scene(shape), programs=on) for on in (True, False))
                self.assertEqual([draw.pipeline for draw in program.draws if draw.program is not None], drawn)
                if not drawn:
                    self.assertEqual([[array.tobytes() for array in _draw_arrays(draw)] for draw in program.draws],
                                     [[array.tobytes() for array in _draw_arrays(draw)] for draw in rows.draws])

    def test_endpoints_are_packed_once_and_again_when_one_moves(self):
        shape = self.blended(Circle(fill_opacity=.6), Square(fill_opacity=.9))
        start, target = shape._program["sources"]
        scene, cache = build_scene(shape), LeafCache()
        geometry = triangle_scene.gpu_program_geometry
        with patch.object(geometry, "pack_rows", wraps=geometry.pack_rows) as packed, \
                patch.object(geometry, "blend_sources", wraps=geometry.blend_sources) as based, \
                patch.object(geometry, "ProgramRecipe", wraps=geometry.ProgramRecipe) as summed:
            for alpha, moved, reads in ((.2, None, (2, 1, 1)), (.4, None, (2, 1, 1)),
                                        (.6, start, (3, 2, 2)), (.8, target, (4, 3, 3))):
                if moved is not None:
                    moved.shift([.5, 0, 0])
                shape.blend_program(start, target, alpha, defer=True)
                fill, stroke = prepare_triangle_frame(scene, leaf_cache=cache, programs=True).draws
                self.assertEqual((packed.call_count, based.call_count, summed.call_count), reads)
                self.assertEqual((fill.program["scalars"], stroke.program["scalars"]), ([alpha], [alpha]))
                for rows, end in zip(fill.program["sources"], (start, target)):
                    np.testing.assert_array_equal(rows[:, :3], end.get_points())
            # A fade of the start alone reads what the blend read of it.
            shape.record_program("paint", (start,), [.5, .5], lambda: None, defer=True)
            fill, stroke = prepare_triangle_frame(scene, leaf_cache=cache, programs=True).draws
            self.assertEqual((packed.call_count, based.call_count, summed.call_count), (4, 3, 4))
            self.assertEqual([len(draw.program["sources"]) for draw in (fill, stroke)], [1, 1])

    def test_an_endpoint_is_not_told_by_the_address_it_took_over(self):
        # A play's endpoints are its own copies, gone when it ends: the next
        # play's can land where they were, at the revision they had.
        shape = self.blended(Circle(fill_opacity=.6), Square(fill_opacity=.9))
        start, target = shape._program["sources"]
        scene, cache = build_scene(shape), LeafCache()
        prepare_triangle_frame(scene, leaf_cache=cache, programs=True)
        owner, _, rows = cache.program_sources[id(target)]
        cache.program_sources[id(start)] = (owner, start.revision, rows)
        fill, _ = prepare_triangle_frame(scene, leaf_cache=cache, programs=True).draws
        np.testing.assert_array_equal(fill.program["sources"][0][:, :3], start.get_points())

    def test_a_surfaces_program_is_a_blend_of_nets_of_its_size_or_nothing(self):
        def another_kind(surface):
            surface._program["kind"] = "paint"

        def other_nets(surface):
            surface._program["sources"] = tuple(Surface(resolution=(5, 5)) for _ in range(2))

        for change, drawn in ((None, True), (another_kind, False), (other_nets, False)):
            with self.subTest(change=change and change.__name__):
                surface = self.blended(Surface(resolution=(3, 3)), Surface(resolution=(3, 3)).shift([1, 0, 0]))
                if change is not None:
                    change(surface)
                draw, = prepare_triangle_frame(build_scene(surface), net_surfaces=True, programs=True).draws
                self.assertEqual((draw.net_shape[:2], draw.program is not None, draw.net is None),
                                 ((3, 3), drawn, drawn))
                if not drawn:
                    np.testing.assert_array_equal(draw.net[:, :3], surface.data["point"])

    def test_a_surfaces_program_is_reserved_for_the_rounder_of_its_ends(self):
        # A net halfway between two bends no more than the rounder of them,
        # whichever it leaves; the next play's ends are looked at afresh.
        flat, ball = Surface(resolution=(5, 5)), Sphere(resolution=(5, 5))
        rounder = max(prepare_triangle_frame(build_scene(end), net_surfaces=True).draws[0].net_density
                      for end in (flat, ball))
        surface, cache = flat.copy(), LeafCache()
        scene = build_scene(surface)
        for ends, density in (((flat, flat), 0), ((flat, ball), rounder), ((flat, flat), 0), ((ball, flat), rounder)):
            self.assertTrue(surface.blend_program(*ends, .5, defer=True))
            draw, = prepare_triangle_frame(scene, leaf_cache=cache, net_surfaces=True, programs=True).draws
            self.assertIsNotNone(draw.program)
            self.assertAlmostEqual(draw.net_density, density)

    def test_a_textured_surfaces_blend_keeps_its_textures(self):
        with TemporaryDirectory() as directory:
            filename = Path(directory) / "sample.png"
            Image.new("RGBA", (3, 2), (31, 95, 181, 173)).save(filename)
            sheet = TexturedSurface(Surface(resolution=(3, 3)), str(filename))
            still, = prepare_triangle_frame(build_scene(sheet), net_surfaces=True).draws
            moving, = prepare_triangle_frame(build_scene(self.blended(sheet, sheet.copy().shift([1, 0, 0]))),
                                             net_surfaces=True, programs=True).draws
            self.assertEqual((still.program, moving.net), (None, None))
            self.assertEqual(set(moving.textures), {"LightTexture", "DarkTexture"})
            self.assertEqual((moving.pipeline, moving.textures), (still.pipeline, still.textures))


@requires_lyon
class TriangleSceneMeshes(unittest.TestCase):
    """The reference's fills, as meshes of the Lyon helper's."""

    @classmethod
    def setUpClass(cls):
        cls.tessellator = LyonFillTessellator()

    def test_disappearing_fill_has_no_geometry(self):
        for points in (np.empty((0, 3)), np.zeros((1, 3)), np.zeros((5, 3))):
            with self.subTest(source_points=len(points)):
                path = VMobject(fill_opacity=1, stroke_width=0)
                path.set_points(points)
                frame = reference.prepare_triangle_frame(build_scene(path), self.tessellator)
                self.assertEqual(frame.draws, [])
                self.assertEqual(frame.limitations, [])

    def test_visible_plane_fit_residual_cannot_spend_the_curve_error_budget(self):
        path = closed_contours([
            (-1e-5, -1e-5, 0), (1e-5, -1e-5, 0),
            (1e-5, 1e-5, 0), (-1e-5, 1e-5, 1e-7),
        ])
        scene = build_scene(path, resolution=(768, 432))
        scene.camera.frame.scale(1e-5).reorient(25, 35, 5)
        scene.camera.refresh_uniforms()
        points = path.get_points().copy()
        xy, origin, basis, _ = planar_coordinates(points)
        # The old world-space plane threshold accepts this source, and the
        # perspective map is well-defined, but its fitted plane is visibly wrong.
        reference.world_to_pixel(points, scene.camera.uniforms, scene.camera.draw_fbo.size)
        error = np.linalg.norm(_camera_pixels(points, scene.camera)
                               - _camera_pixels(xy @ basis + origin, scene.camera), axis=1)
        self.assertGreater(float(error.max()), 0.01)
        with self.assertRaises(UnsupportedPrototype):
            reference.prepare_triangle_frame(scene, self.tessellator, pixel_tolerance=0.01)

    def test_source_frame_corpus_prepares_and_matches_coverage_probes(self):
        for case in renderer_cases():
            if case.name in ("gradient_curve", "fill_border_wide"):
                continue
            with self.subTest(fixture=case.name):
                frame = reference.prepare_triangle_frame(case.build(), self.tessellator)
                self.assertEqual(frame.limitations, [])
                for draw in frame.draws:
                    self.assertTrue(np.isfinite(draw.vertices["point"]).all())
                    if draw.indices is not None and draw.indices.size:
                        self.assertLess(int(draw.indices.max()), len(draw.vertices))
                if case.probes:
                    fills = [draw for draw in frame.draws if draw.indices is not None]
                    coverage = np.zeros(len(case.probes), dtype=bool)
                    for draw in fills:
                        coverage |= _covered(draw, [probe.point for probe in case.probes])
                    np.testing.assert_array_equal(coverage, [probe.covered for probe in case.probes])

    def test_preparation_and_mesh_edits_do_not_mutate_source_points_or_styles(self):
        scene = get_fixture("stroke_behind_overlap").build()
        columns = ("point", "fill_rgba", "stroke_rgba", "stroke_width", "fill_border_width")
        snapshots = [{name: mob.data[name].copy() for name in columns} for mob in scene.mobjects]
        frame = reference.prepare_triangle_frame(scene, self.tessellator)
        for draw in frame.draws:
            draw.vertices["point"][:] = 999
            if draw.indices is not None:
                draw.indices[:] = 0
        for mob, snapshot in zip(scene.mobjects, snapshots):
            for name in columns:
                np.testing.assert_array_equal(mob.data[name], snapshot[name])

    def test_authored_fill_stroke_order_z_index_and_depth_survive_preparation(self):
        raised = Square(fill_color=RED, fill_opacity=1, stroke_color=BLUE,
                        stroke_width=8, z_index=5)
        behind = Circle(fill_color=GREEN, fill_opacity=1, stroke_color=YELLOW,
                        stroke_width=8, stroke_behind=True)
        depth = Square(fill_color=WHITE, fill_opacity=1, stroke_width=0, depth_test=True)
        frame = reference.prepare_triangle_frame(build_scene(raised, behind, depth), self.tessellator)
        expected = [("stroke", YELLOW), ("surface", GREEN), ("surface_depth", WHITE),
                    ("surface", RED), ("stroke", BLUE)]
        self.assertEqual(len(frame.draws), len(expected))
        for draw, (pipeline, color) in zip(frame.draws, expected):
            self.assertEqual(draw.pipeline, pipeline)
            channel = "stroke_rgba" if pipeline.startswith("stroke") else "rgba"
            np.testing.assert_allclose(draw.vertices[channel][0, :3], color_to_rgb(color), atol=1e-7)

    def test_rotated_mesh_retains_plane_area_and_mixed_depth_overlay(self):
        scene = get_fixture("rotated_plane").build()
        frame = reference.prepare_triangle_frame(scene, self.tessellator)
        fill = frame.draws[0]
        self.assertAlmostEqual(_area(fill), 2.4 ** 2, places=5)
        self.assertGreater(np.ptp(fill.vertices["point"][:, 2]), 0.5)
        mixed = reference.prepare_triangle_frame(get_fixture("mixed_depth").build(), self.tessellator,
                                                 coalesce=False)
        self.assertEqual([draw.pipeline.endswith("_depth") for draw in mixed.draws],
                         [True, True, False])
        self.assertEqual(mixed.draws[-1].uniforms["is_fixed_in_frame"], 1.0)

    def test_source_morph_rebuilds_correct_concave_coverage(self):
        path = concave_quad(0)
        scene = build_scene(path)
        original_points = path.get_points().copy()
        first = reference.prepare_triangle_frame(scene, self.tessellator).draws[0]
        path.set_points(concave_quad(1).get_points().copy())
        self.assertEqual(path.get_points().shape, original_points.shape)
        last = reference.prepare_triangle_frame(scene, self.tessellator).draws[0]
        self.assertAlmostEqual(_area(first), 16, places=5)
        self.assertAlmostEqual(_area(last), 4, places=5)
        probes = [(-1.5, 1.5), (-1 / 3, 1 / 3)]
        np.testing.assert_array_equal(_covered(first, probes), [True, True])
        np.testing.assert_array_equal(_covered(last, probes), [True, False])


@requires_lyon
class TriangleSceneMeshCache(unittest.TestCase):
    def setUp(self):
        self.tessellator = LyonFillTessellator()
        self.cache = reference.TriangleMeshCache()
        self.scene = get_fixture("curved_fill").build()
        self.path = self.scene.mobjects[0]

    def prepare(self, **kwargs):
        return reference.prepare_triangle_frame(self.scene, self.tessellator,
                                                mesh_cache=self.cache, **kwargs)

    def assert_quality(self, frame, tolerance=0.25):
        self.assertLessEqual(_max_boundary_error(self.path, frame.draws[0], self.scene.camera),
                             tolerance + 1e-4)

    def test_opaque_constant_painter_borders_coalesce_without_changing_object_order(self):
        red = Square(fill_color=RED, fill_opacity=1, stroke_width=0, fill_border_width=20)
        blue = Circle(fill_color="#0000ff", fill_opacity=1, stroke_width=0, fill_border_width=20).shift([.2, .1, 0])
        self.scene = build_scene(red, blue)
        source = [(shape.data["point"].copy(), shape.data["fill_rgba"].copy()) for shape in (red, blue)]
        separate = self.prepare(fill_borders=True, coalesce=False)
        self.assertEqual(len(separate.draws), 2)
        self.assertTrue(all(not draw.coverage for draw in separate.draws))
        merged = self.prepare(fill_borders=True)
        self.assertEqual(len(merged.draws), 1)
        np.testing.assert_array_equal(merged.draws[0].vertices[merged.draws[0].indices],
            np.concatenate([draw.vertices[draw.indices] for draw in separate.draws]))
        for shape, (points, rgba) in zip((red, blue), source):
            np.testing.assert_array_equal(shape.data["point"], points)
            np.testing.assert_array_equal(shape.data["fill_rgba"], rgba)

    def test_translucent_paint_shading_and_depth_borders_keep_coverage_ownership(self):
        for kind in ("translucent", "paint", "shaded", "depth"):
            with self.subTest(kind=kind):
                shape = Square(fill_color=RED, fill_opacity=1, stroke_width=0, fill_border_width=20)
                if kind == "translucent":
                    shape.data["fill_rgba"][:, 3] = .999
                elif kind == "paint":
                    shape.data["fill_rgba"][0] = [0, 0, 1, 1]
                elif kind == "shaded":
                    shape.uniforms["shading"] = [.2, 0, 0]
                else:
                    shape.depth_test = True
                self.scene = build_scene(shape)
                frame = self.prepare(fill_borders=True)
                self.assertEqual(len(frame.draws), 1)
                self.assertTrue(frame.draws[0].coverage)

    @bytes_policy

    def test_fill_only_runs_skip_stroke_expansion_share_camera_and_preserve_exact_edits(self):
        other = self.path.copy().shift([1.5, 0, 0])
        self.scene = build_scene(self.path, other)
        source = [path.data.copy() for path in (self.path, other)]
        self.prepare()
        self.scene.camera.frame.scale(0.95)
        with (patch.object(self.path, "get_shader_data", side_effect=AssertionError("unused stroke data")),
              patch.object(other, "get_shader_data", side_effect=AssertionError("unused stroke data")),
              patch.object(reference, "projection_matrix", wraps=reference.projection_matrix) as projection):
            merged = self.prepare()
        self.assertEqual(len(merged.draws), 1)
        self.assertEqual(merged.mesh_cache_stats["hits"], 2)
        self.assertEqual(projection.call_count, 1)
        separate = self.prepare(coalesce=False)
        np.testing.assert_array_equal(
            merged.draws[0].vertices[merged.draws[0].indices],
            np.concatenate([draw.vertices[draw.indices] for draw in separate.draws]))
        for path, before in zip((self.path, other), source):
            # Derived normal/joint data may refresh; authored geometry/paint cannot.
            for field in ("point", "fill_rgba", "stroke_rgba", "stroke_width", "fill_border_width"):
                np.testing.assert_array_equal(path.data[field], before[field])
        other.data["point"][1, 0] += 0.125
        edited = self.prepare()
        self.assertEqual(edited.mesh_cache_stats["hits"], 1)
        self.assertEqual(edited.mesh_cache_stats["regenerations"], 1)
        self.assertFalse(np.array_equal(merged.draws[0].vertices, edited.draws[0].vertices))

    def test_unchanged_projection_reuses_error_but_tighter_quality_still_refines(self):
        self.prepare()
        self.prepare()  # Establish the first retained projection-error value.
        with patch.object(reference, "projection_scale_bound",
                          wraps=reference.projection_scale_bound) as bound:
            same = self.prepare()
            self.assertEqual(same.mesh_cache_stats["hits"], 1)
            bound.assert_not_called()
            # Lighting position affects draw uniforms, not geometric projection.
            self.scene.camera.light_source.shift([1, 0, 0])
            self.assertEqual(self.prepare().mesh_cache_stats["hits"], 1)
            bound.assert_not_called()
            self.assertEqual(self.prepare(pixel_tolerance=0.3).mesh_cache_stats["hits"], 1)
            bound.assert_not_called()
            refined = self.prepare(pixel_tolerance=0.025)
            self.assertEqual(refined.mesh_cache_stats["regenerations"], 1)
            self.assertGreater(bound.call_count, 0)
            self.assert_quality(refined, tolerance=0.025)

    def test_every_projection_dependency_rechecks_a_retained_mesh(self):
        def change_view(scene, path):
            view = list(scene.camera.uniforms["view"])
            view[12] += 0.25
            scene.camera.uniforms["view"] = view

        def change_rescale(scene, path):
            scale = list(scene.camera.uniforms["frame_rescale_factors"])
            scale[0] *= 1.25
            scene.camera.uniforms["frame_rescale_factors"] = scale

        def change_fixed(scene, path):
            path.uniforms["is_fixed_in_frame"] = 0.5

        def change_resolution(scene, path):
            width, height = scene.camera.draw_fbo.size
            scene.camera.draw_fbo.size = (width * 2, height)

        for change in (change_view, change_rescale, change_fixed, change_resolution):
            with self.subTest(dependency=change.__name__):
                self.cache = reference.TriangleMeshCache()
                self.scene = get_fixture("curved_fill").build()
                self.path = self.scene.mobjects[0]
                self.prepare()
                self.prepare()
                # Keep these exact camera uniforms, including deliberate direct
                # array/list edits that do not bump a broad camera revision.
                self.scene.camera.refresh_uniforms = lambda: None
                change(self.scene, self.path)
                # The bound is recomputed either per entry or, when the cache
                # batches its retained meshes, once for the frame.
                with patch.object(reference, "projection_scale_bound",
                                  wraps=reference.projection_scale_bound) as bound, \
                        patch.object(reference, "_batched_projection_errors",
                                     wraps=reference._batched_projection_errors) as batched:
                    self.prepare()
                    self.assertGreater(bound.call_count + batched.call_count, 0)

    def test_failed_projection_keys_never_turn_into_successful_cache_hits(self):
        for field in ("view", "frame_rescale_factors", "is_fixed_in_frame", "resolution"):
            with self.subTest(dependency=field):
                self.cache = reference.TriangleMeshCache()
                self.scene = get_fixture("curved_fill").build()
                self.path = self.scene.mobjects[0]
                self.prepare()
                self.prepare()
                self.scene.camera.refresh_uniforms = lambda: None
                if field == "resolution":
                    self.scene.camera.draw_fbo.size = (384, np.nan)
                elif field == "is_fixed_in_frame":
                    self.path.uniforms[field] = np.nan
                else:
                    values = list(self.scene.camera.uniforms[field])
                    values[0] = np.nan
                    self.scene.camera.uniforms[field] = values
                for attempt in range(2):
                    with self.subTest(attempt=attempt), self.assertRaisesRegex(
                            UnsupportedPrototype, "nonfinite"):
                        self.prepare()

    def test_camera_zoom_refines_before_quality_failure_and_reuses_on_return(self):
        first = self.prepare()
        self.assertEqual(first.mesh_cache_stats["regenerations"], 1)
        self.assert_quality(first)
        old_vertices = first.draws[0].vertices
        # Small steps fit within the refinement headroom; both source and
        # primitive buffers are retained despite distinct camera uniforms.
        for _ in range(5):
            self.scene.camera.frame.scale(0.95)
            frame = self.prepare()
            self.assertEqual(frame.mesh_cache_stats["hits"], 1)
            self.assertIs(frame.draws[0].vertices, old_vertices)
            self.assert_quality(frame)
        self.scene.camera.frame.scale(0.25)
        refined = self.prepare()
        self.assertEqual(refined.mesh_cache_stats["regenerations"], 1)
        self.assertGreater(len(refined.draws[0].vertices), len(old_vertices))
        self.assert_quality(refined)
        self.scene.camera.frame.scale(8)
        returned = self.prepare()
        self.assertEqual(returned.mesh_cache_stats["hits"], 1)
        self.assertIs(returned.draws[0].vertices, refined.draws[0].vertices)
        self.assertEqual(self.cache.stats["entries"], 1)

    @bytes_policy

    def test_uniform_opacity_updates_preserve_mesh_and_old_frames(self):
        first = self.prepare()
        vertices = first.draws[0].vertices.copy()
        indices = first.draws[0].indices
        points = self.path.get_points().copy()
        revision = self.path.revision
        # Public array writes must work even without a revision increment.
        self.path.data["fill_rgba"][:] = [.2, .4, .7, .35]
        self.assertEqual(self.path.revision, revision)
        with patch.object(reference, "_generate_mesh",
                          side_effect=AssertionError("paint rebuilt geometry")):
            updated = self.prepare()
            repeated = self.prepare()
        draw = updated.draws[0]
        self.assertIs(draw.indices, indices)
        np.testing.assert_array_equal(draw.vertices["point"], vertices["point"])
        np.testing.assert_array_equal(draw.vertices["d_normal_point"], vertices["d_normal_point"])
        np.testing.assert_allclose(draw.vertices["rgba"], np.tile([.2, .4, .7, .35], (len(draw.vertices), 1)))
        np.testing.assert_array_equal(first.draws[0].vertices, vertices)
        np.testing.assert_array_equal(self.path.get_points(), points)
        self.assertEqual(updated.mesh_cache_stats["regenerations"], 0)
        self.assertEqual(updated.mesh_cache_stats["paint_updates"], 1)
        self.assertEqual(repeated.mesh_cache_stats["paint_updates"], 0)
        self.assertEqual(updated.mesh_cache_stats["retained_bytes"], first.mesh_cache_stats["retained_bytes"])
        with self.assertRaises(ValueError):
            draw.vertices.flags.writeable = True

    @bytes_policy

    def test_float64_paint_overflow_rejects_cache_refresh_like_fresh_generation(self):
        first = self.prepare()
        preserved = first.draws[0].vertices.copy()
        self.path.data = self.path.data.astype(np.dtype([
            (name, "f8", self.path.data.dtype.fields[name][0].shape)
            for name in self.path.data.dtype.names]))
        self.path.data["fill_rgba"][:, 0] = 1e300
        self.assertTrue(np.isfinite(self.path.data["fill_rgba"]).all())
        source = self.path.data.tobytes()
        for cache in (self.cache, None):
            with self.subTest(cached=cache is not None), self.assertRaisesRegex(
                    ValueError, "attributes must be finite float32 values"):
                reference.prepare_triangle_frame(self.scene, self.tessellator, mesh_cache=cache)
        self.assertEqual(self.cache.stats["entries"], 0)
        self.assertEqual(self.path.data.tobytes(), source)
        np.testing.assert_array_equal(first.draws[0].vertices, preserved)

    def test_changed_paint_does_not_skip_geometry_or_camera_invalidation(self):
        self.prepare()
        self.path.set_fill(opacity=.3)
        self.scene.camera.frame.scale(.2)
        refined = self.prepare()
        self.assertEqual(refined.mesh_cache_stats["regenerations"], 1)
        self.assert_quality(refined)
        self.path.set_fill(opacity=.6)
        self.path.data["point"][:, 0] += .1
        moved = self.prepare()
        self.assertEqual(moved.mesh_cache_stats["regenerations"], 1)
        self.assert_quality(moved)

    def test_perspective_camera_distance_pan_rotation_and_resolution(self):
        self.scene.camera.frame.reorient(10, 25, 0)
        first = self.prepare()
        focal = self.scene.camera.frame.get_focal_distance()
        self.scene.camera.frame.shift([0, 0, -0.75 * focal])
        near = self.prepare()
        self.assertEqual(near.mesh_cache_stats["regenerations"], 1)
        self.assert_quality(near)
        self.scene.camera.frame.shift([0, 0, focal])
        far = self.prepare()
        self.assertEqual(far.mesh_cache_stats["hits"], 1)
        self.assertIs(far.draws[0].vertices, near.draws[0].vertices)
        self.scene.camera.frame.shift([0.1, -0.1, 0]).reorient(12, 23, 2)
        moved = self.prepare()
        self.assertEqual(moved.mesh_cache_stats["hits"], 1)
        self.assert_quality(moved)
        self.scene.camera.draw_fbo.size = (6144, 3456)
        resized = self.prepare()
        self.assertEqual(resized.mesh_cache_stats["regenerations"], 1)
        self.assert_quality(resized)
        self.assertGreater(len(resized.draws[0].vertices), len(first.draws[0].vertices))

    def test_quality_change_refines_then_keeps_the_finer_mesh(self):
        coarse = self.prepare(pixel_tolerance=1.0)
        fine = self.prepare(pixel_tolerance=0.05)
        self.assertEqual(fine.mesh_cache_stats["regenerations"], 1)
        self.assertGreater(len(fine.draws[0].vertices), len(coarse.draws[0].vertices))
        self.assert_quality(fine, tolerance=0.05)
        relaxed = self.prepare(pixel_tolerance=2.0)
        self.assertEqual(relaxed.mesh_cache_stats["hits"], 1)
        self.assertIs(relaxed.draws[0].vertices, fine.draws[0].vertices)

    @bytes_policy

    def test_in_place_source_paint_normal_and_generator_changes_invalidate(self):
        first = self.prepare()
        self.path.data["point"][:, 0] *= 0.7
        moved = self.prepare()
        self.assertEqual(moved.mesh_cache_stats["regenerations"], 1)
        self.assertLess(_area(moved.draws[0]), _area(first.draws[0]))
        self.path.data["fill_rgba"][:, :3] = [1, 0, 0]
        painted = self.prepare()
        self.assertEqual(painted.mesh_cache_stats["regenerations"], 0)
        self.assertEqual(painted.mesh_cache_stats["paint_updates"], 1)
        np.testing.assert_array_equal(painted.draws[0].vertices["rgba"][:, 1:3], 0)
        normal = self.path.get_unit_normal().copy()
        with patch.object(self.path, "get_unit_normal", return_value=-normal):
            flipped = self.prepare()
        self.assertEqual(flipped.mesh_cache_stats["regenerations"], 1)
        first_delta = painted.draws[0].vertices["d_normal_point"] - painted.draws[0].vertices["point"]
        last_delta = flipped.draws[0].vertices["d_normal_point"] - flipped.draws[0].vertices["point"]
        np.testing.assert_allclose(last_delta, -first_delta, atol=1e-7)
        self.tessellator = LyonFillTessellator()
        self.assertEqual(self.prepare().mesh_cache_stats["regenerations"], 1)
        self.tessellator.cache_key = "different-settings"
        self.assertEqual(self.prepare().mesh_cache_stats["regenerations"], 1)

    @bytes_policy

    def test_only_changed_subobjects_regenerate_and_contour_changes_keep_holes(self):
        other = get_fixture("annulus_hole").build().mobjects[0]
        self.scene = build_scene(self.path, other)
        self.assertEqual(self.prepare().mesh_cache_stats["regenerations"], 2)
        original = other.get_points().copy()
        other.data["point"][:, :2] *= 0.9
        frame = self.prepare(coalesce=False)
        self.assertEqual(frame.mesh_cache_stats["hits"], 1)
        self.assertEqual(frame.mesh_cache_stats["regenerations"], 1)
        np.testing.assert_array_equal(_covered(frame.draws[1], [(0, 0), (0.75, 0)]), [False, True])
        other.set_points(original[:len(original) // 2])
        updated = self.prepare()
        self.assertEqual(updated.mesh_cache_stats["hits"], 1)
        self.assertEqual(updated.mesh_cache_stats["regenerations"], 1)

    def test_retained_bytes_entries_and_lifetime_are_bounded(self):
        first = self.prepare()
        size = first.mesh_cache_stats["retained_bytes"]
        self.assertGreater(size, first.geometry_bytes)  # Source and plane metadata count.
        self.cache = reference.TriangleMeshCache(max_bytes=size, max_entries=1)
        self.scene = build_scene(self.path, self.path.copy())
        bounded = self.prepare()
        self.assertEqual(bounded.mesh_cache_stats["entries"], 1)
        self.assertLessEqual(bounded.mesh_cache_stats["retained_bytes"], size)
        self.assertEqual(bounded.mesh_cache_stats["evictions"], 1)
        self.cache = reference.TriangleMeshCache(max_bytes=1)
        oversized = self.prepare()
        self.assertEqual(oversized.mesh_cache_stats["entries"], 0)
        self.assertEqual(oversized.mesh_cache_stats["retained_bytes"], 0)
        self.assertEqual(len(oversized.draws), 1)
        self.assertAlmostEqual(_area(oversized.draws[0]), 2 * _area(first.draws[0]), places=5)
        self.cache = reference.TriangleMeshCache()
        self.prepare()
        self.scene = build_scene()
        absent = self.prepare()
        self.assertEqual(absent.mesh_cache_stats["entries"], 0)
        self.assertEqual(absent.mesh_cache_stats["retained_bytes"], 0)
        self.assertEqual(absent.mesh_cache_stats["evictions"], 2)

    def test_cached_arrays_cannot_be_changed_by_frame_consumers(self):
        frame = self.prepare()
        for array in (frame.draws[0].vertices, frame.draws[0].indices):
            with self.assertRaises(ValueError):
                array.setflags(write=True)
            with self.assertRaises(ValueError):
                array[:] = 0
        self.assertIs(self.prepare().draws[0].vertices, frame.draws[0].vertices)

    def test_projection_failure_never_reuses_under_resolved_geometry(self):
        self.prepare()
        self.scene.camera.frame.shift([0, 0, -2 * self.scene.camera.frame.get_focal_distance()])
        with self.assertRaisesRegex(UnsupportedPrototype, "projection"):
            self.prepare()

    def test_cached_plane_residual_is_rechecked_when_camera_magnifies_it(self):
        self.path = closed_contours([
            (-1e-5, -1e-5, 0), (1e-5, -1e-5, 0),
            (1e-5, 1e-5, 0), (-1e-5, 1e-5, 1e-7),
        ])
        self.scene = build_scene(self.path, resolution=(768, 432))
        self.prepare(pixel_tolerance=0.01)
        self.scene.camera.frame.scale(1e-5).reorient(25, 35, 5)
        with self.assertRaisesRegex(UnsupportedPrototype, "plane-fitting residual"):
            self.prepare(pixel_tolerance=0.01)
        self.assertEqual(self.cache.stats["entries"], 0)

    def test_failed_source_regeneration_cannot_publish_the_previous_fill(self):
        self.prepare()
        self.path.data["point"][1, 0] += 0.2
        with patch.object(self.tessellator, "tessellate",
                          side_effect=UnsupportedPrototype("generation failed")):
            with self.assertRaisesRegex(UnsupportedPrototype, "generation failed"):
                self.prepare()
        self.assertEqual(self.cache.stats["entries"], 0)
        self.assertEqual(self.prepare().mesh_cache_stats["regenerations"], 1)


if __name__ == "__main__":
    unittest.main()
