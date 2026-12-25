"""The patch fill (docs/phase_b1_plan.md): preparation, wire, driver commands
and, with MANIMS_TEST_GPU=1, pixels against Phase A (tests/phase_a), whose
fills are Lyon's meshes and whose borders the CPU expands."""

import importlib.util
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from manimcanvas.animation.transform import Transform
from manimcanvas.constants import BLUE, GREEN, LEFT, RED, RIGHT, UP
from manimcanvas.mobject.geometry import Annulus, Circle, Square
from manimcanvas.mobject.types.vectorized_mobject import VMobject
from manimcanvas.utils.rate_functions import linear
from manimcanvas.web.generated_geometry import serialize_generated_frame
from manimcanvas.web.geometry import GeometryCache, parse_geometry_message, serialize_scene
from manimcanvas.web.gpu_border_geometry import (
    MAX_SHARED_COUNT, _winding_reach,
    OBJECT_WORDS, PATCH_VERTICES_PER_CURVE, indices_per_curve, patch_draw_count,
)
from manimcanvas.web.triangle_scene import LeafCache, UnsupportedPrototype, prepare_triangle_frame
from tests import phase_a
from tests.renderer_fixtures import build_scene, closed_contours, renderer_cases


def _squares(opacity=1, border=4, depth=False):
    shapes = [Square(side_length=1, fill_color=color, fill_opacity=opacity, stroke_width=0,
                     fill_border_width=border).shift([x, 0, 0])
              for color, x in ((RED, -.25), (BLUE, .25))]
    for shape in shapes:
        shape.depth_test = depth
    return build_scene(*shapes, resolution=(960, 540))


def _bow_tie(lobe):
    """A contour that crosses itself between two lobes, wound apart; the
    left one ``lobe`` high, so at 1 its areas cancel."""
    return closed_contours([(-2, -lobe), (2, 1), (2, -1), (-2, lobe)])


def _open_ring():
    ring = Annulus(inner_radius=1, outer_radius=2.5, fill_color=GREEN, fill_opacity=1, stroke_width=0)
    part = ring.copy()
    part.pointwise_become_partial(ring, 0, .8)
    return part


def _prepare(scene, cache, **kwargs):
    return prepare_triangle_frame(scene, leaf_cache=cache, **kwargs)


def _encode(frame, scene, wire):
    return parse_geometry_message(serialize_generated_frame(frame, scene.camera.uniforms, wire))


class PatchFillPreparation(unittest.TestCase):
    def test_patch_draws_carry_curves_and_object_records_and_no_mesh(self):
        scene, cache = _squares(), LeafCache()
        separate = _prepare(scene, cache, coalesce=False)
        together = _prepare(scene, cache)
        self.assertEqual(len(separate.draws), 2)
        for shape, draw in zip(scene.mobjects, separate.draws):
            self.assertEqual(draw.pipeline, "patch")
            self.assertEqual(len(draw.vertices), 0)
            self.assertEqual(len(draw.border_sources), shape.get_num_curves())
            self.assertEqual(draw.patch_layout, ((shape.get_num_curves(), 1, 0),), "a lone object is group 0")
            self.assertEqual(draw.fill_objects.shape, (1, OBJECT_WORDS))
            anchors = draw.border_sources[:, 0:3]
            np.testing.assert_allclose(draw.fill_objects[0, :3], anchors.mean(axis=0), atol=1e-6)
            self.assertEqual(draw.count, patch_draw_count(draw.patch_layout, draw.border_capacity))
        run, = together.draws
        self.assertEqual(run.pipeline, "patch")
        # Two opaque squares of different colours: each its own group.
        self.assertEqual(run.patch_layout, tuple((n, b, i) for i, (n, b, _) in enumerate(d.patch_layout[0] for d in separate.draws)))
        np.testing.assert_array_equal(run.border_sources,
                                      np.concatenate([d.border_sources for d in separate.draws]))
        self.assertEqual(run.fill_objects.shape, (2, OBJECT_WORDS))
        offsets = np.cumsum([0, *(len(d.border_sources) for d in separate.draws[:-1])])
        np.testing.assert_array_equal(run.fill_objects[:, 3], offsets)
        np.testing.assert_array_equal(run.fill_objects[:, 4], [len(d.border_sources) for d in separate.draws])
        np.testing.assert_array_equal(run.fill_objects[:, 5], 1)
        self.assertEqual(run.count, patch_draw_count(run.patch_layout, run.border_capacity))
        # The wire carries the curves and the records, and no triangle.
        header, payload = _encode(together, scene, GeometryCache())
        batch, = header["batches"]
        self.assertEqual((batch["indexed"], batch["index_count"], batch["fill_num_verts"]), (False, 0, 0))
        self.assertEqual(len(payload), run.border_sources.nbytes + run.fill_objects.nbytes)

    def test_each_row_fans_from_its_own_subpath(self):
        part = _open_ring()
        part.get_shader_data()
        points, bases = part.data["point"], part.data["base_normal"][0::2]
        subpaths = part.get_subpaths()
        self.assertEqual(len(subpaths), 2)
        self.assertFalse(np.allclose(subpaths[1][0], subpaths[1][-1]))   # the later one is open
        second = len(subpaths[0]) + 1                                     # its first row
        np.testing.assert_array_equal(bases[:second // 2], np.broadcast_to(points[0], (second // 2, 3)))
        np.testing.assert_array_equal(bases[second // 2:], np.broadcast_to(points[second], (len(bases) - second // 2, 3)))
        # One subpath: the path's first point, as before.
        square = Square()
        square.get_shader_data()
        np.testing.assert_array_equal(square.data["base_normal"][0::2],
                                      np.broadcast_to(square.data["point"][0], (len(square.data[0::2]), 3)))

    def test_every_curve_is_packed_even_without_a_border(self):
        plain = Square(side_length=1, fill_color=RED, fill_opacity=1, stroke_width=0, fill_border_width=0)
        partial = Square(side_length=1, fill_color=BLUE, fill_opacity=1, stroke_width=0,
                         fill_border_width=4).shift([1.5, 0, 0])
        partial.data["fill_border_width"][:3] = 0  # the first curve has no border
        scene = build_scene(plain, partial)
        draws = _prepare(scene, LeafCache(), coalesce=False).draws
        for shape, draw in zip((plain, partial), draws):
            self.assertEqual(len(draw.border_sources), shape.get_num_curves())
        self.assertEqual(draws[0].patch_layout, ((4, 0, 0),))
        self.assertFalse(draws[0].border_sources[:, 37].any())
        self.assertEqual(draws[0].count, PATCH_VERTICES_PER_CURVE * 4)
        self.assertEqual(draws[1].patch_layout, ((4, 1, 0),))
        np.testing.assert_array_equal(draws[1].border_sources[:, 37], [0, 1, 1, 1])
        self.assertEqual(draws[1].count, 4 * (PATCH_VERTICES_PER_CURVE + indices_per_curve(draws[1].border_capacity)))

    def test_camera_only_changes_resend_nothing_and_repack_nothing(self):
        scene, leaves, wire = _squares(), LeafCache(), GeometryCache()
        first = _prepare(scene, leaves)
        header, raw = _encode(first, scene, wire)
        self.assertTrue(raw)
        self.assertEqual(header["format_version"], 7)
        self.assertTrue(header["object_data"])
        draw, = first.draws
        for scale, shift in ((.75, [0, 0, 0]), (1, [.01, -.02, 0]), (.05, [0, 0, 0])):
            scene.camera.frame.scale(scale).shift(shift)
            current = _prepare(scene, leaves)
            changed, = current.draws
            for field in ("border_sources", "fill_objects"):
                self.assertIs(getattr(draw, field), getattr(changed, field))
            with patch("manimcanvas.web.generated_geometry.hashlib.blake2b",
                       side_effect=AssertionError("rehashed a camera-only frame")):
                updated, payload = _encode(current, scene, wire)
            self.assertEqual(payload, b"")
            self.assertEqual(updated["border_data"], {})
            self.assertEqual(updated["object_data"], {})
            batch = updated["batches"][0]
            self.assertTrue(batch["cached"])
            self.assertEqual(batch["hash"], header["batches"][0]["hash"])
            self.assertEqual(batch["objects"], header["batches"][0]["objects"])
            self.assertEqual(current.cache_stats["gpu_border_source_updates"], 2)
            self.assertEqual(current.cache_stats["gpu_border_assemblies"], 1)
        self.assertEqual(updated["batches"][0]["count"], changed.count)
        # A curve's steps grow with zoom: the reservation and the draw count
        # follow, and still nothing is resent.
        scene, leaves, wire = (build_scene(Circle(fill_opacity=1, stroke_width=0, fill_border_width=2)),
                               LeafCache(), GeometryCache())
        header, _ = _encode(_prepare(scene, leaves), scene, wire)
        scene.camera.frame.scale(.05)
        current = _prepare(scene, leaves)
        updated, payload = _encode(current, scene, wire)
        self.assertGreater(current.draws[0].border_capacity, header["batches"][0]["border"]["capacity"])
        self.assertGreater(updated["batches"][0]["count"], header["batches"][0]["count"])
        self.assertTrue(updated["batches"][0]["cached"])
        self.assertEqual(payload, b"")
        self.assertEqual(updated["object_data"], {})

    def test_source_and_style_edits_repack_only_what_changed(self):
        scene, leaves, wire = _squares(opacity=.5), LeafCache(), GeometryCache()
        previous, _ = _encode(_prepare(scene, leaves), scene, wire)
        first, second = scene.mobjects
        first.shift([0, .3, 0])
        current = _prepare(scene, leaves)
        header, raw = _encode(current, scene, wire)
        self.assertTrue(raw)
        self.assertNotEqual(header["batches"][0]["border"]["hash"], previous["batches"][0]["border"]["hash"])
        self.assertNotEqual(header["batches"][0]["objects"]["hash"], previous["batches"][0]["objects"]["hash"])
        # Counters are cumulative: two packings for the first frame, one more here.
        self.assertEqual(current.cache_stats["gpu_border_source_updates"], 3)
        record = current.draws[0].fill_objects
        np.testing.assert_allclose(record[0, :3], current.draws[0].border_sources[:4, 0:3].mean(axis=0), atol=1e-6)
        self.assertAlmostEqual(float(record[0, 1]), .3, places=5)
        # A fill colour change keeps the geometry and the base point.
        second.set_fill(GREEN)
        current = _prepare(scene, leaves)
        header, raw = _encode(current, scene, wire)
        self.assertTrue(raw)
        self.assertEqual(current.cache_stats["gpu_border_source_updates"], 4)
        np.testing.assert_array_equal(current.draws[0].fill_objects, record)
        # Per-point paint makes a material run of its own, with its field.
        second.set_fill(color=[RED, GREEN, BLUE, RED])
        current = _prepare(scene, leaves)
        self.assertEqual([draw.pipeline for draw in current.draws], ["patch", "patch"])
        self.assertIsNone(current.draws[0].paint)
        self.assertIsNotNone(current.draws[1].paint)
        header, _ = _encode(current, scene, wire)
        self.assertNotIn("paint_hash", header["batches"][0])
        self.assertIn("paint_hash", header["batches"][1])

    def test_translucency_and_depth_keep_one_run_and_the_depth_pipeline(self):
        scene = _squares(opacity=.5)
        frame = _prepare(scene, LeafCache())
        translucent, depth = frame.draws, _prepare(_squares(depth=True), LeafCache()).draws
        self.assertEqual(len(translucent), 1)
        self.assertNotIn("coverage", _encode(frame, scene, GeometryCache())[0]["batches"][0],
                         "a patch fill owns its samples without a coverage reference")
        self.assertEqual([group for _, _, group in translucent[0].patch_layout], [0, 1],
                         "translucent objects never share a count")
        self.assertEqual(len(depth), 1)
        self.assertEqual(depth[0].pipeline, "patch_depth")
        self.assertEqual([group for _, _, group in depth[0].patch_layout], [0, 1])

    def test_opaque_same_colour_objects_of_one_winding_sign_share_a_group(self):
        from manimcanvas.mobject.geometry import Annulus
        from manimcanvas.web.gpu_border_geometry import patch_groups
        from tests.renderer_fixtures import get_fixture
        same = [Square(side_length=1, fill_color=RED, fill_opacity=1, stroke_width=0).shift([x, 0, 0])
                for x in (-1.5, 0, 1.5)]
        ring = Annulus(inner_radius=.2, outer_radius=.4, fill_color=RED, fill_opacity=1, stroke_width=0)
        reversed_square = get_fixture("reversed_winding").build().mobjects[0].set_fill(RED, opacity=1)
        blue = Square(side_length=1, fill_color=BLUE, fill_opacity=1, stroke_width=0)
        scene = build_scene(*same, ring, reversed_square, blue)
        run, = _prepare(scene, LeafCache()).draws
        signs = [int(record[6]) for record in run.fill_objects]
        self.assertEqual(signs[:4], [signs[0]] * 4, "squares and an annulus share a sign")
        self.assertEqual(signs[4], -signs[0], "the reversed contour has the opposite sign")
        groups = [group for _, _, group in run.patch_layout]
        self.assertEqual(groups, [0, 0, 0, 0, 1, 2])
        self.assertEqual([g[:2] for g in patch_groups(run.patch_layout)], [(0, 4), (4, 1), (5, 1)])
        # A count that changes sign never shares: a hole outside its outer,
        # or one contour whose lobes wind apart.
        crossing = closed_contours([(-2, -2), (2, -2), (2, 2), (-2, 2)], [(1, -1), (1, 1), (3, 1), (3, -1)])
        apart = closed_contours([(-2, -1), (-1, -1), (-1, 1), (-2, 1)], [(1, -1), (1, 1), (2, 1), (2, -1)])
        for path in (crossing, apart, _bow_tie(1), _bow_tie(1.5)):
            with self.subTest(path=path):
                scene = build_scene(path, Square(fill_opacity=1, stroke_width=0, fill_border_width=0))
                run, = _prepare(scene, LeafCache()).draws
                self.assertEqual(int(run.fill_objects[0, 6]), 0)
                self.assertEqual([group for _, _, group in run.patch_layout], [0, 1])

    def test_winding_reach_is_the_count_furthest_from_zero(self):
        def reach(*contours):
            return _winding_reach([np.array(contour, dtype=float) for contour in contours])

        def ring(turns, radius=1.0):
            angles = np.linspace(0, 2 * np.pi * turns, 24 * abs(turns), endpoint=False)
            return radius * np.column_stack((np.cos(angles), np.sin(angles)))

        square, bow = [(0, 0), (2, 0), (2, 2), (0, 2)], [(-2, -1), (2, 1), (2, -1), (-2, 1)]
        star = [(2 * np.sin(4 * np.pi * k / 5), 2 * np.cos(4 * np.pi * k / 5)) for k in range(5)]
        self.assertEqual([reach(square), reach(square[::-1]), reach(ring(3)), reach(ring(-2))], [1, -1, 3, -2])
        self.assertEqual([reach(ring(1, 2), ring(-1)), reach(ring(1, 2), ring(1))], [1, 2], "a hole, and an overlap")
        self.assertEqual([reach(star), reach(bow)], [-2, 0])
        self.assertEqual(reach([(0, 0), (1, 1), (2, 2)]), 1, "what covers nothing keeps the sign it always had")
        # A lobe of the other sign that no vertex is level with: three long
        # edges crossing pairwise between the vertices' two levels.
        lobe = [(-3, -3), (1, 3), (3, 3), (-3, 2.9), (3, -2.9), (-1, 3), (-3, 3), (3, -3)]
        rng = np.random.default_rng(7)
        cases = [[lobe], [lobe[::-1]]]
        for _ in range(120):
            cases.append([(rng.uniform(-3, 3, (rng.integers(3, 14), 2)) if rng.integers(3)
                           else np.round(rng.uniform(-3, 3, (rng.integers(3, 14), 2)))).tolist()
                          for _ in range(rng.integers(1, 4))])
        points = rng.uniform(-3, 3, (6000, 2))
        for index, contours in enumerate(cases):
            with self.subTest(case=index):
                count = np.zeros(len(points), dtype=int)
                for contour in contours:
                    for (ax, ay), (bx, by) in zip(contour, contour[1:] + contour[:1]):
                        side = (bx - ax) * (points[:, 1] - ay) - (by - ay) * (points[:, 0] - ax)
                        count += ((ay <= points[:, 1]) & (points[:, 1] < by) & (side > 0)).astype(int)
                        count -= ((by <= points[:, 1]) & (points[:, 1] < ay) & (side < 0)).astype(int)
                found, low, high = reach(*contours), int(count.min()), int(count.max())
                if low < 0 < high:
                    self.assertEqual(found, 0)
                elif found:   # 0 says a lobe the points missed, or a sliver: that object draws alone
                    self.assertTrue(found >= max(high, 1) if low >= 0 else found <= low, (found, low, high))

    def test_the_sign_of_a_count_is_not_looked_for_at_any_price(self):
        # A line that crosses itself thousands of times takes a pass of many
        # thousand steps and more passes after it, in every frame it moves in.
        rng, steps, sort = np.random.default_rng(3), [], np.argsort

        def counted(values, *args, **kwargs):
            steps.append(len(values))
            return sort(values, *args, **kwargs)
        turns = np.linspace(0, 2 * np.pi, 1200, endpoint=False)
        rose = np.column_stack([part(turns) + .8 * part(31 * turns) for part in (np.cos, np.sin)])
        walk = np.cumsum(rng.normal(size=(3000, 2)), axis=0)
        x = np.linspace(-5, 5, 7800)
        area = np.column_stack([np.sin(3 * x) + rng.normal(scale=.05, size=len(x)), -x])
        area = np.concatenate([area, [(-2, -5), (-2, 5)]])
        with patch.object(np, "argsort", counted):
            for name, contour, alone in (("rose", rose, True), ("walk", walk, True), ("area", area, False)):
                with self.subTest(name):
                    steps.clear()
                    self.assertEqual(_winding_reach([contour]) == 0, alone)
                    self.assertLessEqual(sum(steps), 1 << 14)

    def test_a_group_s_counts_stay_within_the_stencil_s(self):
        # Seven bits hold a group's count: 128 coins of one colour in one
        # pile count to 0, which is nothing. A contour wound twice spends two.
        coins = [Circle(radius=.5, fill_color=RED, fill_opacity=1, stroke_width=0) for _ in range(300)]
        twice = closed_contours(*[[(-1, -1), (1, -1), (1, 1), (-1, 1)]] * 2).set_fill(RED, opacity=1)
        twice.set_stroke(width=0)
        run, = _prepare(build_scene(*coins), LeafCache()).draws
        pairs, = _prepare(build_scene(*[twice.copy() for _ in range(130)]), LeafCache()).draws
        for layout, spent in ((run.patch_layout, 1), (pairs.patch_layout, 2)):
            sizes = np.bincount([group for _, _, group in layout])
            self.assertEqual(sizes.max(), MAX_SHARED_COUNT // spent)
            self.assertEqual(len(sizes), -(-len(layout) // (MAX_SHARED_COUNT // spent)), "no more groups than it takes")
        self.assertEqual({float(record[6]) for record in pairs.fill_objects}, {1.0}, "the wire carries the sign alone")

    def test_nonplanar_closed_contour_is_refused_as_phase_a_refuses_it(self):
        path = closed_contours([(-1, -1, 0), (1, -1, 0), (1, 1, 1), (-1, 1, 0)])
        scene = build_scene(path)
        for rows in (False, True):
            with self.subTest(rows=rows), self.assertRaises(UnsupportedPrototype):
                _prepare(scene, LeafCache(), patch_rows=rows)
        with self.assertRaises(UnsupportedPrototype):
            phase_a.prepare_triangle_frame(scene, phase_a.LyonFillTessellator(lazy=True),
                                           mesh_cache=phase_a.TriangleMeshCache(), fill_borders=True, gpu_borders=True)

    def test_on_its_way_to_another_plane_it_is_drawn(self):
        """In a play that no GPU program can draw, such as one along an arc."""
        square = Square(fill_opacity=.5, stroke_width=0).rotate(1, RIGHT + UP)
        scene, animation = build_scene(square), Transform(square, Circle(fill_opacity=.5, stroke_width=0), path_arc=1)
        animation.begin()
        animation.interpolate(.5)
        self.assertGreater(np.linalg.svd(square.get_points() - square.get_points().mean(axis=0))[1][2], .1, "in no plane")
        for rows in (False, True):
            draw, = _prepare(scene, LeafCache(), patch_rows=rows).draws
            self.assertEqual(draw.pipeline, "patch")
        for source in ("rows", "records"):
            with self.subTest(source=source), patch.dict(os.environ, MANIMS_PATCH_SOURCE=source):
                square.set_animating_status(True)
                cache = GeometryCache()
                self.assertTrue(serialize_scene(scene, cache))
                square.set_animating_status(False)
                with self.assertRaises(UnsupportedPrototype, msg="it stays there"):
                    serialize_scene(scene, cache)

    def test_every_selection_draws_a_fill_as_patches(self):
        scene, wire = _squares(), GeometryCache()
        for renderer in ("triangles", "phase_b", "triangles"):
            header, raw = parse_geometry_message(serialize_scene(scene, wire, renderer=renderer))
            self.assertEqual([batch["pipeline"] for batch in header["batches"]], ["patch"])
            self.assertTrue(header["object_data"])
            self.assertTrue(raw, "the switch resets the wire cache")
            _, raw = parse_geometry_message(serialize_scene(scene, wire, renderer=renderer))
            self.assertEqual(raw, b"", "and the frame after it resends nothing")
        with self.assertRaises(ValueError):
            serialize_scene(scene, wire, renderer="meshes")


@unittest.skipUnless(importlib.util.find_spec("wgpu"), "needs wgpu")
class PatchFillCommands(unittest.TestCase):
    """The driver's commands for a patch run, on the fake device of
    tests.test_generated_wgpu: no GPU is needed to see the draws."""

    def setUp(self):
        from tests.test_generated_wgpu import _Device
        from manimcanvas.web.wgpu_renderer import WgpuRenderer

        class Device(_Device):
            def create_bind_group_layout(self, **descriptor):
                return ("layout", len(descriptor["entries"]))

            def create_pipeline_layout(self, **descriptor):
                return ("pipeline_layout", len(descriptor["bind_group_layouts"]))

        self.renderer = WgpuRenderer.__new__(WgpuRenderer)
        self.renderer.device = Device()
        for name in ("_generated_geometry", "_generated_uniforms", "_generated_textures",
                     "_generated_paints", "_generated_paint_bindings", "_border_sources",
                     "_border_outputs", "_object_tables", "_patch_uniforms", "_net_sources",
                     "_net_outputs", "_program_sources", "_program_outputs", "_program_pipelines",
                     "_row_outputs", "_row_sources", "_row_scratch", "_net_scratch", "_net_patterns",
                     "texture_cache"):
            setattr(self.renderer, name, {})
        self.renderer._patch_layouts = None
        self.renderer._net_compute_pipeline = self.renderer._row_finalize_pipeline = None
        self.renderer._border_compute_pipeline = None
        self.renderer._stale_index_buffers = []
        self.renderer.sampler = object()
        self.renderer._ensure_targets = Mock()
        self.renderer._modules = {"resolve2": object(), "border_compute": object(), "patch_fill": object()}
        self.renderer._spatial_pipeline = self.renderer._spatial_texture = self.renderer._spatial_binding = None
        self.renderer.resolve_texture = None
        self.renderer.out_texture = self.renderer.device.create_texture(size=(128, 72, 1))
        self.renderer.out_view = self.renderer.out_texture.create_view()
        self.renderer.depth_view = object()
        self.renderer._pipeline = Mock(side_effect=lambda name, samples: SimpleNamespace(
            name=name, get_bind_group_layout=lambda group: (name, samples, group)))
        self.renderer._patch_pipeline = lambda kind, depth, samples: SimpleNamespace(name=("patch", kind, depth))

    def frame(self, scene=None, wire=None):
        scene = scene or _squares()
        frame = _prepare(scene, LeafCache())
        frame.samples, frame.supersample = 1, 1
        return _encode(frame, scene, wire or GeometryCache())

    def draws(self):
        events = self.renderer.device.events
        return [event for event in events if event[0] in ("draw", "draw_indexed", "set_stencil_reference")
                or (event[0] == "set_pipeline" and getattr(event[1], "name", None) != "border_compute")]

    def test_each_object_is_marked_stripped_and_covered_in_order(self):
        header, raw = self.frame()
        self.renderer.render(header, raw)
        layout = header["batches"][0]["border"]["layout"]
        capacity = header["batches"][0]["border"]["capacity"]
        strip = indices_per_curve(capacity)
        expected, offset = [], 0
        self.assertEqual([group for _, _, group in layout], [0, 1], "two colours: two groups")
        for index, (curves, bordered, _) in enumerate(layout):
            fan = PATCH_VERTICES_PER_CURVE * curves
            expected += [("set_pipeline", ("patch", "mark_fan", False)), ("draw", fan // 2, 1, 0, index),
                         ("set_pipeline", ("patch", "mark_patch", False)), ("draw", fan // 2, 1, 0, index),
                         ("set_pipeline", "generated_surface_strip_mark"), ("set_stencil_reference", 0x80),
                         ("draw_indexed", strip * curves, 1, strip * offset),
                         ("set_pipeline", ("patch", "cover", False)), ("set_stencil_reference", 0),
                         ("draw", fan, 1, 0, index),
                         ("set_pipeline", "generated_surface_strip_cover"),
                         ("draw_indexed", strip * curves, 1, strip * offset)]
            offset += curves
        recorded = [(name, args[0].name) if name == "set_pipeline" else (name, *args)
                    for name, *args in self.draws()]
        self.assertEqual(recorded, expected)
        self.assertEqual(sum(1 for event in self.renderer.device.events if event[0] == "submit"), 1)
        self.assertEqual(len(self.renderer._object_tables), 1)

    def test_malformed_patch_batches_are_rejected_without_submission(self):
        header, raw = self.frame()
        batch = header["batches"][0]
        tampered = []
        for change in (
            lambda h: h["batches"][0]["border"]["layout"].append([1, 0, 2]),
            lambda h: h["batches"][0]["border"]["layout"][0].__setitem__(1, 2),
            lambda h: h["batches"][0]["border"]["layout"][0].__setitem__(2, -1),
            lambda h: h["batches"][0].__setitem__("count", batch["count"] - 3),
            lambda h: h["batches"][0]["objects"].__setitem__("count", 3),
            lambda h: h["batches"][0].__setitem__("indexed", True),
            lambda h: h["batches"][0].__setitem__("fill_num_verts", 3),
            lambda h: h.__setitem__("format_version", 6),
            lambda h: h["object_data"].__setitem__(batch["objects"]["hash"],
                                                    {"offset": 0, "nbytes": 12}),
            lambda h: h["batches"][0].__setitem__("coverage", True),
        ):
            copy = parse_geometry_message(serialize_generated_frame(
                _prepare(_squares(), LeafCache()), _squares().camera.uniforms, GeometryCache()))[0]
            copy["samples"], copy["supersample"] = 1, 1
            change(copy)
            tampered.append(copy)
        for copy in tampered:
            with self.assertRaises((ValueError, KeyError)):
                self.renderer.render(copy, raw)
            self.assertFalse(any(event[0] == "submit" for event in self.renderer.device.events))
            self.assertEqual(self.renderer._object_tables, {})
            self.assertEqual(self.renderer._border_outputs, {})

    def test_copies_of_one_object_each_read_their_own_programs_records(self):
        # Two copies of one object sent to one place, one after the other,
        # are one program: one evaluation while their scalars agree, two when
        # they part. The strips and the fan must follow, frame by frame, from
        # one copy's records to the other's; bound once, the second kept
        # drawing the first's, and then a buffer retired when the two agreed.
        self.renderer._modules.update(row_blend=object(), row_finalize=object())
        dots = [Circle(radius=.3, fill_opacity=1, stroke_width=0).shift(3 * LEFT) for _ in range(2)]
        moves = [Transform(dot, dot.copy().shift(6 * RIGHT), rate_func=linear) for dot in dots]
        scene, wire = build_scene(*dots), GeometryCache()
        with patch.dict(os.environ, MANIMS_PROGRAMS="gpu"):
            for move in moves:
                move.begin()
            for alphas in ((0, 0), (.25, 0), (.5, .25), (1, .75), (1, 1), (1, 1), (.5, 1), (.5, .5)):
                for move, alpha in zip(moves, alphas):
                    move.interpolate(alpha)
                header, raw = parse_geometry_message(serialize_scene(scene, wire, renderer="triangles"))
                batches = [batch for batch in header["batches"] if batch["pipeline"] == "patch"]
                self.assertEqual([batch["program"]["scalars"] for batch in batches], [[alpha] for alpha in alphas])
                self.renderer.device.events.clear()
                self.renderer.render(header, raw)
                events = self.renderer.device.events
                submit = next(i for i, event in enumerate(events) if event[0] == "submit")
                retired = [event[1] for event in events[submit:] if event[0] == "destroy"]
                # What each pass reads through its second group: the border
                # stage's records, and the fan's, one object after another.
                read, name = {"strips": [], "fan": []}, None
                for event in events[:submit]:
                    if event[0] == "set_pipeline":
                        name = ("strips" if event[1] is self.renderer._border_compute_pipeline
                                else "fan" if event[1].name == ("patch", "mark_fan", False) else None)
                    elif event[0] == "set_bind_group" and event[1] == 1 and name in read:
                        buffer = event[2]["entries"][0]["resource"]["buffer"]
                        self.assertTrue(not buffer.destroyed or any(buffer is gone for gone in retired),
                                        f"{name} reads a buffer already retired, at {alphas}")
                        read[name].append(buffer)
                records = {output["state"][1]: output["records"] for output in self.renderer._program_outputs.values()}
                expected = [id(records[(alpha,)]) for alpha in alphas]
                self.assertEqual([id(buffer) for buffer in read["fan"]], expected, alphas)
                self.assertLessEqual({id(buffer) for buffer in read["strips"]}, set(expected), alphas)

    def test_object_table_records_are_checked_against_the_layout(self):
        header, raw = self.frame()
        span = header["object_data"][header["batches"][0]["objects"]["hash"]]
        table = np.frombuffer(raw[span["offset"]:span["offset"] + span["nbytes"]], dtype="<f4").copy()
        table[3] = 1  # first object's curve offset
        broken = raw[:span["offset"]] + table.tobytes() + raw[span["offset"] + span["nbytes"]:]
        with self.assertRaises(ValueError):
            self.renderer.render(header, broken)
        self.assertFalse(any(event[0] == "submit" for event in self.renderer.device.events))


@unittest.skipUnless(os.environ.get("MANIMS_TEST_GPU") == "1", "GPU image comparison not requested")
class SharedCountPixels(unittest.TestCase):
    """Objects that share a stencil count draw what they draw apart."""

    def pictures(self, *mobjects):
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        scene, pictures, groups = build_scene(*mobjects, resolution=(480, 270), samples=4), [], []
        for budget in (MAX_SHARED_COUNT, 0):   # none to spend: every object on its own
            driver = WgpuRenderer()
            with patch("manimcanvas.web.gpu_border_geometry.MAX_SHARED_COUNT", budget):
                header, payload = parse_geometry_message(serialize_scene(scene, GeometryCache(), renderer="triangles"))
            pictures.append(np.asarray(driver.render(header, payload), dtype=int))
            groups.append(sum(len({group for _, _, group in batch["border"]["layout"]})
                              for batch in header["batches"] if batch["pipeline"] == "patch"))
            driver.close()
        self.assertEqual(groups[1], len(mobjects))
        return pictures, groups[0]

    def test_sharing_a_count_changes_no_picture(self):
        look = dict(fill_color=RED, fill_opacity=1, stroke_width=0)
        rng = np.random.default_rng(3)

        def scribbles():
            return [closed_contours(rng.uniform(-3, 3, (rng.integers(4, 9), 2)).tolist()) for _ in range(5)]
        cases = {"a pile of 128": [Circle(radius=1, **look) for _ in range(128)],
                 "a bar over a bow tie": [_bow_tie(1), closed_contours([(-3, -.5), (3, -.5), (3, .5), (-3, .5)])],
                 "over an uneven one": [closed_contours([(-3, -.5), (3, -.5), (3, .5), (-3, .5)]), _bow_tie(1.5)],
                 **{f"scribbles {k}": scribbles() for k in range(12)},
                 "a row of coins": [Circle(radius=.4, **look).shift([x, 0, 0]) for x in np.linspace(-3, 3, 30)]}
        shared = {}
        for name, mobjects in cases.items():
            for mobject in mobjects:
                mobject.set_fill(RED, opacity=1).set_stroke(width=0)
            with self.subTest(case=name):
                (together, apart), shared[name] = self.pictures(*mobjects)
                self.assertEqual(int((np.abs(together - apart) > 1).sum()), 0)
        self.assertEqual((shared["a pile of 128"], shared["a row of coins"]), (2, 1), "still shared where they may")


@unittest.skipUnless(os.environ.get("MANIMS_TEST_GPU") == "1", "GPU image comparison not requested")
class PatchFillPixels(unittest.TestCase):
    """Patches against CPU-border Phase A, which shares neither their fill nor
    the drivers' border stage, at the existing gate: at most 0.5% of pixels
    off by more than 24 of 255."""

    @classmethod
    def setUpClass(cls):
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        cls.drivers = (WgpuRenderer(), WgpuRenderer())
        cls.tessellator = phase_a.LyonFillTessellator()

    @classmethod
    def tearDownClass(cls):
        for driver in cls.drivers:
            driver.close()

    def mesh(self, scene, cache=None):
        """Phase A's picture of the scene."""
        frame = phase_a.prepare_triangle_frame(scene, self.tessellator, fill_borders=True,
                                               mesh_cache=phase_a.TriangleMeshCache() if cache is None else cache)
        frame.samples, frame.supersample = 4, 2
        header, payload = parse_geometry_message(
            phase_a.serialize_generated_frame(frame, scene.camera.uniforms, phase_a.GeometryCache()))
        self.assertNotIn("patch", [batch["pipeline"] for batch in header["batches"]])
        return np.asarray(self.drivers[0].render(header, payload), dtype=int)

    def patches(self, scene, cache=None):
        """The engine's picture of the scene, and its frame."""
        frame = _prepare(scene, LeafCache() if cache is None else cache)
        frame.samples, frame.supersample = 4, 2
        header, payload = _encode(frame, scene, GeometryCache())
        return np.asarray(self.drivers[1].render(header, payload), dtype=int), frame

    def assert_within_gate(self, mesh, patch, name):
        diff = np.abs(mesh - patch)
        self.assertLessEqual((diff.max(axis=2) > 24).mean(), .005, name)

    def test_fixture_corpus_matches_cpu_border_phase_a(self):
        for case in renderer_cases():
            with self.subTest(fixture=case.name):
                patch, _ = self.patches(case.build())
                self.assert_within_gate(self.mesh(case.build()), patch, case.name)

    def test_an_open_later_subpath_closes_to_its_own_start(self):
        # A ring whose inner contour is partly drawn, as mid Write or
        # Create: fanned from the path's first point, the open contour was
        # closed across the ring (475 pixels of this frame; 24 at its edges
        # once each row fans from its own subpath's start).
        def build():
            return build_scene(_open_ring(), resolution=(480, 270))
        mesh, (patch, _) = self.mesh(build()), self.patches(build())
        self.assertLess(int((np.abs(mesh - patch).max(axis=2) > 24).sum()), 80)

    def test_quality_fixtures_match_within_every_region(self):
        from tests.renderer_quality_fixtures import build_quality_frame
        for content in ("tex", "perspective", "hairlines", "border"):
            for view in ("normal", "zoom"):
                for policy in ("production_default", "zero_for_aa"):
                    with self.subTest(content=content, view=view, policy=policy):
                        quality = build_quality_frame(content, view, border_policy=policy)
                        mesh = self.mesh(quality.scene)
                        quality = build_quality_frame(content, view, border_policy=policy)
                        patch, _ = self.patches(quality.scene)
                        self.assert_within_gate(mesh, patch, f"{content}_{view}_{policy}")
                        # Within a region the gate is the frame's; this bound
                        # catches a region drawn wrong (a filled hole is all of
                        # it). Curved edges differ by Lyon's quarter-pixel
                        # flattening: about 1% of a 27-pixel hole region.
                        diff = np.abs(mesh - patch)
                        for roi in quality.rois:
                            left, top, right, bottom = roi.box
                            error = diff[top:bottom, left:right]
                            self.assertLessEqual((error.max(axis=2) > 24).mean(), .05, roi)
                            self.assertLessEqual(error.max(), 64, roi)

    def test_camera_motion_and_a_morph_regenerate_nothing_but_the_morph(self):
        from tests.renderer_fixtures import concave_quad
        cache = LeafCache()
        scene = build_scene(concave_quad(0).set_fill(RED, opacity=.55, border_width=4),
                            Circle(radius=.65, fill_color=BLUE, fill_opacity=1, stroke_width=0,
                                   fill_border_width=2).shift([1.5, .5, 0]), resolution=(480, 270))
        reference = phase_a.TriangleMeshCache()
        _, frame = self.patches(scene, cache)
        packed = frame.cache_stats["gpu_border_source_updates"]  # cumulative: both objects
        self.assertEqual(packed, 2)
        for step in range(1, 5):
            scene.camera.frame.scale(.8).shift([.05, -.02, 0])
            patch, frame = self.patches(scene, cache)
            self.assertEqual(frame.cache_stats["gpu_border_source_updates"], packed, step)
            self.assert_within_gate(self.mesh(scene, reference), patch, f"camera step {step}")
        quad = scene.mobjects[0]
        for alpha in (.5, 2 / 3 + .001, 1):
            quad.set_points(concave_quad(alpha).get_points())
            patch, frame = self.patches(scene, cache)
            packed += 1
            self.assertEqual(frame.cache_stats["gpu_border_source_updates"], packed, alpha)
            self.assert_within_gate(self.mesh(scene, reference), patch, f"morph {alpha}")


if __name__ == "__main__":
    unittest.main()
