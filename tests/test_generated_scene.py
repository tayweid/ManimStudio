"""CPU regressions for the production source-to-triangle integration.

These exercise the serialized material/order contract and public-array cache
invalidation, of the package's frames and of the reference's (tests/phase_a),
whose fills are meshes and whose borders the CPU expands. Image quality and
shader execution belong to GPU acceptance.
"""

from functools import wraps
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from manimcanvas.constants import BLUE, GREEN, LEFT, RED, RIGHT
from manimcanvas.mobject.geometry import Circle, Square
from manimcanvas.mobject.types.vectorized_mobject import VMobject
from manimcanvas.mobject.types.vmobject_3d import VMobject3D
from manimcanvas.mobject.types.image_mobject import ImageMobject
from manimcanvas.mobject.types.surface import Surface, TexturedSurface
from manimcanvas.web.generated_geometry import serialize_generated_frame
from manimcanvas.web.geometry import GeometryCache, _jsonable, parse_geometry_message, serialize_scene
from manimcanvas.web.gpu_border_geometry import PATCH_VERTICES_PER_CURVE, indices_per_curve
from manimcanvas.web.triangle_scene import (
    LeafCache, UnsupportedPrototype, begin_triangle_frame, draw_order, finish_triangle_frame,
    planar_coordinates, prepare_leaf, prepare_triangle_frame,
)
from tests import phase_a
from tests.phase_a import requires_lyon
from tests.phase_a.triangle_scene import _border_hull, mesh_mobject, projection_scale_bound
from tests.renderer_fixtures import build_scene, closed_contours

# These tests write into public arrays directly, on purpose, to prove the
# byte comparison sees the edit. That comparison is the MANIMS_RENDER_CACHE=bytes
# policy, and the verify mode of the default revision policy; the revision
# contract itself is covered by tests/test_render_cache_revision.py.
bytes_policy = patch.dict(os.environ, {"MANIMS_RENDER_CACHE": "bytes"})


def draw_area(draw):
    points = draw.vertices["point"][draw.indices.reshape(-1, 3)].astype(float)
    return float(np.linalg.norm(np.cross(points[:, 1] - points[:, 0],
                                         points[:, 2] - points[:, 0]), axis=1).sum() / 2)


def draw_bounds(draw):
    return np.array([draw.vertices["point"][:, :2].min(axis=0),
                     draw.vertices["point"][:, :2].max(axis=0)])


def bordered_square():
    return Square(side_length=2, fill_opacity=.4, stroke_width=0, fill_border_width=10, joint_type="auto")


def saddle():
    return VMobject(fill_opacity=.5, stroke_width=0).set_points_as_corners(
        [[-1, -1, 0], [1, -1, 0], [1, 1, 1], [-1, 1, 0], [-1, -1, 0]])


def each_source(test):
    """Run ``test`` on a fresh square, scene and cache for each way a path's
    curves are sent (MANIMS_PATCH_SOURCE): packed as records, or as its rows."""
    @wraps(test)
    def run(self):
        for self.rows in (False, True):
            with self.subTest(rows=self.rows):
                self.setUp()
                test(self)
    return run


class GeneratedSceneGeometry(unittest.TestCase):
    """The package's frames, whose drivers fill a path from its curves."""

    def setUp(self):
        self.cache = LeafCache()
        self.path = bordered_square()
        self.scene = build_scene(self.path)

    def prepare(self, scene=None):
        return prepare_triangle_frame(scene or self.scene, leaf_cache=self.cache, coalesce=False,
                                      patch_rows=self.rows)

    def source(self, draw):
        """(points, border widths, fill colour) of a patch draw's curves, three
        rows a curve, the colour the path's one."""
        if self.rows:
            rows, = draw.rows
            curves = rows[(np.arange(1, 3 * (len(rows) // 2) + 1) * 2) // 3]
            return curves[:, :3], curves[:, 16], rows[0, 9:13]
        records = draw.border_sources[:, :36].reshape(-1, 12)
        return records[:, :3], records[:, 7], draw.border_sources[0, 40:44]

    def test_only_foreground_filled_depth_strokes_use_the_fill_plane(self):
        for rows in (False, True):
            for filled, depth, behind in ((True, True, False), (False, True, False),
                                          (True, False, False), (True, True, True)):
                with self.subTest(rows=rows, filled=filled, depth=depth, behind=behind):
                    path = Square(fill_opacity=float(filled), stroke_width=4,
                                  stroke_behind=behind).set_flat_stroke(False)
                    if depth:
                        path.apply_depth_test()
                    frame = prepare_triangle_frame(build_scene(path), coalesce=False, patch_rows=rows)
                    names = [draw.pipeline.removesuffix("_depth") for draw in frame.draws]
                    self.assertEqual(names, (["stroke", "patch"] if behind else ["patch", "stroke"]) if filled
                                     else ["stroke"])
                    stroke = next(d for d in frame.draws if d.pipeline.startswith("stroke"))
                    self.assertEqual(bool(stroke.uniforms.get("stroke_on_fill", 0)),
                                     filled and depth and not behind)
                    self.assertEqual(stroke.uniforms["flat_stroke"], 0)
                    for draw in frame.draws:
                        self.assertEqual(draw.pipeline.endswith("_depth"), depth)
                        if not draw.pipeline.startswith("stroke"):
                            self.assertFalse(draw.uniforms.get("stroke_on_fill", 0))

    @bytes_policy
    @each_source
    def test_border_width_join_and_zero_toggle_change_what_a_driver_expands(self):
        original = self.path.get_points().copy()
        first, = self.prepare().draws
        self.assertEqual(first.patch_layout, ((4, 1, 0),))
        np.testing.assert_array_equal(self.source(first)[1], 10)
        strips = indices_per_curve(first.border_capacity)
        self.assertEqual(first.count, 4 * (PATCH_VERTICES_PER_CURVE + strips))
        self.assertEqual(self.prepare().cache_stats["gpu_border_source_updates"], 1)
        revision = self.path.revision
        self.path.data["fill_border_width"][:] = 20  # no revision bump
        self.assertEqual(self.path.revision, revision)
        wide = self.prepare()
        self.assertEqual(wide.cache_stats["gpu_border_source_updates"], 2)
        np.testing.assert_array_equal(self.source(wide.draws[0])[1], 20)
        # A joint is a uniform of the border stage: nothing is read again.
        self.path.uniforms["joint_type"] = 3
        miter = self.prepare()
        self.assertEqual(miter.cache_stats["gpu_border_source_updates"], 2)
        self.assertEqual((wide.draws[0].uniforms["joint_type"], miter.draws[0].uniforms["joint_type"]), (1, 3))
        self.path.data["fill_border_width"][:] = 0
        plain, = self.prepare().draws
        self.assertEqual(plain.patch_layout, ((4, 0, 0),))
        self.assertEqual(plain.count, 4 * PATCH_VERTICES_PER_CURVE, "the interior alone")
        np.testing.assert_array_equal(self.path.get_points(), original)
        np.testing.assert_array_equal(self.source(first)[1], 10, "an earlier frame keeps what it was given")

    @bytes_policy
    @each_source
    def test_uniform_border_paint_refresh_preserves_geometry_and_old_frames(self):
        before, = self.prepare().draws
        points, widths, color = (array.copy() for array in self.source(before))
        self.path.data["fill_rgba"][:] = [.2, .4, .8, .3]
        after, = self.prepare().draws
        np.testing.assert_array_equal(self.source(before)[2], color)
        np.testing.assert_allclose(self.source(after)[2], [.2, .4, .8, .3])
        np.testing.assert_array_equal(self.source(after)[0], points)
        np.testing.assert_array_equal(self.source(after)[1], widths)
        self.assertEqual((after.count, after.patch_layout), (before.count, before.patch_layout))
        np.testing.assert_array_equal(after.fill_objects, before.fill_objects)
        if self.rows:
            self.assertIs(after.row_parts[0][0], before.row_parts[0][0], "the geometry a driver holds")

    @each_source
    def test_a_border_follows_the_camera_by_its_uniforms_alone(self):
        # Whether a width is of the world or of the frame is for the border
        # stage to work out (test_border_compute), from the uniforms.
        for scales in (False, True):
            with self.subTest(scale_stroke_with_zoom=scales):
                self.setUp()
                self.path.set_scale_stroke_with_zoom(scales)
                first, = self.prepare().draws
                last = first
                for move in (lambda frame: frame.scale(.8), lambda frame: frame.shift([.1, -.15, 0]),
                             lambda frame: frame.increment_phi(.4)):
                    move(self.scene.camera.frame)
                    frame = self.prepare()
                    moved, = frame.draws
                    self.assertEqual(frame.cache_stats["gpu_border_source_updates"], 1)
                    self.assertEqual(moved.uniforms["scale_stroke_with_zoom"], float(scales))
                    self.assertNotEqual(moved.uniforms, last.uniforms)
                    np.testing.assert_array_equal(self.source(moved)[1], self.source(first)[1])
                    last = moved
                self.assertAlmostEqual(moved.uniforms["frame_scale"], .8 * first.uniforms["frame_scale"])

    @each_source
    def test_variable_width_and_camera_facing_depth_border_keep_source_positions(self):
        self.path.data["fill_border_width"][0, 0] = 11
        self.path.get_shader_data()  # Prime existing derived normal/joint fields.
        before = self.path.data.tobytes()
        varying, = self.prepare().draws
        self.assertEqual(sorted(set(self.source(varying)[1])), [10, 11])
        self.assertEqual(self.path.data.tobytes(), before)
        self.path.set_flat_stroke(False)
        self.path.apply_depth_test()
        camera_facing, = self.prepare().draws
        self.assertEqual(camera_facing.pipeline, "patch_depth")
        self.assertEqual(camera_facing.uniforms["flat_stroke"], 0)
        # Facing the camera, the strips leave the authored plane; the border
        # stage turns them, from the curves as they were authored.
        np.testing.assert_array_equal(self.source(camera_facing)[0], self.source(varying)[0])
        updates = self.cache.gpu_border_cache.source_updates
        self.scene.camera.frame.shift([.2, .3, 0])
        moved = self.prepare()
        self.assertEqual(moved.cache_stats["gpu_border_source_updates"], updates)
        self.assertNotEqual(moved.draws[0].uniforms["camera_position"], camera_facing.uniforms["camera_position"])

    @each_source
    def test_borders_keep_object_ownership_when_objects_share_a_draw(self):
        other = self.path.copy().shift([.2, .1, 0])
        draw, = prepare_triangle_frame(build_scene(self.path, other), leaf_cache=self.cache,
                                       patch_rows=self.rows).draws
        # Each object's strips overlap its own fill and the other object;
        # a stencil group each keeps a sample from being painted twice by
        # one and lets both paint it.
        self.assertEqual(draw.patch_layout, ((4, 1, 0), (4, 1, 1)))
        self.assertEqual(draw.count, 8 * (PATCH_VERTICES_PER_CURVE + indices_per_curve(draw.border_capacity)))

    @each_source
    def test_open_fill_border_can_draw_when_fill_interior_is_empty(self):
        path = VMobject(fill_opacity=.3, stroke_width=0, fill_border_width=20)
        path.set_points_as_corners([[-1, 0, 0], [1, 0, 0]])
        draw, = prepare_triangle_frame(build_scene(path), leaf_cache=self.cache, patch_rows=self.rows).draws
        self.assertEqual((draw.pipeline, draw.patch_layout), ("patch", ((1, 1, 0),)))
        self.assertEqual(draw.count, PATCH_VERTICES_PER_CURVE + indices_per_curve(draw.border_capacity))
        points, widths, color = self.source(draw)
        np.testing.assert_array_equal(points, [[-1, 0, 0], [0, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(widths, 20)
        self.assertAlmostEqual(float(color[3]), .3)

    @each_source
    def test_curve_subdivision_follows_the_zoom_without_reading_the_path_again(self):
        path = Circle(radius=.8, fill_opacity=.4, stroke_width=0, fill_border_width=1)
        scene = build_scene(path)
        first, = self.prepare(scene).draws
        scene.camera.frame.scale(.1)
        close = self.prepare(scene)
        self.assertGreater(close.draws[0].count, first.count)
        scene.camera.frame.scale(30)
        far = self.prepare(scene)
        self.assertEqual(far.draws[0].count, close.draws[0].count, "a reservation is kept while it fits")
        self.assertEqual(far.cache_stats["gpu_border_source_updates"], 1)
        alone, = prepare_triangle_frame(scene, patch_rows=self.rows).draws
        self.assertLess(alone.count, first.count, "and made for the zoom it is made at")

    @bytes_policy
    @each_source
    def test_canonical_snapshot_is_refreshed_by_a_stroke_only_edit(self):
        wire = GeometryCache()
        first = self.prepare()
        serialize_generated_frame(first, self.scene.camera.uniforms, wire)
        self.path.data["stroke_rgba"][:, 0] = .3  # Public direct write, no fill change.
        second = self.prepare()
        for before, after in zip(self.source(first.draws[0]), self.source(second.draws[0])):
            np.testing.assert_array_equal(before, after)
        entry = self.cache.gpu_border_cache.sources[id(self.path)]
        self.assertEqual(entry.source.raw_data.tobytes(), self.path.data.tobytes())
        self.assertEqual(entry.nbytes, sum(a.nbytes for a in entry.source.arrays()) + entry.rgba.nbytes
                         + (0 if self.rows else entry.curves.nbytes))
        # The fill is the one the receiver holds. Rows carry the stroke's
        # colour beside the fill's, 32 bytes for the path.
        header, raw = parse_geometry_message(
            serialize_generated_frame(second, self.scene.camera.uniforms, wire))
        self.assertTrue(header["batches"][0]["cached"])
        self.assertEqual(len(raw), 32 if self.rows else 0)
        with patch("manimcanvas.web.border_geometry._border_density",
                   side_effect=AssertionError("fresh canonical snapshot was discarded")), \
             patch("manimcanvas.web.gpu_border_geometry._curve_areas",
                   side_effect=AssertionError("fresh canonical snapshot was discarded")):
            self.scene.camera.frame.scale(.92)
            self.prepare()

    def test_nonplanar_outline_requires_defined_surface_and_preserves_world_z(self):
        for rows in (False, True):
            for nets in (False, True):
                with self.subTest(rows=rows, nets=nets):
                    path = saddle()
                    path.get_shader_data()
                    source = path.data.tobytes()
                    with self.assertRaisesRegex(UnsupportedPrototype, "nonplanar"):
                        prepare_triangle_frame(build_scene(path), patch_rows=rows, net_surfaces=nets)
                    # An outline alone does not define the saddle's interior. The existing
                    # VMobject3D conversion explicitly chooses a triangulated Surface; that
                    # actual mesh is supported without flattening its authored world depth.
                    surface = VMobject3D(path, resolution=12, opacity=.5)
                    vertices = surface.get_points().copy()
                    indices = surface.get_triangle_indices().copy()
                    frame = prepare_triangle_frame(build_scene(surface), patch_rows=rows, net_surfaces=nets)
                    self.assertEqual(len(frame.draws), 1)
                    self.assertEqual(frame.draws[0].pipeline, "surface_depth")
                    np.testing.assert_array_equal(frame.draws[0].vertices["point"], vertices[indices])
                    self.assertEqual(float(np.ptp(frame.draws[0].vertices["point"][:, 2])), 1.)
                    np.testing.assert_array_equal(surface.get_points(), vertices)
                    np.testing.assert_array_equal(surface.get_triangle_indices(), indices)
                    self.assertEqual(path.data.tobytes(), source)

    def test_image_and_textured_surface_keep_order_depth_textures_and_wire_deltas(self):
        for surfaces in ("grids", "nets"):
            with self.subTest(surfaces=surfaces), TemporaryDirectory() as directory, \
                    patch.dict(os.environ, MANIMS_SURFACE=surfaces):
                filename = Path(directory) / "sample.png"
                Image.new("RGBA", (3, 2), (31, 95, 181, 173)).save(filename)
                image = ImageMobject(str(filename), height=1)
                texture = TexturedSurface(Surface(
                    u_range=(-1, 1), v_range=(-1, 1), resolution=(3, 3)), str(filename))
                texture.apply_depth_test()
                fill = Square(fill_opacity=1, stroke_width=0, fill_border_width=0)
                image.z_index, fill.z_index, texture.z_index = 2, 1, 0
                scene = build_scene(image, fill, texture)
                source = [obj.get_points().copy() for obj in (image, fill, texture)]
                frame = prepare_triangle_frame(scene, net_surfaces=surfaces == "nets")
                self.assertEqual([d.pipeline for d in frame.draws], ["texsurface_depth", "patch", "image"])
                self.assertEqual([d.vertices.dtype.itemsize for d in frame.draws], [36, 40, 24])
                self.assertEqual(frame.draws[0].net is not None, surfaces == "nets")
                self.assertEqual(set(frame.draws[0].textures), {"LightTexture", "DarkTexture"})
                self.assertEqual(set(frame.draws[2].textures), {"Texture"})
                wire_cache = GeometryCache()
                first, payload = parse_geometry_message(serialize_scene(scene, wire_cache, renderer="triangles"))
                second, repeated = parse_geometry_message(serialize_scene(scene, wire_cache, renderer="triangles"))
                self.assertEqual([b["pipeline"] for b in first["batches"]], ["texsurface_depth", "patch", "image"])
                self.assertEqual("net" in first["batches"][0], surfaces == "nets")
                self.assertEqual(len(first["texture_data"]), 1)
                ref = next(iter(first["texture_data"].values()))
                self.assertEqual(payload[ref["offset"]:ref["offset"] + ref["nbytes"]], filename.read_bytes())
                self.assertTrue(all(b["cached"] for b in second["batches"]))
                self.assertEqual(second["texture_data"], {})
                self.assertEqual(repeated, b"")
                for obj, before in zip((image, fill, texture), source):
                    np.testing.assert_array_equal(obj.get_points(), before)

    def test_leaves_carry_texture_payloads_and_limitations_into_the_frame(self):
        # A leaf prepared on its own carries what its draws add to a frame
        # beside themselves, so a frame assembled from retained leaves
        # (docs/phase_b4_plan.md) is the frame prepared whole. The texture
        # bytes must reach the message from the frame: the module's read
        # cache is bounded and may have let the file go.
        for rows in (False, True):
            with self.subTest(rows=rows), TemporaryDirectory() as directory:
                filename = Path(directory) / "sample.png"
                Image.new("RGBA", (3, 2), (31, 95, 181, 173)).save(filename)
                raw = filename.read_bytes()
                image = ImageMobject(str(filename), height=1)
                gradients = [Circle(radius=1, stroke_width=0, fill_border_width=0).shift(side)
                             for side in (LEFT, RIGHT)]
                for gradient in gradients:
                    gradient.set_fill(color=[RED, GREEN, BLUE], opacity=[0.2, 0.6, 0.9])
                scene = build_scene(gradients[0], image, gradients[1])
                frame = prepare_triangle_frame(scene, coalesce=False, patch_rows=rows)
                (key, payload), = frame.texture_data.items()
                self.assertEqual(payload, raw)
                # Two leaves carry the same note; the frame records it once.
                self.assertEqual(len(frame.limitations), 1)
                self.assertIn("non-affine fill paint", frame.limitations[0])

                assembled, context = begin_triangle_frame(scene, patch_rows=rows)
                camera_uniforms = context.camera_uniforms
                self.assertEqual(draw_order(scene), [gradients[0], image, gradients[1]])
                leaves = [prepare_leaf(sm, {**camera_uniforms, **{name: _jsonable(value) for name, value
                                                                 in sm.uniforms.items()}}, context)
                          for sm in draw_order(scene)]
                self.assertEqual([leaf.textures for leaf in leaves], [None, {key: raw}, None])
                self.assertEqual(leaves[1].draws[0].textures, {"Texture": key})
                self.assertEqual([list(leaf.limitations) for leaf in leaves],
                                 [frame.limitations, [], frame.limitations])
                for leaf in leaves:
                    assembled.add_leaf(leaf)
                finish_triangle_frame(assembled, context, coalesce=False)
                self.assertEqual((assembled.limitations, assembled.texture_data, assembled.source_bytes),
                                 (frame.limitations, frame.texture_data, frame.source_bytes))
                with patch.dict("manimcanvas.web.geometry._TEXTURE_BY_HASH", clear=True):
                    message = serialize_generated_frame(frame, scene.camera.uniforms)
                    self.assertEqual(serialize_generated_frame(assembled, scene.camera.uniforms), message)
                header, data = parse_geometry_message(message)
                where = header["texture_data"][key]
                self.assertEqual(data[where["offset"]:where["offset"] + where["nbytes"]], raw)
                self.assertEqual(header["limitations"], frame.limitations)


@requires_lyon
class PhaseASceneGeometry(unittest.TestCase):
    """The reference's fill meshes, with the borders the CPU expands."""

    def setUp(self):
        self.tessellator = phase_a.LyonFillTessellator()
        self.cache = phase_a.TriangleMeshCache()
        self.path = bordered_square()
        self.scene = build_scene(self.path)

    def prepare(self):
        return phase_a.prepare_triangle_frame(self.scene, self.tessellator,
            mesh_cache=self.cache, fill_borders=True, coalesce=False)

    def test_only_foreground_filled_depth_strokes_use_the_fill_plane(self):
        for filled, depth, behind in ((True, True, False), (False, True, False),
                                      (True, False, False), (True, True, True)):
            with self.subTest(filled=filled, depth=depth, behind=behind):
                path = Square(fill_opacity=float(filled), stroke_width=4,
                              stroke_behind=behind).set_flat_stroke(False)
                if depth:
                    path.apply_depth_test()
                frame = phase_a.prepare_triangle_frame(build_scene(path), self.tessellator,
                                                       coalesce=False)
                stroke = next(d for d in frame.draws if d.pipeline.startswith("stroke"))
                self.assertEqual(bool(stroke.uniforms.get("stroke_on_fill", 0)),
                                 filled and depth and not behind)
                self.assertEqual(stroke.uniforms["flat_stroke"], 0)
                for draw in frame.draws:
                    if not draw.pipeline.startswith("stroke"):
                        self.assertFalse(draw.uniforms.get("stroke_on_fill", 0))

    @bytes_policy
    def test_border_width_join_and_zero_toggle_invalidate_actual_geometry(self):
        original = self.path.get_points().copy()
        first = self.prepare()
        self.assertTrue(first.draws[0].coverage)
        np.testing.assert_allclose(draw_bounds(first.draws[0]), [[-1.05, -1.05], [1.05, 1.05]])
        self.assertEqual(self.prepare().mesh_cache_stats["hits"], 1)
        revision = self.path.revision
        self.path.data["fill_border_width"][:] = 20  # no revision bump
        self.assertEqual(self.path.revision, revision)
        wide = self.prepare()
        self.assertEqual(wide.mesh_cache_stats["regenerations"], 0)
        self.assertEqual(wide.mesh_cache_stats["border_regenerations"], 1)
        np.testing.assert_allclose(draw_bounds(wide.draws[0]), [[-1.1, -1.1], [1.1, 1.1]])
        self.path.uniforms["joint_type"] = 3
        miter = self.prepare()
        self.assertEqual(miter.mesh_cache_stats["regenerations"], 0)
        self.assertEqual(miter.mesh_cache_stats["border_regenerations"], 1)
        self.assertFalse(np.array_equal(miter.draws[0].vertices, wide.draws[0].vertices))
        self.path.data["fill_border_width"][:] = 0
        plain = self.prepare()
        self.assertEqual(plain.mesh_cache_stats["regenerations"], 0)
        self.assertFalse(plain.draws[0].coverage)
        self.assertAlmostEqual(draw_area(plain.draws[0]), 4, places=5)
        np.testing.assert_array_equal(self.path.get_points(), original)
        np.testing.assert_allclose(draw_bounds(first.draws[0]), [[-1.05, -1.05], [1.05, 1.05]])

    @bytes_policy
    def test_uniform_border_paint_refresh_preserves_geometry_and_old_frames(self):
        before = self.prepare().draws[0]
        old_vertices = before.vertices.copy()
        self.path.data["fill_rgba"][:] = [.2, .4, .8, .3]
        with patch("tests.phase_a.triangle_scene._generate_mesh",
                   side_effect=AssertionError("paint regenerated geometry")):
            updated = self.prepare()
        after = updated.draws[0]
        self.assertEqual(updated.mesh_cache_stats["paint_updates"], 1)
        self.assertEqual(updated.mesh_cache_stats["regenerations"], 0)
        self.assertEqual(updated.mesh_cache_stats["border_regenerations"], 0)
        self.assertIs(before.indices, after.indices)
        np.testing.assert_array_equal(before.vertices, old_vertices)
        np.testing.assert_array_equal(after.vertices["point"], old_vertices["point"])
        np.testing.assert_allclose(after.vertices["rgba"], np.tile([.2, .4, .8, .3], (len(after.vertices), 1)))

    def test_camera_dependent_width_regenerates_but_pan_reuses(self):
        self.path.set_scale_stroke_with_zoom(False)
        source = self.path.get_points().copy()
        first = self.prepare()
        self.scene.camera.frame.scale(.8)
        zoom = self.prepare()
        self.assertEqual(zoom.mesh_cache_stats["regenerations"], 0)
        self.assertEqual(zoom.mesh_cache_stats["border_regenerations"], 1)
        np.testing.assert_allclose(draw_bounds(zoom.draws[0]), [[-1.04, -1.04], [1.04, 1.04]])
        self.assertFalse(np.array_equal(first.draws[0].vertices, zoom.draws[0].vertices))
        self.scene.camera.frame.shift([.1, -.15, 0])
        pan = self.prepare()
        self.assertEqual(pan.mesh_cache_stats["hits"], 1)
        self.assertIs(pan.draws[0].vertices, zoom.draws[0].vertices)
        np.testing.assert_array_equal(self.path.get_points(), source)

    def test_world_width_survives_camera_zoom_with_mesh_reuse(self):
        self.path.set_scale_stroke_with_zoom(True)
        first = self.prepare()
        self.scene.camera.frame.scale(.8)
        zoom = self.prepare()
        self.assertEqual(zoom.mesh_cache_stats["hits"], 1)
        self.assertIs(zoom.draws[0].vertices, first.draws[0].vertices)
        np.testing.assert_allclose(draw_bounds(zoom.draws[0]), [[-1.05, -1.05], [1.05, 1.05]])

    def test_border_hull_checks_singularity_beyond_source_controls(self):
        path = closed_contours([(-.01, 0, .94), (.01, 0, .94),
                                (.01, 0, .96), (-.01, 0, .96)])
        uniforms = {"view": np.eye(4).T.flatten(), "frame_rescale_factors": [1, 1, 1],
                    "is_fixed_in_frame": 0}
        vertices, indices = mesh_mobject(path, self.tessellator, uniforms, (400, 300))
        self.assertGreater(len(indices), 0)
        with patch.object(self.tessellator, "tessellate", side_effect=AssertionError("singular border reached tessellator")):
            with self.assertRaisesRegex(UnsupportedPrototype, "singular"):
                mesh_mobject(path, self.tessellator, uniforms, (400, 300),
                              border_settings=(.2, "bevel"))

    def test_border_projection_hull_contains_generated_miter_geometry(self):
        path = closed_contours([(-1, -.1), (1, 0), (-1, .1)])
        self.scene = build_scene(path)
        self.scene.camera.refresh_uniforms()
        points = path.get_points()
        _, origin, basis, _ = planar_coordinates(points)
        for join in ("bevel", "miter"):
            vertices, _ = mesh_mobject(path, self.tessellator, self.scene.camera.uniforms,
                self.scene.camera.draw_fbo.size, border_settings=(.2, join))
            hull = _border_hull(points, basis, (.2, join))
            local_hull = (hull - origin) @ basis.T
            local_mesh = (vertices["point"] - origin) @ basis.T
            self.assertTrue(np.all(local_mesh >= local_hull.min(axis=0) - 1e-6))
            self.assertTrue(np.all(local_mesh <= local_hull.max(axis=0) + 1e-6))
            self.assertGreater(projection_scale_bound(hull, basis,
                self.scene.camera.uniforms, self.scene.camera.draw_fbo.size), 0)

    def test_variable_width_and_camera_facing_depth_border_keep_source_positions(self):
        self.path.data["fill_border_width"][0, 0] = 11
        self.path.get_shader_data()  # Prime existing derived normal/joint fields.
        before = self.path.data.tobytes()
        varying = self.prepare().draws[0]
        self.assertTrue(varying.coverage)
        self.assertEqual(self.path.data.tobytes(), before)
        self.path.set_flat_stroke(False)
        self.path.apply_depth_test()
        camera_facing = self.prepare().draws[0]
        self.assertEqual(camera_facing.pipeline, "surface_depth")
        self.assertTrue(camera_facing.coverage)
        # Actual camera-facing strips leave the authored XY plane; their depth
        # is preserved for the driver's coverage and final depth passes.
        self.assertGreater(np.ptp(camera_facing.vertices["point"][:, 2]), 1e-5)
        self.scene.camera.frame.shift([.2, .3, 0])
        moved = self.prepare()
        self.assertEqual(moved.mesh_cache_stats["regenerations"], 0)
        self.assertEqual(moved.mesh_cache_stats["border_regenerations"], 1)
        self.assertFalse(np.array_equal(moved.draws[0].vertices, camera_facing.vertices))

    def test_borders_keep_object_ownership_when_plain_fills_could_coalesce(self):
        other = self.path.copy().shift([.2, .1, 0])
        scene = build_scene(self.path, other)
        frame = phase_a.prepare_triangle_frame(scene, self.tessellator, mesh_cache=self.cache,
                                               fill_borders=True)
        self.assertEqual(len(frame.draws), 2)
        self.assertTrue(all(draw.coverage for draw in frame.draws))
        for draw in frame.draws:
            # Two fill triangles first; border strips add eight triangles. They
            # intentionally overlap and require the driver's stencil ownership.
            self.assertEqual(draw.count, 30)
            self.assertAlmostEqual(draw_area(draw), 4.8, places=5)

    def test_open_fill_border_can_draw_when_fill_interior_is_empty(self):
        path = VMobject(fill_opacity=.3, stroke_width=0, fill_border_width=20)
        path.set_points_as_corners([[-1, 0, 0], [1, 0, 0]])
        frame = phase_a.prepare_triangle_frame(build_scene(path), self.tessellator,
                                               mesh_cache=self.cache, fill_borders=True)
        self.assertEqual(len(frame.draws), 1)
        draw = frame.draws[0]
        self.assertTrue(draw.coverage)
        self.assertEqual(draw.count, 6)
        np.testing.assert_allclose(draw.vertices["rgba"][:, 3], .3)
        np.testing.assert_allclose(draw_bounds(draw), [[-1, -.1], [1, .1]])

    def test_curve_subdivision_updates_border_without_regenerating_retained_fill(self):
        self.path = Circle(radius=.8, fill_opacity=.4, stroke_width=0, fill_border_width=1)
        self.scene = build_scene(self.path)
        first = self.prepare()
        self.scene.camera.frame.scale(3)
        zoom_out = self.prepare()
        self.assertEqual(zoom_out.mesh_cache_stats["regenerations"], 0)
        self.assertEqual(zoom_out.mesh_cache_stats["border_regenerations"], 1)
        self.assertLess(zoom_out.draws[0].count, first.draws[0].count)

    @bytes_policy
    def test_combined_border_cache_obeys_retention_limit(self):
        first = self.prepare()
        retained = first.mesh_cache_stats["retained_bytes"]
        self.assertGreater(retained, first.geometry_bytes)
        self.cache.max_bytes = 1
        self.path.data["fill_border_width"][:] = 20
        uncached = self.prepare()
        self.assertTrue(uncached.draws[0].coverage)
        self.assertEqual(uncached.mesh_cache_stats["retained_bytes"], 0)
        self.assertEqual(uncached.mesh_cache_stats["entries"], 0)

    @bytes_policy
    def test_border_canonical_snapshot_is_retained_after_stroke_only_edit(self):
        first = self.prepare().draws[0]
        previous = self.cache._entries[id(self.path)].coverage_geometry
        self.path.data["stroke_rgba"][:, 0] = .3  # Public direct write, no fill change.
        second = self.prepare().draws[0]
        self.assertIs(first.vertices, second.vertices)
        source = self.cache._entries[id(self.path)].coverage_geometry.source
        self.assertEqual(source.raw_data.tobytes(), self.path.data.tobytes())
        self.assertEqual(previous.nbytes, sum(a.nbytes for a in (
            *source.arrays(), previous.vertices, previous.indices)))
        with patch("tests.phase_a.border_geometry._border_density",
                   side_effect=AssertionError("fresh canonical snapshot was discarded")):
            self.scene.camera.frame.scale(.92)
            self.prepare()

    def test_nonplanar_outline_is_refused(self):
        with self.assertRaisesRegex(UnsupportedPrototype, "nonplanar"):
            phase_a.prepare_triangle_frame(build_scene(saddle()), self.tessellator, fill_borders=True)

    def test_border_cpu_batch_chunks_do_not_reject_valid_individual_objects(self):
        from tests.phase_a.border_geometry import emit_border_triangles
        other = self.path.copy().shift([.2, .1, 0])
        scene = build_scene(self.path, other)
        # Each square has eight border triangles; the shared CPU operation must
        # split a sixteen-triangle aggregate when its chunk capacity is eight.
        with patch("tests.phase_a.triangle_scene.MAX_BORDER_TRIANGLES", 8), patch(
                "tests.phase_a.triangle_scene.emit_border_triangles", wraps=emit_border_triangles) as emit:
            frame = phase_a.prepare_triangle_frame(scene, self.tessellator, mesh_cache=self.cache,
                                                   fill_borders=True)
            self.assertEqual(emit.call_count, 2)
        self.assertEqual(len(frame.draws), 2)
        self.assertTrue(all(draw.coverage for draw in frame.draws))
        # Reuse does not invoke vector emission at all, including its grouped
        # preparation path. Each object retains its own immutable output.
        with patch("tests.phase_a.triangle_scene.emit_border_triangles",
                   side_effect=AssertionError("cached border was emitted")):
            repeated = phase_a.prepare_triangle_frame(scene, self.tessellator, mesh_cache=self.cache,
                                                      fill_borders=True)
        for before, after in zip(frame.draws, repeated.draws):
            self.assertIs(before.vertices, after.vertices)


if __name__ == "__main__":
    unittest.main()
