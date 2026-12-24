"""The renderer trusts ``Mobject.revision`` the way the checkpoint ledger does.

Every mutation a checkpoint must see bumps the counter, so a retained source
snapshot read at the same revision is the same source; the per-frame byte
comparison of every array becomes the verify mode (MANIMS_VERIFY_LEDGER=1),
which still reads the arrays and raises naming the attribute a bypassing
write left stale. MANIMS_RENDER_CACHE=bytes restores the comparison.

What is kept of a path is the facts its style decides, and its rows or the
curve records packed from them; of a surface, its net. The tests' reference
(tests/phase_a) keeps its fill meshes by the same rule.
"""

import os
import unittest
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import numpy as np

from manimcanvas.constants import BLUE, RED
from manimcanvas.mobject.geometry import Circle, Square
from manimcanvas.mobject.mobject import Mobject
from manimcanvas.mobject.three_dimensions import Sphere
from manimcanvas.web import border_geometry, gpu_border_geometry, gpu_net_geometry, triangle_scene
from manimcanvas.web.border_geometry import BorderSource, RenderCacheStale, _density_counts, render_cache_policy
from manimcanvas.web.generated_geometry import serialize_generated_frame
from manimcanvas.web.geometry import GeometryCache, parse_geometry_message, serialize_scene
from manimcanvas.web.gpu_border_geometry import (
    BorderRecipeCache, RowsSource, density_summary, required_from_density, row_source_ready,
)
from manimcanvas.web.triangle_scene import LeafCache, prepare_triangle_frame
from tests.phase_a import border_geometry as mesh_border_geometry
from tests.phase_a import gpu_border_geometry as mesh_border_runs
from tests.phase_a import triangle_scene as mesh_scene
from tests.phase_a import requires_lyon, serialize_generated_frame as serialize_reference_frame
from tests.phase_a.triangle_geometry import LyonFillTessellator
from tests.phase_a.triangle_scene import TriangleMeshCache
from tests.renderer_fixtures import build_scene
from tests.test_border_geometry import UNIFORMS


def shape(**kwargs):
    return Circle(fill_opacity=.5, stroke_width=0, fill_border_width=4, **kwargs)


def read_records(cache, mob, uniforms=UNIFORMS):
    return cache.source(mob, uniforms, revision=mob.revision)


def read_rows(cache, mob, uniforms=UNIFORMS):
    return cache.rows(mob, uniforms, revision=mob.revision).rows


# What a BorderRecipeCache hands back of a path (float32 rows whose first three
# words are points), with the module that compares its bytes and the class that
# reads it: its curve records, or its rows, which the driver makes them of.
READS = (("records", read_records, border_geometry, BorderSource),
         ("rows", read_rows, gpu_border_geometry, RowsSource))


# The suite runs under MANIMS_VERIFY_LEDGER=1, where every trusted reuse still
# compares bytes; these tests pin what the default does without it.
no_verify = patch.dict(os.environ, {"MANIMS_VERIFY_LEDGER": "0"})


def switch_reads(frame):
    """How often ``frame()`` asks the environment for each switch, through
    whichever module holds a name for the question."""
    originals = {name: getattr(border_geometry, name) for name in ("render_cache_policy", "verify_render_cache")}
    calls = dict.fromkeys(originals, 0)

    def counting(name):
        def read():
            calls[name] += 1
            return originals[name]()
        return read

    with ExitStack() as stack:
        for module in (triangle_scene, border_geometry, gpu_border_geometry, gpu_net_geometry,
                       mesh_scene, mesh_border_geometry, mesh_border_runs):
            for name in originals.keys() & vars(module).keys():
                stack.enter_context(patch.object(module, name, counting(name)))
        frame()
    return calls


class RenderCachePolicy(unittest.TestCase):
    def test_policy_defaults_to_revision_and_rejects_unknown_values(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MANIMS_RENDER_CACHE", None)
            self.assertEqual(render_cache_policy(), "revision")
        with patch.dict(os.environ, {"MANIMS_RENDER_CACHE": "bytes"}):
            self.assertEqual(render_cache_policy(), "bytes")
        with patch.dict(os.environ, {"MANIMS_RENDER_CACHE": "hash"}), self.assertRaises(ValueError):
            render_cache_policy()


class BorderSourceRevision(unittest.TestCase):
    @no_verify
    def test_same_revision_skips_byte_comparison_but_a_method_mutation_is_read(self):
        for name, read, module, _ in READS:
            with self.subTest(name):
                mob = shape()
                cache = BorderRecipeCache()
                cache.begin_frame()
                first = read(cache, mob)
                cache.finish_frame()
                cache.begin_frame()
                with patch.object(module, "_same_bytes", side_effect=AssertionError("compared bytes")):
                    again = read(cache, mob)
                self.assertIs(again, first)
                cache.finish_frame()
                mob.shift([1, 0, 0])  # bumps revision through affects_data
                cache.begin_frame()
                moved = read(cache, mob)
                self.assertIsNot(moved, first)
                self.assertFalse(np.array_equal(moved[:, :3], first[:, :3]))

    def test_bytes_policy_still_reads_arrays_every_frame(self):
        for name, read, _, _ in READS:
            with self.subTest(name), patch.dict(os.environ, {"MANIMS_RENDER_CACHE": "bytes"}):
                mob = shape()
                cache = BorderRecipeCache()
                cache.begin_frame()
                first = read(cache, mob)
                cache.finish_frame()
                mob.data["point"][:, 0] += .5  # bypasses the counter on purpose
                cache.begin_frame()
                self.assertFalse(np.array_equal(read(cache, mob), first))

    def test_verify_mode_names_the_attribute_a_bypassing_write_left_stale(self):
        for name, read, _, _ in READS:
            with self.subTest(name):
                mob = shape()
                cache = BorderRecipeCache()
                cache.begin_frame()
                first = read(cache, mob)
                cache.finish_frame()
                mob.data["point"][:, 0] += .5
                # The switch is read at begin_frame, once for the frame's reads.
                with patch.dict(os.environ, {"MANIMS_VERIFY_LEDGER": "1"}):
                    cache.begin_frame()
                    with self.assertRaisesRegex(RenderCacheStale, "Circle changed in 'data'"):
                        read(cache, mob)
                # Without verification the reuse is stale: the policy's documented
                # contract is that every mutation goes through a bumping method.
                with no_verify:
                    cache.begin_frame()
                    self.assertIs(read(cache, mob), first)

    def test_custom_source_getters_and_dirty_flags_are_never_trusted(self):
        for source_class in (BorderSource, RowsSource):
            with self.subTest(source_class.__name__):
                mob = shape()
                source = source_class.read(mob)
                mob.data["point"][:, 0] += .5
                # Dirty derived state re-reads even when the caller trusts the revision.
                mob.needs_new_unit_normal = True
                fresh = source_class.read(mob, previous=source, trusted=True)
                self.assertIsNot(fresh, source)
        custom = shape()
        custom.get_shader_data = lambda: Circle.get_shader_data(custom)
        self.assertFalse(row_source_ready(custom), "its rows say nothing of what its getter returns")
        first = BorderSource.read(custom)
        custom.data["point"][:, 0] += .5
        self.assertIsNot(BorderSource.read(custom, previous=first, trusted=True), first)


class Shifted(Square):
    """A path whose drawn points are its own getter's, which no revision
    covers."""
    offset = 0.

    def get_shader_data(self):
        data = super().get_shader_data().copy()
        data["point"][:, 0] += self.offset
        return data


class Unread(np.ndarray):
    """Rows whose size and layout may be asked, and nothing that they hold."""

    def __getitem__(self, key):
        raise AssertionError("read the rows")

    tobytes = view = __getitem__


class LeafCacheRevision(unittest.TestCase):
    """What a LeafCache keeps of a scene's leaves, frame by frame."""

    SOURCES = (("rows", True), ("records", False))

    @staticmethod
    def prepare(scene, cache, rows):
        return prepare_triangle_frame(scene, leaf_cache=cache, patch_rows=rows, net_surfaces=True)

    @staticmethod
    def updates(frame):
        """The path and surface reads that packed anything, over the cache's
        whole life (its counters are cumulative)."""
        return frame.cache_stats["gpu_border_source_updates"] + frame.cache_stats["gpu_net_updates"]

    @staticmethod
    def curves(draw):
        """A patch draw's curve records or rows: points first, one path's."""
        curves, = (draw.border_sources,) if draw.rows is None else draw.rows
        return curves

    @staticmethod
    def wire(scene, frame):
        """The whole frame as bytes, as a receiver that holds nothing gets it."""
        return serialize_generated_frame(frame, scene.camera.uniforms, GeometryCache())

    def assert_same_arrays(self, before, after):
        self.assertEqual(len(before.draws), len(after.draws))
        for old, new in zip(before.draws, after.draws):
            for name in ("border_sources", "rows", "fill_objects", "paint", "net"):
                self.assertIs(getattr(old, name), getattr(new, name), name)

    @no_verify
    def test_a_path_with_a_getter_of_its_own_is_read_every_frame(self):
        for name, rows in self.SOURCES:
            with self.subTest(source=name):
                path = Shifted(fill_opacity=1)
                scene, cache = build_scene(path), LeafCache()
                self.prepare(scene, cache, rows)
                path.offset = 1.
                self.assertEqual(self.wire(scene, self.prepare(scene, cache, rows)),
                                 self.wire(scene, self.prepare(scene, LeafCache(), rows)))

    @no_verify
    def test_unchanged_frame_reads_no_source_arrays(self):
        original = Mobject.get_points
        for name, rows in self.SOURCES:
            shapes = (shape(), Square(fill_opacity=1, stroke_width=0), shape().set_fill([RED, BLUE], opacity=.5),
                      Sphere(resolution=(5, 5)))
            scene, cache = build_scene(*shapes), LeafCache()
            first = self.prepare(scene, cache, rows)
            for drawn in shapes:
                drawn._data = drawn._data.view(Unread)

            def guarded(mobject):
                if any(mobject is drawn for drawn in shapes):
                    raise AssertionError("read points")
                return original(mobject)  # the camera frame may read its own

            with self.subTest(name), patch.object(np, "array_equal", side_effect=AssertionError("compared arrays")), \
                    patch.object(border_geometry, "_same_bytes", side_effect=AssertionError("compared bytes")), \
                    patch.object(gpu_border_geometry, "_same_bytes", side_effect=AssertionError("compared bytes")), \
                    patch.object(Mobject, "get_points", guarded):
                second = self.prepare(scene, cache, rows)
                self.assertEqual([draw.pipeline for draw in second.draws], ["patch", "patch", "surface_depth"])
                self.assert_same_arrays(first, second)
                self.assertEqual(second.cache_stats, first.cache_stats, "nothing was packed or assembled")

    def test_method_mutations_and_color_changes_are_seen(self):
        for name, rows in self.SOURCES:
            with self.subTest(name):
                circle = shape()
                scene, cache = build_scene(circle), LeafCache()
                first = self.prepare(scene, cache, rows)
                circle.set_fill(RED, opacity=.25)
                second = self.prepare(scene, cache, rows)
                self.assertEqual(self.updates(second), self.updates(first) + 1)
                before, after = self.curves(first.draws[0]), self.curves(second.draws[0])
                color = slice(9, 13) if rows else slice(40, 44)
                np.testing.assert_allclose(after[0, color], circle.data["fill_rgba"][0])
                self.assertFalse(np.array_equal(before[0, color], after[0, color]))
                np.testing.assert_array_equal(np.delete(after, color, axis=1), np.delete(before, color, axis=1))
                circle.scale(1.5)
                third = self.prepare(scene, cache, rows)
                self.assertEqual(self.updates(third), self.updates(second) + 1)
                self.assertGreater(np.abs(self.curves(third.draws[0])[:, :3]).max(), np.abs(before[:, :3]).max())
                circle.set_stroke(RED, width=3)  # and what its style decides
                self.assertEqual([draw.pipeline for draw in third.draws], ["patch"])
                self.assertEqual([draw.pipeline for draw in self.prepare(scene, cache, rows).draws],
                                 ["patch", "stroke"])

    def test_verify_mode_names_what_a_bypassing_write_left_stale(self):
        def move(mobject):
            mobject.data["point"][:, 1] += .25

        def reorder(mobject):
            mobject.outer_vert_indices[[1, 2]] = mobject.outer_vert_indices[[2, 1]]

        def stroke(mobject):
            mobject.data["stroke_width"] = 3

        styles = "'fill_rgba', 'fill_border_width', 'stroke_width' or 'stroke_rgba'"
        for name, rows in self.SOURCES:
            for make, write, stale in ((shape, move, "Circle changed in 'data'"),
                                       (shape, reorder, "Circle changed in 'outer_vert_indices'"),
                                       (shape, stroke, f"Circle changed in {styles}"),
                                       (partial(Sphere, resolution=(5, 5)), move, "Sphere changed in 'data'")):
                with self.subTest(name, write=write.__name__, stale=stale):
                    drawn = make()
                    scene, cache = build_scene(drawn), LeafCache()
                    first = self.prepare(scene, cache, rows)
                    write(drawn)
                    with patch.dict(os.environ, {"MANIMS_VERIFY_LEDGER": "1"}):
                        with self.assertRaisesRegex(RenderCacheStale, f"^{stale} since its last frame without a "
                                                                      "revision bump$"):
                            self.prepare(scene, cache, rows)
                    # Without verification the frame draws what it kept.
                    with no_verify:
                        self.assert_same_arrays(first, self.prepare(scene, cache, rows))
                    with patch.dict(os.environ, {"MANIMS_RENDER_CACHE": "bytes"}):
                        refreshed = self.wire(scene, self.prepare(scene, cache, rows))
                    self.assertEqual(refreshed, self.wire(scene, self.prepare(scene, LeafCache(), rows)))
                    self.assertNotEqual(refreshed, self.wire(scene, first))

    def test_a_strokes_rows_are_compared_every_frame(self):
        # Not trusted at a revision: a write that bumps nothing is drawn, from
        # the shader data read again or from rows that no longer compare. A
        # path with a stroke has its fill drawn from the same rows.
        for name, rows, path in (("records", False, Circle(stroke_width=3)), ("rows", True, Circle(stroke_width=3)),
                                 ("rows", True, Circle(stroke_width=3, fill_opacity=1))):
            for verify in ("0", "1"):
                with self.subTest(name, filled=path.has_fill(), verify=verify), \
                        patch.dict(os.environ, {"MANIMS_VERIFY_LEDGER": verify}):
                    scene, cache = build_scene(path), LeafCache()
                    self.prepare(scene, cache, rows)
                    path.data["point"][:, 0] += .5
                    self.assertEqual(self.wire(scene, self.prepare(scene, cache, rows)),
                                     self.wire(scene, self.prepare(scene, LeafCache(), rows)))

    def test_a_camera_change_grows_only_the_reservations_and_a_replaced_object_is_read(self):
        for name, rows in self.SOURCES:
            with self.subTest(name):
                circle, sphere = shape(), Sphere(resolution=(5, 5))
                scene, cache = build_scene(circle, sphere), LeafCache()
                first = self.prepare(scene, cache, rows)
                scene.camera.frame.scale(.1)  # ten times closer: more steps a curve and a patch
                zoomed = self.prepare(scene, cache, rows)
                self.assertEqual(self.updates(zoomed), self.updates(first))
                self.assert_same_arrays(first, zoomed)
                self.assertGreater(zoomed.draws[0].border_capacity, first.draws[0].border_capacity)
                self.assertGreater(zoomed.draws[1].net_capacity, first.draws[1].net_capacity)
                copies = circle.copy(), sphere.copy()  # new objects at the same revisions are their own entries
                self.assertEqual([copy.revision for copy in copies], [circle.revision, sphere.revision])
                replaced = self.prepare(build_scene(*copies), cache, rows)
                self.assertEqual(self.updates(replaced), self.updates(zoomed) + 2)

    def test_the_policy_and_verify_switch_are_read_once_per_frame(self):
        # The caches read both at begin_frame and hand them to their reads, so
        # the environment is asked as often for a scene of eight as of two.
        def reads_per_frame(count, rows):
            scene = build_scene(*(shape().shift([.3 * i, 0, 0]) for i in range(count)),
                                *(Sphere(resolution=(5, 5)) for _ in range(count)))
            cache = LeafCache()
            self.prepare(scene, cache, rows)
            return switch_reads(lambda: self.prepare(scene, cache, rows))

        for name, rows in self.SOURCES:
            with self.subTest(name):
                two, eight = reads_per_frame(2, rows), reads_per_frame(8, rows)
                self.assertEqual(two, eight)
                self.assertLessEqual(max(two.values()), 3)

    def test_serialized_frames_agree_between_policies(self):
        scene = build_scene(shape(), Square(fill_opacity=.5, stroke_width=0, fill_border_width=2),
                            Square(stroke_width=3), Sphere(resolution=(5, 5)))
        for source in ("rows", "records"):
            frames = {}
            for policy in ("revision", "bytes"):
                with patch.dict(os.environ, {"MANIMS_RENDER_CACHE": policy, "MANIMS_PATCH_SOURCE": source}):
                    cache = GeometryCache()
                    serialize_scene(scene, cache, renderer="triangles")
                    scene.camera.frame.shift([.01, 0, 0])
                    header, raw = parse_geometry_message(serialize_scene(scene, cache, renderer="triangles"))
                    scene.camera.frame.shift([-.01, 0, 0])
                    frames[policy] = ([b["hash"] for b in header["batches"]], raw)
            with self.subTest(source):
                self.assertEqual(frames["revision"], frames["bytes"])


@requires_lyon
class MeshCacheRevision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tessellator = LyonFillTessellator()

    def prepare(self, scene, cache):
        return mesh_scene.prepare_triangle_frame(scene, self.tessellator, mesh_cache=cache,
                                                 fill_borders=True, gpu_borders=True)

    @no_verify
    def test_a_path_with_a_getter_of_its_own_is_read_every_frame(self):
        path = Shifted(fill_opacity=1, fill_border_width=4, stroke_width=0)
        scene, cache = build_scene(path), TriangleMeshCache()
        first = self.prepare(scene, cache)
        path.offset = 1.
        wires = [serialize_reference_frame(self.prepare(scene, kept), scene.camera.uniforms, GeometryCache())
                 for kept in (cache, TriangleMeshCache())]
        self.assertEqual(*wires)
        self.assertNotEqual(wires[0], serialize_reference_frame(first, scene.camera.uniforms, GeometryCache()))

    @no_verify
    def test_unchanged_frame_reads_no_source_arrays(self):
        shapes = (shape(), Square(fill_opacity=1, stroke_width=0))
        scene, cache = build_scene(*shapes), TriangleMeshCache()
        self.prepare(scene, cache)
        first = self.prepare(scene, cache)  # each class's getters are judged once, on the first reuse
        original = Mobject.get_points

        def guarded(mobject):
            if any(mobject is drawn for drawn in shapes):
                raise AssertionError("read points")
            return original(mobject)  # the camera frame may read its own

        with patch.object(np, "array_equal", side_effect=AssertionError("compared arrays")), \
                patch.object(mesh_border_geometry, "_same_bytes", side_effect=AssertionError("compared bytes")), \
                patch.object(Mobject, "get_points", guarded):
            second = self.prepare(scene, cache)
        for before, after in zip(first.draws, second.draws):
            self.assertIs(before.vertices, after.vertices)
            self.assertIs(before.indices, after.indices)
        self.assertEqual(second.mesh_cache_stats["regenerations"], 0)
        # This counter is cumulative across frames.
        self.assertEqual(second.mesh_cache_stats["gpu_border_source_updates"],
                         first.mesh_cache_stats["gpu_border_source_updates"])

    def test_method_mutations_and_color_changes_are_seen(self):
        circle = shape()
        scene, cache = build_scene(circle), TriangleMeshCache()
        first = self.prepare(scene, cache)
        circle.set_fill(RED, opacity=.25)
        second = self.prepare(scene, cache)
        self.assertEqual(second.mesh_cache_stats["paint_updates"], 1)
        np.testing.assert_allclose(second.draws[0].vertices["rgba"][0], circle.data["fill_rgba"][0])
        circle.scale(1.5)
        third = self.prepare(scene, cache)
        self.assertEqual(third.mesh_cache_stats["regenerations"], 1)
        self.assertGreater(np.abs(third.draws[0].vertices["point"]).max(),
                           np.abs(first.draws[0].vertices["point"]).max())

    def test_verify_mode_catches_a_bypassing_point_write_in_the_fill_path(self):
        circle = shape()
        scene, cache = build_scene(circle), TriangleMeshCache()
        self.prepare(scene, cache)
        circle.data["point"][:, 1] += .25
        with patch.dict(os.environ, {"MANIMS_VERIFY_LEDGER": "1"}):
            with self.assertRaisesRegex(RenderCacheStale, "changed in '(points|data)'"):
                self.prepare(scene, cache)
        with patch.dict(os.environ, {"MANIMS_RENDER_CACHE": "bytes"}):
            refreshed = self.prepare(scene, cache)
        self.assertEqual(refreshed.mesh_cache_stats["regenerations"], 1)

    def test_camera_changes_and_a_replaced_object_still_regenerate(self):
        circle = shape()
        scene, cache = build_scene(circle), TriangleMeshCache()
        first = self.prepare(scene, cache)
        scene.camera.frame.scale(.1)  # a real refinement, not a source change
        zoomed = self.prepare(scene, cache)
        self.assertEqual(zoomed.mesh_cache_stats["regenerations"], 1)
        self.assertGreater(len(zoomed.draws[0].vertices), len(first.draws[0].vertices))
        copy = circle.copy()  # a new object at the same revision is its own entry
        self.assertEqual(copy.revision, circle.revision)
        replaced = self.prepare(build_scene(copy), cache)
        self.assertEqual(replaced.mesh_cache_stats["regenerations"], 1)

    def test_the_policy_and_verify_switch_are_read_once_per_frame(self):
        # The caches read both at begin_frame and hand them to their reads
        # (classify, the mesh source, the border source), so a frame's reads
        # do not grow with the scene.
        def reads_per_frame(count):
            scene = build_scene(*(shape().shift([.3 * i, 0, 0]) for i in range(count)))
            cache = TriangleMeshCache()
            self.prepare(scene, cache)
            return switch_reads(lambda: self.prepare(scene, cache))

        two, eight = reads_per_frame(2), reads_per_frame(8)
        self.assertEqual(two, eight)
        self.assertLessEqual(max(two.values()), 3)


if __name__ == "__main__":
    unittest.main()


class ZoomStepLeftovers(unittest.TestCase):
    """A zoom step must not re-read or rebuild what only the camera changed."""

    def test_density_summary_reserves_exactly_what_the_step_counts_need(self):
        # Two vertices a step of the curve that needs the most: the reference
        # reads a path again at each zoom to count them, the engine once.
        mob = shape()
        records, rows = BorderSource.read(mob), RowsSource.read(mob)
        for scale in (8., 2., 1., .5, .1, .02, .005):
            counted = mesh_border_geometry.BorderSource.read(mob, dict(UNIFORMS, frame_scale=scale))
            needed = mesh_border_runs.required_capacity(counted)
            self.assertEqual(max(4, 2 * _density_counts(records.density[records.active], scale).max()), needed)
            for source in (records, rows):
                max_density, capped = density_summary(source)
                self.assertFalse(capped)
                self.assertEqual(required_from_density(max_density, capped, scale), needed)
        self.assertEqual(required_from_density(0.0, True, 1.0), 64)
        self.assertEqual(required_from_density(0.0, False, 1.0), 4)
        with self.assertRaises(ValueError):
            required_from_density(1.0, False, 0.0)

    def test_a_trusted_zoom_step_reads_nothing_and_still_grows_the_reservation(self):
        for name, read, _, source_class in READS:
            with self.subTest(name):
                mob = shape()
                cache = BorderRecipeCache()
                cache.begin_frame()
                first = read(cache, mob)
                before = cache.capacity(mob)
                cache.finish_frame()
                closer = dict(UNIFORMS, frame_scale=UNIFORMS["frame_scale"] / 8)
                with no_verify, patch.object(source_class, "read", side_effect=AssertionError("re-read the source")):
                    cache.begin_frame()
                    self.assertIs(read(cache, mob, closer), first)
                    cache.finish_frame()
                grown = cache.capacity(mob)
                self.assertGreater(grown, before)
                need = mesh_border_runs.required_capacity(mesh_border_geometry.BorderSource.read(mob, closer))
                self.assertGreaterEqual(grown, need)
                self.assertEqual(cache.source_updates, 1)


@requires_lyon
class BatchedProjectionBounds(unittest.TestCase):
    def test_batched_bounds_equal_the_per_entry_bounds(self):
        from tests.phase_a.triangle_scene import (
            _batched_projection_errors, _projection_state, prepare_triangle_frame)
        shapes = [shape().shift([i - 2, .3 * i, 0]).scale(.5 + .2 * i) for i in range(5)]
        shapes.append(Square(fill_opacity=1, stroke_width=0).shift([0, -2, 0]))
        scene, cache = build_scene(*shapes), TriangleMeshCache()
        tessellator = LyonFillTessellator()
        prepare_triangle_frame(scene, tessellator, mesh_cache=cache, fill_borders=True, gpu_borders=True)
        scene.camera.frame.scale(.3).shift([.4, -.2, 0])
        scene.camera.refresh_uniforms()
        uniforms = {key: v for key, v in scene.camera.uniforms.items()}
        resolution = tuple(scene.camera.draw_fbo.size)
        entries = [cache._entries[id(sm)] for sm in shapes]
        _, projection = _projection_state(uniforms, resolution, None)
        batched = _batched_projection_errors(entries, projection, resolution)
        for entry, error in zip(entries, batched):
            single = entry.geometry.pixel_error(entry.source, uniforms, resolution, projection=projection)
            self.assertAlmostEqual(error, single, delta=1e-9 * max(1.0, single))
        # And the frame path uses them: every entry is memoized for this camera.
        before = cache.stats["regenerations"]
        prepare_triangle_frame(scene, tessellator, mesh_cache=cache, fill_borders=True, gpu_borders=True)
        keys = {cache._entries[id(sm)].projection_key for sm in shapes if id(sm) in cache._entries}
        self.assertEqual(len(keys), 1)

