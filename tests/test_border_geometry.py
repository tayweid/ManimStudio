"""A path's curves as the border stage is given them, read once while they
stand, and Manim's fill-border triangle strips as the tests' reference
(tests/phase_a) expands them on the CPU."""

import itertools
import os
import unittest
from unittest.mock import patch

import numpy as np

from manimcanvas.constants import RED
from manimcanvas.mobject.geometry import Circle, Square
from manimcanvas.web import border_geometry as engine
from manimcanvas.web.border_geometry import (
    BorderSource, RenderCacheStale, _border_density, _density_counts, standard_source_methods,
)
from manimcanvas.web.fill_paint import TessellationLimitError
from tests.phase_a import border_geometry as phase_a
from tests.phase_a.border_geometry import border_step_counts, emit_border_triangles


DTYPE = np.dtype([("point", "f4", 3), ("fill_rgba", "f4", 4),
                  ("fill_border_width", "f4", 1), ("joint_angle", "f4", 1),
                  ("base_normal", "f4", 3)])


def segment(points=((-1, 0, 0), (0, 0, 0), (1, 0, 0)), widths=(20, 20, 20)):
    data = np.zeros(3, dtype=DTYPE)
    data["point"] = points
    data["fill_rgba"] = (.2, .4, .8, .3)
    data["fill_border_width"][:, 0] = widths
    data["base_normal"] = (0, 0, 1)
    return data


UNIFORMS = dict(frame_scale=1., scale_stroke_with_zoom=1., flat_stroke=1.,
                is_fixed_in_frame=0., joint_type=1., camera_position=(0, 0, 10))


def border(data, **changes):
    return emit_border_triangles(data, dict(UNIFORMS, **changes), normal_offset=False)


# Both reads of a path's curves: the engine's, which nothing of the camera
# enters, and the reference's, whose step counts and strips follow it. Each
# with the module whose _border_density it calls.
READS = (("engine", engine, BorderSource.read),
         ("phase_a", phase_a, lambda path, **kwargs: phase_a.BorderSource.read(path, UNIFORMS, **kwargs)))


class BorderGeometry(unittest.TestCase):
    def test_camera_updates_reuse_canonical_bytes_density_and_expansion(self):
        # The engine has one read for every zoom: a curve's steps follow from
        # the density it keeps.
        path = Circle(fill_opacity=.5, fill_border_width=2)
        first = BorderSource.read(path).frozen()
        original = path.data.tobytes()
        with patch("manimcanvas.web.border_geometry._border_density",
                   side_effect=AssertionError("unchanged curves recomputed density")):
            self.assertIs(BorderSource.read(path, previous=first), first)
        counts = [_density_counts(first.density, scale) for scale in (1., .1)]
        self.assertFalse(np.array_equal(*counts))
        for scale, count in zip((1., .1), counts):
            np.testing.assert_array_equal(count, border_step_counts(first.data["point"].reshape(-1, 3, 3), scale))
        self.assertEqual(path.data.tobytes(), original)
        for array, again in zip(first.arrays(), first.frozen().arrays()):
            self.assertIs(array, again, "what is frozen is shared, not copied again")
            self.assertFalse(array.flags.writeable)
            with self.assertRaises(ValueError):
                array.setflags(write=True)

    def test_reference_camera_updates_recount_steps_and_keep_the_curves(self):
        path = Circle(fill_opacity=.5, fill_border_width=2)
        first = phase_a.BorderSource.read(path, UNIFORMS).frozen()
        original = path.data.tobytes()
        with patch("tests.phase_a.border_geometry._border_density",
                   side_effect=AssertionError("unchanged curves recomputed density")):
            self.assertIs(phase_a.BorderSource.read(path, UNIFORMS, previous=first), first)
            zoom = phase_a.BorderSource.read(path, dict(UNIFORMS, frame_scale=.1), previous=first).frozen()
        for name in ("data", "density", "active", "raw_data", "raw_indices"):
            self.assertIs(getattr(first, name), getattr(zoom, name))
        self.assertFalse(np.array_equal(first.counts, zoom.counts))
        expected = border_step_counts(first.data["point"].reshape(-1, 3, 3), .1)
        np.testing.assert_array_equal(zoom.counts, expected)
        self.assertEqual(path.data.tobytes(), original)
        for array in zoom.arrays():
            self.assertFalse(array.flags.writeable)
            with self.assertRaises(ValueError):
                array.setflags(write=True)

    def test_canonical_snapshot_detects_direct_writes_and_dirty_derived_data(self):
        for name, module, read in READS:
            with self.subTest(read=name):
                path = Square(fill_opacity=.5, fill_border_width=2)
                previous = read(path).frozen()
                revision = path.revision
                path.data["fill_border_width"][0] = 7
                changed = read(path, previous=previous).frozen()
                self.assertEqual(path.revision, revision)
                self.assertNotEqual(previous, changed)
                self.assertNotEqual(previous.data.tobytes(), changed.data.tobytes())
                self.assertEqual(changed.data["fill_border_width"][0], 7)
                path.needs_new_joint_angles = True
                with patch.object(module, "_border_density", wraps=_border_density) as density:
                    read(path, previous=changed)
                self.assertEqual(density.call_count, 1)
                self.assertFalse(path.needs_new_joint_angles)
                path.needs_new_unit_normal = True
                with patch.object(module, "_border_density", wraps=_border_density) as density:
                    read(path, previous=changed)
                self.assertEqual(density.call_count, 1)
                self.assertFalse(path.needs_new_unit_normal)
                # Derived expansion indices can also be edited directly.
                path.outer_vert_indices[:3] = path.outer_vert_indices[:3][::-1]
                reordered = read(path, previous=changed)
                np.testing.assert_array_equal(reordered.data["point"][:3], changed.data["point"][:3][::-1])

    def test_a_kept_source_is_compared_by_its_bytes(self):
        values = np.array([[0., 1, 2], [np.nan, 4, 5]], dtype="f4")
        other = values.copy()
        other[0, 0] = -0.
        for (name, module, _), shape in itertools.product(READS, ((2, 3), (6,))):
            kept, changed = values.reshape(shape), other.reshape(shape)
            for what, array, same in (
                ("itself", kept, True), ("a copy", kept.copy(), True), ("a negative zero", changed, False),
                ("strided", np.repeat(kept, 2, axis=0)[::2], True),
                ("strided and changed", np.repeat(changed, 2, axis=0)[::2], False),
                ("fewer rows", kept[:1], False), ("another type", kept.view("i4"), False),
            ):
                with self.subTest(read=name, shape=shape, array=what):
                    self.assertIs(bool(module._same_bytes(kept, array)), same)
                    self.assertIs(bool(module._same_bytes(array, kept)), same)

    def test_a_frozen_array_is_one_nothing_can_write_again(self):
        # A read-only array may be made writable by whoever owns it, so what
        # is kept is a copy; what is a copy already is not copied again.
        owned = np.arange(6, dtype="f4").reshape(2, 3)
        owned.setflags(write=False)
        for name, module, _ in READS:
            with self.subTest(read=name):
                frozen = module._readonly(owned)
                self.assertFalse(np.shares_memory(frozen, owned))
                np.testing.assert_array_equal(frozen, owned)
                self.assertIs(module._readonly(frozen), frozen)
                with self.assertRaises(ValueError):
                    frozen.setflags(write=True)

    def test_custom_source_getter_cannot_reuse_arbitrary_external_state(self):
        class DynamicBorder(Square):
            def get_shader_data(self):
                self.calls += 1
                data = super().get_shader_data()
                data["fill_border_width"] *= self.multiplier
                return data

        for name, _, read in READS:
            for trusted in (False, True):
                with self.subTest(read=name, trusted=trusted):
                    path = DynamicBorder(fill_opacity=.5, fill_border_width=2)
                    path.calls, path.multiplier = 0, 1
                    first = read(path).frozen()
                    path.multiplier = 2
                    second = read(path, previous=first, trusted=trusted)
                    self.assertEqual(path.calls, 2)
                    self.assertFalse(first.cacheable)
                    self.assertNotEqual(first, second)
                    np.testing.assert_array_equal(second.data["fill_border_width"],
                                                  first.data["fill_border_width"] * 2)

    def test_only_the_library_s_own_getters_can_be_read_once(self):
        class Renamed(Square):
            def shift(self, *vectors):
                return super().shift(*vectors)

        class DynamicNormal(Square):
            def get_unit_normal(self):
                return np.array([0., 0., 1.])

        self.assertTrue(standard_source_methods(Square()))
        self.assertTrue(standard_source_methods(Renamed()))
        self.assertFalse(standard_source_methods(DynamicNormal()))
        path = Square()
        path.get_shader_data = lambda: Square.get_shader_data(path)
        self.assertFalse(standard_source_methods(path), "an instance's own getter is as arbitrary as a class's")

    def test_a_trusted_read_compares_nothing_and_verification_names_what_was_written(self):
        # ``trusted`` is the caller's word that the revision has not moved. A
        # write that bumps nothing is then not seen, unless the caller asks for
        # the read to be verified, as MANIMS_VERIFY_LEDGER=1 does.
        for name, module, read in READS:
            with self.subTest(read=name):
                path = Circle(fill_opacity=.5, fill_border_width=2)
                first = read(path).frozen()
                with patch.object(module, "_same_bytes", side_effect=AssertionError("compared bytes")):
                    self.assertIs(read(path, previous=first, trusted=True, verify=False), first)
                self.assertIs(read(path, previous=first, trusted=True, verify=True), first)
                for attribute, array in (("data", path.data), ("outer_vert_indices", path.outer_vert_indices)):
                    saved = array.copy()
                    array[:3] = saved[:3][::-1]
                    self.assertIs(read(path, previous=first, trusted=True, verify=False), first)
                    with self.assertRaisesRegex(RenderCacheStale, f"Circle changed in '{attribute}'"):
                        read(path, previous=first, trusted=True, verify=True)
                    with patch.dict(os.environ, MANIMS_VERIFY_LEDGER="1"), self.assertRaises(RenderCacheStale):
                        read(path, previous=first, trusted=True)
                    with patch.dict(os.environ, MANIMS_VERIFY_LEDGER="0"):
                        self.assertIs(read(path, previous=first, trusted=True), first)
                    self.assertIsNot(read(path, previous=first), first, "without the caller's word the bytes decide")
                    array[:] = saved
                self.assertIs(read(path, previous=first), first)

    def test_open_variable_width_is_one_trapezoid_without_implicit_closure(self):
        data = segment(widths=(10, 999, 30))
        triangles = border(data)
        self.assertEqual(triangles.shape, (2, 3, 3))
        # Handle width is deliberately different: the shader interpolates only
        # endpoint widths. Open endpoints end at x=-1 and x=1 without caps.
        expected = np.array([[[-1, -.05, 0], [-1, .05, 0], [1, -.15, 0]],
                             [[-1, .05, 0], [1, -.15, 0], [1, .15, 0]]])
        np.testing.assert_allclose(triangles, expected, atol=1e-14)

    def test_partial_sentinels_invisible_segments_and_zero_widths(self):
        valid = segment(widths=(0, 0, 20))
        sentinel = segment(points=((2, 0, 0), (2, 0, 0), (3, 0, 0)))
        hidden = segment()
        hidden["fill_rgba"][:, 3] = 0
        zero = segment(widths=(0, 0, 0))
        np.testing.assert_array_equal(border(np.concatenate([valid, sentinel, hidden, zero])),
                                      border(valid))
        # A collapsed end handle uses the finite limiting tangent; an entirely
        # collapsed curve is the sentinel above and emits no vertices.
        collapsed_end = segment(points=((-1, 0, 0), (1, 0, 0), (1, 0, 0)))
        np.testing.assert_allclose(border(collapsed_end), border(segment()), atol=1e-14)

    def test_width_zoom_policy_and_readonly_source_byte_invariance(self):
        data = segment()
        before = data.tobytes()
        data.flags.writeable = False
        unchanged = border(data, frame_scale=.5)
        np.testing.assert_array_equal(unchanged, border(data))
        fixed_width = border(data, frame_scale=.5, scale_stroke_with_zoom=0)
        np.testing.assert_allclose(fixed_width[:, :, 1], unchanged[:, :, 1] / 2)
        fixed_width[:] = 10
        self.assertEqual(data.tobytes(), before)

    def test_wgsl_count_ties_are_even_and_zoom_refines(self):
        points = np.array([[[0, 0, 0], [1, 0, 0], [0, 2, 0]]], dtype="f4")
        for name, counts in (("engine", lambda scale: _density_counts(_border_density(points), scale)),
                             ("phase_a", lambda scale: border_step_counts(points, scale))):
            with self.subTest(counts=name):
                self.assertEqual(counts(200).tolist(), [2])  # round(.5)=0
                self.assertEqual(counts(40).tolist(), [4])   # round(2.5)=2
                self.assertEqual(counts(20).tolist(), [7])
                self.assertEqual(counts(.001).tolist(), [32])
                for scale in (0, -1, np.nan, np.inf, 1e-50):  # the last is 0 as a float32
                    with self.assertRaises(ValueError):
                        counts(scale)

    def test_curves_say_only_whether_they_are_seen_and_wide(self):
        # Colour is the paint's. A segment is hidden where all its rows are,
        # and has a border where it is seen and any of its widths is not 0.
        path = Square(fill_color=RED, fill_opacity=.5, fill_border_width=2)
        path.data["fill_rgba"][:3, 3] = 0           # the first side, and the corner of the second
        path.data["fill_border_width"][4:7] = 0     # the third side, and the corners beside it
        for name, _, read in READS:
            with self.subTest(read=name):
                source = read(path)
                self.assertTrue((source.data["fill_rgba"][:, :3] == 1).all())
                self.assertEqual(source.data["fill_rgba"][:, 3].tolist(), [0, 0, 0] + [1] * 9)
                self.assertEqual(source.data["fill_border_width"].reshape(4, 3).tolist(),
                                 [[2, 2, 2], [2, 2, 0], [0, 0, 0], [0, 2, 2]])
                self.assertEqual(source.active.tolist(), [False, True, False, True])

    def test_density_refuses_points_it_cannot_measure(self):
        points = np.zeros((2, 3, 3))
        self.assertEqual(_border_density(points).tolist(), [0, 0])
        for bad in (points[0], points[:, :2], np.full_like(points, np.nan), np.full_like(points, np.inf)):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                _border_density(bad)

    def test_authored_square_join_corners_follow_manim_not_svg_names(self):
        square = Square(side_length=2, fill_opacity=.4, stroke_width=0,
                        fill_border_width=20)
        data = square.get_shader_data()
        source = data.tobytes()
        # The first edge runs left from (1,1). Source auto and "bevel" extend
        # to the offset-line intersection at this 90-degree corner. Source
        # "miter" uses the opposite diagonal, unlike SVG's miter convention.
        expected = {0: [[1, 1.1, 0], [1, .9, 0]],
                    1: [[1.1, 1.1, 0], [.9, .9, 0]],
                    2: [[1.1, 1.1, 0], [.9, .9, 0]],
                    3: [[.9, 1.1, 0], [1.1, .9, 0]]}
        for joint, corners in expected.items():
            with self.subTest(joint=joint):
                np.testing.assert_allclose(border(data, joint_type=joint)[0, :2],
                                           corners, atol=2e-8)
        self.assertEqual(data.tobytes(), source)

    def test_auto_join_switches_continuously_for_sharp_corners(self):
        data = segment()
        for cosine, expected_mix in ((-.8, 0), (-.85, .5), (-.9, 1)):
            data["joint_angle"][2] = np.arccos(cosine)
            automatic = border(data, joint_type=1)
            bevel = border(data, joint_type=2)
            miter = border(data, joint_type=3)
            np.testing.assert_allclose(automatic, (1 - expected_mix) * bevel + expected_mix * miter,
                                       atol=1e-6)  # Authored angles are float32.

    def test_camera_facing_strip_keeps_actual_world_depth(self):
        data = segment()
        camera = (0, 10, 10)
        result = border(data, flat_stroke=0, camera_position=camera)
        # For an X-axis line, the lateral direction is perpendicular to X and
        # the sightline. A screen-plane drop would lose the nonzero Z offsets.
        np.testing.assert_allclose(result[:, :, 2], -result[:, :, 1], atol=1e-14)
        np.testing.assert_allclose(np.abs(result[:, :, 1]), .1 / np.sqrt(2), atol=1e-14)
        fixed = border(data, flat_stroke=0, is_fixed_in_frame=1, camera_position=camera)
        np.testing.assert_array_equal(fixed, border(data))
        shifted = emit_border_triangles(data, dict(UNIFORMS, flat_stroke=0, camera_position=camera))
        self.assertFalse(np.array_equal(result, shifted))
        with_normals, normals = emit_border_triangles(data,
            dict(UNIFORMS, flat_stroke=0, camera_position=camera), return_normals=True)
        np.testing.assert_array_equal(with_normals, shifted)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1)
        centers = np.array([[-1, 0, 0], [1, 0, 0]])
        expected_normals = np.asarray(camera, dtype=float) - centers
        expected_normals /= np.linalg.norm(expected_normals, axis=1)[:, None]
        np.testing.assert_allclose(normals[0, :2], np.tile(expected_normals[0], (2, 1)))
        np.testing.assert_allclose(normals[0, 2], expected_normals[1])
        self.assertTrue(np.isfinite(border(data, flat_stroke=0, camera_position=(10, 0, 0))).all())

    def test_bounded_failure_does_not_change_source(self):
        data = segment()
        original = data.tobytes()
        with patch("tests.phase_a.border_geometry.MAX_BORDER_TRIANGLES", 1):
            with self.assertRaises(TessellationLimitError):
                border(data)
        self.assertEqual(data.tobytes(), original)
        data["fill_border_width"][0] = -1
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            border(data)

    def test_ragged_curve_batches_preserve_object_order_and_normals(self):
        straight = segment(widths=(0, 5, 20))
        curve = segment(points=((-1, 0, 0), (.3, .8, 0), (1, 0, 0)), widths=(10, 90, 30))
        curve["joint_angle"][[0, 2], 0] = [.7, -2.5]
        hidden = segment()
        hidden["fill_rgba"][:, 3] = 0
        data = np.concatenate([straight, curve, hidden])
        for flat in (0, 1):
            for joint in range(4):
                uniforms = dict(UNIFORMS, frame_scale=7, flat_stroke=flat, joint_type=joint,
                                camera_position=(.4, 2., 4.))
                individual = [emit_border_triangles(part, uniforms, return_normals=True)
                              for part in (straight, curve, hidden)]
                counts = border_step_counts(data["point"].reshape(-1, 3, 3), 7)
                batched = emit_border_triangles(data, uniforms, return_normals=True, step_counts=counts)
                for index in (0, 1):
                    np.testing.assert_array_equal(batched[index], np.concatenate([item[index] for item in individual]))
        with self.assertRaisesRegex(ValueError, "step_counts"):
            emit_border_triangles(data, UNIFORMS, step_counts=[2, 33, 2])

    def test_corner_geometry_is_rotation_equivariant(self):
        data = segment(points=((-1, 0, 0), (.3, .8, 0), (1, 0, 0)), widths=(10, 90, 30))
        data["joint_angle"][[0, 2], 0] = [.7, -2.5]
        angle = .63
        rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                             [-np.sin(angle), 0, np.cos(angle)]])
        rotated = data.copy()
        rotated["point"] = data["point"] @ rotation.T
        rotated["base_normal"] = data["base_normal"] @ rotation.T
        camera = np.array([.4, 2., 4.])
        for flat in (0, 1):
            for joint in range(4):
                kwargs = dict(flat_stroke=flat, joint_type=joint)
                expected = border(data, camera_position=camera, **kwargs) @ rotation.T
                actual = border(rotated, camera_position=camera @ rotation.T, **kwargs)
                np.testing.assert_allclose(actual, expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
