"""Corner construction must preserve the scalar path's geometry and state.

``add_line_to`` is the independent reference for the bulk operation.  In
particular, each scalar line starts at a float32 *stored* anchor even when
the caller supplies float64 endpoints.
"""

import os
import unittest
from unittest.mock import patch

import numpy as np

from manimcanvas.animation.creation import ShowCreation
from manimcanvas.animation.growing import GrowFromCenter
from manimcanvas.animation.indication import ShowPassingFlash, WiggleOutThenIn
from manimcanvas.animation.rotation import Rotating
from manimcanvas.animation.transform import Transform
from manimcanvas.compatibility import Uncreate
from manimcanvas.constants import DL, DOWN, LEFT, PI, RIGHT, UP
from manimcanvas.mobject.functions import ParametricCurve
from manimcanvas.mobject.geometry import Arrow, Circle, Dot, Line, Square
from manimcanvas.mobject.mobject import Group, Mobject
from manimcanvas.mobject.number_line import NumberLine
from manimcanvas.mobject.numbers import DecimalNumber
from manimcanvas.mobject.svg.text_mobject import Text
from manimcanvas.mobject.three_dimensions import Sphere
from manimcanvas.mobject.types.dot_cloud import DotCloud
from manimcanvas.mobject.types.vectorized_mobject import VGroup, VMobject
from manimcanvas.utils.iterables import resize_array
from manimcanvas.utils.rate_functions import linear, there_and_back


def add_corners_scalar(mobject, points):
    for point in points:
        mobject.add_line_to(point)
    return mobject


@Mobject.affects_data
def append_points_legacy(mobject, points):
    """The old append algorithm, independent of production append_points."""
    n = mobject.get_num_points()
    mobject.resize_points(n + len(points))
    mobject.data[n:] = mobject.data[n - 1]
    mobject.data["point"][n:] = points
    mobject.refresh_bounding_box()
    return mobject


class ScalarParametricCurve(ParametricCurve):
    add_points_as_corners = add_corners_scalar


class CornerConstructionTests(unittest.TestCase):
    def assertSamePath(self, actual, expected):
        # Check every vertex field, including inherited per-point styling.
        np.testing.assert_array_equal(actual.data, expected.data)
        np.testing.assert_array_equal(
            actual.get_subpath_end_indices(), expected.get_subpath_end_indices()
        )
        np.testing.assert_array_equal(actual.get_bounding_box(), expected.get_bounding_box())

    def test_bulk_matches_scalar_for_input_dtypes_and_long_lines(self):
        rng = np.random.default_rng(42)
        for long_lines in (False, True):
            for dtype in (np.float32, np.float64, np.int64):
                with self.subTest(long_lines=long_lines, dtype=dtype):
                    points = (rng.normal(size=(80, 3)) * 100).astype(dtype)
                    actual = VMobject(long_lines=long_lines).start_new_path([0.1, 0.2, 0.3])
                    expected = actual.copy()
                    result = actual.add_points_as_corners(points)
                    add_corners_scalar(expected, points)
                    self.assertIs(result, actual)
                    self.assertSamePath(actual, expected)

    def test_float64_endpoints_start_next_line_at_stored_float32_anchor(self):
        # Adjacent integers here round differently in float32.  Using the
        # original preceding endpoint instead of its stored value changes
        # the next handle, even though all anchors still look correct.
        points = np.array([
            [16777217.0, 0.100000001, -0.333333333],
            [16777219.0, 0.200000001, -0.666666667],
            [16777213.0, 0.300000001, -0.999999999],
        ])
        for long_lines in (False, True):
            with self.subTest(long_lines=long_lines):
                actual = VMobject(long_lines=long_lines).start_new_path([16777215, 0, 0])
                expected = actual.copy()
                actual.add_points_as_corners(points)
                add_corners_scalar(expected, points)
                self.assertSamePath(actual, expected)

    def test_existing_subpaths_duplicates_and_closed_paths_are_preserved(self):
        for long_lines in (False, True):
            with self.subTest(long_lines=long_lines):
                actual = VMobject(long_lines=long_lines).start_new_path([0, 0, 0])
                actual.add_line_to([1, 0, 0]).add_line_to([0, 0, 0])
                actual.start_new_path([4, 2, 0])
                actual.add_line_to([5, 2, 0])
                expected = actual.copy()
                prefix = actual.data.copy()
                points = np.array([[5, 2, 0], [5, 3, 0], [5, 3, 0], [4, 2, 0]])
                actual.add_points_as_corners(points)
                add_corners_scalar(expected, points)
                np.testing.assert_array_equal(actual.data[:len(prefix)], prefix)
                self.assertSamePath(actual, expected)
                self.assertEqual(len(actual.get_subpaths()), 2)

    def test_extension_inherits_last_vertex_style(self):
        actual = VMobject().set_points_as_corners([[0, 0, 0], [1, 1, 0], [2, 0, 0]])
        actual.set_stroke(color=["#ff0000", "#0000ff"], width=[1, 9], opacity=[0.2, 0.8])
        actual.set_fill(color=["#00ff00", "#ffffff"], opacity=[0.3, 0.7], border_width=2)
        expected = actual.copy()
        last = actual.data[-1].copy()
        prefix_length = len(actual.data)
        points = np.array([[3, -1, 0], [4, 0, 0], [5, 1, 0]])
        actual.add_points_as_corners(points)
        add_corners_scalar(expected, points)
        self.assertSamePath(actual, expected)
        for field in ("stroke_rgba", "stroke_width", "fill_rgba", "fill_border_width"):
            np.testing.assert_array_equal(
                actual.data[field][prefix_length:],
                np.repeat(last[field][None, :], len(actual.data) - prefix_length, axis=0),
            )

    def test_lists_tuples_and_generators_match_array_input(self):
        points = [[1.25, 2, 0], [2.5, -1, 0], [-3, 0, 0]]
        for input_type in (list, tuple, np.array, iter):
            with self.subTest(input_type=input_type):
                actual = VMobject().start_new_path([0, 0, 0])
                expected = actual.copy()
                actual.add_points_as_corners(input_type(points))
                add_corners_scalar(expected, points)
                self.assertSamePath(actual, expected)

    def test_stateful_generator_sees_each_appended_endpoint(self):
        def points_from_current_endpoint(mobject):
            for _ in range(4):
                yield mobject.get_last_point() + np.array([1.25, -0.5, 0.25])

        actual = VMobject().start_new_path([0, 0, 0])
        expected = actual.copy()
        actual.add_points_as_corners(points_from_current_endpoint(actual))
        add_corners_scalar(expected, points_from_current_endpoint(expected))
        self.assertSamePath(actual, expected)
        np.testing.assert_array_equal(actual.get_last_point(), [5, -2, 1])

    def test_overridden_add_line_to_is_still_called_for_each_point(self):
        class CustomLine(VMobject):
            def add_line_to(self, point, allow_null_line=True):
                self.calls.append(tuple(point))
                self.set_stroke(width=len(self.calls))
                return super().add_line_to(np.array(point) + [0, 0, 1], allow_null_line)

        actual = CustomLine().start_new_path([0, 0, 0])
        actual.calls = []
        expected = actual.copy()
        expected.calls = []
        points = np.array([[1, 0, 0], [2, 1, 0], [3, 0, 0]])
        actual.add_points_as_corners(points)
        add_corners_scalar(expected, points)
        self.assertEqual(actual.calls, [tuple(p) for p in points])
        self.assertSamePath(actual, expected)

    def test_nonfinite_coordinates_preserve_scalar_propagation(self):
        for long_lines in (False, True):
            with self.subTest(long_lines=long_lines), np.errstate(invalid="ignore"):
                actual = VMobject(long_lines=long_lines).start_new_path([0, 0, 0])
                expected = actual.copy()
                points = np.array([[np.inf, 1, 0], [2, 2, 0], [3, np.nan, 0], [4, 4, 0]])
                actual.add_points_as_corners(points)
                add_corners_scalar(expected, points)
                for field in actual.data.dtype.names:
                    np.testing.assert_array_equal(actual.data[field], expected.data[field])

    def test_overridden_append_points_keeps_per_line_updates(self):
        class CustomAppend(VMobject):
            def append_points(self, points):
                # The following line must start at this adjusted endpoint.
                return super().append_points(np.asarray(points) + [0, 0, 1])

        actual = CustomAppend().start_new_path([0, 0, 0])
        expected = actual.copy()
        points = np.array([[1, 0, 0], [2, 1, 0], [3, 0, 0]])
        actual.add_points_as_corners(points)
        add_corners_scalar(expected, points)
        self.assertSamePath(actual, expected)

    def test_empty_inputs_are_noop_even_without_started_path(self):
        for has_points in (False, True):
            for input_type in (list, tuple, np.array, iter):
                with self.subTest(has_points=has_points, input_type=input_type):
                    actual = VMobject()
                    if has_points:
                        actual.start_new_path([0, 0, 0]).add_line_to([1, 0, 0])
                    group = VGroup(actual)
                    before_data = actual.data
                    before_revisions = (actual.revision, group.revision)
                    result = actual.add_points_as_corners(input_type([]))
                    self.assertIs(result, actual)
                    self.assertIs(actual.data, before_data)
                    self.assertEqual((actual.revision, group.revision), before_revisions)

    def test_nonempty_input_still_requires_started_path(self):
        actual = VMobject()
        with self.assertRaisesRegex(Exception, "Mobject with no points"):
            actual.add_points_as_corners(np.array([[1, 2, 0]]))
        self.assertFalse(actual.has_points())

    def test_append_invalidates_derived_geometry_and_ancestor_revisions(self):
        actual = VMobject().set_points_as_corners([[0, 0, 0], [1, 0, 0], [1, 1, 0]])
        middle = VGroup(actual)
        top = VGroup(middle)
        for mob in (actual, middle, top):
            mob.get_bounding_box()
            mob._triangulation_cache = object()
            mob._data_has_changed = False
        actual.get_subpath_end_indices()
        actual.get_joint_angles()
        actual.get_unit_normal()
        expected = actual.copy()
        revisions = [mob.revision for mob in (actual, middle, top)]
        points = np.array([[2, 3, 1], [-3, 4, 2]])
        actual.add_points_as_corners(points)
        add_corners_scalar(expected, points)
        self.assertIsNone(actual.subpath_end_indices)
        self.assertTrue(actual.needs_new_joint_angles)
        self.assertTrue(actual.needs_new_unit_normal)
        for mob, revision in zip((actual, middle, top), revisions):
            self.assertGreater(mob.revision, revision)
            self.assertTrue(mob._data_has_changed)
            self.assertFalse(hasattr(mob, "_triangulation_cache"))
        self.assertSamePath(actual, expected)
        np.testing.assert_array_equal(top.get_bounding_box(), actual.get_bounding_box())
        np.testing.assert_array_equal(actual.get_joint_angles(), expected.get_joint_angles())
        np.testing.assert_array_equal(actual.get_unit_normal(), expected.get_unit_normal())


class PointAppendTests(unittest.TestCase):
    mobject_classes = (Mobject, DotCloud, VMobject)

    def test_initial_append_inherits_empty_objects_style_defaults(self):
        points = np.array([[1, 2, 0], [3, 4, 1]])
        for mobject_class in self.mobject_classes:
            with self.subTest(mobject_class=mobject_class):
                actual = mobject_class(color="#369abc").clear_points()
                actual.set_opacity(0.37)
                if isinstance(actual, DotCloud):
                    actual.set_radius(0.123)
                if isinstance(actual, VMobject):
                    actual.set_stroke(width=7.5)
                expected = actual.copy()
                defaults = actual._data_defaults.copy()
                actual.append_points(points)
                append_points_legacy(expected, points)
                np.testing.assert_array_equal(actual.data, expected.data)
                for field in actual.data.dtype.names:
                    if field != "point":
                        np.testing.assert_array_equal(
                            actual.data[field], np.repeat(defaults[field], len(points), axis=0)
                        )

    def test_append_preserves_nonuniform_existing_styles_and_aliased_points(self):
        initial = np.array([[0, 0, 0], [1, 2, 0], [2, -1, 1]])
        for mobject_class in self.mobject_classes:
            for alias in (False, True):
                with self.subTest(mobject_class=mobject_class, alias=alias):
                    actual = mobject_class().set_points(initial)
                    actual.set_color(["#ff0000", "#00ff00"], opacity=[0.2, 0.9])
                    if isinstance(actual, DotCloud):
                        actual.set_radii([0.1, 0.2, 0.3])
                    if isinstance(actual, VMobject):
                        actual.set_stroke(width=[1, 5, 9])
                    expected = actual.copy()
                    prefix = actual.data.copy()
                    actual_points = actual.get_points()[1:]
                    expected_points = expected.get_points()[1:]
                    if not alias:
                        actual_points = actual_points.copy()
                        expected_points = expected_points.copy()
                    actual.append_points(actual_points)
                    append_points_legacy(expected, expected_points)
                    np.testing.assert_array_equal(actual.data, expected.data)
                    np.testing.assert_array_equal(actual.data[:len(prefix)], prefix)
                    np.testing.assert_array_equal(actual.get_points()[-2:], initial[1:])

    def test_append_calls_custom_resize_points_hook(self):
        for mobject_class in self.mobject_classes:
            with self.subTest(mobject_class=mobject_class):
                class TracksResize(mobject_class):
                    def resize_points(self, new_length, resize_func=resize_array):
                        self.last_resize = new_length
                        return super().resize_points(new_length, resize_func=resize_func)

                actual = TracksResize().set_points([[0, 0, 0]])
                expected = actual.copy()
                del actual.last_resize
                points = np.array([[1, 1, 0], [2, 0, 0]])
                self.assertIs(actual.append_points(points), actual)
                append_points_legacy(expected, points)
                self.assertEqual(actual.last_resize, 3)
                np.testing.assert_array_equal(actual.data, expected.data)

    def test_empty_append_to_existing_points_preserves_data_and_revision_behavior(self):
        for mobject_class in self.mobject_classes:
            with self.subTest(mobject_class=mobject_class):
                actual = mobject_class().set_points([[0, 0, 0]])
                expected = actual.copy()
                data = actual.data
                revision = actual.revision
                expected_revision = expected.revision
                actual.append_points(np.empty((0, 3)))
                append_points_legacy(expected, np.empty((0, 3)))
                self.assertIs(actual.data, data)
                np.testing.assert_array_equal(actual.data, expected.data)
                self.assertEqual(actual.revision - revision, expected.revision - expected_revision)

    def test_empty_append_to_empty_object_preserves_legacy_error(self):
        for mobject_class in self.mobject_classes:
            with self.subTest(mobject_class=mobject_class):
                actual = mobject_class().clear_points()
                expected = actual.copy()
                with self.assertRaises(IndexError):
                    append_points_legacy(expected, np.empty((0, 3)))
                with self.assertRaises(IndexError):
                    actual.append_points(np.empty((0, 3)))
                np.testing.assert_array_equal(actual.data, expected.data)


class ParametricCurveCornerTests(unittest.TestCase):
    def test_sampling_order_discontinuities_and_smoothing_match_scalar_path(self):
        for smoothing in (False, True):
            for long_lines in (False, True):
                with self.subTest(smoothing=smoothing, long_lines=long_lines):
                    def build(curve_class):
                        calls = []

                        def callback(t):
                            # The callback is intentionally stateful: changing
                            # its number/order of evaluations changes the curve.
                            calls.append(float(t))
                            return [t, np.sin(t) + len(calls) / 1000, t * t / 10]

                        curve = curve_class(
                            callback, t_range=(-1, 1, 0.13), discontinuities=[0],
                            epsilon=0.01, use_smoothing=smoothing, long_lines=long_lines,
                        )
                        return curve, calls

                    actual, actual_calls = build(ParametricCurve)
                    expected, expected_calls = build(ScalarParametricCurve)
                    self.assertEqual(actual_calls, expected_calls)
                    self.assertEqual(len(actual_calls), 18)
                    self.assertEqual(len(actual.get_subpaths()), 2)
                    np.testing.assert_array_equal(actual.data, expected.data)
                    np.testing.assert_array_equal(
                        actual.get_subpath_end_indices(), expected.get_subpath_end_indices()
                    )


class ArrowWithoutPoints(unittest.TestCase):
    def test_an_arrow_morphed_into_a_group_still_scales(self):
        from manimcanvas import Arrow, Circle, Square, Transform, LEFT, RIGHT

        arrow = Arrow(LEFT, RIGHT)
        morph = Transform(arrow, VGroup(Square(), Circle()))
        morph.begin()
        morph.interpolate(1)
        morph.finish()
        self.assertFalse(arrow.has_points())
        width = arrow.get_width()
        arrow.scale(1.5)
        self.assertAlmostEqual(arrow.get_width(), 1.5 * width, places=5)



class WordsOfManimCE(unittest.TestCase):
    """Arguments a ManimCE file gives, which stopped the scene."""

    def test_a_stroke_in_the_background_is_one_behind_the_fill(self):
        group = VGroup(Square(), Circle()).set_stroke(width=5, background=True)
        self.assertEqual([shape.stroke_behind for shape in group], [True, True])
        group.set_stroke(background=False)
        self.assertEqual([shape.stroke_behind for shape in group], [False, False])

    def test_a_tip_has_the_length_it_is_given(self):
        along = lambda shape: shape.get_points()[:, 0]
        line = Line(LEFT, 3 * RIGHT, tip_length=0.2).add_tip()
        self.assertAlmostEqual(line.tip.get_width(), 0.2, places=5)
        self.assertAlmostEqual(line.tip.get_height(), 0.2, places=5)
        self.assertAlmostEqual(Line(LEFT, 3 * RIGHT).add_tip().tip.get_width(), Line().get_default_tip_length(), places=5)
        for length in (0.2, 0.5):
            arrow = Arrow(LEFT, 3 * RIGHT, buff=0, tip_length=length)
            points = arrow.get_points()
            widest = points[np.isclose(points[:, 1], points[:, 1].max())]
            self.assertAlmostEqual(float(along(arrow).max() - widest[:, 0].max()), length, places=5)
            self.assertAlmostEqual(float(along(arrow).max()), 3, places=5)
        self.assertTrue(np.isfinite(Arrow(LEFT, LEFT + 0.25 * RIGHT, tip_length=0.2).get_points()).all())   # all buff

        class Pointer(Line):
            tip_length = 0.3   # of its own
        self.assertAlmostEqual(Pointer(LEFT, RIGHT).add_tip().tip.get_width(), 0.3, places=5)
        # An axis has its own, as in CE
        self.assertAlmostEqual(NumberLine([0, 4], include_tip=True, tip_length=0.01).tip.get_width(), 0.25, places=5)

    def test_a_text_takes_the_width_of_its_edges(self):
        text = VGroup(Text("ab"), Square())
        text[0].apply_depth_test(anti_alias_width=0)
        self.assertEqual({glyph.uniforms["anti_alias_width"] for glyph in text[0].family_members_with_points()}, {0})
        text.apply_depth_test(anti_alias_width=2, recurse=False)   # it alone
        self.assertEqual({glyph.uniforms["anti_alias_width"] for glyph in text[0].family_members_with_points()}, {0})
        self.assertFalse(text[1].depth_test)


class GroupsThatShareAMember(unittest.TestCase):
    """A shape can be in several groups. Moving one of them moved the box of
    it, of its members and of the groups around it, and another group that
    holds one of its members stayed where it had been: ``row[1:].shift(DOWN)``
    left ``row``'s own box behind, for a slice is a group of its own."""

    MOVES = {
        "shift": lambda g: g.shift(3 * UP),
        "scale": lambda g: g.scale(3),
        "scale about a point": lambda g: g.scale(2, about_point=5 * LEFT),
        "stretch": lambda g: g.stretch(3, 1),
        "rotate": lambda g: g.rotate(PI / 3, about_edge=DL),
        "flip": lambda g: g.flip(UP, about_edge=RIGHT),
        "function": lambda g: g.apply_function(lambda p: 2 * p + UP),
        "matrix": lambda g: g.apply_matrix([[1, 2], [0, 1]]),
        "move to": lambda g: g.move_to(4 * RIGHT),
        "next to": lambda g: g.next_to(6 * RIGHT, UP),
        "to a corner": lambda g: g.to_corner(DL),
        "arrange": lambda g: g.arrange(DOWN, buff=2),
        "width": lambda g: g.set_width(9),
        "become": lambda g: g.become(g.copy().shift(3 * UP)),
        "slice": lambda g: g[:1].shift(3 * UP),
    }

    @staticmethod
    def shapes(member=Square):
        """What moves holds a shape one level down; two groups, one inside
        the other, hold the same shape beside others."""
        shared = member()
        moved = Group(Group(shared, Circle()), Dot().shift(2 * RIGHT))
        diagram = Group(shared, Dot().shift(LEFT))
        page = Group(diagram, Dot().shift(DOWN))
        return moved, diagram, page

    def hold(self, *groups):
        """Each group's box against one reduced anew from its members'."""
        for group in groups:
            fresh = group.copy()
            for mob in fresh.get_family():
                if mob.submobjects:
                    mob._needs_new_bounding_box = True
            np.testing.assert_allclose(group.get_bounding_box(), fresh.get_bounding_box(), atol=1e-5)

    def test_every_group_of_a_member_hears_of_a_move(self):
        cloud = np.random.RandomState(1).rand(9, 3)
        members = {"path": Square, "cloud": lambda: DotCloud(cloud), "group": lambda: VGroup(Square(), Dot().shift(UP))}
        for name, move in self.MOVES.items():
            for kind, member in members.items():
                with self.subTest(move=name, member=kind):
                    groups = self.shapes(member)
                    self.hold(*groups)   # and every box has been read
                    move(groups[0])
                    self.hold(*groups)

    def test_a_group_whose_inner_group_is_already_waiting_hears_of_it(self):
        # Reading the outer box leaves the inner one unread, so the next move
        # may not stop there.
        moved, diagram, page = self.shapes()
        self.hold(page)
        for _ in range(3):
            moved.shift(UP)
            self.assertAlmostEqual(page.get_top()[1], max(m.get_top()[1] for m in (*diagram, page[1])), places=6)
            self.assertTrue(diagram._needs_new_bounding_box)

    def test_a_label_goes_by_where_a_row_is(self):
        row = VGroup(*(Square() for _ in range(4))).arrange(RIGHT)
        self.assertAlmostEqual(row.get_bottom()[1], -1)
        row[1:].shift(3 * DOWN)
        self.assertAlmostEqual(Dot().next_to(row, DOWN, buff=0).get_top()[1], -4)

    def test_a_move_flags_each_group_once(self):
        # Members keep the groups a LaggedStart made of them.
        shapes = [Square() for _ in range(40)]
        moved, others = VGroup(*shapes), [VGroup(*shapes) for _ in range(5)]
        page = VGroup(*others)
        for group in (moved, page, *others):
            group.get_bounding_box()
        flagged = []

        class Watched(VGroup):
            def __setattr__(self, name, value):
                if name == "_needs_new_bounding_box" and value:
                    flagged.append(self)
                super().__setattr__(name, value)

        for group in (page, *others):
            group.__class__ = Watched
        for move in (lambda: moved.shift(UP), lambda: moved.rotate(1)):
            flagged.clear()
            move()
            self.assertEqual(sorted(map(id, flagged)), sorted(map(id, (page, *others))))


class ContourEnds(unittest.TestCase):
    """A path keeps where its contours end once it has read it off its
    points. A play that wrote the points left it: a shape morphed into one
    of as many points, whose contours end elsewhere, kept its own ends, and
    turned its joints at them."""

    PLAYS = {
        "morph": lambda start, end: Transform(start, end),
        "along an arc": lambda start, end: Transform(start, end, path_arc=1),
        "drawn": lambda start, end: ShowCreation(start),
        "undrawn": lambda start, end: Uncreate(start),
        "flash": lambda start, end: ShowPassingFlash(start),
        "grown": lambda start, end: GrowFromCenter(start),
    }

    @staticmethod
    def shapes():
        """Two paths of two contours: a triangle and a square, a square and a triangle."""
        def corners(count, x):
            ring = [[x, 0, 0], [x + 1, 0, 0], [x + 1, 1, 0], [x, 1, 0]][:count]
            return np.array([*ring, ring[0]], dtype=float)
        paths = []
        for first, second in ((3, 4), (4, 3)):
            path = VMobject().set_points_as_corners(corners(first, 0))
            path.start_new_path(corners(second, 2)[0])
            paths.append(path.add_points_as_corners(corners(second, 2)[1:]))
        return paths

    def test_the_two_have_as_many_points_and_other_ends(self):
        start, end = self.shapes()
        self.assertEqual(start.get_num_points(), end.get_num_points())
        self.assertNotEqual(list(start.get_subpath_end_indices()), list(end.get_subpath_end_indices()))

    def test_a_play_leaves_the_ends_its_points_have(self):
        for mode in ("off", "shadow", "gpu"):
            for name, play in self.PLAYS.items():
                with self.subTest(name, mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                    start, end = self.shapes()
                    animation = play(start, end)
                    animation.begin()
                    steps = [lambda alpha=alpha: animation.interpolate(alpha) for alpha in (0, 0.3, 0.7, 1)]
                    for step in (*steps, animation.finish):
                        step()
                        np.testing.assert_array_equal(
                            start.get_subpath_end_indices(),
                            start.get_subpath_end_indices_from_points(start.get_points()))

    def test_a_morphed_path_has_the_contours_of_what_it_became(self):
        # Along an arc too, which comes a rounding short of where it ends:
        # contours are apart, and closed, where a point repeats exactly.
        for mode in ("off", "shadow", "gpu"):
            for arc in (0, 1, -2, PI):
                for rate, lands in ((linear, 1), (there_and_back, 0)):
                    with self.subTest(mode=mode, arc=arc, lands=lands), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                        shapes = [path.scale(3.37).shift(0.77 * UP) for path in self.shapes()]
                        path, expected = shapes[0], shapes[lands].copy()
                        morph = Transform(*shapes, path_arc=arc, rate_func=rate)
                        morph.begin()
                        morph.interpolate(0.4)
                        morph.interpolate(1)
                        np.testing.assert_array_equal(path.get_points(), expected.get_points())
                        morph.finish()
                        np.testing.assert_array_equal(path.get_subpath_end_indices(), expected.get_subpath_end_indices())
                        np.testing.assert_allclose(path.get_joint_angles(), expected.get_joint_angles(), atol=1e-6)


class PointsOfAnother(unittest.TestCase):
    """match_points copied the points and told the path nothing: one that had
    been drawn kept its own corners, contour ends and normal under them."""

    SHAPES = {
        "a square": Square,
        "a circle": lambda: Circle().scale(2),
        "two contours": lambda: ContourEnds.shapes()[0],
        "turned over": lambda: Square().rotate(PI, UP),
        "a line": lambda: Line(LEFT, RIGHT),
    }

    @staticmethod
    def read(path):
        return (path.get_joint_angles().copy(), path.get_subpath_end_indices(), path.get_unit_normal().copy(),
                path.get_bounding_box().copy())

    def test_a_path_has_what_its_new_points_say(self):
        for name, make in self.SHAPES.items():
            for other, make_other in self.SHAPES.items():
                for source_read in (True, False):
                    with self.subTest(f"{name} given the points of {other}", source_read=source_read):
                        path, source = make(), make_other()
                        for shape in (path, source) if source_read else (path,):
                            self.read(shape)
                        path.match_points(source)
                        for got, expected in zip(self.read(path), self.read(VMobject().set_points(source.get_points()))):
                            np.testing.assert_allclose(got, expected, atol=1e-6)

    def test_what_is_no_path_gives_its_points_alone(self):
        for source in (DotCloud(np.random.RandomState(1).rand(5, 3)), Sphere(resolution=(5, 5)), Group()):
            with self.subTest(type(source).__name__):
                path = Square()
                self.read(path)
                path.match_points(source)
                np.testing.assert_array_equal(path.get_points(), source.get_points())
                self.assertEqual(len(path.get_joint_angles()), len(source.get_points()))

    def test_a_play_that_does_it_each_frame_works_nothing_out_again(self):
        path = ContourEnds.shapes()[0]
        wiggle = WiggleOutThenIn(path)
        wiggle.begin()
        with patch.object(VMobject, "get_subpath_end_indices_from_points") as worked_out:
            for alpha in (0.2, 0.5, 0.8):
                wiggle.interpolate(alpha)
                path.get_joint_angles()
        worked_out.assert_not_called()


class ShapesHeldTwice(unittest.TestCase):
    """In ``VGroup(VGroup(a, b), VGroup(b, c))`` the family names ``b`` twice,
    once for each group that holds it, and a move reached it twice: a shift
    took it twice as far as the others. The same shapes held once say where
    each belongs."""

    MOVES = {name: move for name, move in GroupsThatShareAMember.MOVES.items() if name != "arrange"} | {
        "wag": lambda g: g.wag(),
        "backwards": lambda g: g.reverse_points(),
        "stretch about an edge": lambda g: g.stretch(2, 0, about_edge=LEFT),
    }

    @staticmethod
    def shapes(member):
        """The same three shapes, with the middle one held twice, and once."""
        groups = []
        for second in (lambda b, c: (b, c), lambda b, c: (c,)):
            a, b, c = Square(), member().shift(2 * RIGHT + UP), Dot().shift(5 * RIGHT)
            groups.append(Group(Group(a, b), Group(*second(b, c))))
        return groups

    def same(self, twice, once):
        for shape, other in zip(dict.fromkeys(twice.family_members_with_points()), once.family_members_with_points()):
            np.testing.assert_allclose(shape.get_points(), other.get_points(), atol=1e-5)
            np.testing.assert_allclose(shape.get_bounding_box(), other.get_bounding_box(), atol=1e-5)

    def test_a_move_takes_each_shape_once(self):
        cloud = np.random.RandomState(1).rand(9, 3)
        for kind, member in {"path": Square, "cloud": lambda: DotCloud(cloud), "group": lambda: VGroup(Circle())}.items():
            for name, move in self.MOVES.items():
                with self.subTest(move=name, member=kind):
                    twice, once = self.shapes(member)
                    move(twice)
                    move(once)
                    self.same(twice, once)

    def test_a_number_keeps_the_size_it_is_drawn_at(self):
        twice, once = self.shapes(lambda: DecimalNumber(2.5))
        for group in (twice, once):
            group.scale(2)
            group[0][1].set_value(7.25)   # set again at its own font size
        self.assertEqual(twice[0][1].font_size, once[0][1].font_size)
        self.same(twice, once)

    def test_a_turn_draws_the_same_in_every_mode(self):
        for mode in ("off", "shadow", "gpu"):
            with self.subTest(mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                twice, once = self.shapes(Square)
                for group in (twice, once):
                    turn = Rotating(group, PI / 2)
                    turn.begin()
                    turn.interpolate(0.5)
                self.same(twice, once)


if __name__ == "__main__":
    unittest.main()
