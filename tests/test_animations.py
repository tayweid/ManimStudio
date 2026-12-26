"""Unit tests for manimcanvas-specific animations (no GL context needed)."""

import itertools
import math
import os
import unittest
from unittest.mock import patch

import numpy as np

from manimcanvas import (
    BLUE, DOWN, GREEN, LEFT, ORIGIN, OUT, PI, RED, RIGHT, TAU, UP, Animation,
    AnimationGroup, Annulus, ApplyMethod, Arrow, Axes, Circle, DecimalNumber,
    Dodecahedron, Dot, DotCloud, FadeIn, FadeOut, FlickerIn, Group,
    GrowFromCenter, Indicate, Integer, PhaseFlow, Polygon,
    ReplacementTransform, Restore, Rotate, Rotating, Scene, ShowCreation,
    ShowCreationThenFadeOut, ShowIncreasingSubsets, ShowSubmobjectsOneByOne,
    Sphere, Square, Succession, Swap, Text, ThreeDScene, Transform,
    TransformMatchingShapes, Triangle, TurnInsideOut, Uncreate,
    UpdateFromAlphaFunc, VGroup, VMobject, ValueTracker, Wait, Write,
    always_redraw, cycle_animation, linear, path_along_arc, rotate_vector,
    smooth, there_and_back, turn_animation_into_updater,
)
from manimcanvas.animation.fading import _flicker_schedule
from manimcanvas.camera.camera_frame import CameraFrame
from manimcanvas.mobject.three_dimensions import SurfaceMesh
from manimcanvas.mobject.types.dot_cloud import GlowDot
from manimcanvas.utils.space_ops import rotation_matrix_transpose


class FlickerInTests(unittest.TestCase):
    def test_schedule_is_deterministic(self):
        """Checkpoint replays re-run the animation from source; the sputter
        pattern must come out identical every time."""
        self.assertEqual(_flicker_schedule(4, 0), _flicker_schedule(4, 0))
        self.assertNotEqual(_flicker_schedule(4, 0), _flicker_schedule(4, 1))

    def test_schedule_starts_dark_and_settles_lit(self):
        anim = FlickerIn(Square())
        self.assertEqual(anim._level_at(0.0), 0.0)
        self.assertEqual(anim._level_at(1.0), 1.0)
        # steady from the settle point on: no sputter in the final stretch
        self.assertEqual(anim._level_at(0.8), 1.0)

    def test_schedule_actually_sputters(self):
        anim = FlickerIn(Square())
        levels = [anim._level_at(a / 200) for a in range(200)]
        drops = sum(
            1 for a, b in zip(levels, levels[1:]) if b == 0.0 and a > 0.0
        )
        self.assertGreaterEqual(drops, 2, "no off-sputters after lighting")

    def test_dark_during_an_off_sputter_and_lit_when_done(self):
        square = Square(fill_opacity=0.8, fill_color='#FF0000')
        anim = FlickerIn(square, run_time=1)
        anim.begin()
        # first off-sputter after the light has come on at least once
        off_at = next(t for t, level in anim.schedule[1:] if level == 0.0)
        anim.interpolate(off_at + 1e-4)
        self.assertAlmostEqual(square.get_fill_opacity(), 0.0, places=3)
        anim.finish()
        self.assertAlmostEqual(square.get_fill_opacity(), 0.8, places=3)

    def test_zero_flickers_is_a_clean_switch_on(self):
        anim = FlickerIn(Square(), flickers=0)
        self.assertEqual(anim.schedule, [(0.0, 0.0), (0.62, 1.0)])


if __name__ == '__main__':
    unittest.main()


class UpdatersDuringAnimationTests(unittest.TestCase):
    """CE pauses the animated mobject's own updaters for the play (2026-09-11
    field-report fix: a FadeIn of an always_redraw snapped in at full
    opacity, and a rebuild with a different point count broke the
    interpolation)."""

    @staticmethod
    def live_polygon():
        sides = ValueTracker(3)
        corners = [RIGHT, UP, LEFT, DOWN]
        live = always_redraw(
            lambda: Polygon(*corners[:int(sides.get_value())], fill_opacity=1))
        return sides, live

    def test_defaults_follow_ce(self):
        self.assertTrue(Animation(Square()).suspend_mobject_updating)
        self.assertTrue(Transform(Square(), Square()).suspend_mobject_updating)
        self.assertTrue(Rotating(Square()).suspend_mobject_updating)
        # CE keeps these reading their updaters each frame
        self.assertFalse(
            ShowIncreasingSubsets(VGroup(Square())).suspend_mobject_updating)

    def test_fade_in_pauses_the_live_mobject_and_resumes_after(self):
        _, live = self.live_polygon()
        anim = FadeIn(live)
        anim.begin()
        self.assertTrue(live.updating_suspended)
        anim.interpolate(0.5)
        live.update(1 / 30)   # what the scene loop does after each step
        self.assertAlmostEqual(live.get_fill_opacity(), 0.5, places=6)
        anim.finish()
        self.assertFalse(live.updating_suspended)
        self.assertAlmostEqual(live.get_fill_opacity(), 1.0, places=6)

    def test_interpolation_survives_an_endpoint_rebuild_with_another_point_count(self):
        sides, live = self.live_polygon()
        anim = FadeIn(live)
        anim.begin()
        n_aligned = live.get_num_points()
        sides.set_value(4)
        # The endpoint copies carry the always_redraw closure, which
        # rebuilds the original as a square: more points than the aligned
        # endpoints.
        anim.update_mobjects(1 / 30)
        self.assertNotEqual(live.get_num_points(), n_aligned)
        anim.interpolate(0.5)   # raised "could not broadcast" before
        self.assertEqual(live.get_num_points(), n_aligned)
        self.assertAlmostEqual(live.get_fill_opacity(), 0.5, places=6)
        np.testing.assert_allclose(
            live.get_points(),
            0.5 * anim.starting_mobject.get_points() + 0.5 * anim.target_copy.get_points())


class TurnInsideOutTests(unittest.TestCase):
    """It called a method that VMobject does not have, and raised on every
    path. How it draws is tests/test_program_library.py's."""

    @staticmethod
    def two_contours():
        """A square and a triangle inside it: one path, whose contours have
        different lengths, so they break elsewhere once it is reversed."""
        path = VMobject(fill_opacity=1)
        path.set_points_as_corners([[0, 0, 0], [3, 0, 0], [3, 3, 0], [0, 3, 0], [0, 0, 0]])
        path.start_new_path(np.array([1.0, 1.0, 0]))
        return path.add_points_as_corners([[2, 1, 0], [1.5, 2, 0], [1, 1, 0]])

    def test_a_path_ends_as_its_own_points_reversed(self):
        shapes = {"square": Square, "ring": Annulus, "contours": self.two_contours,
                  "open": lambda: VMobject().set_points_as_corners([LEFT, UP, RIGHT, DOWN]),
                  "letters": lambda: Text("B8"), "group": lambda: VGroup(self.two_contours(), VGroup(Square()))}
        for name, make in shapes.items():
            for mode in ("off", "shadow", "gpu"):
                for rate, expected in ((lambda t: t, make().reverse_points()), (there_and_back, make())):
                    with self.subTest(shape=name, mode=mode, returns=rate is there_and_back), \
                            patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                        shape = make()
                        turn = TurnInsideOut(shape, rate_func=rate)
                        turn.begin()
                        for alpha in (0.25, 0.5, 0.75, 1.0):
                            turn.interpolate(alpha)
                        turn.finish()
                        for mob, end in zip(shape.family_members_with_points(), expected.family_members_with_points()):
                            # Exactly: two contours are apart where a point
                            # repeats, and a rounding there joins them.
                            np.testing.assert_array_equal(mob.get_points(), end.get_points())
                            np.testing.assert_array_equal(
                                mob.get_subpath_end_indices(), mob.get_subpath_end_indices_from_points(end.get_points()))

    def test_what_another_animation_gives_the_shape_stays(self):
        square = Square(fill_opacity=1)
        turn = TurnInsideOut(square)
        turn.begin()
        turn.interpolate(0.5)
        square.set_fill('#FF0000')
        turn.interpolate(1.0)
        turn.finish()
        self.assertEqual(square.get_fill_color(), '#FF0000')

    def test_a_reversed_group_keeps_its_members_contours(self):
        group = VGroup(self.two_contours())
        group[0].get_subpath_end_indices()
        group.reverse_points()
        np.testing.assert_array_equal(
            group[0].get_subpath_end_indices(), group[0].get_subpath_end_indices_from_points(group[0].get_points()))


class ArcsInDepth(unittest.TestCase):
    """A path along an arc turns about its axis, and moved nothing along it:
    a shape sent right and toward the viewer went right."""

    MOVES = {"about the view": (OUT, 3 * RIGHT + 2 * OUT), "about up": (UP, RIGHT + OUT - 4 * UP),
             "about a slant": (RIGHT + UP + OUT, 3 * RIGHT - UP + 2 * OUT), "along the axis alone": (OUT, 2 * OUT)}

    def test_an_arc_goes_as_far_along_its_axis_as_it_was_sent(self):
        for name, (axis, move) in self.MOVES.items():
            unit = axis / np.linalg.norm(axis)
            depth = (move @ unit) * unit
            for mode in ("off", "gpu"):
                with self.subTest(name, mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                    dot = Dot(LEFT + 0.5 * UP)
                    start = dot.get_center().copy()
                    play = Transform(dot, dot.copy().shift(move), path_arc=2.0, path_arc_axis=axis, rate_func=linear)
                    play.begin()
                    for alpha in (0.25, 0.5, 1.0):
                        play.interpolate(alpha)
                        # The arc of the move without its depth, and that much of the depth.
                        flat = path_along_arc(2.0, axis)(np.zeros((1, 3)), (move - depth)[None], alpha)[0]
                        np.testing.assert_allclose(dot.get_center() - start, flat + alpha * depth, atol=1e-5)
                    play.finish()
                    np.testing.assert_allclose(dot.get_center(), start + move, atol=1e-5)

    def test_two_shapes_at_two_depths_change_places(self):
        near, far = Square().shift(LEFT + 2 * OUT), Square().shift(RIGHT - OUT)
        places = far.get_center().copy(), near.get_center().copy()
        swap = Swap(near, far)
        swap.begin()
        swap.interpolate(1)
        swap.finish()
        for shape, place in zip((near, far), places):
            np.testing.assert_allclose(shape.get_center(), place, atol=1e-5)

    def test_a_flat_arc_keeps_its_bytes(self):
        def as_before(angle, axis, start, end, alpha):
            """The formula as it was, which is right where nothing goes along the axis."""
            vects = end - start
            centers = start + 0.5 * vects
            if angle != np.pi:
                centers += np.cross(axis, vects / 2.0) / math.tan(angle / 2)
            return centers + np.dot(start - centers, rotation_matrix_transpose(alpha * angle, axis))

        rng = np.random.RandomState(3)
        for dtype in ("f4", "f8"):
            start, end = (rng.uniform(-3, 3, (25, 3)).astype(dtype) for _ in range(2))
            start[:, 2] = end[:, 2] = rng.uniform(-1, 1, 25)
            for angle in (-2.5, 0.4, np.pi):
                for alpha in (0, 0.3, 1):
                    with self.subTest(dtype=dtype, angle=angle, alpha=alpha):
                        self.assertEqual(path_along_arc(angle)(start, end, alpha).tobytes(),
                                         as_before(angle, OUT, start, end, alpha).tobytes())


def still_scene(skip=False, kind=Scene):
    """A scene that draws nothing, at four frames a second."""
    scene = kind(window=None)
    scene.show_animation_progress, scene.camera.fps = False, 4
    scene.skip_animations = scene.original_skipping_status = skip
    scene.emit_frame = scene.camera.capture = lambda *args, **kwargs: None
    return scene


class Turning(unittest.TestCase):
    """The Rotate a scene gets went straight from a shape to its turned copy:
    it shrank to 0.7 half way through a quarter turn and to a point half way
    through a half turn, and stood still for a whole one."""

    SHAPES = {
        "a path": lambda: Square().shift(RIGHT),
        "a group": lambda: Group(Square(), VGroup(Dot().shift(2 * UP), Text("ab"))),
        "a surface": lambda: Sphere(resolution=(11, 11)).shift(RIGHT),
        "dots": lambda: DotCloud(np.random.RandomState(1).rand(9, 3)),
        "a path and a surface": lambda: Group(Square(), Sphere(resolution=(11, 11)).shift(UP)),
    }

    def assert_same_points(self, shape, expected):
        for member, there in zip(shape.family_members_with_points(), expected.family_members_with_points()):
            for key in member.pointlike_data_keys:
                np.testing.assert_allclose(member.data[key], there.data[key], atol=1e-5)

    def test_a_shape_keeps_its_size_all_the_way(self):
        turns = ((PI / 2, {}), (PI, dict(axis=UP)), (TAU, {}), (-PI, dict(about_point=2 * LEFT)), (2, dict(about_edge=DOWN)))
        for mode in ("off", "shadow", "gpu"):
            for name, make in self.SHAPES.items():
                for angle, how in turns:
                    with self.subTest(name, mode=mode, angle=angle, **how), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                        shape, start = make(), make()
                        turn = Rotate(shape, angle, rate_func=linear, **how)
                        turn.begin()
                        for alpha in (0.2, 0.5, 1):
                            turn.interpolate(alpha)
                            self.assert_same_points(shape, start.copy().rotate(alpha * angle, **how))
                        turn.finish()
                        self.assert_same_points(shape, start.rotate(angle, **how))

    def test_it_takes_what_ce_does(self):
        square, start = Square(), Square()
        turn = Rotate(square, PI / 2, UP, RIGHT)   # the point is the fourth
        self.assertEqual((turn.run_time, turn.rate_func), (1, smooth))
        self.assertEqual(Rotate(square).angle, PI)
        turn.begin()
        turn.finish()
        self.assert_same_points(square, start.rotate(PI / 2, UP, RIGHT))
        # What the one that was a Transform took as well
        turn = Rotate(square, PI, None, path_arc=PI, path_arc_axis=OUT, path_func=path_along_arc(PI), lag_ratio=0.5)
        self.assertEqual((turn.lag_ratio, *turn.axis), (0.5, *OUT))
        # No edge is its middle.
        np.testing.assert_array_equal(Rotate(square, PI, OUT, None, None).about_edge, [0, 0, 0])

    def test_with_no_point_given_it_turns_in_place(self):
        # Rotating went round the middle of the scene.
        for turn in (Rotate, Rotating):
            for how in ({}, dict(about_edge=None), dict(lag_ratio=0.5)):
                with self.subTest(turn.__name__, **how):
                    square = Square().shift(3 * RIGHT)
                    animation = turn(square, PI / 2, rate_func=linear, **how)
                    animation.begin()
                    for alpha in (0.3, 0.6, 1):
                        animation.interpolate(alpha)
                        np.testing.assert_allclose(square.get_center(), 3 * RIGHT, atol=1e-6)
                    animation.finish()

    def test_it_starts_from_where_the_shape_is_by_then(self):
        square = Square()
        turn = Rotate(square, PI / 2)
        square.shift(3 * UP)
        turn.begin()
        turn.finish()
        np.testing.assert_allclose(square.get_center(), 3 * UP, atol=1e-6)
        still_scene().play(turn)
        square.shift(RIGHT)
        turn.begin()   # by hand, with no scene to say that it does
        np.testing.assert_allclose(square.get_center(), 3 * UP + RIGHT, atol=1e-6)

    def test_an_entrance_beside_it_ends_in_place(self):
        """The entrance begins first, and the shape is at its first frame by
        then. Turned from there it stayed a point, or where it came from."""
        entrances = {
            "grown": GrowFromCenter, "created": ShowCreation,
            "from below": lambda shape: FadeIn(shape, shift=UP), "from half its size": lambda shape: FadeIn(shape, scale=0.5),
        }
        plays = {
            "beside it": lambda move, *both: both,
            "in a group": lambda move, *both: [AnimationGroup(*both)],
            "in a later turn": lambda move, *both: [Succession(ApplyMethod(move, UP), AnimationGroup(*both), ApplyMethod(move, DOWN))],
        }
        for (name, entrance), (way, play), skip in itertools.product(entrances.items(), plays.items(), (False, True)):
            with self.subTest(f"{name}, {way}", skip=skip):
                square = Square().shift(RIGHT)
                still_scene(skip).play(*play(square.shift, entrance(square), Rotate(square, PI / 2)))
                self.assert_same_points(square, Square().shift(RIGHT).rotate(PI / 2))

    def test_begun_by_hand_a_group_tells_it_of_its_start(self):
        def by_hand(play):
            play.begin()
            play.interpolate(0.5)
        ways = {
            "by hand": by_hand,
            "by hand, after a scene": lambda play: (still_scene().play(play), play.mobject.rotate(-PI / 2), by_hand(play)),
            "as an updater": lambda play: (turn_animation_into_updater(play).update(0.5), play.mobject.update(0)),
            "in a cycle": lambda play: (cycle_animation(play).update(0.5), play.mobject.update(0)),
        }
        for name, begin in ways.items():
            with self.subTest(name):
                square = Square()
                play = AnimationGroup(GrowFromCenter(square), Rotate(square, PI / 2))
                begin(play)
                self.assert_same_points(square, Square().rotate(PI / 4))
                play.finish()
                self.assert_same_points(square, Square().rotate(PI / 2))

    def test_the_shape_may_become_another_meanwhile(self):
        """The last of two has the points, as ever, and neither stops the scene."""
        def group():
            return VGroup(Square(), Dot(UP))
        turn = lambda shape: Rotate(shape, PI / 2)
        plays = {
            "turned, a circle": (Square, lambda s: (turn(s), Transform(s, Circle())), Circle),
            "a circle, turned": (Square, lambda s: (Transform(s, Circle()), turn(s)), lambda: Square().rotate(PI / 2)),
            "turned, one of them a circle": (group, lambda g: (turn(g), Transform(g[0], Circle())),
                                             lambda: VGroup(Circle(), group().rotate(PI / 2)[1])),
            "two of them, turned": (lambda: VGroup(Square()), lambda g: (Transform(g, VGroup(Circle(), Dot(3 * UP))), turn(g)),
                                    lambda: VGroup(Square(), Square()).rotate(PI / 2)),
        }
        for (name, (make, animations, expected)), skip in itertools.product(plays.items(), (False, True)):
            with self.subTest(name, skip=skip):
                shape = make()
                still_scene(skip).play(*animations(shape))
                self.assert_same_points(shape, expected())

    def test_the_later_of_two_has_the_whole_shape(self):
        """A Transform gives the shape other members as it begins, and leaves it
        its target's. Turned with those, "12,345" kept the first four signs."""
        def seen(shape):
            return [member.get_points() for member in shape.family_members_with_points()
                    if max(member.get_stroke_opacity(), member.get_fill_opacity()) > 0 and np.ptp(member.get_points(), axis=0).max() > 1e-6]

        def assert_same(shape, expected):
            self.assertEqual(len(seen(shape)), len(seen(expected)))
            for points, there in zip(seen(shape), seen(expected)):
                np.testing.assert_allclose(points, there, atol=1e-5)

        starts = {"a path": Square, "a group": lambda: VGroup(Square(), Dot(3 * UP), Dot(3 * RIGHT))}
        ends = {
            "a path": Circle,
            "fewer": lambda: VGroup(Circle()),
            "more": lambda: VGroup(Circle(), Dot(UP), Dot(RIGHT), Dot(DOWN)),
            "more squares": lambda: VGroup(*(Square(1).shift(i * RIGHT) for i in range(4))),   # with as many points
            "nested": lambda: VGroup(VGroup(Dot(), Dot(UP)), Circle()),
            "a plain group": lambda: Group(Circle(), Dot(UP), Dot(RIGHT)),
        }
        for (one, make), (other, end), lag, mode in itertools.product(starts.items(), ends.items(), (0, 0.5), ("off", "gpu")):
            with self.subTest(f"{one} to {other}", lag=lag, mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                turn = lambda shape: Rotate(shape, PI / 2, rate_func=linear, lag_ratio=lag)
                turned, morphed, alone = make(), make(), make()
                last_turned = AnimationGroup(Transform(turned, end()), turn(turned))
                last_morphed = AnimationGroup(turn(morphed), Transform(morphed, end()))
                morph = Transform(alone, end())
                for play in (last_turned, last_morphed, morph):
                    play.begin()
                    play.interpolate(0.5)
                if not lag:
                    assert_same(turned, make().rotate(PI / 4))
                assert_same(morphed, alone)
                for play in (last_turned, last_morphed):
                    play.finish()
                assert_same(turned, make().rotate(PI / 2))
                assert_same(morphed, end())
        # The square stands still in these, so nothing says that it is another's too.
        for mode in ("off", "gpu"):
            for name, shape, end in (("less one that is not seen", VGroup(Square(), Square().set_opacity(0)), VGroup(Square())),
                                     ("with a path for the group", VGroup(Square()), Circle().add(Square()))):
                with self.subTest(name, mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                    play = AnimationGroup(Transform(shape, end, path_arc=1), Rotate(shape, PI / 2, rate_func=linear))
                    play.begin()
                    for alpha in (0.25, 0.5):
                        play.interpolate(alpha)
                    assert_same(shape, Square().rotate(PI / 4))
                    play.finish()
                    assert_same(shape, Square().rotate(PI / 2))

    def test_an_edit_of_its_target_beside_it_fades_none_of_it(self):
        for mode, skip in itertools.product(("off", "gpu"), (False, True)):
            with self.subTest(mode=mode, skip=skip), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                shapes = VGroup(Square(), Circle().shift(2 * RIGHT), Triangle().shift(2 * UP))
                turned = shapes.copy().rotate(PI / 2)
                still_scene(skip).play(shapes.animate.become(VGroup(Circle(), Circle())), Rotate(shapes, PI / 2))
                self.assert_same_points(shapes, turned)
                self.assertEqual([shape.get_stroke_opacity() for shape in shapes], [1, 1, 1])

    def test_it_ends_with_the_members_it_had(self):
        make = lambda: VGroup(Square(), VGroup(Dot(UP), Dot(RIGHT)))
        more, fewer = VGroup(*(VGroup(Circle(), Dot(), Dot()) for _ in range(4))), VGroup(Dot())
        for (name, end), mode in itertools.product((("more", more), ("fewer", fewer)), ("off", "gpu")):
            with self.subTest(name, mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                shape = make()
                family = list(shape.get_family())
                still_scene().play(Transform(shape, end), Rotate(shape, PI / 2))
                self.assertEqual(shape.get_family(), family)
                self.assert_same_points(shape, make().rotate(PI / 2))
                # Not while the other goes on, listed first or last
                for order in (1, -1):
                    shape = make()
                    turn, morph = Succession(Rotate(shape, PI / 2), Wait(1)), Transform(shape, end, run_time=2)
                    still_scene().play(*(turn, morph)[::order])
                    self.assert_same_points(shape, end)
                    self.assertEqual(len(shape.get_family()), len(end.get_family()))

    def test_a_reveal_beside_it_goes_on(self):
        reveals = {ShowIncreasingSubsets: [1, 3, 5, 6], ShowSubmobjectsOneByOne: [1, 1, 1, 1]}
        for (reveal, counts), order, mode in itertools.product(reveals.items(), (1, -1), ("off", "gpu")):
            with self.subTest(reveal.__name__, order=order, mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                shape = VGroup(*(Dot(rotate_vector(RIGHT, i * PI / 3)) for i in range(6)))
                dots, turned = list(shape), shape.copy().rotate(PI / 2)
                scene, seen = still_scene(), []
                scene.emit_frame = lambda: seen.append(len(shape))
                scene.play(*(reveal(shape, run_time=1), Rotate(shape, PI / 2))[::order])
                self.assertEqual(seen, counts)
                self.assertEqual(len(shape), counts[-1])
                for dot in shape:
                    self.assert_same_points(dot, turned[dots.index(dot)])

    def test_what_an_updater_adds_meanwhile_stays_where_it_is(self):
        shape, scene = VGroup(Square(), Dot(UP)), still_scene()
        adder = Dot(3 * DOWN).add_updater(lambda dot, dt: shape.add(Dot(3 * UP)) if scene.time > 0.4 and len(shape) == 2 else None)
        scene.add(adder, shape)
        scene.play(Rotate(shape, PI / 2, about_point=ORIGIN))
        np.testing.assert_allclose([member.get_center() for member in shape], [ORIGIN, LEFT, 3 * UP], atol=1e-6)

    def test_a_change_of_colour_beside_it_stays(self):
        for skip in (False, True):
            with self.subTest(skip=skip):
                square, scene = Square(), still_scene(skip)
                turn = Rotate(square, PI / 2)
                scene.play(Transform(square, VGroup(Circle(), Circle())), turn)   # and this has more to put back
                scene.play(square.animate.set_color(RED), turn)
                self.assertEqual(square.get_stroke_color(), RED)
                self.assert_same_points(square, Square().rotate(PI))

    def test_only_what_became_something_else_is_put_back_whole(self):
        """One of a group becomes something else as the group turns. All of them
        lost their colours by it, and one that faded in was there at once."""
        for order, mode in itertools.product(itertools.permutations(range(4)), ("off", "gpu")):
            with self.subTest(order=order, mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                row, scene, seen = VGroup(*(Square(0.8, fill_opacity=1).shift(i * RIGHT) for i in (1, 2, 3))), still_scene(), []
                scene.emit_frame = lambda: seen.append((row[1].get_center().copy(), row[1].get_fill_opacity(), row[2].get_center().copy()))
                plays = (Rotate(row, PI / 2, about_point=ORIGIN), Transform(row[0], Text("abc")),
                         FadeIn(row[1]), row[2].animate.set_color(RED))
                scene.play(*(plays[i] for i in order))
                for time, (faded, opacity, coloured) in zip((0.25, 0.5, 0.75, 1), seen, strict=True):
                    np.testing.assert_allclose(faded, 2 * rotate_vector(RIGHT, smooth(time) * PI / 2), atol=1e-5)
                    np.testing.assert_allclose(coloured, 3 * rotate_vector(RIGHT, smooth(time) * PI / 2), atol=1e-5)
                    self.assertAlmostEqual(opacity, smooth(time), places=5)
                np.testing.assert_allclose(row[2].get_center(), 3 * UP, atol=1e-5)
                self.assertEqual((row[1].get_fill_opacity(), row[2].get_fill_color()), (1, RED))

    def test_two_others_beside_it_leave_it_turned(self):
        """The first of the two to finish lifted the locks of the other, which then
        wrote the points it had begun with."""
        group = lambda: VGroup(Square(), Square().shift(3 * RIGHT))
        plays = {
            "a fade, a colour": (group, lambda g, turn: (turn, FadeIn(g), g.animate.set_color(RED))),
            "a fade, then it, a colour": (group, lambda g, turn: (FadeIn(g), turn, g.animate.set_color(RED))),
            "one of them grown": (group, lambda g, turn: (GrowFromCenter(g[0]), turn, g.animate.set_color(RED))),
            "of all, of one": (group, lambda g, turn: (turn, g.animate.set_opacity(0.3), g[1].animate.set_color(RED))),
            "one a circle": (group, lambda g, turn: (Transform(g[0], Circle()), turn, g.animate.set_color(RED))),
            # Its letters have the points, and none is left in the square's place
            "a text a square": (lambda: VGroup(Text("ab"), Circle()), lambda g, turn: (Transform(g[0], Square()), turn, g.animate.set_color(RED))),
        }
        for (name, (make, animations)), mode in itertools.product(plays.items(), ("off", "shadow", "gpu")):
            with self.subTest(name, mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                shape = make()
                still_scene().play(*animations(shape, Rotate(shape, PI / 2)))
                self.assert_same_points(shape, make().rotate(PI / 2))
                self.assertEqual(shape[1].get_stroke_color(), RED)

    def test_beside_a_colour_it_turns_about_any_point(self):
        # A turn of nothing rounded the points, and the other took them for changed.
        for lag, mode in itertools.product((0, 0.5), ("off", "gpu")):
            with self.subTest(lag=lag, mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                arrow, scene, seen = Arrow([0.3, 0.1, 0], [2.3, 0.7, 0]), still_scene(), []
                start, about = arrow.copy(), arrow.get_start()
                scene.emit_frame = lambda: seen.append(arrow.copy())
                scene.play(Rotate(arrow, PI / 2, about_point=about, lag_ratio=lag), arrow.animate.set_color(RED))
                if not lag:
                    self.assert_same_points(seen[1], start.copy().rotate(PI / 4, about_point=about))
                self.assert_same_points(arrow, start.rotate(PI / 2, about_point=about))
                self.assertEqual(arrow.get_fill_color(), RED)

    def test_it_is_put_back_in_more_than_its_points(self):
        square, scene, seen = Square().set_shading(0.1, 0.2, 0.3), still_scene(), []
        scene.emit_frame = lambda: seen.append(square.get_shading())
        scene.play(Transform(square, Circle().set_shading(0.7, 0.8, 0.9)), Rotate(square))
        np.testing.assert_allclose([*seen, square.get_shading()], [(0.1, 0.2, 0.3)] * 5)

    def test_one_with_a_start_of_its_own(self):
        class FromTheLeft(Rotating):
            def create_starting_mobject(self):
                return self.mobject.copy().shift(LEFT)
        for others in (lambda shape: (), lambda shape: (shape.animate.set_color(RED),)):
            square = Square()
            still_scene().play(*others(square), FromTheLeft(square, PI / 2, run_time=1))
            self.assert_same_points(square, Square().shift(LEFT).rotate(PI / 2))

    def test_a_number_may_get_longer_meanwhile(self):
        value = ValueTracker(8)
        for skip in (False, True):
            with self.subTest(skip=skip):
                number = always_redraw(lambda: DecimalNumber(value.get_value(), num_decimal_places=0))
                scene = still_scene(skip)
                scene.add(number)
                scene.play(Rotate(number, PI / 2), value.animate.set_value(12))
                self.assertEqual(len(number), 2)

    def test_a_number_counts_as_it_turns(self):
        """Its updater moves the start on, whose digit has more points by then
        than the one that a program was recorded over."""
        for mode in ("off", "shadow", "gpu"):
            with self.subTest(mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                value, scene, seen = ValueTracker(2), still_scene(), []
                number = DecimalNumber(2, num_decimal_places=0).add_updater(lambda number: number.set_value(value.get_value()))
                scene.emit_frame = lambda: seen.append(number[0].get_points() - number[0].get_center())
                scene.play(value.animate(rate_func=linear).set_value(8), Rotate(number, PI, rate_func=linear))
                five = DecimalNumber(5, num_decimal_places=0)[0].rotate(PI / 2)
                np.testing.assert_allclose(seen[1], five.get_points() - five.get_center(), atol=1e-5)
                self.assertEqual(number.get_value(), 8)

    def test_the_members_turn_one_after_the_other(self):
        for kind in (Rotate, Rotating):
            for mode in ("off", "gpu"):
                with self.subTest(kind.__name__, mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                    row = VGroup(Square(), Square().shift(3 * RIGHT).add(Dot().shift(3 * RIGHT)))
                    start = row.copy()
                    center = start.get_center()
                    turn = kind(row, PI, about_point=center, lag_ratio=1, rate_func=linear)
                    turn.begin()   # the group, a square, the other one and its dot: a quarter each
                    turn.interpolate(0.625)
                    self.assert_same_points(row[0], start[0].copy().rotate(PI, about_point=center))
                    self.assert_same_points(row[1].copy().set_submobjects([]),
                                            start[1].copy().set_submobjects([]).rotate(PI / 2, about_point=center))
                    self.assert_same_points(row[1][0], start[1][0])
                    turn.finish()
                    self.assert_same_points(row, start.rotate(PI, about_point=center))

    def test_the_camera_turns_as_far_as_it_is_told(self):
        # Its rotate turns the way it looks, on from where the last frame left it.
        for kind in (Rotate, Rotating):
            with self.subTest(kind.__name__):
                frame = CameraFrame().rotate(0.3, UP)
                start = frame.copy()
                turn = kind(frame, PI / 2, axis=RIGHT, rate_func=linear)
                turn.begin()
                for alpha in (0.2, 0.5, 1):
                    turn.interpolate(alpha)
                    np.testing.assert_allclose(frame.get_orientation().as_matrix(),
                                               start.copy().rotate(alpha * PI / 2, RIGHT).get_orientation().as_matrix(), atol=1e-7)
                turn.finish()
                np.testing.assert_allclose(frame.get_orientation().as_matrix(),
                                           start.rotate(PI / 2, RIGHT).get_orientation().as_matrix(), atol=1e-7)


class OneByOne(unittest.TestCase):
    def test_one_by_one_comes_to_the_last(self):
        dots, scene, seen = VGroup(*(Dot(i * RIGHT) for i in range(3))), still_scene(), []
        members = list(dots)
        scene.emit_frame = lambda: seen.append([members.index(dot) for dot in dots])
        scene.play(ShowSubmobjectsOneByOne(dots, run_time=1.5, rate_func=linear))
        self.assertEqual(seen, [[0], [0], [1], [1], [2], [2]])
        self.assertEqual(list(dots), members[2:])


class KindsOfJoint(unittest.TestCase):
    def test_a_morph_has_the_one_or_the_other(self):
        """There is no kind 0.5, and the renderer stopped at it."""
        square, circle = Square(joint_type="auto"), Circle(joint_type="miter")
        kinds = [mob.uniforms["joint_type"] for mob in (square, circle)]
        animation = Transform(square, circle)
        animation.begin()
        for alpha, kind in ((0, 0), (.3, 0), (.7, 1), (1, 1)):
            animation.interpolate(alpha)
            self.assertEqual(square.uniforms["joint_type"], kinds[kind])


class OneShapeInTwoAnimations(unittest.TestCase):
    def test_a_group_has_what_one_of_it_became(self):
        """The group's animation ended first, found a member with another number of
        letters than its own target had, and gave the group copies of the target's."""
        groups = {
            "moved": lambda group: group.animate.shift(UP), "coloured": lambda group: group.animate.set_color(RED),
            "faded in": FadeIn,
        }
        for name, animate in groups.items():
            for text in ("abcd", "a"):
                with self.subTest(name, text=text):
                    group = VGroup(Square(), Text("ab"), Circle())
                    members, target = list(group), Text(text).shift(2 * DOWN)
                    still_scene().play(animate(group), Transform(group[1], target))
                    self.assertEqual(list(group), members)
                    self.assertEqual(len(group[1]), len(target))
                    np.testing.assert_allclose(group[1].get_center(), target.get_center(), atol=1e-5)

    def test_the_later_of_two_leaves_no_gap(self):
        """What the later one had not to change stayed as the other left it: in rows
        of another number, or with the middle that belongs to other points."""
        shape = lambda *corners: Polygon(*corners, fill_opacity=1)
        triangle, plays = lambda: shape(ORIGIN, 2 * RIGHT, 2 * UP), {}
        plays["more corners"] = (lambda one: one.animate.set_color(GREEN), lambda: shape(ORIGIN, 2 * RIGHT, 2 * RIGHT + 2 * UP, 2 * UP))
        plays["as many"] = (lambda one: one.animate.shift(3 * LEFT), lambda: shape(ORIGIN, 2 * RIGHT, RIGHT + 3 * UP))
        plays["fading in"] = (FadeIn, lambda: shape(ORIGIN, 2 * RIGHT, 2 * RIGHT + 2 * UP, 2 * UP))
        for (name, (other, end)), mode, skip in itertools.product(plays.items(), ("off", "gpu"), (False, True)):
            with self.subTest(name, mode=mode, skip=skip), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                both, alone = triangle(), triangle()
                still_scene(skip).play(other(both), Transform(both, end()))
                still_scene(skip).play(Transform(alone, end()))
                for key in both.data.dtype.names:
                    if "rgba" not in key:
                        np.testing.assert_allclose(both.data[key], alone.data[key], atol=1e-5, err_msg=key)

    def test_a_target_that_changes_meanwhile_is_what_it_becomes(self):
        for skip in (False, True):
            with self.subTest(skip=skip):
                value = ValueTracker(7)
                live = DecimalNumber(7).shift(2 * RIGHT).add_updater(lambda number: number.set_value(value.get_value()))
                number, scene = DecimalNumber(7).shift(2 * LEFT), still_scene(skip)
                scene.add(number, live)
                scene.play(Transform(number, live), value.animate.set_value(12345))
                self.assertEqual(len(number.family_members_with_points()), len("12,345.00"))
                np.testing.assert_allclose(number.get_center(), live.get_center(), atol=1e-5)

    def test_a_shape_is_drawn_as_it_becomes_another(self):
        # The one wrote its points into the rows that the other had made more of.
        for mode, draw, make, end in itertools.product(("off", "gpu"), (ShowCreation, Uncreate, Write), (Square, lambda: Text("ab")),
                                                       (Circle, lambda: Text("abc"))):
            with self.subTest(draw.__name__, mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                shape, target = make(), end()
                still_scene().play(draw(shape), Transform(shape, target))
                shapes, there = shape.family_members_with_points(), target.family_members_with_points()
                self.assertEqual(len(shapes), len(there))
                for got, wanted in zip(shapes, there):
                    np.testing.assert_allclose(got.get_points(), wanted.get_points(), atol=1e-5)


class ShorterThanItsPlay(unittest.TestCase):
    """The scene tells an animation how much of its own time has passed. In a
    longer play that was more than all of it, and what moved by a rate that has
    no end, as a turn does, went on past where it was to stop."""

    def test_it_stays_at_its_end(self):
        animations = {
            "a turn": lambda shape: Rotate(shape, PI / 2),
            "a turn at one speed": lambda shape: Rotating(shape, PI / 2, run_time=1),
            "a function of the time": lambda shape: UpdateFromAlphaFunc(shape, lambda mobject, alpha: mobject.move_to(alpha * RIGHT)),
            "a flow": lambda shape: PhaseFlow(lambda point: RIGHT, shape, virtual_time=1, suspend_mobject_updating=False, run_time=1),
        }
        for (name, animate), mode in itertools.product(animations.items(), ("off", "gpu")):
            with self.subTest(name, mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                shape, scene, seen = Square(), still_scene(), []
                scene.emit_frame = lambda: seen.append(shape.get_points().copy())
                scene.play(animate(shape), Dot().animate(run_time=2).shift(UP))
                for points in seen[4:]:
                    np.testing.assert_allclose(points, seen[3], atol=1e-6)
                np.testing.assert_allclose(shape.get_points(), seen[3], atol=1e-6)


class GroupsOfTwoKinds(unittest.TestCase):
    """A Group holds any mobject and a VGroup only paths. Neither has a row of
    its own, but a Transform from one to the other read the columns that only
    one of them would have, and stopped the scene."""

    @staticmethod
    def square():
        return Square(fill_opacity=1).shift(3 * LEFT)

    @staticmethod
    def disc():
        return Dot(radius=1, color=RED).shift(3 * RIGHT + UP)

    MORPHS = {
        "as many": lambda one, other, a, b: (one(a(), b()), other(b(), a())),
        "to more": lambda one, other, a, b: (one(a()), other(b(), a(), b())),
        "to fewer": lambda one, other, a, b: (one(b(), a(), b()), other(a())),
        "nested": lambda one, other, a, b: (one(one(a(), b()), a()), other(other(b(), a()), b())),
    }
    # A plain Group takes these in its own way (GroupsAndShapes in test_surface_net).
    OTHERS = {
        "to none": lambda one, other, a, b: (one(a(), b()), other()),
        "a path to a group": lambda one, other, a, b: (one(a(), b()), other(other(b(), a()), b())),
        "a group to a path": lambda one, other, a, b: (one(one(a(), b()), b()), other(b(), a())),
    }

    def play(self, one, other, morph, **kwargs):
        """What is drawn at each step and after it, and what it became."""
        start, end = (self.MORPHS | self.OTHERS)[morph](one, other, self.square, self.disc)
        play, steps = Transform(start, end, **kwargs), []
        play.begin()
        for alpha in (0.3, 0.7, 1):
            play.interpolate(alpha)
            steps.append([member.data.copy() for member in start.family_members_with_points()])
        play.finish()
        steps.append([member.data.copy() for member in start.family_members_with_points()])
        return steps, start, end

    def test_they_morph_as_two_vgroups_do(self):
        for mode in ("off", "shadow", "gpu"):
            for morph in self.MORPHS:
                for arc in (0, 1):
                    with patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                        expected = self.play(VGroup, VGroup, morph, path_arc=arc)[0]
                        for one, other in ((VGroup, Group), (Group, VGroup), (Group, Group)):
                            with self.subTest(morph, mode=mode, arc=arc, kinds=(one.__name__, other.__name__)):
                                steps = self.play(one, other, morph, path_arc=arc)[0]
                                for got, wanted in zip(steps, expected):
                                    self.assertEqual(len(got), len(wanted))
                                    for data, there in zip(got, wanted):
                                        for key in ("point", "stroke_rgba", "stroke_width", "fill_rgba"):
                                            np.testing.assert_allclose(data[key], there[key], atol=1e-5)

    def test_what_is_left_is_the_target_alone(self):
        for one, other in ((VGroup, Group), (Group, VGroup), (Group, Group)):
            for morph in self.MORPHS | self.OTHERS:
                with self.subTest(morph, kinds=(one.__name__, other.__name__)):
                    _, start, end = self.play(one, other, morph)
                    self.assertIsInstance(start, one)
                    self.assertEqual(len(start.get_family()), len(end.get_family()))
                    for shape, there in zip(start.family_members_with_points(), end.family_members_with_points()):
                        self.assertEqual((shape.get_color(), shape.get_fill_opacity()),
                                         (there.get_color(), there.get_fill_opacity()))
                    np.testing.assert_allclose(start.get_bounding_box(), end.get_bounding_box(), atol=1e-5)

    def test_what_a_vgroup_is_short_of_fades_in(self):
        # Of an empty one too, whose copy has no member to say that it is transparent.
        start = VGroup(VGroup())
        Transform(start, VGroup(Square(), Square())).begin()
        self.assertEqual([member.get_stroke_opacity() for member in start], [1, 0])


    def test_become_leaves_what_it_is_given(self):
        square = Square()
        given = Group(square)
        for shape in (Group(Group(Circle(), Circle())), Group(Circle(), Circle()), VGroup(), Group()):
            shape.become(given)
            self.assertEqual((square.get_num_points(), len(square.submobjects), len(given)), (9, 0, 1))
            np.testing.assert_allclose(shape.get_bounding_box(), given.get_bounding_box(), atol=1e-6)
        for shape, ball in ((Square(), Sphere()), (Group(Square(), Dot()), Group(Sphere()))):
            given = [(mob.get_num_points(), len(mob.submobjects)) for mob in ball.get_family()]
            shape.become(ball)
            self.assertEqual([(mob.get_num_points(), len(mob.submobjects)) for mob in ball.get_family()], given)

    def test_a_redraw_with_some_of_its_own_copies_nothing(self):
        axes = Axes()
        drawn = VGroup(axes, Circle())
        with patch.object(VMobject, "copy") as copy:
            drawn.become(VGroup(axes, Square()))
            axes.become(axes)
        copy.assert_not_called()
        self.assertEqual((drawn[0], drawn[1].get_num_points()), (axes, 9))

    def test_a_redraw_copies_nothing(self):
        # As always_redraw does it every frame: other digits, and as many.
        number, given = DecimalNumber(1.25), DecimalNumber(8.75)
        self.assertFalse(number.is_aligned_with(given))
        with patch.object(VMobject, "copy") as copy:
            number.become(given)
        copy.assert_not_called()
        for shape, other in zip(number.get_family(), given.get_family()):
            np.testing.assert_array_equal(shape.get_points(), other.get_points())

    def test_become_over_and_over_does_not_grow(self):
        shape = Group(Square())
        shape.save_state()
        sizes = []
        for _ in range(3):
            shape.become(Group(Group(Circle(), Circle())))
            shape.restore()
            sizes.append((len(shape.get_family()), len(shape.saved_state.get_family()), len(shape.family_members_with_points())))
        self.assertEqual(sizes, sizes[:1] * 3)
        # A row that is drawn again with one dot, then with four, and so on
        row, sizes = Group(), []
        for count in (4, 1) * 3:
            given = Group(*(Dot(i * RIGHT) for i in range(count)), Group(Square()))
            row.become(given)
            sizes.append(len(row.get_family()))
            np.testing.assert_allclose(row.get_bounding_box(), given.get_bounding_box(), atol=1e-6)
        self.assertEqual(sizes[1:], sizes[1:2] * 5)

    def test_become_takes_its_own_members_in_another_order(self):
        for kind in (VGroup, Group):
            pair = kind(Square(), Circle().shift(3 * RIGHT))
            square, circle = pair.copy()
            pair.become(kind(pair[1], pair[0]))
            for member, there in zip(pair, (circle, square)):
                np.testing.assert_array_equal(member.get_points(), there.get_points())

    def test_a_dot_becomes_two(self):
        for mode in ("off", "shadow", "gpu"):
            with patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                for start, end in ((GlowDot(LEFT), Group(GlowDot(UP), GlowDot(DOWN))), (Group(GlowDot(UP), GlowDot(DOWN)), GlowDot(LEFT))):
                    still_scene().play(Transform(start, end))
                    np.testing.assert_allclose(start.get_bounding_box(), end.get_bounding_box(), atol=1e-6)


class DepthOfAShapeDrawnAgain(unittest.TestCase):
    """A ThreeDScene gives what it adds a depth test. A flat shape that was
    drawn again, or became another, lost it, and lay over what is in front."""

    CHANGES = {
        "always_redraw": (lambda: always_redraw(lambda: VGroup(Square(), Dot())), lambda scene, shape: scene.wait(0.1)),
        "become": (Square, lambda scene, shape: shape.become(VGroup(Circle(), Dot(), Square()))),
        "restore": (lambda: Square().save_state(), lambda scene, shape: shape.shift(UP).restore()),
        "a number": (lambda: DecimalNumber(1.5), lambda scene, shape: shape.set_value(123.75)),
        "into another": (Square, lambda scene, shape: scene.play(Transform(shape, Circle()))),
        "into a group": (Square, lambda scene, shape: scene.play(Transform(shape, VGroup(Circle(), Dot())))),
        "into a plain group": (Square, lambda scene, shape: scene.play(Transform(shape, Group(Circle(), Dot())))),
        "a group into more": (lambda: VGroup(Square(), Dot()),
                              lambda scene, shape: scene.play(Transform(shape, VGroup(Circle(), Dot(), Square())))),
        "a word": (lambda: Text("ab"), lambda scene, shape: scene.play(Transform(shape, Text("abcd")))),
    }

    def test_a_label_beside_a_solid_has_the_depth_test_it_was_given(self):
        """A solid has one of its own. The label got it from the ball as their group
        landed, and was gone behind the ball."""
        pair = lambda text: Group(Sphere(radius=1.2, resolution=(9, 9)), Text(text))
        off = lambda group: group[1].deactivate_depth_test()
        changes = {
            "a morph": lambda group, new: [Transform(group, new("longer")), Transform(group, new("a")), group.animate.become(new("abc"))],
            "a return": lambda group, new: [group.save_state().animate.become(new("longer")), Restore(group)],
        }
        for (name, change), (kind, told, expected) in itertools.product(changes.items(), (
                (Scene, None, False), (ThreeDScene, None, True), (ThreeDScene, off, False))):
            with self.subTest(name, scene=kind.__name__, told_not_to=told is off):
                group, scene = pair("ab"), still_scene(kind=kind)
                scene.add(group)
                if told:
                    told(group)
                for play in change(group, pair):
                    scene.play(play)
                    self.assertEqual({shape.depth_test for shape in group[1].family_members_with_points()}, {expected})
                    self.assertTrue(group[0].depth_test)
        # And one that is redrawn as a label that was told so
        scene = still_scene(kind=ThreeDScene)
        label = always_redraw(lambda: Text("abc"[:1 + int(2 * scene.time)]).deactivate_depth_test())
        scene.add(label)
        scene.play(Wait(1))
        self.assertEqual({shape.depth_test for shape in label.family_members_with_points()}, {False})

    def test_what_was_told_to_lie_over_everything_stays_there(self):
        """It had a depth test again as soon as it, or the group it is in, was added,
        which FadeIn does too: no label could be kept in front of the bars it names."""
        flags = lambda shape: {member.depth_test for member in shape.family_members_with_points()}
        for name, make in {"a word": lambda: Text("ab"), "a number": lambda: DecimalNumber(1.5), "a shape": Square}.items():
            for when in ("before it is added", "after"):
                with self.subTest(name, told=when):
                    scene, bar, label = still_scene(kind=ThreeDScene), Square(), make()
                    both = VGroup(bar, label)
                    if when == "after":
                        scene.add(both)
                    label.deactivate_depth_test()
                    edges = [member.uniforms["anti_alias_width"] for member in label.get_family()]
                    scene.add(both)
                    scene.play(FadeOut(both))
                    scene.play(FadeIn(both))
                    scene.play(label.animate.shift(UP))
                    if name == "a number":
                        label.set_value(123.75)   # with more digits, that nobody told
                        scene.add(both, *label)
                    else:
                        self.assertEqual([member.uniforms["anti_alias_width"] for member in label.get_family()], edges)
                    self.assertEqual((flags(label), flags(bar)), ({False}, {True}))
                    label.apply_depth_test()
                    scene.add(both)
                    self.assertEqual(flags(label), {True})

    def test_but_not_a_solid(self):
        """Its far side would be drawn over its near one."""
        for make in (Sphere, Dodecahedron, lambda: SurfaceMesh(Sphere()), lambda: Dot().become(Dodecahedron())):
            for again in (lambda group: group, lambda group: Group(*group), lambda group: group.copy()):
                scene, solid, word = still_scene(kind=ThreeDScene), make(), Text("a")
                group = again(Group(solid, word).deactivate_depth_test())
                scene.add(group)
                with self.subTest(solid=type(solid).__name__):
                    for told, depth_test in zip(group, (True, False)):
                        self.assertEqual({part.depth_test for part in told.family_members_with_points()}, {depth_test})

    def test_a_word_in_a_group_that_becomes_another_is_not_hidden(self):
        """The members are paired as the morph has it, and among more or fewer a bar could
        get what the word was told."""
        for name, to in {"as many": (Circle, Text), "more": (Circle, Text, Dot), "more before it": (Circle, Dot, Text), "fewer": (Text,)}.items():
            with self.subTest(name):
                scene, both = still_scene(kind=ThreeDScene), VGroup(Square(), Text("ab").deactivate_depth_test())
                scene.add(both)
                scene.play(Transform(both, VGroup(*(kind("abcd") if kind is Text else kind() for kind in to))))
                scene.play(FadeOut(both))
                scene.play(FadeIn(both))
                word = both[to.index(Text)]
                self.assertEqual({member.depth_test for member in word.family_members_with_points()}, {False})

    def test_it_keeps_its_depth_test(self):
        for name, (make, change) in self.CHANGES.items():
            for kind, expected in ((ThreeDScene, True), (Scene, False)):
                with self.subTest(name, scene=kind.__name__):
                    scene, shape = still_scene(kind=kind), make()
                    scene.add(shape)
                    change(scene, shape)
                    self.assertEqual({member.depth_test for member in shape.family_members_with_points()}, {expected})

    def test_its_edges_do_not_change_as_it_lands(self):
        for target in (VGroup(Circle(), Dot()), DotCloud([LEFT, RIGHT]), Group(Dot(), DotCloud([LEFT, RIGHT]))):
            with self.subTest(target=str(target)):
                scene, shape = still_scene(kind=ThreeDScene), Square()
                scene.add(shape)
                scene.play(Transform(shape, target))
                self.assertEqual([member.uniforms["anti_alias_width"] for member in shape.family_members_with_points()],
                                 [member.uniforms["anti_alias_width"] for member in target.family_members_with_points()])

    def test_members_added_one_by_one_give_theirs_to_the_group(self):
        scene, square, dot = still_scene(kind=ThreeDScene), Square(), Dot()
        scene.add(square, dot)
        both = VGroup(square, dot)
        scene.play(Transform(both, VGroup(Circle(), Dot(), Square())))
        self.assertTrue(all(member.depth_test for member in both.family_members_with_points()))

    def test_it_can_be_taken_away(self):
        square = Square().apply_depth_test().deactivate_depth_test()
        self.assertFalse(square.become(Circle()).depth_test)


class WhereASkippedPlayEnds(unittest.TestCase):
    """A play ends with what its copies are, and a skipped one, which is one step, had
    brought them up to date before anything moved."""

    def test_a_label_that_turns_to_the_camera_faces_it(self):
        """It had turned already with the scene, and did not turn again."""
        def face(label):
            turn = scene.camera.frame.get_orientation().as_matrix()
            if not np.allclose(turn, label.faces):
                label.set_points(label.flat @ turn.T)
                label.faces = turn

        plays = {
            "alone": lambda label: FadeIn(label, suspend_mobject_updating=False),
            "beside a number that counts": lambda label: FadeIn(VGroup(label, count), suspend_mobject_updating=False),
            "one of several": lambda label: AnimationGroup(FadeIn(label, suspend_mobject_updating=False), FadeIn(Dot())),
            "before another": lambda label: Succession(FadeIn(label, suspend_mobject_updating=False), FadeIn(Dot())),
        }
        for name, play in plays.items():
            with self.subTest(name):
                scene, label, tracker = still_scene(True, ThreeDScene), Square(), ValueTracker(3)
                count = Integer(3).add_updater(lambda number: number.set_value(tracker.get_value()))
                label.flat, label.faces = label.get_points().copy(), np.eye(3)
                label.add_updater(face)
                scene.play(play(label), scene.camera.frame.animate.reorient(0, 60), tracker.animate.set_value(12))
                np.testing.assert_allclose(
                    label.get_points(), label.flat @ scene.camera.frame.get_orientation().as_matrix().T, atol=1e-5)

    def test_members_put_in_another_order_stay_themselves(self):
        scene, tracker = still_scene(True), ValueTracker(0)
        left, right = Square(color=RED).shift(LEFT), Square(color=BLUE).shift(RIGHT)
        both = VGroup(left, right).add_updater(
            lambda group: group.sort(lambda point: point[0] * (1 - 2 * tracker.get_value())))
        scene.add(both)
        scene.play(both.animate(suspend_mobject_updating=False).shift(UP), tracker.animate.set_value(1))
        self.assertEqual(both.submobjects, [right, left])
        np.testing.assert_allclose(left.get_center(), LEFT + UP, atol=1e-5)
        self.assertEqual(left.get_color(), Square(color=RED).get_color())

    def test_it_ends_as_the_played_one(self):
        """Where a copy has other points by then, and where two animations have the same shape."""
        plays = {
            "a number that is written": lambda both, how: [Write(both[1], **how)],
            "a number that goes": lambda both, how: [FadeOut(both, **how)],
            "a word that is moved and shown": lambda both, how: [Indicate(both[0]), both.animate(**how).shift(DOWN)],
            "a word that changes as it goes": lambda both, how: [FadeOut(both, **how), Transform(both[0], Text("abc"))],
        }
        def end(skip, play, how):
            scene, tracker = still_scene(skip), ValueTracker(3)
            both = VGroup(Text("a"), Integer(3).shift(RIGHT).add_updater(lambda number: number.set_value(tracker.get_value())))
            scene.add(both)
            word = both[0]
            scene.play(*play(both, how), tracker.animate.set_value(4))
            scene.play(FadeIn(both))
            return [(part.data["point"], part.data["fill_rgba"]) for part in VGroup(both, word).family_members_with_points()]

        for (name, play), how, mode in itertools.product(
                plays.items(), ({}, dict(suspend_mobject_updating=False)), ("off", "shadow", "gpu")):
            with self.subTest(name, programs=mode, **how), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                skipped, played = end(True, play, how), end(False, play, how)
                self.assertEqual(len(skipped), len(played))
                for (points, fill), (points_played, fill_played) in zip(skipped, played):
                    np.testing.assert_allclose(points, points_played, atol=1e-4)
                    np.testing.assert_allclose(fill, fill_played, atol=1e-4)


class AnimationsFromAGenerator(unittest.TestCase):
    def test_the_group_is_the_kind_that_holds_them(self):
        # A generator was used up by the time the kind was asked for.
        for shapes, kind in (((Square(), Dot()), VGroup), ((Square(), DotCloud()), Group)):
            for given in (lambda: (FadeIn(shape) for shape in shapes), lambda: [FadeIn(shape) for shape in shapes]):
                group = AnimationGroup(given()).group
                self.assertIs(type(group), kind)
                self.assertEqual(group.submobjects, list(shapes))


class Waiting(unittest.TestCase):
    """``Wait`` raised wherever it was written. It is a time in which nothing
    moves, played alone or between two animations."""

    @staticmethod
    def scene(skip=False):
        scene = Scene(window=None)
        scene.show_animation_progress = False
        scene.skip_animations = scene.original_skipping_status = skip
        scene.camera.fps = 10
        return scene

    def test_a_wait_takes_its_time_and_leaves_nothing(self):
        for name, wait, time in (("bare", lambda: Wait(), 1), ("timed", lambda: Wait(0.5), 0.5),
                                 ("by name", lambda: Wait(run_time=2), 2)):
            for skip in (False, True):
                with self.subTest(name, skip=skip):
                    scene, square = self.scene(skip), Square()
                    scene.add(square)
                    before = square.get_points().copy()
                    scene.play(wait())
                    self.assertAlmostEqual(scene.get_time(), time, places=6)
                    self.assertEqual(scene.mobjects, [square])
                    np.testing.assert_array_equal(square.get_points(), before)

    def test_a_succession_waits_between_two_animations(self):
        for skip in (False, True):
            with self.subTest(skip=skip):
                scene, one, two = self.scene(skip), Square(), Dot()
                scene.add(one, two)
                scene.play(Succession(one.animate.shift(UP), Wait(2), two.animate.shift(DOWN)))
                self.assertAlmostEqual(scene.get_time(), 4, places=6)
                np.testing.assert_allclose([one.get_center(), two.get_center()], [UP, DOWN], atol=1e-6)
                self.assertEqual(scene.mobjects, [one, two])

    def test_each_part_of_a_succession_takes_its_own_time(self):
        one, two = Square(), Dot()
        turns = Succession(one.animate(rate_func=linear).shift(4 * UP), Wait(2),
                           two.animate(run_time=0.5, rate_func=linear).shift(4 * DOWN))
        self.assertEqual(turns.get_run_time(), 3.5)
        turns.begin()
        for time, up, down in ((0.25, 1, 0), (0.5, 2, 0), (1, 4, 0), (2, 4, 0), (3, 4, 0), (3.25, 4, 2), (3.5, 4, 4)):
            turns.interpolate(time / 3.5)
            with self.subTest(time=time):
                np.testing.assert_allclose((one.get_center()[1], -two.get_center()[1]), (up, down), atol=1e-5)
        turns.finish()

    def test_a_skipped_succession_ends_as_a_played_one(self):
        # A skipped play is one step, from the start to the end.
        for skip in (False, True):
            with self.subTest(skip=skip):
                scene, shapes = self.scene(skip), [Square() for _ in range(4)]
                scene.add(*shapes)
                scene.play(Succession(*(shape.animate.shift(UP) for shape in shapes)), run_time=0.4)
                np.testing.assert_allclose([shape.get_center() for shape in shapes], [UP] * 4, atol=1e-6)


class Turns(unittest.TestCase):
    """The scene added all of a ``Succession``'s shapes when the play began:
    one that fades in third was there whole until then, and one that had faded
    out was back, whole, until the end. It draws what its animations would,
    played one after the other."""

    # What is on screen, and the animations
    PLAYS = {
        "in, wait, in": lambda a, b, c: ([], [FadeIn(a), Wait(), FadeIn(b)]),
        "out, in": lambda a, b, c: ([a], [FadeOut(a), FadeIn(b)]),
        "out and in again": lambda a, b, c: ([a], [FadeOut(a), FadeIn(a)]),
        "one becomes another, which moves": lambda a, b, c: ([a], [ReplacementTransform(a, b), b.animate.shift(UP)]),
        "one moves behind another": lambda a, b, c: ([a, c], [a.animate.shift(UP), FadeIn(b)]),
        "one, then its group": lambda a, b, c: ([c], [FadeIn(a), FadeIn(VGroup(a, b))]),
        "several at a time": lambda a, b, c: ([], [AnimationGroup(FadeIn(a), FadeIn(b)), FadeOut(a), FadeIn(c)]),
        "turns within a turn": lambda a, b, c: ([], [Succession(FadeIn(a), FadeIn(b)), Succession(FadeOut(a), FadeIn(c))]),
        "their parts": lambda a, b, c: ([a], [FadeIn(c), TransformMatchingShapes(a, VGroup(b)), FadeOut(c)]),
        "with a flash": lambda a, b, c: ([], [ShowCreationThenFadeOut(a), FadeIn(b)]),
    }

    def play(self, name, *, together, skip=False):
        """What is seen in each frame, and what is left in the scene."""
        shapes = [Square().set_fill(color, 1).shift(side) for color, side in ((RED, LEFT), (BLUE, RIGHT), (GREEN, DOWN))]
        names = dict(zip(map(id, shapes), "abc"))
        scene = Scene(window=None)
        scene.show_animation_progress = False
        scene.skip_animations = scene.original_skipping_status = skip
        scene.camera.fps = 4
        on_screen, turns = self.PLAYS[name](*shapes)
        scene.add(*on_screen)
        frames, update_frame, begin_animations = [], scene.update_frame, scene.begin_animations

        def seen():
            return [(names.get(id(shape), "part"), round(float(shape.get_fill_opacity()), 4), *shape.get_center().round(4))
                    for shape in scene.get_mobject_family_members() if shape.has_points() and shape.get_fill_opacity() > 0]

        def next_frame(*args, **kwargs):
            update_frame(*args, **kwargs)
            frames.append(seen())

        def begin(animations):
            begin_animations(animations)
            frames[-1:] = [seen()] if frames else []   # it begins at the instant the last one ends

        with patch.object(scene, "update_frame", next_frame), patch.object(scene, "begin_animations", begin), \
                patch.object(scene, "emit_frame"), patch.object(scene.camera, "capture"):
            for play in ([Succession(*turns)] if together else turns):
                scene.play(play)
        return frames, seen(), [names.get(id(mobject), type(mobject).__name__) for mobject in scene.mobjects]

    def test_it_draws_what_its_animations_would_one_by_one(self):
        for name in self.PLAYS:
            with self.subTest(name):
                frames, *left = self.play(name, together=True)
                expected, *there = self.play(name, together=False)
                self.assertEqual(left, there)
                self.assertEqual(len(frames), len(expected))
                for index, (frame, wanted) in enumerate(zip(frames, expected)):
                    self.assertEqual(frame, wanted, f"frame {index}")

    def test_skipping_leaves_what_playing_does(self):
        for name in self.PLAYS:
            with self.subTest(name):
                self.assertEqual(self.play(name, together=True, skip=True)[1:], self.play(name, together=False)[1:])

    def test_beside_other_animations_it_still_takes_turns(self):
        for name, play in (("in a group", lambda turns, other: [AnimationGroup(turns, other)]),
                           ("in a group in a group", lambda turns, other: [AnimationGroup(AnimationGroup(turns), other)]),
                           ("in one play", lambda turns, other: [turns, other])):
            with self.subTest(name):
                scene, seen = Scene(window=None), []
                scene.show_animation_progress, scene.camera.fps = False, 4
                a, b, c = Square(), Square(), Square()
                with patch.object(scene, "emit_frame", lambda: seen.append(list(scene.mobjects))), \
                        patch.object(scene.camera, "capture"):
                    scene.play(*play(Succession(FadeIn(a), FadeIn(b)), FadeIn(c, run_time=2)))
                self.assertEqual(seen, [[a, c]] * 3 + [[a, c, b]] * 5)

    def test_a_group_with_no_turns_in_it_is_added_as_one(self):
        scene = Scene(window=None)
        scene.skip_animations = scene.original_skipping_status = True
        play = AnimationGroup(FadeIn(Square()), AnimationGroup(FadeIn(Square()), FadeIn(Square())))
        scene.play(play)
        self.assertEqual(scene.mobjects, [play.group])

    def test_a_label_comes_in_beside_what_has_moved(self):
        # It is not in the scene, to be updated, in the turns before its own.
        for skip in (False, True):
            with self.subTest(skip=skip):
                scene, square = Scene(window=None), Square()
                scene.show_animation_progress, scene.camera.fps = False, 4
                scene.skip_animations = scene.original_skipping_status = skip
                fade = FadeIn(always_redraw(lambda: Dot().next_to(square, RIGHT)))
                with patch.object(scene, "emit_frame"), patch.object(scene.camera, "capture"):
                    scene.play(Succession(square.animate.shift(2 * UP), fade))
                np.testing.assert_allclose(fade.starting_mobject.get_center()[1], 2, atol=1e-6)

    def test_a_label_is_beside_what_has_moved_at_the_next_turn(self):
        # On screen it is updated as a turn ends, as when a play does.
        for skip in (False, True):
            with self.subTest(skip=skip):
                scene, square, dot = still_scene(skip), Square(), Dot()
                label = Dot().add_updater(lambda label: label.next_to(square, UP))
                scene.add(square, label, dot)
                scene.play(Succession(square.animate.shift(2 * UP), ApplyMethod(dot.next_to, label, RIGHT)))
                np.testing.assert_allclose(dot.get_center()[1], label.get_center()[1], atol=1e-6)

    def test_each_turn_has_its_own_time(self):
        """What moves by itself is where it would be had the animations been
        played one by one. A skipped play is not drawn, and gave an updater the
        time twice: as the one step it was, and again as it ended."""
        plays = {
            "one at a time": lambda a, b: [Succession(Rotate(a), Rotate(b, run_time=2), Rotate(a), run_time=3)],
            "in, then a wait": lambda a, b: [Succession(b.animate.shift(UP), Wait(2))],
            "a wait, then out": lambda a, b: [Succession(Wait(2), Rotate(b))],
            "turns in turns": lambda a, b: [Succession(Succession(Rotate(a), Wait()), Succession(Rotate(b), Wait(0.5)))],
            "beside each other": lambda a, b: [AnimationGroup(
                Succession(Rotate(a), Wait()), Succession(Wait(), Rotate(b)), lag_ratio=0.5, run_time=2)],
            "no turns": lambda a, b: [Rotate(b, run_time=2), a.animate.shift(UP)],
            "nothing": lambda a, b: [Wait(2)],
        }
        for name, play in plays.items():
            for skip in (False, True):
                with self.subTest(name, skip=skip):
                    scene = still_scene(skip)
                    shapes = [Square().add_updater(lambda shape, dt: shape.shift(dt * RIGHT)) for _ in range(3)]
                    scene.add(*shapes)
                    scene.play(*play(*shapes[:2]))
                    np.testing.assert_allclose([shape.get_center()[0] for shape in shapes], [scene.get_time()] * 3, atol=1e-5)

    def test_a_skipped_play_takes_no_more_steps_than_a_played_one(self):
        scene, updates = still_scene(skip=True), []
        dots = [Dot() for _ in range(200)]
        scene.add(*dots, Square().add_updater(lambda shape, dt: updates.append(dt)))
        scene.play(*(Succession(FadeOut(dot, run_time=index + 1), Wait(200 - index)) for index, dot in enumerate(dots)),
                   run_time=1)
        self.assertLessEqual(sum(dt > 0 for dt in updates), scene.camera.fps)
        self.assertAlmostEqual(sum(updates), 1)

    def test_run_by_hand_it_cleans_up_after_all_of_them(self):
        scene, a, b = Scene(window=None), Square(), Square()
        scene.add(a, b)
        turns = Succession(FadeOut(a), FadeOut(b))
        turns.begin()
        turns.finish()
        turns.clean_up_from_scene(scene)
        self.assertEqual(scene.mobjects, [])
