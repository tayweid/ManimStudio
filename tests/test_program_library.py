"""B3b (docs/phase_b3_plan.md): the affine, paint and partial programs;
their animations under MANIMS_PROGRAMS, over filled shapes and over the
paths without fill an episode draws with; composition with CPU writes; and,
with MANIMS_TEST_GPU=1, pixels against the CPU path at several alphas, and
against Phase A's picture of it (tests/phase_a)."""

import itertools
import os
import unittest
from unittest.mock import patch

import numpy as np

from manimcanvas.animation.animation import Animation
from manimcanvas.animation.composition import LaggedStart
from manimcanvas.animation.creation import DrawBorderThenFill, ShowCreation, Uncreate, Write
from manimcanvas.animation.fading import FadeIn, FadeOut, FadeTransform, VFadeIn, VFadeOut
from manimcanvas.animation.indication import Indicate, ShowPassingFlash, TurnInsideOut, WiggleOutThenIn
from manimcanvas.animation.movement import Homotopy, MoveAlongPath, PhaseFlow
from manimcanvas.animation.rotation import Rotate, Rotating
from manimcanvas.animation.transform import Transform
from manimcanvas.animation.update import MaintainPositionRelativeTo, UpdateFromAlphaFunc, UpdateFromFunc
from manimcanvas.constants import BLUE, DOWN, GREEN, GREY, LEFT, ORIGIN, OUT, PI, PINK, RED, RIGHT, UP, YELLOW
from manimcanvas.mobject.functions import FunctionGraph
from manimcanvas.mobject.geometry import Annulus, Circle, DashedLine, Dot, Line, Polygon, Square
from manimcanvas.mobject.mobject import Group, Mobject
from manimcanvas.mobject.svg.text_mobject import Text
from manimcanvas.mobject.three_dimensions import Cone, Sphere
from manimcanvas.mobject.types.point_cloud_mobject import PMobject
from manimcanvas.mobject.types.vectorized_mobject import VGroup, VMobject, partial_points
from manimcanvas.scene.checkpoints import DERIVED_DATA_KEYS
from manimcanvas.utils.space_ops import rotation_matrix_transpose
from manimcanvas.web import gpu_program_geometry as programs_geometry
from manimcanvas.web.geometry import GeometryCache, expand_delta, parse_geometry_message, serialize_scene
from tests import phase_a
from tests.phase_a import requires_lyon
from tests.renderer_fixtures import build_scene

# The CPU path the programs are held to packs its curve records on the CPU
# (MANIMS_PATCH_SOURCE=records, stated since rows are the default), so a
# fault in row_finalize.wgsl, which finalizes both a program's output and a
# rows-sourced path, cannot cancel on both sides. PHASE_B_ROWS is the stack
# the viewer draws.
PHASE_B = dict(MANIMS_SURFACE="nets", MANIMS_PATCH_SOURCE="records")
PHASE_B_ROWS = dict(PHASE_B, MANIMS_PATCH_SOURCE="rows")
# The reference (tests/phase_a) makes its fill borders on the CPU, so that it
# shares no kernel with the engine, whose border stage it would use.
PHASE_A = dict(MANIMS_BORDER_GENERATOR="cpu")


def _shapes():
    circle = Circle(radius=1.2, fill_color=BLUE, fill_opacity=.6, stroke_color=RED, stroke_width=6,
                    fill_border_width=3).shift([-3, 0, 0])
    text = Text("program", font_size=56, color=YELLOW).shift([1.5, 1.5, 0])
    square = Square(side_length=1.5, fill_color=GREEN, fill_opacity=.9, stroke_color=BLUE, stroke_width=10,
                    fill_border_width=3).shift([2, -1.5, 0])
    return VGroup(circle, text, square)


CASES = {
    "rotate": lambda g: [Rotate(g, angle=2.0)],
    "rotate_axis": lambda g: [Rotate(g[0], angle=1.0, axis=UP + RIGHT), Rotating(g[2], angle=3.0, axis=UP)],
    "vfade": lambda g: [VFadeIn(g[0]), VFadeOut(g[1]), VFadeIn(g[2])],
    "show_creation": lambda g: [ShowCreation(g)],
    "uncreate": lambda g: [Uncreate(g[1])],
    "write": lambda g: [Write(g[1]), DrawBorderThenFill(g[0])],
    "flash": lambda g: [ShowPassingFlash(g[0].copy().set_stroke(YELLOW, 8), time_width=.5)],
}
ALPHAS = (0.0, .11, .3, .5, .62, .8, .97, 1.0)


def _strokes():
    """Paths without fill, as an episode's axes, curves and dashed lines
    are (the dashes' set_opacity gives them a fill, of no area), beside a
    filled square and a word."""
    axes = VGroup(Line([-4, -2.5, 0], [4, -2.5, 0], stroke_width=3),
                  Line([-4, -2.5, 0], [-4, 2, 0], stroke_width=3),
                  *(Line([x, -2.65, 0], [x, -2.35, 0], stroke_width=2) for x in (-2, 0, 2)))
    curve = FunctionGraph(lambda x: .3 * x * x - 1.5, x_range=(-2.5, 2.5, .25), color=YELLOW, stroke_width=5)
    dashed = DashedLine([-3.5, 1.4, 0], [2, 1.4, 0], color=BLUE).set_opacity(.5)
    ring = Circle(radius=.8, stroke_color=RED, stroke_width=6).shift([2.8, -.4, 0])
    square = Square(side_length=1.2, fill_color=GREEN, fill_opacity=.9, stroke_color=BLUE, stroke_width=6,
                    fill_border_width=3).shift([-2.6, .2, 0])
    word = Text("stroke", font_size=40, color=YELLOW).shift([0, 2.5, 0])
    return VGroup(axes, curve, dashed, ring, square, word)


# Plays of the strokes, then ones that mix in filled members. A gradient
# writes the fill colours too, unseen, which a stroke's program never reads.
# Two animations of one member in a play keep the CPU path (programs.admits):
# a program recorded after the other's write would hide it.
STROKE_CASES = {
    "create": lambda g: [ShowCreation(VGroup(g[0], g[1], g[2]))],
    "uncreate": lambda g: [Uncreate(g[1])],
    "vfade": lambda g: [VFadeIn(g[3]), VFadeOut(g[2])],
    "rotate": lambda g: [Rotate(g[3], angle=2.0), Rotating(g[1], angle=1.0, axis=UP)],
    "rotate_dashes": lambda g: [Rotate(VGroup(g[3], g[2]), angle=2.0)],
    "transform": lambda g: [Transform(g[1], FunctionGraph(lambda x: 1 - .2 * x * x, x_range=(-3, 2, .25),
                                                          color=BLUE, stroke_width=3)),
                            FadeIn(g[2], shift=DOWN), FadeOut(g[0])],
    "write": lambda g: [Write(g[3]), DrawBorderThenFill(g[1])],
    "flash": lambda g: [ShowPassingFlash(g[3].copy().set_stroke(YELLOW, 8), time_width=.5)],
    "gradient": lambda g: [ShowCreation(g[1].set_stroke(width=[2, 10, 3]).set_color([RED, YELLOW, GREEN])),
                           VFadeIn(g[3].set_color([RED, BLUE]))],
    "fade_create": lambda g: [VFadeIn(g[1]), ShowCreation(g[1])],
}
MIXED_CASES = {
    "create_mixed": lambda g: [ShowCreation(VGroup(g[0], g[4])), FadeIn(g[5])],
    "rotate_mixed": lambda g: [Rotate(VGroup(g[3], g[4]), angle=1.5), VFadeOut(g[5])],
    "transform_mixed": lambda g: [Transform(VGroup(g[1], g[4]), VGroup(g[1].copy().shift(UP), g[4].copy().shift(DOWN)))],
    "write_mixed": lambda g: [Write(VGroup(g[1], g[4], g[5]))],
    "draw_mixed": lambda g: [DrawBorderThenFill(VGroup(g[1], g[4]), lag_ratio=.3)],
    "fill_create": lambda g: [Transform(g[3], g[3].copy().set_fill(BLUE, 1)), ShowCreation(g[3])],
    "transform_twice": lambda g: [Transform(VGroup(g[1], g[3], g[4]), VGroup(g[1], g[3], g[4]).copy().shift(UP)),
                                  Transform(g[3], g[3].copy().set_stroke(BLUE, 12))],
}
STROKE_ALPHAS = (0.0, .07, .19, .3, .42, .5, .63, .77, .91, 1.0)


def _state(mobject):
    """What the ledger compares, plus the derived-column flags."""
    return [([sm._data[k].tobytes() for k in sm._data.dtype.names if k not in DERIVED_DATA_KEYS],
             sorted((k, np.asarray(v).tobytes()) for k, v in sm.uniforms.items()),
             sm.needs_new_unit_normal, sm.needs_new_joint_angles) for sm in mobject.get_family()]


def _play(name, mode, frames=None, render=None, *, cases=CASES, shapes=_shapes, env=PHASE_B, alphas=ALPHAS,
          renderer="triangles", begun=None, interpolated=None, inspect=None):
    """Run a case under a mode, serialized for ``renderer`` ("phase_a" is
    the reference's); ``render(header, payload)`` per frame when given,
    ``begun(group)`` once every animation has begun, ``interpolated(group)``
    after each frame's interpolation and ``inspect(group, header)`` after
    its serialization too."""
    with patch.dict(os.environ, **env, MANIMS_PROGRAMS=mode):
        group = shapes()
        anims = cases[name](group)
        # A case's own mobject is drawn beside the group unless it only
        # gathers the group's members.
        drawn = set(map(id, group.get_family()))
        extra = [a.mobject for a in anims if not drawn.issuperset(map(id, a.mobject.family_members_with_points()))]
        scene, wire = build_scene(group, *extra, resolution=(480, 270), samples=4), phase_a.GeometryCache()
        for anim in anims:
            anim.begin()
        if begun is not None:
            begun(group)
        kinds, out = set(), []
        for alpha in alphas:
            for anim in anims:
                anim.interpolate(alpha)
            if interpolated is not None:
                interpolated(group)
            header, payload = parse_geometry_message(phase_a.serialize_scene(scene, wire, renderer=renderer))
            kinds.update(b["program"]["kind"] for b in header["batches"] if "program" in b)
            if inspect is not None:
                inspect(group, header)
            if render is not None:
                out.append(render(header, payload))
        for anim in anims:
            anim.finish()
        return _state(group), kinds, out


def _play_strokes(name, mode, render=None, **options):
    """A stroke or mixed case, at ten alphas."""
    return _play(name, mode, render=render, cases={**STROKE_CASES, **MIXED_CASES}, shapes=_strokes,
                 alphas=STROKE_ALPHAS, **options)


SURVEY_ALPHAS = (.05, .3, .6, .97)


def _play_survey(mode, render=None, inspect=None):
    """PriceDiscovery's survey (3.a, found by B6, docs/phase_b4_plan.md):
    grey rays fading in, lagged, beside a dashed pick whose updater
    rebuilds its DashedLine with become() every frame. FadeIn's starting
    and target copies carry the updater, and Animation.update_mobjects runs
    it on them each frame, as a scene's frame does before the
    interpolation, so the blends' sources are rows become() wrote after the
    begin: a fresh DashedLine's, base points not yet written. The pick's
    set_opacity fills the dashes too (a patch program each). Returns the
    rendered frames and the program (pipeline, kind) pairs sent."""
    with patch.dict(os.environ, **PHASE_B, MANIMS_PROGRAMS=mode):
        hub, end = np.array([2.5, -1.5, 0]), np.array([-3.5, -.5, 0])
        rays = VGroup(*(Line(hub, [3 * np.cos(t) - 1, 3 * np.sin(t), 0]).set_stroke(GREY, width=2, opacity=.5)
                        for t in np.linspace(.3, 2.8, 9)))
        pick = VGroup(DashedLine(hub, end, color=PINK, stroke_width=2.5),
                      Dot(hub, radius=.05, color=PINK)).set_opacity(.9)
        pick.add_updater(lambda m: m[0].become(DashedLine(hub, end, color=PINK, stroke_width=2.5).set_opacity(.9)))
        scene, wire = build_scene(rays, pick, resolution=(480, 270), samples=4), GeometryCache()
        play = LaggedStart(*(FadeIn(ray) for ray in rays), FadeIn(pick), lag_ratio=.03)
        play.begin()
        kinds, out, last = set(), [], 0.0
        for alpha in SURVEY_ALPHAS:
            play.update_mobjects(alpha - last)
            play.interpolate(alpha)
            last = alpha
            header, payload = parse_geometry_message(serialize_scene(scene, wire, renderer="triangles"))
            kinds.update((b["pipeline"], b["program"]["kind"]) for b in header["batches"] if "program" in b)
            if inspect is not None:
                inspect(header, payload)
            if render is not None:
                out.append(render(header, payload))
        play.finish()
        return out, kinds


class RowPrograms(unittest.TestCase):
    """Each program's CPU evaluation is the CPU path's own arithmetic."""

    def test_partial_program_writes_what_pointwise_become_partial_writes(self):
        for a, b in ((0, .37), (0, 1), (.2, .9), (.45, .45), (0, 0)):
            mob, source = Circle(), Circle()
            for each in (mob, source):
                each.get_joint_angles()
                each.get_unit_normal()
            expected = Circle()
            expected.get_joint_angles()
            expected.pointwise_become_partial(source, a, b)
            self.assertTrue(mob.partial_program(source, a, b, defer=True))
            self.assertEqual(mob._program["kind"], "partial")
            self.assertEqual(mob.data.tobytes(), expected.data.tobytes(), (a, b))
            self.assertFalse(mob.needs_new_unit_normal)
        points, i1, i4 = partial_points(Circle().get_points(), 8, .3, .6)
        self.assertEqual((i1, i4), (4, 11))
        self.assertTrue(np.all(points[:i1] == points[i1]) and np.all(points[i4:] == points[i4 - 1]))

    def test_paint_program_writes_what_set_opacity_writes(self):
        mob, source = Circle(fill_opacity=.6, stroke_width=4), Circle(fill_opacity=.6, stroke_width=4)
        expected = Circle(fill_opacity=.6, stroke_width=4)
        expected.set_stroke(opacity=.25)
        expected.set_fill(opacity=.125)
        self.assertTrue(mob.paint_program(source, .25, .125, defer=True))
        self.assertEqual(mob.data["stroke_rgba"].tobytes(), expected.data["stroke_rgba"].tobytes())
        self.assertEqual(mob.data["fill_rgba"].tobytes(), expected.data["fill_rgba"].tobytes())

    def test_affine_program_writes_what_rotate_writes(self):
        for about_point in (None, np.array([.3, -.2, .1])):
            mob, source = Square().shift([1, .5, 0]), Square().shift([1, .5, 0])
            expected = Square().shift([1, .5, 0])
            rot_matrix_T = rotation_matrix_transpose(.7, UP + RIGHT)
            expected.rotate(.7, UP + RIGHT, about_point=about_point, about_edge=None)
            self.assertTrue(mob.affine_program(source, rot_matrix_T, about_point, defer=True))
            self.assertEqual(len(mob._program["scalars"]), 16)
            self.assertEqual(mob.data["point"].tobytes(), expected.data["point"].tobytes())
            self.assertTrue(mob.needs_new_unit_normal)
            matrix = np.asarray(mob._program["scalars"]).reshape(4, 4).T   # column-major on the wire
            points = source.get_points()
            mapped = (matrix[:3, :3] @ points.T).T + matrix[:3, 3]
            np.testing.assert_allclose(mapped, expected.get_points(), atol=1e-6)

    def test_a_cpu_write_supersedes_a_pending_program(self):
        mob, source = Circle(fill_opacity=.5), Circle(fill_opacity=.5)
        mob.partial_program(source, 0, .4, defer=True)
        count = []
        original = Mobject._materialize_program
        with patch.object(Mobject, "_materialize_program", lambda self: (count.append(1), original(self))):
            mob.set_fill(opacity=.9)   # reads (materializes), writes, and drops the program
        self.assertEqual(count, [1])
        self.assertNotIn("_program", mob.__dict__)
        expected = Circle(fill_opacity=.5)
        expected.get_joint_angles()
        expected.pointwise_become_partial(source, 0, .4)
        expected.set_fill(opacity=.9)
        self.assertEqual(mob.data["point"].tobytes(), expected.data["point"].tobytes())
        self.assertEqual(mob.data["fill_rgba"].tobytes(), expected.data["fill_rgba"].tobytes())

    def test_wire_scalars_and_validation(self):
        self.assertEqual(programs_geometry.wire_scalars("partial", [0, .37], 17), [0.0, 0.0, 2.0, 0.96, 0.0])
        self.assertEqual(programs_geometry.wire_scalars("partial", [0, 1], 17), [0.0, 0.0, 7.0, 1.0, 1.0])
        self.assertEqual(programs_geometry.wire_scalars("paint", [.5, .25], 17), [.5, .25])
        good = {"kind": "partial", "sources": ["0" * 32], "scalars": [0, 0, 2, .96, 0], "rows": 17, "channels": 17}
        programs_geometry.validate_program(good)
        for bad in ({**good, "scalars": [0, 0, 9, .5, 0]}, {**good, "scalars": [0, 0, 2, 1.5, 0]},
                    {**good, "scalars": [0, 0, 2, .5, 2]}, {**good, "channels": 10},
                    {**good, "kind": "affine"}, {"kind": "paint", "sources": ["0" * 32], "scalars": [1], "rows": 3, "channels": 17}):
            with self.assertRaises(ValueError, msg=str(bad)):
                programs_geometry.validate_program(bad)


class ProgramSources(unittest.TestCase):
    """What a program's draws are decided from: its sources' rows."""

    def rows(self, mobject):
        mobject.get_shader_data()
        return programs_geometry.pack_rows(mobject)

    def test_a_stroke_is_one_source_s_width_and_another_s_opacity(self):
        # The piece Transform adds to match a longer target: width 4 and
        # opacity 0 at the start, width 0 and opacity 1 at the end, a
        # stroke at every alpha between.
        start = Square(stroke_color=BLUE, stroke_width=4, fill_opacity=.5).set_stroke(opacity=0)
        end = Square(stroke_color=BLUE, stroke_width=0, fill_opacity=.5)
        self.assertTrue(programs_geometry.ProgramRecipe([self.rows(start), self.rows(end)]).has_stroke)
        self.assertFalse(programs_geometry.ProgramRecipe([self.rows(end), self.rows(end)]).has_stroke)
        self.assertFalse(programs_geometry.ProgramRecipe([self.rows(start), self.rows(start)]).has_stroke)

    def test_a_blend_s_endpoints_are_based_on_the_blend_s_own_subpaths(self):
        # Two contours against one of as many rows: the blended path has
        # one subpath, so every row fans from its first point, which the
        # lerp of the endpoints' base rows must then be.
        ring = Annulus(inner_radius=1, outer_radius=2, fill_opacity=1)
        disc = Circle(radius=2, fill_opacity=1)
        disc.insert_n_curves(ring.get_num_curves() - disc.get_num_curves())   # split, no null curves
        first, second = self.rows(ring), self.rows(disc)
        self.assertEqual(first.shape, second.shape)
        self.assertFalse((first[0::2, 13:16] == first[0, :3]).all())      # the ring's own: two subpaths
        based = programs_geometry.blend_sources(first, second)
        for rows in based:
            np.testing.assert_array_equal(rows[0::2, 13:16], np.broadcast_to(rows[0, :3], (len(rows[0::2]), 3)))
            np.testing.assert_array_equal(rows[1::2], (first if rows is based[0] else second)[1::2])
        # Endpoints that break at the same curves are returned as they are.
        other = ring.copy().shift(RIGHT)
        same = programs_geometry.blend_sources(first, self.rows(other))
        self.assertIs(same[0], first)

    def test_a_blend_breaks_where_one_endpoint_alone_breaks(self):
        # Both rest a handle on its anchor at the third curve, and only one
        # goes elsewhere from there: so does every path between the two.
        two = [[0, 0], [1, 1], [2, 0], [1, -1], [0, 0], [0, 0], [4, 0], [5, 1], [6, 0], [5, -1], [4, 0]]
        one = [[0, 3], [1, 4], [2, 3], [3, 4], [4, 3], [4, 3], [4, 3], [5, 4], [6, 3], [3, 1], [0, 3]]
        two, one = (np.column_stack((points, np.zeros(len(points)))) for points in (two, one))

        def rows(points):
            return self.rows(VMobject(fill_opacity=1).set_points(points))
        self.assertEqual([len(np.unique(rows(points)[0::2, 13:16], axis=0)) for points in (two, one)], [2, 1])
        for ends in ((two, one), (one, two)):
            based = programs_geometry.blend_sources(*(rows(points) for points in ends))
            for alpha in (.25, .5):
                between = rows((1 - alpha) * ends[0] + alpha * ends[1])
                np.testing.assert_allclose((1 - alpha) * based[0][0::2, 13:16] + alpha * based[1][0::2, 13:16],
                                           between[0::2, 13:16], atol=1e-6)

    def test_a_blend_breaks_where_its_own_rows_do(self):
        # Every way a curve of the one end meets one of the other: (handle,
        # next anchor) from its anchor. A subpath ends where the handle is at
        # rest in both and the next anchor is elsewhere in either; one a
        # hair away is not.
        curves = {"moving": ([.5, 1, 0], [1, .5, 0]), "moving up": ([0, 1, 0], [0, 2, 0]), "null": ([0, 0, 0], [0, 0, 0]),
                  "a hair": ([0, 0, 0], [5e-5, 0, 0]), "across": ([0, 0, 0], [2, 0, 0]), "up": ([0, 0, 0], [0, 3, 0])}

        def path(names, corner):
            """Each named curve from a corner of its own, and one to the next's."""
            points = []
            for index, name in enumerate(names):
                start = np.array([index % 7, index % 5, 0.]) + corner
                handle, end = (start + step for step in curves[name])
                points += [start, handle, end, end + [.25, .75, 0]]
            return np.array([*points, corner])

        def rows(points):
            return self.rows(VMobject(fill_opacity=1).set_points(points))
        pairs = list(itertools.product(curves, repeat=2))
        ends = [path(names, corner) for names, corner in zip(zip(*pairs), ([0, 0, 0], [.5, 8, 0]))]
        based = programs_geometry.blend_sources(*map(rows, ends))
        for alpha in (.25, .5):
            between = rows((1 - alpha) * ends[0] + alpha * ends[1])
            self.assertEqual(len(np.unique(between[0::2, 13:16], axis=0)), 1 + 4 * 4 - 2 * 2, "subpaths")
            np.testing.assert_allclose((1 - alpha) * based[0][0::2, 13:16] + alpha * based[1][0::2, 13:16],
                                       between[0::2, 13:16], atol=2e-6)

    def test_every_animation_readies_its_sources(self):
        # A program is drawn from its sources' joint angles, unit normals and
        # base points, which nothing refreshes on the rows it stands for.
        def paths():
            return VGroup(Square(fill_opacity=1), Line([-1, 0, 0], [1, 1, 0])).shift(UP)

        plays = (ShowCreation, Uncreate, ShowPassingFlash, DrawBorderThenFill, Write, VFadeIn, VFadeOut, FadeIn,
                 lambda m: Transform(m, paths().scale(2)), lambda m: Rotate(m, angle=1.0))
        for play in plays:
            with patch.dict(os.environ, MANIMS_PROGRAMS="gpu"):
                animation = play(paths())
                with self.subTest(play=type(animation).__name__):
                    animation.begin()
                    sources = [sm for _, *ends in animation.families for sm in ends if sm.has_points()]
                    self.assertGreaterEqual(len(sources), 2)
                    for source in sources:
                        self.assertFalse(source.needs_new_joint_angles or source.needs_new_unit_normal)
                        self.assertTrue((source._data["base_normal"][0::2] == source._data["point"][0]).all())
                    animation.finish()

    def test_a_target_in_the_middle_of_a_turn_is_readied(self):
        # The turn's program leaves the joint angles right and the normal to
        # the next read, and the target itself is the blend's source.
        with patch.dict(os.environ, MANIMS_PROGRAMS="gpu"):
            target = Square()
            turn, blend = Rotate(target, angle=1.0, axis=UP), Transform(Square(), target)
            turn.begin()
            turn.interpolate(1.0)
            self.assertEqual((target.needs_new_joint_angles, target.needs_new_unit_normal), (False, True))
            blend.begin()
            self.assertIs(blend.target_copy, target)
            np.testing.assert_allclose(target._data["base_normal"][1], [np.sin(1), 0, np.cos(1)], atol=1e-6)
            for play in (turn, blend):
                play.finish()

    def test_fade_transform_readies_its_ends_as_sources(self):
        # Its ghosts are stretched after Animation.begin, and the blend, the
        # GPU's or the CPU's, draws from the ends' joint angles and unit
        # normals: left stale, the CPU's drew no stroke from its second frame.
        for mode in ("off", "gpu"):
            with self.subTest(mode=mode), patch.dict(os.environ, {"MANIMS_PROGRAMS": mode}):
                animation = FadeTransform(Square(fill_opacity=1, color=BLUE).shift(3 * RIGHT),
                                          Circle(fill_opacity=1, color=RED).scale(2))
                animation.begin()
                for end in (animation.starting_mobject, animation.ending_mobject):
                    for member in end.family_members_with_points():
                        self.assertFalse(member.needs_new_joint_angles)
                        self.assertFalse(member.needs_new_unit_normal)
                        np.testing.assert_array_equal(
                            member._data["base_normal"][0::2],
                            np.broadcast_to(member._data["point"][0], (len(member._data[0::2]), 3)))
                for alpha in (.3, .6):   # each frame's read must leave the next as right
                    animation.interpolate(alpha)
                    for member in animation.mobject.family_members_with_points():
                        normal = member.get_shader_data()["base_normal"][1]
                        np.testing.assert_allclose(np.abs(normal), [0, 0, 1], atol=1e-6)


class LibraryAnimations(unittest.TestCase):
    def test_every_case_ends_in_the_same_state_in_every_mode(self):
        for name in CASES:
            with self.subTest(case=name):
                off, off_kinds, _ = _play(name, "off")
                self.assertEqual(off_kinds, set())
                for mode in ("shadow", "gpu"):
                    state, kinds, _ = _play(name, mode)
                    self.assertEqual(state, off, (name, mode))
                    self.assertTrue(kinds, (name, mode))

    def test_gpu_frames_read_no_rows(self):
        for name in ("rotate", "vfade", "show_creation", "flash"):
            with patch.object(Mobject, "_materialize_program", side_effect=AssertionError(f"{name} read rows mid-play")):
                with patch.dict(os.environ, **PHASE_B, MANIMS_PROGRAMS="gpu"):
                    group = _shapes()
                    anims = CASES[name](group)
                    extra = [a.mobject for a in anims if a.mobject not in group.get_family()]
                    scene, wire = build_scene(group, *extra, resolution=(480, 270), samples=4), GeometryCache()
                    for anim in anims:
                        anim.begin()
                    for alpha in ALPHAS:
                        for anim in anims:
                            anim.interpolate(alpha)
                        serialize_scene(scene, wire, renderer="triangles")
            for anim in anims:
                anim.finish()

    def test_updaters_and_composition_keep_the_cpu_path(self):
        with patch.dict(os.environ, **PHASE_B, MANIMS_PROGRAMS="gpu"):
            live = Circle(fill_opacity=.5)
            live.add_updater(lambda m, dt: None)
            fade = VFadeIn(live)
            fade.begin()
            fade.interpolate(.5)
            self.assertNotIn("_program", live.__dict__, "an updater on the family keeps the fade on the CPU")
            fade.finish()
            # A fade on top of a transform in one play: the transform's blend is
            # materialized and the opacity applied to its rows, as the CPU does.
            mob, target = Circle(fill_opacity=.5).shift([-1, 0, 0]), Square(fill_opacity=.5).shift([1, 0, 0])
            anims = [Transform(mob, target), VFadeIn(mob)]
            for anim in anims:
                anim.begin()
            for anim in anims:
                anim.interpolate(.5)
            self.assertNotIn("_program", mob.__dict__)
            with patch.dict(os.environ, MANIMS_PROGRAMS="off"):
                expected, expected_target = Circle(fill_opacity=.5).shift([-1, 0, 0]), Square(fill_opacity=.5).shift([1, 0, 0])
                reference = [Transform(expected, expected_target), VFadeIn(expected)]
                for anim in reference:
                    anim.begin()
                for anim in reference:
                    anim.interpolate(.5)
            self.assertEqual(mob.data["point"].tobytes(), expected.data["point"].tobytes())
            self.assertEqual(mob.data["fill_rgba"].tobytes(), expected.data["fill_rgba"].tobytes())
            for anim in anims + reference:
                anim.finish()

    def test_a_second_writer_keeps_the_cpu_path(self):
        # Two animations of one member in a play, whichever runs first: a
        # program recorded after the other's write would be drawn from its
        # own sources' rows and hide that write (a fill, an opacity), so
        # once the member is not as the animation left it the frame is
        # the CPU's (programs.admits), with the same rows as programs off.
        plays = (lambda ring: [Transform(ring, ring.copy().set_fill(BLUE, 1)), ShowCreation(ring)],
                 lambda ring: [ShowCreation(ring), Transform(ring, ring.copy().set_fill(BLUE, 1))],
                 lambda ring: [VFadeIn(ring), ShowCreation(ring)],
                 lambda ring: [ShowCreation(ring), VFadeIn(ring)],
                 lambda ring: [Transform(ring, ring.copy().set_stroke(BLUE, 12)), DrawBorderThenFill(ring)],
                 lambda ring: [DrawBorderThenFill(ring), Transform(ring, ring.copy().set_stroke(BLUE, 12))],
                 lambda ring: [Transform(ring, ring.copy().set_stroke(BLUE, 12)), FadeTransform(ring, Square())],
                 lambda ring: [FadeTransform(ring, Square()), Transform(ring, ring.copy().set_stroke(BLUE, 12))],
                 lambda ring: [Transform(ring, ring.copy().shift(UP)), Rotate(ring, angle=1.0)])

        def frames(play, mode):
            with patch.dict(os.environ, **PHASE_B, MANIMS_PROGRAMS=mode):
                ring = Circle(radius=1.2, stroke_color=RED, stroke_width=6)
                anims = play(ring)
                for anim in anims:
                    anim.begin()
                seen = []
                for alpha in ALPHAS:
                    for anim in anims:
                        anim.interpolate(alpha)
                    seen.append(("_program" in ring.__dict__, _state(ring)))
                for anim in anims:
                    anim.finish()
                return seen

        for index, play in enumerate(plays):
            off = frames(play, "off")
            for mode in ("shadow", "gpu"):
                with self.subTest(play=index, mode=mode):
                    self.assertEqual(frames(play, mode), off)

    def test_a_write_between_two_plays_is_no_second_writer(self):
        # It is where the second play starts, whose begin drops the notes of
        # the first.
        with patch.dict(os.environ, **PHASE_B, MANIMS_PROGRAMS="gpu"):
            path = Circle()
            play = ShowCreation(path)
            play.begin()
            play.finish()
            path.shift(UP)
            play.begin()
            self.assertIn("_program", path.__dict__)
            play.finish()

    def test_program_sources_carry_their_base_points(self):
        # Every row kernel takes a source's even base_normal rows to be its
        # first point, as the CPU path's read (get_shader_data) writes it;
        # a source become() rebuilt after the begin must be sent so too,
        # or the patch fill fans each dash out to the stale base point.
        sent = []

        def inspect(header, payload):
            for ref in header.get("program_data", {}).values():
                rows = np.frombuffer(payload[ref["offset"]:ref["offset"] + ref["nbytes"]], dtype="<f4")
                sent.append(rows.reshape(-1, programs_geometry.ROW_FLOATS))

        _, kinds = _play_survey("gpu", inspect=inspect)
        self.assertLessEqual({("patch", "blend"), ("stroke", "blend")}, kinds)
        self.assertTrue(sent)
        for rows in sent:
            np.testing.assert_array_equal(rows[0::2, 13:16], np.broadcast_to(rows[0, :3], rows[0::2, :3].shape))

    def test_an_arc_transform_keeps_the_cpu_path(self):
        with patch.dict(os.environ, **PHASE_B, MANIMS_PROGRAMS="gpu"):
            mob = Circle()
            anim = Transform(mob, Square(), path_arc=1.0)
            anim.begin()
            anim.interpolate(.5)
            self.assertNotIn("_program", mob.__dict__)
            anim.finish()

    def test_a_surface_keeps_the_cpu_path(self):
        # Only a path can be cut or turned by a program: a surface's
        # ShowCreation is the CPU's, and so is every member of a Rotate that
        # turns one, which is all or nothing.
        def frames(mode):
            with patch.dict(os.environ, **PHASE_B, MANIMS_PROGRAMS=mode):
                shown, turned = Sphere(resolution=(9, 5)), Group(Square(), Sphere(resolution=(9, 5)))
                anims, members, seen = [ShowCreation(shown), Rotate(turned, angle=1.0, axis=UP)], (shown, *turned), []
                for anim in anims:
                    anim.begin()
                for alpha in ALPHAS:
                    for anim in anims:
                        anim.interpolate(alpha)
                    self.assertFalse(any(sm._program is not None for sm in members), (mode, alpha))
                    seen.append([sm.data["point"].tobytes() for sm in members])
                for anim in anims:
                    anim.finish()
                return seen

        self.assertEqual(frames("gpu"), frames("off"))


class LibraryWire(unittest.TestCase):
    def test_each_case_sends_its_kind(self):
        expected = {"rotate": {"affine"}, "vfade": {"paint"}, "show_creation": {"partial"},
                    "write": {"partial", "blend"}, "flash": {"partial"}}
        for name, kinds in expected.items():
            _, seen, _ = _play(name, "gpu")
            self.assertEqual(seen, kinds, name)


# What each of the stroke and mixed cases sends. A member two animations
# write sends nothing.
STROKE_KINDS = {"create": {"partial"}, "uncreate": {"partial"}, "vfade": {"paint"}, "rotate": {"affine"},
                "rotate_dashes": {"affine"}, "transform": {"blend"}, "write": {"partial", "blend"},
                "flash": {"partial"}, "gradient": {"partial", "paint"}, "fade_create": set(),
                "create_mixed": {"partial", "blend"}, "rotate_mixed": {"affine", "paint"},
                "transform_mixed": {"blend"}, "write_mixed": {"partial", "blend"},
                "draw_mixed": {"partial", "blend"}, "fill_create": set(), "transform_twice": {"blend"}}
# Those where no path a program draws has a fill (the dashes have one).
WITHOUT_FILL = {"uncreate", "rotate", "write", "flash", "gradient", "fade_create", "fill_create"}
# How many times a play's begins read rows: a Transform's compares those its
# own first frame recorded with its ends', to lock what does not move, once a
# member of the family (a dash each), and a second animation of a member
# takes its joint angles from the points the first's begin recorded.
BEGIN_READS = {"transform": 63, "create_mixed": 7, "transform_mixed": 3, "transform_twice": 5,
               "fade_create": 1, "fill_create": 1}
# And its frames: a write's index transition writes the outline's rows over
# the border phase's program (set_data), once a member, and a member two
# animations write goes to the CPU path from the program the second's begin
# recorded.
STROKE_READS = {"write": 2, "write_mixed": 8, "draw_mixed": 2, "fade_create": 1, "fill_create": 1}


def _filled(mobject):
    return mobject.has_points() and bool(np.any(mobject._data["fill_rgba"][:, 3]))


class StrokePrograms(unittest.TestCase):
    """The stroke and mixed cases: what each sends, which members another
    writer keeps on the CPU path, and what a reader finds in the middle of
    the play."""

    def test_every_case_ends_in_the_cpu_paths_state(self):
        for name, kinds in STROKE_KINDS.items():
            with self.subTest(case=name):
                off, off_kinds, _ = _play_strokes(name, "off")
                self.assertEqual(off_kinds, set())
                for mode in ("shadow", "gpu"):
                    state, seen, _ = _play_strokes(name, mode)
                    self.assertEqual(state, off, mode)
                    self.assertEqual(seen, kinds, mode)

    def test_a_program_draws_a_fill_only_where_a_source_has_one(self):
        # A path without fill is its program's stroke alone, a filled one a
        # patch too.
        def inspect(group, header):
            drawn = [batch["pipeline"] for batch in header["batches"] if "program" in batch]
            self.assertLessEqual(set(drawn), {"patch", "stroke"})
            filled = [sm for sm in group.get_family()
                      if sm._program is not None and any(map(_filled, sm._program["sources"]))]
            self.assertEqual(drawn.count("patch"), len(filled))
            patches.append(len(filled))

        for name in STROKE_KINDS:
            with self.subTest(case=name):
                patches = []
                _play_strokes(name, "gpu", inspect=inspect)
                self.assertEqual(any(patches), name not in WITHOUT_FILL)

    def test_every_frame_reads_as_the_cpu_path_writes_it(self):
        # What an updater or another animation reads in the middle of a play
        # that programs draw: the rows, evaluated for the read, and the row a
        # member without points keeps its style in, but the derived columns
        # of both, and the uniforms, as the animations leave them and as the
        # frame's own reads do.
        def frames(name, mode):
            seen = []

            def record(group, header=None):
                seen.append([([rows[k].tobytes() for rows in (sm.data, sm._data_defaults) for k in rows.dtype.names
                               if k not in DERIVED_DATA_KEYS],
                              sorted((k, np.asarray(v).tobytes()) for k, v in sm.uniforms.items()))
                             for sm in group.get_family()])
            _, kinds, _ = _play_strokes(name, mode, interpolated=record, inspect=record)
            return seen, kinds

        for name in STROKE_KINDS:
            with self.subTest(case=name):
                (off, _), (gpu, kinds) = frames(name, "off"), frames(name, "gpu")
                self.assertEqual(len(gpu), len(off))
                self.assertEqual([(frame, member) for frame, pair in enumerate(zip(gpu, off))
                                  for member, (got, expected) in enumerate(zip(*pair)) if got != expected], [])
                self.assertEqual(kinds, STROKE_KINDS[name], "read or not, the programs are what is drawn")

    def test_a_path_a_program_draws_has_the_cpu_paths_box(self):
        # What next_to and get_center find in the middle of a play, by the
        # first read of the box since its begin.
        plays = {"rotate": lambda m: Rotate(m, angle=2.0), "fade": VFadeIn,
                 "create": ShowCreation, "draw": DrawBorderThenFill,
                 "transform": lambda m: Transform(m, m.copy().scale(2).shift(UP))}
        for name, play in plays.items():
            for alpha in (.3, .7, 1.0):
                boxes = {}
                for mode in ("off", "shadow", "gpu"):
                    with patch.dict(os.environ, **PHASE_B, MANIMS_PROGRAMS=mode):
                        path = _strokes()[1].rotate(.4)   # its box moves as it turns
                        anim = play(path)
                        anim.begin()
                        anim.interpolate(alpha / 2)
                        anim.interpolate(alpha)
                        boxes[mode] = path.get_bounding_box().tolist()
                        self.assertEqual(path._program is not None, mode != "off")
                        anim.finish()
                self.assertEqual([boxes["shadow"], boxes["gpu"]], [boxes["off"]] * 2, (name, alpha))

    def test_only_the_member_another_animation_writes_leaves_the_gpu(self):
        # Member by member, as the revisions say: the ring, which a second
        # animation of the play writes, before this one or after it, is the
        # CPU path's, and those beside it stay programs. A Rotate is all or
        # nothing, and a fade's CPU path writes the whole family through its
        # group. What the CPU path draws is what it draws with programs off,
        # joint angles and refresh flags included, at every frame, as the
        # animations leave it and as the frame's reads do (but the base
        # points, which a read writes and the programs' sources already have).
        def trio(group):
            return VGroup(group[1], group[3], group[4])   # a curve, the ring, the filled square

        plays = {"create": lambda g: ShowCreation(trio(g), lag_ratio=0), "fade": lambda g: VFadeIn(trio(g)),
                 "draw": lambda g: DrawBorderThenFill(trio(g)),
                 "transform": lambda g: Transform(trio(g), trio(g).copy().shift(UP)),
                 "rotate": lambda g: Rotate(trio(g), angle=1.0)}
        cases = {(name, order): lambda g, play=play, order=order: [
                     play(g), Transform(g[3], g[3].copy().set_stroke(BLUE, 12))][::order]
                 for name, play in plays.items() for order in (1, -1)}

        def frames(case, mode):
            recorded, rows = [], []

            def record(group, header=None):
                recorded.append([sm._program is not None for sm in trio(group)])
                rows.append([(sm._data["joint_angle"].tobytes(), _state(sm)) for sm in trio(group)
                             if sm._program is None])
            state, _, _ = _play(case, mode, cases=cases, shapes=_strokes, alphas=STROKE_ALPHAS,
                                interpolated=record, inspect=record)
            return recorded, rows, state

        for case in cases:
            with self.subTest(play=case[0], order=case[1]):
                _, off_rows, off_state = frames(case, "off")
                recorded, rows, state = frames(case, "gpu")
                beside = case[0] not in ("rotate", "fade")
                self.assertEqual(recorded, [[beside, False, beside]] * (2 * len(STROKE_ALPHAS)))
                self.assertTrue(rows == ([[frame[1]] for frame in off_rows] if beside else off_rows))
                self.assertTrue(state == off_state)

    def test_stroke_frames_read_no_rows(self):
        # But where BEGIN_READS and STROKE_READS say. The play's end reads
        # them all (finish).
        original = Mobject._materialize_program
        for name in STROKE_KINDS:
            with self.subTest(case=name):
                reads, begins, seen = [], [], []
                with patch.object(Mobject, "_materialize_program", lambda mobject: (reads.append(mobject),
                                                                                    original(mobject))):
                    _play_strokes(name, "gpu", begun=lambda group: begins.append(len(reads)),
                                  inspect=lambda group, header: seen.append(len(reads)))
                self.assertEqual(begins, [BEGIN_READS.get(name, 0)])
                self.assertEqual(seen[-1] - begins[0], STROKE_READS.get(name, 0))

    def test_a_stream_sends_a_programs_scalars(self):
        # Format 8 (docs/phase_b4_plan.md, B4.8): past a play's first frame
        # a program run that holds its place is a scalars op, and what the
        # ops leave drawn is every program as a full frame has it.
        def drawn(header):
            return [batch.get("program") for batch in header["batches"]]

        with patch.dict(os.environ, **PHASE_B, MANIMS_PROGRAMS="gpu"):
            group, line = _strokes(), Line([3, 2, 0], [4, 1, 0], stroke_width=3)
            scene, wire = build_scene(group, line, resolution=(480, 270), samples=4), GeometryCache()
            wire.negotiate(True)
            arced = VGroup(group[1], line)
            anims = [*MIXED_CASES["create_mixed"](group), *STROKE_CASES["vfade"](group),
                     Transform(arced, arced.copy().shift(UP), path_arc=1.0)]
            for anim in anims:
                anim.begin()
            headers, shown = [], None
            for alpha in (.2, .4, .6):
                for anim in anims:
                    anim.interpolate(alpha)
                message = serialize_scene(scene, wire, renderer="triangles")
                headers.append(parse_geometry_message(message)[0])
                shown, _ = expand_delta(shown, message)
                full, _ = parse_geometry_message(serialize_scene(scene, GeometryCache(), renderer="triangles"))
                self.assertEqual(drawn(shown), drawn(full), alpha)
            for anim in anims:
                anim.finish()
        self.assertTrue(any("program" in batch for batch in headers[0]["batches"]))
        for header in headers[1:]:
            # The members the lag has not reached, or has finished, hold
            # their scalars; the curve's CPU path and the line's (an arc) are
            # spliced, and the programs drawn between the two are kept.
            self.assertTrue(header["scalars"])
            self.assertEqual([len(batches) for _, _, batches in header["splices"]], [1, 1])
            self.assertFalse(any("program" in batch for _, _, batches in header["splices"] for batch in batches))


def _keep_angles(*indices):
    def keep(group):
        for index in indices:
            for member in group[index].get_family():
                member.needs_new_joint_angles = False
    return keep


def _keep_normals(group):
    for dash in group[2].family_members_with_points():
        dash.data["base_normal"][1::2] = OUT


# The stroke cases whose pictures differ from the CPU path's by more than
# rounding, in a few pixels: the CPU path derives from each frame's rows what
# a program has from its source. A write's border phase begins with set_data,
# which flags the joint angles, so that frame's are read from the path already
# cut and the pen's tip turns towards nothing. A straight dash has no normal
# of its own, so a turned one's is up or down as rounding has it, and a flat
# stroke is drawn .0001 towards its normal. Each function leaves the CPU
# path's rows what the source has.
STROKE_DERIVED = {"write_mixed": _keep_angles(1, 4, 5), "draw_mixed": _keep_angles(1, 4),
                  "rotate_dashes": _keep_normals}


@unittest.skipUnless(os.environ.get("MANIMS_TEST_GPU") == "1", "GPU image comparison not requested")
class LibraryPixels(unittest.TestCase):
    """Every mode draws the same frames at the existing gate, and to the
    pixel where the arithmetic is the same (everything but the blends)."""

    @classmethod
    def setUpClass(cls):
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        cls.driver = WgpuRenderer()

    @classmethod
    def tearDownClass(cls):
        cls.driver.close()

    def render(self, header, payload):
        return np.asarray(self.driver.render(header, payload), dtype=int)

    def test_cases_match_the_cpu_path(self):
        exact = {"rotate", "rotate_axis", "vfade", "show_creation", "uncreate", "flash"}
        for name in CASES:
            with self.subTest(case=name):
                _, _, reference = _play(name, "off", render=self.render)
                # The programs against the records' CPU path, and the
                # viewer's Phase B (its paths that are not programs sent as
                # rows) against the same reference.
                for mode, env in (("shadow", PHASE_B), ("gpu", PHASE_B), ("gpu", PHASE_B_ROWS)):
                    source = env["MANIMS_PATCH_SOURCE"]
                    _, _, frames = _play(name, mode, render=self.render, env=env)
                    for alpha, frame, expected in zip(ALPHAS, frames, reference):
                        diff = np.abs(frame - expected)
                        self.assertLessEqual((diff.max(axis=2) > 24).mean(), .005, (name, mode, source, alpha))
                        if name in exact:
                            self.assertLessEqual(diff.max(), 1, (name, mode, source, alpha))

    def hold_strokes(self, stack, renderer, env):
        """The stroke and mixed cases under gpu, drawn by the engine under
        ``stack``, against ``renderer``'s picture of the CPU path under
        ``env``, at ten alphas: the gate, and to the pixel, blends included
        (a stroke's blend moves its points by float32 rounding at most), once
        a case of STROKE_DERIVED keeps on the CPU path what the program's
        source has."""
        def fills(group, header):   # the scene's square and word: the engine's patches, the reference's meshes
            self.assertEqual(any(batch["pipeline"] == "patch" for batch in header["batches"]), renderer != "phase_a")

        for name in STROKE_KINDS:
            with self.subTest(case=name):
                def cpu_path(**hooks):
                    return _play_strokes(name, "off", render=self.render, renderer=renderer, env=env, inspect=fills,
                                         **hooks)[2]

                _, kinds, frames = _play_strokes(name, "gpu", render=self.render, env=stack)
                self.assertEqual(kinds, STROKE_KINDS[name])
                reference = cpu_path()
                for alpha, frame, expected in zip(STROKE_ALPHAS, frames, reference):
                    self.assertLessEqual((np.abs(frame - expected).max(axis=2) > 24).mean(), .005, (name, alpha))
                if name in STROKE_DERIVED:
                    reference = cpu_path(interpolated=STROKE_DERIVED[name])
                # A turned dash's points are a rounding off one line, and a
                # patch fill counts the sliver between them, where a mesh has
                # no triangle: one of a pixel's sixteen samples, at half
                # opacity.
                limit = 8 if (name, renderer) == ("rotate_dashes", "phase_a") else 1
                for alpha, frame, expected in zip(STROKE_ALPHAS, frames, reference):
                    self.assertLessEqual(np.abs(frame - expected).max(), limit, (name, alpha))

    def test_stroke_cases_match_the_cpu_path(self):
        self.hold_strokes(PHASE_B, "triangles", PHASE_B)

    @requires_lyon
    def test_stroke_cases_match_phase_a(self):
        self.hold_strokes(PHASE_B_ROWS, "phase_a", PHASE_A)

    def test_a_shape_turned_inside_out(self):
        # It is drawn all the way (but flat, half way), and left as its points
        # reversed are drawn: a letter's outline, once turned, had lines from
        # one contour to the next.
        shapes = {"square": lambda: Square(fill_color=BLUE, fill_opacity=.6), "word": lambda: Text("B8g", font_size=200),
                  "ring": lambda: Annulus(inner_radius=.5, outer_radius=1.5, fill_color=GREEN, fill_opacity=.6)}
        for name, make in shapes.items():
            for mode in ("off", "gpu"):
                with self.subTest(shape=name, mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                    shape = make().set_stroke(YELLOW, 6)
                    scene, wire = build_scene(shape, resolution=(480, 270), samples=4), GeometryCache()

                    def still():
                        return self.render(*parse_geometry_message(serialize_scene(scene, wire)))
                    background = still()[0, 0]
                    turn = TurnInsideOut(shape, rate_func=lambda t: t)
                    turn.begin()
                    for alpha in (.2, .45, .55, .8, 1.0):
                        turn.interpolate(alpha)
                        last = still()
                        self.assertGreater((np.abs(last - background).max(axis=2) > 24).sum(), 200, alpha)
                    turn.finish()
                    after, scene.mobjects[0] = still(), make().set_stroke(YELLOW, 6).reverse_points()
                    for drawn in (last, after):
                        self.assertLessEqual((np.abs(drawn - still()).max(axis=2) > 24).sum(), 4)

    def test_sources_rebuilt_by_an_updater_match_the_cpu_path(self):
        # B6's PriceDiscovery 3.a plays: the dashes' blends drew a magenta
        # fan to the rebuilt sources' stale base point, 5.5% of this frame.
        reference, _ = _play_survey("off", render=self.render)
        frames, kinds = _play_survey("gpu", render=self.render)
        self.assertLessEqual({("patch", "blend"), ("stroke", "blend")}, kinds)
        for alpha, frame, expected in zip(SURVEY_ALPHAS, frames, reference):
            diff = np.abs(frame - expected)
            self.assertLessEqual((diff.max(axis=2) > 24).mean(), .005, alpha)


class PlaysAmongOthers(unittest.TestCase):
    """A play whose shape something else reads or writes while it plays: a
    label placed beside it, a colour set by another mobject's updater. The
    stack is the default one: a program must read, and end, as the CPU path
    does with programs off."""

    WRITTEN = {"transform": lambda m: Transform(m, m.copy().shift(UP)), "rotate": lambda m: Rotate(m, angle=1.0),
               "create": ShowCreation, "fade": VFadeIn}

    @staticmethod
    def frames(play, mode, between=lambda shape, alpha: None, alphas=(.2, .6, .8, .9, 1.0)):
        """What each frame draws and leaves: whether it is a program, the
        shape's rows, and its box; then the shape as the play leaves it."""
        with patch.dict(os.environ, MANIMS_PROGRAMS=mode):
            shape = Square(fill_opacity=1, fill_color=BLUE, stroke_color=YELLOW, stroke_width=4)
            group = VGroup(shape)
            anim = play(shape)
            anim.begin()
            drawn, rows, boxes = [], [], [group.get_bounding_box().tolist()]
            for alpha in alphas:
                between(shape, alpha)
                anim.interpolate(alpha)
                drawn.append(shape._program is not None)
                boxes.append([mob.get_bounding_box().tolist() for mob in (shape, group)])
                rows.append([shape.data[key].tolist() for key in ("point", "stroke_rgba", "stroke_width", "fill_rgba")])
            anim.finish()
            return drawn, rows, boxes, _state(shape), shape

    def test_a_write_in_the_middle_of_a_play_stays(self):
        def redden(shape, alpha):
            if alpha == .8:
                shape.set_fill(RED, 1)

        for name, play in self.WRITTEN.items():
            for mode in ("shadow", "gpu"):
                with self.subTest(play=name, mode=mode):
                    _, *off, plain = self.frames(play, "off", redden)
                    drawn, *seen, shape = self.frames(play, mode, redden)
                    self.assertEqual(seen, off)
                    # The programs' sources never hold the write, so from it
                    # on the frames are the CPU path's.
                    self.assertEqual(drawn, [True, True, False, False, False])
                    for mob in (plain, shape):
                        self.assertGreater(mob.data["fill_rgba"][0, 0], .9, "the red it was given")

    def test_a_change_that_writes_no_row_costs_one_frame(self):
        # What a ThreeDScene does to a shape it adds, between the begin of
        # the play that brings it and its first frame.
        def add(shape, alpha):
            if alpha == .2:
                shape.apply_depth_test()
                shape.set_flat_stroke(False)

        for name, play in self.WRITTEN.items():
            with self.subTest(play=name):
                drawn, *seen, _ = self.frames(play, "gpu", add)
                self.assertEqual(seen, list(self.frames(play, "off", add)[1:-1]))
                self.assertEqual(drawn, [False, True, True, True, True])

    def test_a_path_being_drawn_has_the_box_of_what_is_drawn(self):
        plays = dict(self.WRITTEN, uncreate=Uncreate, draw=DrawBorderThenFill,
                     flash=lambda m: ShowPassingFlash(m, time_width=.5))
        for name, play in plays.items():
            off = self.frames(play, "off")
            for mode in ("shadow", "gpu"):
                with self.subTest(play=name, mode=mode):
                    drawn, rows, boxes, state, shape = self.frames(play, mode)
                    self.assertTrue(any(drawn))
                    self.assertEqual((boxes, state), (off[2], off[3]))
        for mode in ("off", "gpu"):
            with self.subTest(mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                line = Line(3 * LEFT, 3 * RIGHT)
                anim = ShowCreation(line, rate_func=lambda t: t)
                anim.begin()
                for alpha in (.25, .5, .75, 1):
                    anim.interpolate(alpha)
                    self.assertAlmostEqual(line.get_right()[0], -3 + 6 * alpha, places=5)
                anim.finish()
                self.assertAlmostEqual(line.get_right()[0], 3, places=5)

    def test_a_surface_or_a_cloud_being_drawn_has_the_box_of_what_is_drawn(self):
        dots = PMobject()
        dots.set_points([[x, x * x, 0] for x in np.linspace(-2, 2, 40)])
        for shape in (Cone(resolution=(9, 5)), dots):
            with self.subTest(type(shape).__name__):
                anim = ShowCreation(shape)
                anim.begin()
                shape.get_bounding_box()
                for alpha in (.3, .6, 1.0):
                    anim.interpolate(alpha)
                    points = shape.data["point"]
                    np.testing.assert_allclose(shape.get_bounding_box()[[0, 2]],
                                               [points.min(axis=0), points.max(axis=0)], atol=1e-6)
                anim.finish()

    def test_a_turn_does_not_drift_when_its_box_is_read(self):
        # A label that follows the shape reads its box after every frame,
        # and the box it reads is the turned shape's.
        shapes = {"path": lambda: Polygon([0, 0, 0], [3, 0, 0], [0, 1, 0]), "surface": lambda: Cone(resolution=(9, 5)),
                  "dashes": lambda: DashedLine(ORIGIN, 2 * RIGHT)}
        for name, make in shapes.items():
            left = []
            for mode in ("off", "gpu"):
                for read in (False, True):
                    with patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                        shape = make()
                        anim = Rotate(shape, angle=PI, axis=UP)
                        anim.begin()
                        for alpha in (.1, .3, .5, .7, .9, 1):
                            anim.interpolate(alpha)
                            if read:
                                shape.get_center()
                        anim.finish()
                        # A dashed line's own group has no points and no
                        # normal, and is flagged for none in either mode.
                        left.append([(sm.data["point"].tobytes(), getattr(sm, "needs_new_unit_normal", None))
                                     for sm in shape.get_family()])
            self.assertEqual(left[1:], left[:1] * 3, name)

    def test_the_last_of_a_lagged_family_arrives(self):
        for lag_ratio in (0, .01, .05, .1, .2, 1 / 3, 1, 4 / 19):
            anim = Animation(Mobject(), lag_ratio=lag_ratio, rate_func=lambda t: t)
            for count in range(1, 60):
                self.assertEqual({anim.get_sub_alpha(1, index, count) for index in range(count)}, {1}, (lag_ratio, count))
        for count in (2, 9, 18):   # the last glyph kept its outline, 4e-16 to 2e-15 wide
            letters = VGroup(*(Square(fill_opacity=1, stroke_width=0) for _ in range(count)))
            anim = Write(letters)
            anim.begin()
            anim.interpolate(.5)
            anim.finish()
            self.assertEqual([float(letter.data["stroke_width"].max()) for letter in letters], [0] * count)


class GroupsAroundAPlay(unittest.TestCase):
    """A play moves a member of a group that something else is placed by: at
    every frame and after the play, the group's box is the box of what its
    members draw. The stack is the default one, in every mode."""

    MODES = ("off", "shadow", "gpu")
    ALPHAS = (.2, .5, .9, 1.0)
    # A member moved by itself: the writers there are, and each program.
    ALONE = {
        "transform": lambda m: Transform(m, m.copy().scale(1.5).shift(2 * UP)),
        "arc": lambda m: Transform(m, m.copy().shift(2 * UP), path_arc=1.0),
        "animate": lambda m: m.animate.shift(3 * UP).build(),
        "fade in": lambda m: FadeIn(m, shift=2 * UP),
        "fade out": lambda m: FadeOut(m, shift=2 * UP, scale=.5),
        "indicate": lambda m: Indicate(m, scale_factor=3),
        "draw": DrawBorderThenFill, "create": ShowCreation, "flash": ShowPassingFlash, "vfade": VFadeIn,
        "rotate": lambda m: Rotate(m, angle=2.0, about_point=ORIGIN),
        "homotopy": lambda m: Homotopy(lambda x, y, z, t: (x, y + 2 * t, z), m),
        "wiggle": lambda m: WiggleOutThenIn(m, scale_value=2),
        "flow": lambda m: PhaseFlow(lambda p: UP, m),
        "path": lambda m: MoveAlongPath(m, Line(ORIGIN, 3 * UP)),
        "update": lambda m: UpdateFromAlphaFunc(m, lambda each, alpha: each.move_to(3 * alpha * UP)),
    }

    @staticmethod
    def shapes():
        """A square, a circle and a line in two groups, one inside the other,
        whose boxes have been read, as arranging them reads them."""
        inner = VGroup(Square(fill_opacity=1), Circle())
        outer = VGroup(inner, Line(LEFT, RIGHT)).arrange(RIGHT)
        return outer, inner, [*inner, outer[1]]

    def hold(self, group):
        """``group``'s box against its members' rows."""
        points = np.vstack([mob.get_points() for mob in group.get_family() if mob.has_points()])
        np.testing.assert_allclose(group.get_bounding_box()[[0, 2]], [points.min(axis=0), points.max(axis=0)], atol=1e-5)

    def play(self, build, mode):
        """``build(outer, inner, leaves)``'s animation, both groups held at
        every frame and after it, and a label placed by the outer one."""
        with patch.dict(os.environ, MANIMS_PROGRAMS=mode):
            outer, inner, leaves = self.shapes()
            label = Dot()
            label.add_updater(lambda dot: dot.next_to(outer, UP, buff=.25))
            anim = build(outer, inner, leaves)
            for group in (outer, inner):
                group.get_bounding_box()
            places = []

            def frame():
                label.update()   # as the scene does after it interpolates
                places.append(label.get_bottom()[1])
                tops = [leaf.get_points()[:, 1].max() for leaf in leaves]
                self.assertAlmostEqual(places[-1], max(tops) + .25, places=5)
                for group in (outer, inner):
                    self.hold(group)

            anim.begin()
            for alpha in self.ALPHAS:
                anim.interpolate(alpha)
                frame()
            anim.finish()
            frame()
            self.assertAlmostEqual(Dot().next_to(outer, UP, buff=.25).get_bottom()[1], places[-1], places=5)
            return places

    def test_a_member_moved_alone(self):
        for name, play in self.ALONE.items():
            for mode in self.MODES:
                with self.subTest(play=name, mode=mode):
                    self.play(lambda outer, inner, leaves: play(leaves[0]), mode)

    def test_the_label_goes_where_the_member_takes_it(self):
        # The report: 1.33 above a group whose square a play had lifted to 3.
        for mode in self.MODES:
            with self.subTest(mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                group = VGroup(Square(), Circle()).arrange(RIGHT)
                group.get_bounding_box()
                anim = Transform(group[0], group[0].copy().shift(2 * UP), rate_func=lambda t: t)
                anim.begin()
                anim.interpolate(.5)
                self.assertAlmostEqual(group.get_top()[1], 2, places=6)
                self.assertAlmostEqual(Dot().next_to(group, UP).get_bottom()[1], 2.25, places=6)
                anim.interpolate(1)
                anim.finish()
                self.assertAlmostEqual(group.get_top()[1], 3, places=6)
                self.assertAlmostEqual(Dot().next_to(group, UP).get_bottom()[1], 3.25, places=6)

    def test_members_sent_off_one_after_another(self):
        up = {"transform": lambda m: Transform(m, m.copy().shift(2 * UP)), "animate": lambda m: m.animate.shift(2 * UP),
              "fade": lambda m: FadeIn(m, shift=2 * UP), "rotate": lambda m: Rotate(m, about_point=ORIGIN)}
        plays = {f"lagged {name}": lambda o, i, leaves, each=each: LaggedStart(*map(each, leaves), lag_ratio=.4)
                 for name, each in up.items()}
        # The family of one animation, a lag between its members: the group's
        # own box, first of the family, went ahead of all of them.
        plays["family"] = lambda outer, inner, leaves: Transform(outer, outer.copy().shift(2 * UP), lag_ratio=.4)
        plays["inner family"] = lambda outer, inner, leaves: FadeIn(inner, shift=2 * UP, lag_ratio=.4)
        for name, play in plays.items():
            for mode in self.MODES:
                with self.subTest(play=name, mode=mode):
                    self.play(play, mode)

    def test_a_member_moved_with_another_group(self):
        # A square of the inner group and the line beside it, turned as a
        # group made for the turn, which the others know nothing of.
        def anchored(m):
            post = m.copy()
            return LaggedStart(UpdateFromFunc(post, lambda each: each.shift(.5 * UP)), MaintainPositionRelativeTo(m, post),
                               lag_ratio=0)

        plays = {name: self.ALONE[name] for name in ("transform", "fade in", "create", "homotopy", "wiggle",
                                                     "flow", "path", "update")}
        plays.update({"rotate": lambda m: Rotate(m, angle=2.0), "anchored": anchored,
                      "function": lambda m: UpdateFromFunc(m, lambda each: each.shift(.5 * UP))})
        for name, play in plays.items():
            for mode in self.MODES:
                with self.subTest(play=name, mode=mode):
                    self.play(lambda outer, inner, leaves: play(VGroup(leaves[0], leaves[2])), mode)

    def test_an_interpolation_outside_a_play(self):
        # What an updater of the scene's own does.
        outer, inner, leaves = self.shapes()
        start, end = leaves[0].copy(), leaves[0].copy().shift(2 * UP)
        for alpha in self.ALPHAS:
            leaves[0].interpolate(start, end, alpha)
            for group in (outer, inner):
                self.hold(group)

    def test_reading_the_box_leaves_the_rows_to_the_gpu(self):
        # The members' boxes are blended with their rows: a label beside the
        # group costs no evaluation of a blend.
        with patch.dict(os.environ, MANIMS_PROGRAMS="gpu"):
            outer, inner, leaves = self.shapes()
            anim = LaggedStart(*(leaf.animate.shift(2 * UP) for leaf in leaves), lag_ratio=.4)
            anim.begin()
            with patch.object(Mobject, "_materialize_program", side_effect=AssertionError("rows read")):
                for alpha in self.ALPHAS:
                    anim.interpolate(alpha)
                    self.assertGreater(outer.get_top()[1], 1)
            anim.finish()

    def test_the_work_grows_with_the_members(self):
        # Each member tells its groups once a frame, and the group's box is
        # reduced once, by the label that reads it.
        def work(count, mode):
            with patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                group = VGroup(*(VGroup(Square()) for _ in range(count))).arrange_in_grid()
                outer = VGroup(VGroup(group), Dot())
                outer.get_bounding_box()
                moves = LaggedStart(*(member[0].animate.shift(UP) for member in group), lag_ratio=.01)
                moves.begin()
                outer.get_bounding_box()
                told, reduced = [], []
                refresh, reduce = Mobject.refresh_bounding_box, Mobject.compute_bounding_box
                with patch.object(Mobject, "refresh_bounding_box",
                                  lambda self, *args, **kwargs: (told.append(1), refresh(self, *args, **kwargs))[1]), \
                        patch.object(Mobject, "compute_bounding_box",
                                     lambda self: (reduced.append(self), reduce(self))[1]):
                    moves.interpolate(.5)
                    outer.get_top()
                    outer.get_center()
                self.assertEqual(reduced, [outer])
                return len(told)

        for mode in self.MODES:
            few, many = work(10, mode), work(80, mode)
            self.assertGreater(few, 0)
            self.assertLessEqual(many, 8 * few, mode)


if __name__ == "__main__":
    unittest.main()
