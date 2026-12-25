"""The blend program (docs/phase_b3_plan.md): the row summary, the
mobject's pending program and its materialize-on-read guarantee, the
MANIMS_PROGRAMS switch and where a program may be recorded
(manimcanvas/utils/programs.py), the Transform integration, the wire, and,
with MANIMS_TEST_GPU=1, pixels against the CPU path at several alphas, and
for paths without fill against Phase A's picture of it (tests/phase_a)."""

import copy
import gc
import importlib.util
import os
import unittest
import weakref
from unittest.mock import patch

import numpy as np

from manimcanvas.animation.transform import Transform
from manimcanvas.constants import BLUE, GREEN, RED, UP, YELLOW
from manimcanvas.mobject.functions import FunctionGraph
from manimcanvas.mobject.geometry import Circle, DashedLine, Dot, Square
from manimcanvas.mobject.mobject import Group, Mobject, copy_mode
from manimcanvas.mobject.svg.text_mobject import Text
from manimcanvas.mobject.three_dimensions import Sphere, Torus
from manimcanvas.mobject.types.vectorized_mobject import VectorizedPoint, VGroup
from manimcanvas.scene.checkpoints import DERIVED_DATA_KEYS, ledger_stale_attribute
from manimcanvas.utils import programs
from manimcanvas.web import gpu_program_geometry as programs_geometry
from manimcanvas.web.generated_geometry import serialize_generated_frame
from manimcanvas.web.geometry import GeometryCache, parse_geometry_message, serialize_scene
from manimcanvas.web.triangle_scene import LeafCache, prepare_triangle_frame
from tests import phase_a
from tests.renderer_fixtures import build_scene

# The CPU path the blends are held to packs its curve records on the CPU
# (MANIMS_PATCH_SOURCE=records, stated since rows are the default), so a
# fault in row_finalize.wgsl, which finalizes both a program's output and a
# rows-sourced path, cannot cancel on both sides.
PHASE_B = dict(MANIMS_SURFACE="nets", MANIMS_PATCH_SOURCE="records")


def _endpoints():
    start = Circle(radius=1.2, fill_color=BLUE, fill_opacity=.6, stroke_color=RED, stroke_width=6,
                   fill_border_width=3).shift([-1, 0, 0])
    target = Square(side_length=2.5, fill_color=GREEN, fill_opacity=.9, stroke_color=BLUE, stroke_width=10,
                    fill_border_width=3).shift([1.5, .5, 0])
    return start, target


def _stroke_endpoints():
    """Paths without fill and their targets: a curve to another, a ring to
    a square's outline, a dashed line moved."""
    curve = FunctionGraph(lambda x: .3 * x * x - 1.5, x_range=(-2.5, 2.5, .25), color=YELLOW, stroke_width=5)
    ring = Circle(radius=.8, stroke_color=RED, stroke_width=6).shift([2.8, -.4, 0])
    dashed = DashedLine([-3.5, 1.4, 0], [2, 1.4, 0], color=BLUE)
    targets = (FunctionGraph(lambda x: 1 - .2 * x * x, x_range=(-3, 2, .25), color=BLUE, stroke_width=3),
               Square(side_length=1.4, stroke_color=GREEN, stroke_width=10).shift([2.2, .6, 0]),
               DashedLine([-3, 2.2, 0], [3, 1.8, 0], color=GREEN))
    return (curve, ring, dashed), targets


def _aligned():
    """(mobject, start copy, target) aligned as Transform.begin aligns them."""
    mob, target = _endpoints()
    mob.align_data_and_family(target)
    start = mob.copy()
    for each in (mob, start, target):
        each.get_joint_angles()
    return mob, start, target


def _state(mobject):
    """What the ledger compares: every column but the derived ones (a
    program's sources carry fresh derived columns; the CPU path's rows
    hold whatever the last read left), the uniforms, the box."""
    return [([sm._data[k].tobytes() for k in sm._data.dtype.names if k not in DERIVED_DATA_KEYS],
             sorted((k, np.asarray(v).tobytes()) for k, v in sm.uniforms.items()),
             sm.bounding_box.tobytes()) for sm in mobject.get_family()]


class ProgramGeometry(unittest.TestCase):
    def test_rows_hash_and_program_key_follow_content(self):
        start, target = _endpoints()
        rows = programs_geometry.pack_rows(start)
        self.assertEqual(rows.shape, (start.get_num_points(), programs_geometry.ROW_FLOATS))
        self.assertFalse(rows.flags.writeable)
        self.assertEqual(programs_geometry.rows_hash(rows), programs_geometry.rows_hash(rows.copy()))
        self.assertNotEqual(programs_geometry.rows_hash(rows),
                            programs_geometry.rows_hash(programs_geometry.pack_rows(target)))
        a, b = programs_geometry.rows_hash(rows), programs_geometry.rows_hash(programs_geometry.pack_rows(target))
        self.assertNotEqual(programs_geometry.program_key("blend", [a, b]), programs_geometry.program_key("blend", [b, a]))

    def test_descriptor_validation(self):
        good = {"kind": "blend", "sources": ["0" * 32, "f" * 32], "scalars": [0.5], "rows": 9, "channels": 17}
        self.assertEqual(programs_geometry.validate_program(good), ("blend", ["0" * 32, "f" * 32], [0.5], 9, 17))
        for bad in ({**good, "kind": "warp"}, {**good, "sources": ["0" * 32]}, {**good, "sources": ["g" * 32, "0" * 32]},
                    {**good, "scalars": [float("nan")]}, {**good, "scalars": [True]}, {**good, "rows": 0},
                    {**good, "channels": "17"}, "blend"):
            with self.assertRaises(ValueError, msg=str(bad)):
                programs_geometry.validate_program(bad)
        with self.assertRaises(ValueError):
            programs_geometry.validate_program(good, stride=72)
        programs_geometry.validate_program(good, stride=68)

    def test_recipe_summarizes_both_endpoints_once(self):
        mob, start, target = _aligned()
        sources = [programs_geometry.pack_rows(start), programs_geometry.pack_rows(target)]
        recipe = programs_geometry.ProgramRecipe(sources)
        self.assertTrue(recipe.aligned)
        self.assertEqual(recipe.curves, programs_geometry.curve_count(mob.get_num_points()))
        self.assertTrue(recipe.has_fill and recipe.has_stroke and recipe.bordered and recipe.uniform_fill)
        record = recipe.fill_record
        self.assertEqual(record.shape, (1, 8))
        self.assertEqual(tuple(record[0, 3:8]), (0, recipe.curves, 1, 0, 0))
        # A reservation grows only when a zoom outgrows it, from either endpoint's need.
        far = recipe.border_capacity(frame_scale=8.0)
        near = recipe.border_capacity(frame_scale=0.5)
        self.assertLessEqual(far, near)
        self.assertEqual(recipe.border_capacity(frame_scale=8.0), near)
        self.assertGreaterEqual(recipe.stroke_vertices(0.5), recipe.stroke_vertices(8.0))
        self.assertFalse(programs_geometry.ProgramRecipe([sources[0], sources[1][:-2]]).aligned)
        self.assertFalse(programs_geometry.ProgramRecipe([sources[0][:1], sources[1][:1]]).aligned)
        # A per-vertex fill colour on either end needs a paint field: not this program.
        painted = sources[1].copy()
        painted[0, 9] += .5
        self.assertFalse(programs_geometry.ProgramRecipe([sources[0], painted]).uniform_fill)

    def test_a_recipe_is_of_the_denser_endpoint_whichever_it_is(self):
        # The last is past float32: its curves take every step there is.
        small, large, vast = (programs_geometry.pack_rows(Circle(radius=radius, fill_opacity=1, stroke_width=2,
                                                                 fill_border_width=2)) for radius in (.1, 3, 1e20))

        def reserved(*sources):
            with np.errstate(over="ignore"):
                recipe = programs_geometry.ProgramRecipe(sources)
            return recipe.density, recipe.capped, recipe.stroke_vertices(8.0), recipe.border_capacity(8.0)
        few, more, most = (reserved(rows) for rows in (small, large, vast))
        self.assertTrue(all(less < greater for less, greater in zip(few[2:], more[2:])))
        self.assertTrue(all(less < greater for less, greater in zip(more[2:], most[2:])))
        for first, second in ((small, large), (large, small)):
            self.assertEqual(reserved(first, second), more)
        for first, second in ((small, vast), (vast, small)):
            self.assertEqual(reserved(first, second), (few[0], *most[1:]))


class ProgramMobject(unittest.TestCase):
    def setUp(self):
        self.count = 0
        original = Mobject._materialize_program

        def counting(mobject):
            self.count += 1
            return original(mobject)
        patcher = patch.object(Mobject, "_materialize_program", counting)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_deferred_blend_writes_rows_on_the_first_read_only(self):
        mob, start, target = _aligned()
        before, revision = mob._data.copy(), mob.revision
        self.assertTrue(mob.blend_program(start, target, .4, defer=True))
        self.assertGreater(mob.revision, revision, "a program is a change the ledger and the renderer see")
        self.assertEqual(mob.get_num_points(), len(before))
        self.assertTrue(mob.has_points())
        self.assertEqual(mob.family_members_with_points(), [mob])
        self.assertEqual(self.count, 0, "counts read no rows")
        np.testing.assert_array_equal(mob._data.view(np.float32), before.view(np.float32))
        expected = mob.copy()   # a copy is a read
        self.assertEqual(self.count, 1)
        self.assertNotIn("_program", expected.__dict__)
        reference = start.copy().interpolate(start, target, .4)
        self.assertEqual(mob.data.tobytes(), reference.data.tobytes())
        self.assertEqual(mob.get_points().tobytes(), reference.get_points().tobytes())
        self.assertEqual(self.count, 1, "materialized once")
        np.testing.assert_array_equal(mob.bounding_box, reference.bounding_box)
        self.assertIn("_program", mob.__dict__, "the renderer still draws the program")
        mob.finish_program()
        self.assertNotIn("_program", mob.__dict__)
        self.assertEqual(mob.data.tobytes(), reference.data.tobytes())

    def test_shadow_blend_writes_rows_now(self):
        mob, start, target = _aligned()
        self.assertTrue(mob.blend_program(start, target, .7, defer=False))
        reference = start.copy().interpolate(start, target, .7)
        self.assertEqual(mob._data.tobytes(), reference._data.tobytes())
        self.assertEqual(self.count, 0)
        self.assertEqual(mob._program["scalars"], [.7])

    def test_misaligned_endpoints_are_refused_untouched(self):
        mob, start, target = _aligned()
        other = Square()
        revision = mob.revision
        self.assertFalse(mob.blend_program(start, other, .5, defer=True))
        self.assertEqual(mob.revision, revision)
        self.assertNotIn("_program", mob.__dict__)

    def test_finish_writes_exactly_what_the_cpu_path_writes(self):
        for alpha in (0.0, .3, 1.0):
            mob, start, target = _aligned()
            mob.blend_program(start, target, alpha, defer=True)
            mob.finish_program()
            reference = start.copy().interpolate(start, target, alpha)
            self.assertEqual(mob._data.tobytes(), reference._data.tobytes(), alpha)

    def test_copies_and_checkpoints_carry_rows_not_programs(self):
        mob, start, target = _aligned()
        mob.blend_program(start, target, .25, defer=True)
        with copy_mode("freeze"):
            frozen = copy.deepcopy(mob)
        self.assertNotIn("_program", frozen.__dict__)
        self.assertFalse(frozen.data.flags.writeable)
        self.assertEqual(self.count, 1)
        self.assertEqual(frozen.data.tobytes(), mob.data.tobytes())
        self.assertIsNone(ledger_stale_attribute(mob, frozen), "a pending program is not a stale checkpoint")
        deep = mob.deepcopy()
        self.assertNotIn("_program", deep.__dict__)
        self.assertEqual(self.count, 1, "once materialized, no copy reads again")

    def test_assigning_rows_supersedes_the_program(self):
        mob, start, target = _aligned()
        mob.blend_program(start, target, .5, defer=True)
        mob.set_data(target.data)
        self.assertNotIn("_program", mob.__dict__)
        self.assertEqual(mob.data.tobytes(), target.data.tobytes())
        mob.blend_program(start, target, .5, defer=True)
        mob.data = target.data.copy()
        self.assertNotIn("_program", mob.__dict__)
        self.assertEqual(mob.data.tobytes(), target.data.tobytes())


class ProgramAdmission(unittest.TestCase):
    """What an animation asks of manimcanvas/utils/programs.py before it
    records a program: its sources made ready at the begin, and the member
    still as the animation left it."""

    def play(self, mode):
        """A pair of paths about to become another, and the animation."""
        patcher = patch.dict(os.environ, MANIMS_PROGRAMS=mode)
        patcher.start()
        self.addCleanup(patcher.stop)
        pair = VGroup(Circle(fill_opacity=.5), Square(fill_opacity=.5))
        return pair, Transform(pair, VGroup(Square(fill_opacity=.5), Circle(fill_opacity=.5)).shift(UP))

    def test_only_a_member_the_animation_left_as_it_is_admits_a_program(self):
        for mode in ("shadow", "gpu"):
            with self.subTest(mode=mode):
                pair, play = self.play(mode)
                circle, square = pair
                # Nothing is noted yet: the begin's own first frame.
                self.assertIsNone(play.program_revisions)
                self.assertTrue(programs.admits(mode, play, circle))
                play.begin()
                for alpha in (.2, .4):
                    self.assertEqual(play.program_revisions,
                                     {id(sm): (sm.revision, sm._program) for sm in pair.get_family()})
                    self.assertTrue(programs.admits(mode, play, circle) and programs.admits(mode, play, square))
                    play.interpolate(alpha)   # moves every revision, and notes them again
                square.set_fill(RED, 1)       # another writer
                self.assertTrue(programs.admits(mode, play, circle))
                self.assertFalse(programs.admits(mode, play, square))
                self.assertFalse(programs.admits(mode, play, Circle()), "not of the animation's family")
                self.assertFalse(programs.admits("off", play, circle))
                for alpha in (.6, .8):        # to the play's end, for its sources never hold that write
                    play.interpolate(alpha)
                    self.assertIsNotNone(circle._program)
                    self.assertIsNone(square._program, "its sources' rows would hide what the other wrote")
                play.finish()
                play.begin()
                self.assertTrue(programs.admits(mode, play, pair[1]), "a begin copies its sources anew")
                play.finish()

    def test_off_notes_and_records_nothing(self):
        pair, play = self.play("off")
        self.assertFalse(programs.admits("off", play, pair[0]))
        play.begin()
        play.interpolate(.5)
        self.assertIsNone(play.program_revisions)
        self.assertFalse(any(sm._program is not None for sm in pair))
        play.finish()
        play.program_revisions = {}
        programs.stamp(play)
        self.assertIsNone(play.program_revisions, "notes of a play begun under another mode are dropped")

    def test_a_begin_readies_the_sources_except_under_off(self):
        # Joint angles, unit normal and base points: a read of the rows
        # refreshes them on the CPU path, and a program's rows are not read.
        for mode in programs.MODES:
            with self.subTest(mode=mode), patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                sources = [Square(), VGroup(Circle())]
                paths = [sources[0], sources[1][0]]
                for path in paths:
                    path.set_points(path.get_points() + UP)
                    self.assertTrue(path.needs_new_joint_angles and path.needs_new_unit_normal)
                programs.begin(*sources)
                for path in paths:
                    self.assertEqual((path.needs_new_joint_angles, path.needs_new_unit_normal),
                                     (mode == "off", mode == "off"))
                    self.assertEqual((path._data["base_normal"][0::2] == path._data["point"][0]).all(), mode != "off")

    def test_freshen_leaves_what_has_no_derived_columns(self):
        # A family may hold members that are not paths, or too short to be
        # one; the paths beside and below them are readied all the same.
        path, point, surface = Circle(), VectorizedPoint(UP), Sphere(resolution=(5, 5))
        read = path.copy()
        family = Group(point, surface, VGroup(path))
        others = [(sm, sm.data.tobytes()) for sm in (family, family[2], point, surface)]
        programs.freshen(family)
        for sm, rows in others:
            self.assertEqual(sm.data.tobytes(), rows, type(sm).__name__)
        read.get_shader_data()
        self.assertFalse(path.needs_new_joint_angles or path.needs_new_unit_normal)
        self.assertEqual(path.data.tobytes(), read.data.tobytes(), "what the CPU path's read computes")


class ProgramTransform(unittest.TestCase):
    def play(self, mode, arc=0.0):
        with patch.dict(os.environ, MANIMS_PROGRAMS=mode):
            mob, target = _endpoints()
            text, text_target = Text("ab", font_size=48), Text("ab", font_size=72, color=GREEN).shift([0, 2, 0])
            anims = [Transform(mob, target, path_arc=arc), Transform(text, text_target)]
            for anim in anims:
                anim.begin()
            frames = []
            for alpha in (0.0, .5, 1.0):
                for anim in anims:
                    anim.interpolate(alpha)
                # A member with every column locked (the text's pointless parent) records nothing.
                frames.append([("_program" in sm.__dict__, sm._program is not None and not sm._program["materialized"])
                               for sm in mob.get_family() + text.get_family() if sm.has_points()])
            for anim in anims:
                anim.finish()
            self.assertFalse(any("_program" in sm.__dict__ for sm in mob.get_family() + text.get_family()))
            return frames, _state(mob) + _state(text)

    def test_mode_switch(self):
        # GPU programs by default (2026-10-07).
        with patch.dict(os.environ):
            os.environ.pop("MANIMS_PROGRAMS", None)
            self.assertEqual(programs.mode(), "gpu")
        # Only gpu leaves the rows to the first read.
        for mode, deferred in (("off", False), ("shadow", False), ("gpu", True)):
            with patch.dict(os.environ, MANIMS_PROGRAMS=mode):
                self.assertEqual(programs.mode(), mode)
                self.assertEqual(programs.deferred(programs.mode()), deferred)
        with patch.dict(os.environ, MANIMS_PROGRAMS="fast"):
            with self.assertRaises(ValueError):
                programs.mode()

    def test_a_forced_renderers_mode_stands_over_the_environments(self):
        # The viewer sets it while Phase B is selected, so the plays write
        # what it draws; an export made meanwhile asks for env_mode().
        self.addCleanup(programs.set_override, None)
        with patch.dict(os.environ, MANIMS_PROGRAMS="off"):
            programs.set_override("gpu")
            self.assertEqual((programs.mode(), programs.env_mode()), ("gpu", "off"))
            with self.assertRaises(ValueError):
                programs.set_override("fast")
            self.assertEqual(programs.mode(), "gpu")
            programs.set_override(None)
            self.assertEqual(programs.mode(), "off")

    def test_every_mode_ends_in_the_same_state(self):
        off_frames, off_state = self.play("off")
        shadow_frames, shadow_state = self.play("shadow")
        gpu_frames, gpu_state = self.play("gpu")
        self.assertEqual(shadow_state, off_state)
        self.assertEqual(gpu_state, off_state)
        self.assertFalse(any(flag for frame in off_frames for flag, _ in frame))
        self.assertTrue(all(pending and not deferred for frame in shadow_frames for pending, deferred in frame))
        self.assertTrue(all(pending and deferred for frame in gpu_frames for pending, deferred in frame))

    def test_an_arc_keeps_the_cpu_path(self):
        frames, state = self.play("gpu", arc=1.0)
        circle_frames = [frame[0] for frame in frames]
        self.assertFalse(any(pending for pending, _ in circle_frames))
        self.assertEqual(state, self.play("off", arc=1.0)[1])

    def test_paths_without_fill_blend_as_filled_ones_do(self):
        # A curve, a ring and a line's dashes beside a filled circle: every
        # path is a program at every frame, its fill or no fill aside, and
        # the play ends in the rows the CPU path writes.
        def play(mode):
            with patch.dict(os.environ, **PHASE_B, MANIMS_PROGRAMS=mode):
                strokes, stroke_targets = _stroke_endpoints()
                mob, target = _endpoints()
                anims = [Transform(a, b) for a, b in zip((mob, *strokes), (target, *stroke_targets))]
                for anim in anims:
                    anim.begin()
                paths = [sm for path in (mob, *strokes) for sm in path.family_members_with_points()]
                self.assertEqual([bool(sm._data["fill_rgba"][:, 3].any()) for sm in paths],
                                 [True] + [False] * (len(paths) - 1))
                frames = []
                for alpha in (0.0, .5, 1.0):
                    for anim in anims:
                        anim.interpolate(alpha)
                    frames.append({(sm._program is not None,
                                    sm._program is not None and not sm._program["materialized"]) for sm in paths})
                for anim in anims:
                    anim.finish()
                return frames, [_state(path) for path in (mob, *strokes)]

        off_frames, state = play("off")
        self.assertEqual(off_frames, [{(False, False)}] * 3)
        for mode in ("shadow", "gpu"):
            self.assertEqual(play(mode), ([{(True, mode == "gpu")}] * 3, state), mode)


class ProgramWire(unittest.TestCase):
    def prepare(self, scene, cache, **kwargs):
        return prepare_triangle_frame(scene, leaf_cache=cache, net_surfaces=True, programs=True, **kwargs)

    def test_program_draws_and_sources_sent_once(self):
        mob, start, target = _aligned()
        sphere, torus = Sphere(resolution=(9, 5)), Torus(resolution=(9, 5))
        sphere.align_data_and_family(torus)
        sphere_start = sphere.copy()
        scene = build_scene(mob, sphere)
        cache, wire = LeafCache(), GeometryCache()
        headers = []
        for alpha in (.2, .6, .6):
            # Programs as blend_program records them, with the rows already written.
            mob._program = {"kind": "blend", "sources": (start, target), "scalars": [alpha], "keys": [], "materialized": True}
            sphere._program = {"kind": "blend", "sources": (sphere_start, torus), "scalars": [alpha], "keys": [], "materialized": True}
            frame = self.prepare(scene, cache)
            self.assertEqual([d.pipeline for d in frame.draws], ["patch", "stroke", "surface_depth"])
            self.assertTrue(all(d.program is not None for d in frame.draws))
            header, payload = parse_geometry_message(serialize_generated_frame(frame, scene.camera.uniforms, wire))
            headers.append((header, len(payload)))
        first, later, same = headers
        self.assertEqual(len(first[0]["program_data"]), 4)
        self.assertEqual(first[0]["batches"][0]["program"]["scalars"], [.2])
        self.assertEqual(first[0]["batches"][0]["program"]["rows"], mob.get_num_points())
        self.assertEqual(first[0]["batches"][0]["program"]["channels"], 17)
        self.assertEqual(first[0]["batches"][2]["program"]["channels"], sphere.data.dtype.itemsize // 4)
        for header, payload_size in (later, same):
            self.assertEqual(payload_size, 0, "only the scalar travels after the first frame")
            self.assertEqual(header["program_data"], {})
            self.assertTrue(all(batch["cached"] for batch in header["batches"]))
            self.assertEqual([batch["program"]["scalars"] for batch in header["batches"]], [[.6]] * 3)
        self.assertEqual(first[0]["batches"][0]["program"]["sources"], later[0]["batches"][0]["program"]["sources"])
        self.assertEqual(first[0]["batches"][0]["border"]["layout"], [[len(start.get_points()) // 2, 1, 0]])

    def test_a_drawn_program_is_never_materialized(self):
        with patch.dict(os.environ, **PHASE_B, MANIMS_PROGRAMS="gpu"):
            mob, target = _endpoints()
            scene, wire = build_scene(mob), GeometryCache()
            anim = Transform(mob, target)
            anim.begin()
            with patch.object(Mobject, "_materialize_program", side_effect=AssertionError("a frame read rows")):
                for alpha in (0.0, .5, 1.0):
                    anim.interpolate(alpha)
                    header, _ = parse_geometry_message(serialize_scene(scene, wire, renderer="triangles"))
                    self.assertEqual([b["pipeline"] for b in header["batches"]], ["patch", "stroke"])
                    self.assertEqual(header["batches"][0]["program"]["scalars"], [alpha])
            anim.finish()

    def test_unsupported_programs_fall_back_to_the_rows(self):
        with patch.dict(os.environ, **PHASE_B, MANIMS_PROGRAMS="gpu"):
            mob, target = _endpoints()
            mob.set_fill([RED, BLUE])   # a paint field, which no program carries
            scene, wire = build_scene(mob), GeometryCache()
            anim = Transform(mob, target)
            anim.begin()
            anim.interpolate(.5)
            header, _ = parse_geometry_message(serialize_scene(scene, wire, renderer="triangles"))
            self.assertTrue(all("program" not in batch for batch in header["batches"]))
            self.assertEqual(mob.data.tobytes(), mob.copy().interpolate(anim.starting_mobject, anim.target_copy, .5).data.tobytes())
            anim.finish()

    def test_a_surface_drawn_as_a_grid_reads_its_blends_rows(self):
        # A net's program is its control points; a grid is the CPU's, evaluated
        # from them, so it is drawn from the rows the program stands for.
        messages = {}
        for mode in ("off", "gpu"):
            with patch.dict(os.environ, {**PHASE_B, "MANIMS_SURFACE": "grids"}, MANIMS_PROGRAMS=mode):
                mob = Sphere(resolution=(9, 5))
                scene, anim = build_scene(mob), Transform(mob, Torus(resolution=(9, 5)))
                anim.begin()
                anim.interpolate(.5)
                self.assertEqual(mob._program is not None, mode == "gpu")
                messages[mode] = serialize_scene(scene, GeometryCache(), renderer="triangles")
                anim.finish()
        self.assertEqual(messages["gpu"], messages["off"])
        header, _ = parse_geometry_message(messages["gpu"])
        self.assertEqual([batch["pipeline"] for batch in header["batches"]], ["surface_depth"])


@unittest.skipUnless(importlib.util.find_spec("wgpu"), "optional WebGPU dependency unavailable")
class ProgramPasses(unittest.TestCase):
    """What a play costs the native driver in passes, on the fake device of
    tests.test_generated_wgpu."""

    def setUp(self):
        from tests.test_patch_fill import PatchFillCommands
        PatchFillCommands.setUp(self)
        self.renderer._modules["row_blend"] = self.renderer._modules["row_finalize"] = object()

    def test_a_stage_is_one_pass_however_much_moves(self):
        # Natively a pass takes command buffers of its own and Metal's queue
        # holds 4,096: a pass an object lost the device past a thousand.
        for count in (2, 30):
            with self.subTest(count), patch.dict(os.environ, **PHASE_B, MANIMS_PROGRAMS="gpu"):
                # Of its own size each, or the driver keeps the evaluation it has.
                squares = [Square(side_length=count + .01 * i, fill_color=BLUE, fill_opacity=1, stroke_width=0,
                                  fill_border_width=2) for i in range(count)]
                moves = [Transform(square, square.copy().shift([1, 0, 0])) for square in squares]
                for move in moves:
                    move.begin()
                    move.interpolate(.5)
                header, payload = parse_geometry_message(
                    serialize_scene(build_scene(*squares), GeometryCache(), renderer="triangles"))
                self.assertEqual(sum("program" in batch for batch in header["batches"]), count)
                before = len(self.renderer.device.events)
                self.renderer.render(header, payload)
                names = [event[0] for event in self.renderer.device.events[before:]]
                passes = []
                while "begin_compute_pass" in names:
                    names = names[names.index("begin_compute_pass") + 1:]
                    passes.append(names[:names.index("end")])
                # The programs, a blend and a finalize each; then the borders.
                self.assertEqual([stage.count("dispatch_workgroups") for stage in passes], [2 * count, count])
                for stage in passes:
                    self.assertEqual(set(stage), {"set_pipeline", "set_bind_group", "dispatch_workgroups"})
                for move in moves:
                    move.finish()

    def frames(self, *alphas):
        """One square's play at each of ``alphas``; a negative one is a
        frame that fails at its end, once all it needs has been made.
        Returns the events of each."""
        square = Square(fill_color=BLUE, fill_opacity=1, stroke_width=0, fill_border_width=4)
        cache, seen, device = GeometryCache(), [], self.renderer.device
        with patch.dict(os.environ, MANIMS_PROGRAMS="gpu"):
            move = Transform(square, square.copy().shift([1, 0, 0]).scale(1.5))
            move.begin()
            for alpha in alphas:
                move.interpolate(abs(alpha))
                header, payload = parse_geometry_message(
                    serialize_scene(build_scene(square), GeometryCache(), renderer="triangles"))
                before = len(device.events)
                if alpha < 0:
                    header["batches"].append({"kind": "generated", "pipeline": "invalid", "stride": 40,
                                              "hash": "x", "uniforms": {}})
                    with self.assertRaisesRegex(ValueError, "unsupported generated pipeline"):
                        self.renderer.render(header, payload)
                else:
                    self.renderer.render(header, payload)
                seen.append([event[0] for event in device.events[before:]])
            move.finish()
        return seen

    def test_a_frame_that_failed_is_not_taken_for_drawn(self):
        # Its evaluations never reached the queue: a frame that asks for
        # them again makes them again, the borders with the rows.
        first, second = self.frames(.25, .75)
        *_, back, again = self.frames(.25, -.75, .25, .75)
        self.assertGreater(second.count("dispatch_workgroups"), 0)
        self.assertEqual(again.count("dispatch_workgroups"), second.count("dispatch_workgroups"))

    def test_a_frame_that_failed_leaves_no_buffer(self):
        self.frames(-.5)
        held = [buffer for scratch in (self.renderer._row_scratch, self.renderer._net_scratch)
                for buffer in scratch.values()]
        self.assertEqual([buffer for buffer in self.renderer.device.buffers
                          if not buffer.destroyed and buffer not in held], [])


class ProgramRows(unittest.TestCase):
    """The rows a play's programs draw from are packed once for the play, and
    held no longer than it."""

    def setUp(self):
        self.packed, pack = [], programs_geometry.pack_rows

        def noted(mobject):
            rows = pack(mobject)
            self.packed.append(weakref.ref(rows))
            return rows
        for patched in (patch.dict(os.environ, MANIMS_PROGRAMS="gpu"),
                        patch.object(programs_geometry, "pack_rows", noted)):
            patched.start()
            self.addCleanup(patched.stop)
        self.square = Square(fill_color=BLUE, fill_opacity=1)
        self.scene, self.cache = build_scene(self.square), GeometryCache()

    def draw(self):
        serialize_scene(self.scene, self.cache, renderer="triangles")

    def held(self):
        gc.collect()
        return sum(rows() is not None for rows in self.packed)

    def play(self):
        """One play of the square; how many packed rows its last frame left."""
        move = Transform(self.square, self.square.copy().shift([1, 0, 0]))
        move.begin()
        for alpha in (.3, .6, 1):
            move.interpolate(alpha)
            self.draw()
        held = self.held()
        move.finish()
        return held

    def test_a_play_that_is_over_leaves_no_packed_rows(self):
        for _ in range(3):
            self.assertTrue(self.play(), "read once for the play")
            for _ in range(2):   # the rest it lands on, and one after
                self.draw()
            self.assertEqual(self.held(), 0)

    def test_a_play_that_another_follows_at_once_leaves_none_either(self):
        # No frame between them is without a program.
        first = self.play()
        self.assertEqual([self.play() for _ in range(4)], [first] * 4)
        self.assertEqual(len(self.packed), 5 * 2, "each play packed its two ends once")


@unittest.skipUnless(os.environ.get("MANIMS_TEST_GPU") == "1", "GPU image comparison not requested")
class ProgramPixels(unittest.TestCase):
    """Every mode draws the same frame, at every alpha, for paths (fill,
    border, stroke) and for nets; the CPU rows after the play are the same."""

    ALPHAS = (0.0, .13, .37, .5, .75, 1.0)

    @classmethod
    def setUpClass(cls):
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        cls.drivers = {mode: WgpuRenderer() for mode in programs.MODES}

    @classmethod
    def tearDownClass(cls):
        for driver in cls.drivers.values():
            driver.close()

    def frames(self, mode, build, renderer="triangles", alphas=ALPHAS):
        """The frames ``renderer`` draws ("phase_a" is the reference's) and
        the rows the play leaves."""
        with patch.dict(os.environ, **PHASE_B, MANIMS_PROGRAMS=mode):
            mobjects, targets = build()
            scene, wire = build_scene(*mobjects, resolution=(480, 270), samples=4), phase_a.GeometryCache()
            anims = [Transform(a, b) for a, b in zip(mobjects, targets)]
            for anim in anims:
                anim.begin()
            frames, sent = [], 0
            for alpha in alphas:
                for anim in anims:
                    anim.interpolate(alpha)
                header, payload = parse_geometry_message(phase_a.serialize_scene(scene, wire, renderer=renderer))
                sent += sum("program" in batch for batch in header["batches"])
                frames.append(np.asarray(self.drivers[mode].render(header, payload), dtype=int))
            for anim in anims:
                anim.finish()
            # Programs drew the frames, or the modes' pictures agree for nothing.
            self.assertEqual(bool(sent), mode != "off", mode)
            return frames, [_state(m) for m in mobjects]

    def assert_modes_agree(self, build, tolerance):
        reference, state = self.frames("off", build)
        for mode in ("shadow", "gpu"):
            frames, end = self.frames(mode, build)
            self.assertEqual(end, state, mode)
            for alpha, frame, expected in zip(self.ALPHAS, frames, reference):
                diff = np.abs(frame - expected)
                self.assertLessEqual((diff.max(axis=2) > 24).mean(), .005, (mode, alpha))
                if tolerance is not None:
                    self.assertLessEqual(diff.max(), tolerance, (mode, alpha))

    def test_paths_with_fill_border_and_stroke(self):
        def build():
            mob, target = _endpoints()
            text = Text("blend", font_size=48).shift([0, -1.5, 0])
            text_target = Text("blend", font_size=64, color=GREEN).shift([0, 1.5, 0])
            return (mob, text), (target, text_target)
        self.assert_modes_agree(build, tolerance=1)

    def test_copies_sent_one_after_another(self):
        # Coins that leave one place for another in turn: copies of one
        # object, so one program at as many scalars as there are coins on
        # the way, which agree at the start, part, and agree again. Each
        # must draw at its own place in every frame.
        coins = 4
        steps = [[min(max((step - 2 * k) / 5, 0), 1) for k in range(coins)] for step in range(13)]
        drawn = {}
        for mode in ("off", "gpu"):
            with patch.dict(os.environ, **PHASE_B, MANIMS_PROGRAMS=mode):
                dots = [Circle(radius=.4, fill_color=YELLOW, fill_opacity=1, stroke_color=RED, stroke_width=4)
                        .shift([-4, 0, 0]) for _ in range(coins)]
                scene, wire = build_scene(*dots, resolution=(480, 270), samples=4), GeometryCache()
                moves = [Transform(dot, dot.copy().shift([8, 1, 0])) for dot in dots]
                for move in moves:
                    move.begin()
                drawn[mode] = []
                for alphas in steps:
                    for move, alpha in zip(moves, alphas):
                        move.interpolate(alpha)
                    header, payload = parse_geometry_message(serialize_scene(scene, wire, renderer="triangles"))
                    self.assertEqual(any("program" in batch for batch in header["batches"]), mode == "gpu")
                    drawn[mode].append(np.asarray(self.drivers[mode].render(header, payload), dtype=int))
                for move in moves:
                    move.finish()
        for alphas, frame, expected in zip(steps, drawn["gpu"], drawn["off"]):
            # A sample on an edge may fall either way (the GPU blends in
            # float32), a sixteenth of a pixel; a misplaced coin is 235.
            self.assertLessEqual(np.abs(frame - expected).max(), 24, alphas)

    def test_a_play_of_more_shapes_than_a_queue_holds_passes(self):
        # 1,500 dots a program each, which is a chart of 1,500 rows fading in.
        def build():
            rng = np.random.default_rng(0)
            places = np.column_stack([rng.uniform(-6, 6, 1500), rng.uniform(-3.5, 3.5, 1500), np.zeros(1500)])
            dots = VGroup(*(Dot(place, radius=.04, color=color)
                            for place, color in zip(places, rng.choice([BLUE, RED, YELLOW], 1500))))
            return (dots,), (dots.copy().shift([.5, .3, 0]).set_opacity(.6),)
        (frame,), state = self.frames("gpu", build, alphas=(.4,))
        (expected,), reference = self.frames("off", build, alphas=(.4,))
        self.assertEqual(state, reference)
        self.assertLessEqual((np.abs(frame - expected).max(axis=2) > 24).mean(), .005)
        self.assertGreater((frame.max(axis=2) > 60).mean(), .05, "the dots are drawn")

    def test_paths_without_fill_match_phase_a(self):
        # At ten alphas, what Phase A draws of the CPU path's rows, and the
        # same rows after the play. Without a fill the two share the stroke
        # pipeline, so what is held here is its instances, the program's
        # finalized rows against the rows as Phase A reads them.
        alphas = (0.0, .07, .19, .3, .42, .5, .63, .77, .91, 1.0)
        reference, state = self.frames("off", _stroke_endpoints, "phase_a", alphas)
        for mode in programs.MODES:
            frames, end = self.frames(mode, _stroke_endpoints, alphas=alphas)
            self.assertEqual(end, state, mode)
            for alpha, frame, expected in zip(alphas, frames, reference):
                diff = np.abs(frame - expected)
                self.assertLessEqual((diff.max(axis=2) > 24).mean(), .005, (mode, alpha))
                self.assertLessEqual(diff.max(), 1, (mode, alpha))

    def test_nets(self):
        # A program's net is reserved from the larger endpoint's density,
        # the CPU path's from the current net's, so the step counts can
        # differ; the gate is the arbiter, as for every zoom.
        def build():
            return (Sphere(radius=1.2, resolution=(17, 9)),), (Torus(resolution=(17, 9)),)
        self.assert_modes_agree(build, tolerance=None)


if __name__ == "__main__":
    unittest.main()
