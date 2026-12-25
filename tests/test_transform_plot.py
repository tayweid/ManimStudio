"""TransformPlot: one plot into another, its parts matched by their keys
(manimcanvas/animation/transform_plot.py).

Headless: a play is run by hand or by a scene that writes no frames, and
what is asked is where each part is and what is left in the scene.
"""

import os
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import numpy as np

import manimcanvas
from manimcanvas import (
    BLUE, RED, AnimationGroup, Circle, Dot, FadeIn, Scene, Square, ThreeDScene, TransformPlot,
    VGroup)
from manimcanvas.__main__ import load_scene_module
from manimcanvas.animation.transform_plot import LAYERS, _Dots, _kind, _match, _moves, _parts
from manimcanvas.plotting import lm, plot
from manimcanvas.scene import function_scene
from tests.test_live_interrupt import FrameHook


def _workers(n=60, seed=1):
    rng = np.random.default_rng(seed)
    educ = rng.uniform(8, 20, n)
    union = rng.choice(["no", "yes"], n)
    age = rng.uniform(20, 60, n)
    wage = 2 + educ + np.where(union == "yes", 6, 0) + 0.1 * age + rng.normal(0, 2, n)
    return {"wage": wage, "educ": educ, "union": union, "age": age}


WORKERS = _workers()
MODEL = lm("wage ~ educ + union + age", WORKERS)
PICTURES = {
    "scatter": lambda: plot("wage ~ educ", WORKERS, method="lm"),
    "coloured": lambda: plot("wage ~ educ + union", WORKERS, method="lm"),
    "panels": lambda: plot("wage ~ educ | union", WORKERS, method="lm"),
    "strip": lambda: plot("wage ~ 1", WORKERS, kind="strip"),
    "levels": lambda: plot("wage ~ union", WORKERS),
    "histogram": lambda: plot("wage ~ 1", WORKERS),
    "small model": lambda: plot(lm("wage ~ educ", WORKERS)),
    "model": lambda: plot(MODEL, "educ"),
    "controls": lambda: plot(MODEL, "educ", kind="controls"),
    "residuals": lambda: plot(MODEL, kind="residuals"),
}


def _snapshot(mobject):
    return [(part.data.tobytes(), len(part.submobjects)) for part in mobject.get_family()]


def _begun(source, target, **options):
    animation = TransformPlot(source, target, **options)
    animation.begin()
    return animation


def _of(moves, kind):
    return [move for move in moves if move.kind == kind]


def _text(plot_, kind):
    """{name: words} of the glyphs of one kind of label."""
    return [(part.name, part.words) for part in _parts(plot_) if _kind(part) == kind]


class _Case(unittest.TestCase):
    def scene(self, cls=Scene):
        scene = cls(window=None)
        scene.skip_animations = True
        self.addCleanup(scene.camera.release)
        return scene


class TestWhatIsLeft(_Case):
    def test_it_is_one_of_the_packages_names(self):
        self.assertIn("TransformPlot", manimcanvas.__all__)
        self.assertIs(manimcanvas.TransformPlot, TransformPlot)

    def test_the_target_itself_is_in_the_scene_in_the_sources_place(self):
        for start, end in (("scatter", "coloured"), ("scatter", "panels"),
                           ("small model", "model"), ("small model", "controls"),
                           ("strip", "scatter"), ("levels", "scatter"),
                           ("model", "residuals"), ("histogram", "strip"),
                           ("panels", "histogram")):
            with self.subTest(start=start, end=end):
                source, target = PICTURES[start](), PICTURES[end]()
                before, after = _snapshot(source), _snapshot(target)
                scene = self.scene()
                behind, front = Square(), Circle()
                scene.add(behind, source, front)
                scene.play(TransformPlot(source, target, run_time=0.1))
                self.assertEqual(scene.mobjects, [behind, target, front])
                self.assertEqual(_snapshot(target), after)
                self.assertEqual(_snapshot(source), before)

    def test_there_and_back_and_there_again(self):
        source, target = PICTURES["scatter"](), PICTURES["coloured"]()
        before = _snapshot(source)
        scene = self.scene()
        scene.add(source)
        for a, b in ((source, target), (target, source), (source, target), (target, source)):
            scene.play(TransformPlot(a, b, run_time=0.1))
            self.assertEqual(scene.mobjects, [b])
        self.assertEqual(_snapshot(source), before)

    def test_a_plot_no_scene_has_yet_and_one_it_has_already(self):
        source, target = PICTURES["scatter"](), PICTURES["coloured"]()
        scene = self.scene()
        scene.play(TransformPlot(source, target, run_time=0.1))
        self.assertEqual(scene.mobjects, [target])
        scene.add(source)       # both on screen: the target is not doubled
        scene.play(TransformPlot(source, target, run_time=0.1))
        self.assertEqual(scene.mobjects, [target])
        before = _snapshot(target)
        scene.play(TransformPlot(target, target, run_time=0.1))
        self.assertEqual((scene.mobjects, _snapshot(target)), ([target], before))

    def test_a_plot_shown_part_by_part_leaves_no_part_behind(self):
        scene, p, q = Scene(window=None), PICTURES["scatter"](), PICTURES["coloured"]()
        scene.add(p.axes, p.points)
        scene.add(p.line)
        during = []
        function_scene.activate(scene)
        try:
            play = TransformPlot(p, q, run_time=0.1)
            watch = play.interpolate
            play.interpolate = lambda alpha: (watch(alpha), during.append(list(scene.mobjects)))
            scene.play(play)
        finally:
            function_scene.deactivate(scene)
        self.assertEqual(scene.mobjects[-1:], [q])
        for shown in [*during, scene.mobjects]:
            self.assertFalse({p.axes, p.points, p.line} & set(shown))

    def test_among_other_animations(self):
        source, target, dot = PICTURES["scatter"](), PICTURES["coloured"](), Dot()
        scene = self.scene()
        scene.add(source)
        scene.play(AnimationGroup(TransformPlot(source, target, run_time=0.1), FadeIn(dot)))
        self.assertEqual({id(m) for m in scene.mobjects}, {id(target), id(dot)})

    def test_a_three_d_scene_gives_the_target_the_depth_it_gave_the_source(self):
        source, target = PICTURES["scatter"](), PICTURES["coloured"]()
        scene = self.scene(ThreeDScene)
        scene.add(source)
        scene.play(TransformPlot(source, target, run_time=0.1))
        self.assertEqual(scene.mobjects, [target])
        self.assertTrue(all(part.depth_test for part in target.get_family()))

    def test_it_takes_plots(self):
        scatter = PICTURES["scatter"]()
        for bad in ((Circle(), scatter), (scatter, Dot()), (scatter, VGroup()), (scatter, "wage")):
            with self.assertRaisesRegex(TypeError, "takes two plots"):
                TransformPlot(*bad)


class TestMatching(_Case):
    def test_each_row_goes_to_where_that_row_is(self):
        for start, end in (("scatter", "coloured"), ("scatter", "panels"),
                           ("small model", "model"), ("strip", "scatter"),
                           ("scatter", "levels"), ("model", "residuals")):
            with self.subTest(start=start, end=end):
                points = _of(_moves(PICTURES[start](), PICTURES[end]()), "point")
                self.assertEqual(len(points), 60)
                self.assertTrue(all(move.start.key == move.end.key for move in points))
                self.assertTrue(all(move.shown == (1, 1) for move in points))

    def test_a_row_in_two_panels_comes_out_of_its_one_dot(self):
        apart = _of(_moves(PICTURES["small model"](), PICTURES["controls"]()), "point")
        self.assertEqual(sorted(move.shown for move in apart), [(0, 1)] * 60 + [(1, 1)] * 60)
        self.assertTrue(all(move.start.key == move.end.key for move in apart))
        together = _of(_moves(PICTURES["controls"](), PICTURES["small model"]()), "point")
        self.assertEqual(sorted(move.shown for move in together), [(1, 0)] * 60 + [(1, 1)] * 60)
        self.assertTrue(all(move.start.key == move.end.key for move in together))

    def test_a_pooled_line_becomes_each_groups(self):
        scatter, coloured = PICTURES["scatter"](), PICTURES["coloured"]()
        lines = _of(_moves(scatter, coloured), "line")
        self.assertEqual([(move.start, move.shown) for move in lines],
                         [(scatter.line, (1, 1)), (scatter.line, (0, 1))])
        self.assertEqual([move.end for move in lines], list(coloured.lines))
        panels = PICTURES["panels"]()
        lines = _of(_moves(panels, scatter), "line")
        self.assertEqual({id(move.start) for move in lines}, {id(p.line) for p in panels.panels})
        self.assertTrue(all(move.end is scatter.line for move in lines))

    def test_one_grouping_is_not_another(self):
        by_union = PICTURES["coloured"]()
        by_age = plot("wage ~ educ + age", WORKERS, method="lm")
        self.assertEqual(sorted(move.shown for move in _of(_moves(by_union, by_age), "line")),
                         [(0, 1)] * 3 + [(1, 0)] * 2)
        same = _of(_moves(by_union, PICTURES["coloured"]()), "line")
        self.assertEqual([(m.start.key, m.shown) for m in same],
                         [(("line", "no"), (1, 1)), (("line", "yes"), (1, 1))])

    def test_a_number_both_axes_have_slides_and_the_rest_fade(self):
        few = {name: values[:30] for name, values in WORKERS.items()}
        few["educ"] = np.linspace(14, 23, 30)
        start, end = PICTURES["scatter"](), plot("wage ~ educ", few, method="lm")
        written = lambda p: {name[2:] for name, _ in _text(p, "tick") if name[1] == "x"}
        shared = written(start) & written(end)
        self.assertTrue(shared and written(end) - shared)
        partner, _, _ = _match(_parts(start), _parts(end))
        kept = {part.name[2:] for j, part in enumerate(_parts(end)) if j in partner
                and part.name and part.name[:2] == ("tick", "x")}
        self.assertEqual(kept, shared)

    def test_numbers_of_another_variable_are_other_numbers(self):
        # Ten years of schooling do not become a fitted wage of ten
        moves = _moves(PICTURES["model"](), PICTURES["residuals"]())
        for kind in ("tick", "tickmark"):
            self.assertTrue(all(sum(move.shown) == 1 for move in _of(moves, kind)))
        # Adjusted for the rest of a model, a wage is still a wage
        ticks = _of(_moves(PICTURES["small model"](), PICTURES["model"]()), "tick")
        kept = {move.end.get_center()[0] for move in ticks if move.shown == (1, 1)}
        self.assertGreater(len(kept), 4)

    def test_a_second_panels_axes_come_in_where_they_belong(self):
        moves = _moves(PICTURES["scatter"](), PICTURES["panels"]())
        axes = _of(moves, "axes")
        self.assertEqual([move.shown for move in axes], [(1, 1)] * 2 + [(0, 1)] * 2)
        self.assertTrue(all(move.start is move.end for move in axes[2:]))

    def test_a_title_that_gains_words_keeps_the_ones_it_had(self):
        source, target = PICTURES["small model"](), PICTURES["model"]()
        titles = [move for move in _of(_moves(source, target), "title")
                  if move.end in target.labels.y_title.get_family()]
        kept = [move for move in titles if move.shown == (1, 1)]
        self.assertEqual(len(kept), len("wage"))
        self.assertTrue(all(move.start is not move.end for move in kept))
        # The new words travel with it: the first new letter starts as far
        # from the first kept one as it ends
        new = next(move for move in titles if move.shown == (0, 1))
        by = kept[0].start.get_center() - kept[0].end.get_center()
        np.testing.assert_allclose(new.ride, by)

    def test_a_variable_that_changes_axis_takes_its_name_along(self):
        source, target = PICTURES["histogram"](), PICTURES["strip"]()
        moves = _moves(source, target)
        kept = [move for move in moves if move.shown == (1, 1)]
        self.assertEqual({move.kind for move in kept}, {"axes", "title"})
        letters = [move for move in kept if move.kind == "title"]
        self.assertEqual([move.start for move in letters],
                         source.labels.x_title.family_members_with_points())

    def test_rows_only_one_plot_has_and_two_dots_for_one_row(self):
        some = {name: values[:40] for name, values in WORKERS.items()}
        scatter, less = PICTURES["scatter"](), plot("wage ~ educ", some, method="lm")
        moves = _of(_moves(scatter, less), "point")
        self.assertEqual(sorted(move.shown for move in moves), [(1, 0)] * 20 + [(1, 1)] * 40)
        moves = _of(_moves(less, scatter), "point")
        self.assertEqual(sorted(move.shown for move in moves), [(0, 1)] * 20 + [(1, 1)] * 40)
        # Two parts with one key are taken in the order they are drawn
        twice = lambda: VGroup(*(Dot([x, 0, 0]) for x in range(3)))
        a, b = twice(), twice()
        for dot in (*a, *b):
            dot.key = ("point", 1)
        self.assertEqual([(move.start, move.end) for move in _moves(a, b)], list(zip(a, b)))
        b.remove(b[2])
        moves = _moves(a, b)
        self.assertEqual([move.end for move in moves], [b[0], b[1], b[0]])
        self.assertEqual([move.shown for move in moves], [(1, 1), (1, 1), (1, 0)])

    def test_a_plot_stacks_its_parts_as_the_play_does(self):
        # LAYERS says again what Panel.PARTS says; this holds the two together
        for name, make in PICTURES.items():
            with self.subTest(plot=name):
                for panel in make().panels:
                    kinds = [_kind(part) for part in _parts(panel)]
                    self.assertLessEqual(set(kinds), set(LAYERS))
                    order = [LAYERS.index(kind) for kind in kinds]
                    self.assertEqual(order, sorted(order))


class TestTheMove(_Case):
    def test_it_starts_as_one_plot_and_ends_as_the_other(self):
        source, target = PICTURES["scatter"](), PICTURES["panels"]()
        centres = lambda plot_: {dot.key[1]: dot.get_center()
                                 for panel in plot_.panels for dot in panel.points}
        start, end = centres(source), centres(target)
        rows = [dot.key[1] for panel in target.panels for dot in panel.points]
        animation = _begun(source, target)
        cloud, = (piece for piece in source.submobjects if isinstance(piece, _Dots))
        for alpha, share in ((0, 0.0), (0.5, 0.5), (1, 1.0)):
            animation.interpolate(alpha)
            expected = [(1 - share) * start[row] + share * end[row] for row in rows]
            np.testing.assert_allclose(cloud.get_points(), expected, atol=1e-5)

    def test_what_leaves_is_gone_before_the_end_and_what_comes_was_not_there(self):
        source, target = PICTURES["histogram"](), PICTURES["strip"]()
        animation = _begun(source, target)
        moves = _moves(*(PICTURES[name]() for name in ("histogram", "strip")))
        bars = [source.submobjects[i] for i, where in enumerate(animation.members)
                if not isinstance(where, np.ndarray) and moves[where].kind == "bar"]
        cloud, = (piece for piece in source.submobjects if isinstance(piece, _Dots))
        alpha = lambda: (max(bar.data["fill_rgba"][0, 3] for bar in bars),
                         cloud.data["rgba"][:, 3].max())
        self.assertGreater(alpha()[0], 0.5)
        self.assertEqual(alpha()[1], 0)
        animation.interpolate(0.5)
        self.assertEqual(alpha()[0], 0)
        animation.interpolate(1)
        self.assertGreater(alpha()[1], 0.3)

    def test_thousands_of_dots_are_one_thing_to_draw(self):
        data = _workers(3000)
        source = plot("wage ~ educ", data, method="lm", sample=3000)
        target = plot("wage ~ educ + union", data, method="lm", sample=3000)
        animation = _begun(source, target)
        self.assertEqual(sum(isinstance(piece, _Dots) for piece in source.submobjects), 1)
        self.assertLess(len(source.submobjects), 150)
        animation.interpolate(0.5)

    def test_a_dot_with_a_style_of_its_own_moves_as_it_is(self):
        source, target = PICTURES["scatter"](), PICTURES["coloured"]()
        source.points[3].set_color(RED).scale(2)
        source.points[20].set_stroke(BLUE, 3)
        target.points[40].become(Square(0.1).move_to(target.points[40]))
        size = source.points[3].get_width() / 2
        animation = _begun(source, target)
        clouds = [piece for piece in source.submobjects if isinstance(piece, _Dots)]
        self.assertEqual([len(cloud.get_points()) for cloud in clouds], [20, 19, 19])
        self.assertAlmostEqual(float(clouds[0].get_radii()[3, 0]), size, delta=0.002)
        np.testing.assert_allclose(clouds[0].data["rgba"][3, :3], RED_RGB, atol=1e-3)
        animation.interpolate(0.5)
        animation.finish()

    def test_it_lags_and_arcs_as_a_transform_does(self):
        source, target = PICTURES["scatter"](), PICTURES["coloured"]()
        source.shift([0, 2, 0])
        animation = _begun(source, target, lag_ratio=0.2, path_arc=1.0)
        cloud, = (piece for piece in source.submobjects if isinstance(piece, _Dots))
        begin = cloud.get_points().copy()
        animation.interpolate(0.35)
        moved = np.linalg.norm(cloud.get_points() - begin, axis=1)
        self.assertGreater(moved[0], 0.5)
        self.assertEqual(moved[-1], 0)
        self.assertGreater(np.abs(cloud.get_points()[:, 0] - begin[:, 0]).max(), 0.05)
        animation.interpolate(1)
        np.testing.assert_allclose(
            cloud.get_points(), [dot.get_center() for dot in target.points], atol=1e-5)


RED_RGB = [int(RED[i:i + 2], 16) / 255 for i in (1, 3, 5)]

FLAT = textwrap.dedent('''\
    import numpy as np
    from manimcanvas import *

    # %%
    Scene()
    rng = np.random.default_rng(0)
    educ = rng.uniform(8, 20, 30)
    union = rng.choice(["no", "yes"], 30)
    data = {"educ": educ, "union": union, "wage": educ + rng.normal(0, 2, 30)}
    strip = plot("wage ~ 1", data, kind="strip")
    scatter = plot("wage ~ educ", data, method="lm")
    groups = plot("wage ~ educ + union", data, method="lm")
    add(strip)

    # %%
    play(TransformPlot(strip, scatter), run_time=0.2)

    # %%
    play(TransformPlot(scatter, groups), run_time=0.2)

    # %%
    play(TransformPlot(groups, strip), run_time=0.2)
''')
NAMES = ("strip", "scatter", "groups")


class TestCheckpoints(unittest.TestCase):
    """A play saves what is on screen after it, which is the target; going
    back and forward, and leaving a play in the middle, find whole plots."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = os.path.join(folder.name, "flat_plots.py")
        with open(path, "w") as file:
            file.write(FLAT)
        self.scene = load_scene_module(path).flat_plots(window=None)
        self.addCleanup(self.scene.camera.release)
        self.scene._scene_filepath = path
        self.scene.skip_animations = True
        self.scene.setup()
        self.scene._create_checkpoint_zero()

    def shown(self, namespace=None):
        """The names of the plots on screen."""
        namespace = namespace or self.scene._live_namespace
        return [name for name in NAMES for mobject in self.scene.mobjects
                if namespace.get(name) is mobject]

    def test_back_and_forward(self):
        # The ledger raises on a change no revision told it of
        with patch.dict(os.environ, {"MANIMS_VERIFY_LEDGER": "1"}):
            self.scene._run_all_units()
            saved = self.scene.animation_checkpoints
            plots = [{name: _snapshot(c["namespace"][name]) for name in NAMES} for c in saved[1:]]
            self.assertTrue(all(each == plots[0] for each in plots))
            on_screen = [name for c in saved[1:] for name in NAMES
                         if c["namespace"][name] in c["state"].mobjects]
            self.assertEqual(on_screen, ["strip"] + ["scatter"] * 2 + ["groups"] * 2 + ["strip"] * 2)
            for index, name in ((4, "groups"), (3, "scatter"), (1, "strip")):
                self.scene._restore_checkpoint_for_display(index)
                self.assertEqual(self.shown(), [name])
                self.assertEqual(_snapshot(self.scene.mobjects[-1]), plots[0][name])
            self.scene.current_animation_index = 1
            self.scene.run_next_animation()
            self.assertEqual(self.scene.current_animation_index, 2)
            self.assertEqual(self.shown(), ["scatter"])
            self.assertEqual(_snapshot(self.scene.mobjects[-1]), plots[0]["scatter"])

    def advance(self, at=None, action=None):
        self.scene.skip_animations = False
        self.scene._web_viewer = FrameHook(self.scene, at, action)
        with patch.object(self.scene, "emit_frame"):
            self.scene._interruptibly(self.scene.advance_to_next_pausepoint)
        self.scene._web_viewer = None

    def test_a_key_in_the_middle_of_it(self):
        self.advance()
        self.assertEqual(self.shown(), ["strip"])
        whole = {name: _snapshot(self.scene._live_namespace[name]) for name in NAMES}
        self.advance(at=4, action="back")
        self.assertEqual((self.scene.current_animation_index, self.shown()), (1, ["strip"]))
        self.advance(at=4, action="finish")
        self.assertEqual((self.scene.current_animation_index, self.shown()), (3, ["scatter"]))
        for name in NAMES:
            self.assertEqual(_snapshot(self.scene._live_namespace[name]), whole[name])


if __name__ == "__main__":
    unittest.main()
