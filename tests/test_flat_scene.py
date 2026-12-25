"""Flat scene files: a whole file as one scene, its `# %%` cells the stops
(docs/flat_cells_plan.md).

The same four layers as test_function_scene: the source map, discovery,
a headless run with checkpoints, and the pause-anchored run. The module's
body is run by the checkpoint engine as a function scene's is, so the
headless runs here hold a flat file to that engine, unit for unit.
"""

import json
import os
import tempfile
import textwrap
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from manimcanvas import Scene, ThreeDScene
from manimcanvas.__main__ import load_scene_module
from manimcanvas.scene.file_watcher import SimpleFileWatcher
from manimcanvas.scene.source_map import (
    SourceMapError, build_units, cell_starts, first_changed_unit, flat_scene,
    pause_anchored)
from manimcanvas.web.library import find_scene_classes
from manimcanvas.web.viewer import WebViewer
from tests.test_checkpoint_reload import poll
from tests.test_function_scene import HeadlessScene
from tests.test_web_viewer import _ViewerHarness


FLAT = textwrap.dedent('''\
    from manimcanvas import *

    # %%
    Scene()
    step = 0.5

    # %% [markdown]
    # A circle, then it moves.

    # %%
    circle = Circle()
    add(circle)

    # %%
    play(circle.animate.shift(RIGHT * step), run_time=0.05)
    play(circle.animate.shift(UP * step), run_time=0.05)

    # %%
    square = Square()
    play(FadeIn(square), run_time=0.05)
    add(Dot())

    # %%
    total = step * 4
''')

# The scene a HeadlessScene's file stands for: named after scene_file.py
NAME = 'scene_file'


def _shape(units):
    return [(u.start_line, u.end_line, u.has_stop, u.is_pause) for u in units]


class TestSourceMap(unittest.TestCase):
    def test_a_file_that_calls_a_scene_class_is_flat(self):
        flat = flat_scene(FLAT)
        self.assertEqual((flat.base, flat.handle, flat.lineno), ('Scene', None, 4))
        self.assertEqual(flat_scene("s = ThreeDScene()\n").handle, 's')
        self.assertIsNone(flat_scene(
            "from manimcanvas import *\nclass A(Scene):\n    def construct(self): pass\n"))

    def test_a_cell_that_draws_ends_at_a_pause(self):
        self.assertEqual(_shape(build_units(FLAT)), [
            (1, 12, True, True),     # the preamble and data ride with the first cell that draws
            (15, 15, True, False),   # a play is a boundary, as ever
            (16, 16, True, False),
            (16, 16, True, True),    # the cell's end, after its last play
            (19, 20, True, False),
            (21, 21, True, True),    # the statements after the play, and the pause
            (24, 24, False, False),  # a cell that draws nothing is no stop
        ])
        self.assertTrue(pause_anchored(FLAT))

    def test_the_declaration_builds_no_second_scene(self):
        first = build_units(FLAT)[0].source
        self.assertNotIn('Scene()', first)
        self.assertIn('\npass\n', first)
        handled = build_units("s = Scene()\nadd(Dot())\n")[0].source
        self.assertIn('s = self', handled)

    def test_a_unit_keeps_its_lines_in_the_file(self):
        units = build_units(FLAT)
        for unit in units:
            code = compile(unit.source, 'flat.py', 'exec')
            lines = [line for _, _, line in code.co_lines() if line]
            self.assertGreaterEqual(min(lines), unit.start_line)

    def test_a_pause_written_at_a_cells_end_is_not_doubled(self):
        source = "Scene()\n# %%\nadd(Dot())\npause()\n# %%\nadd(Dot())\n"
        self.assertEqual(_shape(build_units(source)), [
            (1, 4, True, True),
            (6, 6, True, True),
        ])

    def test_a_pause_in_the_middle_of_a_cell_is_a_stop_too(self):
        source = "Scene()\n# %%\nadd(Dot())\npause()\nadd(Dot())\n"
        self.assertEqual(_shape(build_units(source)), [
            (1, 4, True, True),
            (5, 5, True, True),
        ])

    def test_a_file_without_marks_is_one_cell(self):
        source = "Scene()\nc = Circle()\nplay(FadeIn(c))\nremove(c)\n"
        self.assertEqual(_shape(build_units(source)), [
            (1, 3, True, False),
            (4, 4, True, True),
        ])

    def test_a_handle_spells_the_verbs_too(self):
        source = "s = ThreeDScene()\n# %%\ns.add(Sphere())\n# %%\nx = 1\n"
        self.assertEqual(_shape(build_units(source)), [
            (1, 3, True, True),
            (5, 5, False, False),
        ])

    def test_marks_are_read_as_knuth_reads_them(self):
        source = textwrap.dedent('''\
            Scene()
            #%%
            text = """
            # %% not a cell, a string
            """
            # %% scratch
            #| add(Dot())
              # %% indented, so a comment
            # %% Title [12]
            add(Dot())
        ''')
        self.assertEqual(cell_starts(source), [2, 6, 9])

    def test_a_helpers_verb_is_not_the_cells(self):
        source = "Scene()\ndef show(m):\n    add(m)\n# %%\nx = 1\n"
        self.assertEqual(_shape(build_units(source)), [(1, 5, False, False)])

    def test_a_file_that_builds_its_own_class_is_not_flat(self):
        source = textwrap.dedent('''\
            from manimcanvas import *
            class MyScene(Scene):
                def construct(self):
                    self.play(FadeIn(Dot()))
            scene = MyScene()
        ''')
        self.assertIsNone(flat_scene(source))
        self.assertEqual(len(build_units(source, 'MyScene')), 1)

    def test_what_cannot_stand_is_refused_by_name(self):
        mixed = "Scene()\nclass A(Scene):\n    def construct(self): pass\n"
        with self.assertRaisesRegex(SourceMapError, 'also defines A'):
            flat_scene(mixed)
        with self.assertRaisesRegex(SourceMapError, 'declares its scene once'):
            flat_scene("Scene()\nThreeDScene()\n")
        with self.assertRaisesRegex(SourceMapError, 'takes no arguments'):
            flat_scene("Scene(camera_config={})\n")
        with self.assertRaisesRegex(SourceMapError, 'names its class bare'):
            flat_scene("import manimcanvas\nmanimcanvas.Scene()\n")

    def test_a_change_is_read_from_the_code(self):
        units = build_units(FLAT)
        marked = FLAT.replace("# %%\ncircle", "# %% Circle [7]\ncircle")
        marked = marked.replace("add(circle)\n", "add(circle)\n#-> figs/circle.svg\n")
        self.assertNotEqual(marked, FLAT)
        self.assertIsNone(first_changed_unit(units, build_units(marked)))
        edited = marked.replace("shift(UP * step)", "shift(DOWN * step)")
        self.assertEqual(first_changed_unit(units, build_units(edited)), 2)
        shorter = FLAT[:FLAT.index("# %%\nsquare")]
        self.assertEqual(first_changed_unit(units, build_units(shorter)), 4)


class TestDiscovery(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)

    def write(self, name, source):
        path = os.path.join(self.tmpdir.name, name)
        with open(path, 'w') as f:
            f.write(source)
        return path

    def test_the_library_scan_names_the_scene_after_the_file(self):
        self.assertEqual(find_scene_classes(self.write('wages.py', FLAT)), ['wages'])

    def test_a_wrong_declaration_still_opens_to_say_so(self):
        mixed = "Scene()\nclass A(Scene):\n    def construct(self): pass\n"
        self.assertEqual(find_scene_classes(self.write('mixed.py', mixed)), ['mixed'])

    def test_nothing_in_the_file_runs_at_load(self):
        flag = os.path.join(self.tmpdir.name, 'ran')
        source = FLAT + f"open({flag!r}, 'w').close()\n"
        module = load_scene_module(self.write('quiet.py', source))
        self.assertFalse(os.path.exists(flag))
        self.assertNotIn('step', vars(module))
        scene_class = module.quiet
        self.assertTrue(issubclass(scene_class, Scene))
        self.assertEqual(scene_class.__module__, module.__name__)
        self.assertTrue(scene_class._flat_scene)

    def test_the_class_called_is_the_scenes_kind(self):
        module = load_scene_module(self.write('orbit.py', "s = ThreeDScene()\nadd(Sphere())\n"))
        self.assertTrue(issubclass(module.orbit, ThreeDScene))
        self.assertEqual(module.orbit._scene_handle, 's')

    def test_a_class_manimcanvas_does_not_have_is_refused(self):
        path = self.write('other.py', "from somewhere import StageScene\nStageScene()\n")
        with self.assertRaisesRegex(SourceMapError, "not one of manimcanvas's scene classes"):
            load_scene_module(path)


class TestHeadlessRun(unittest.TestCase):
    def setUp(self):
        self.run = HeadlessScene(FLAT, NAME)
        self.scene = self.run.scene

    def tearDown(self):
        self.run.close()

    def test_it_checkpoints_by_unit_and_stops_at_cells(self):
        self.run.run_all()
        checkpoints = self.scene.animation_checkpoints
        self.assertIsNone(self.scene._unit_error)
        self.assertEqual(
            [cp['unit_index'] for cp in checkpoints], [-1, 0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(
            [bool(cp.get('stop')) for cp in checkpoints],
            [False, True, False, False, True, False, True, False])
        namespace = self.scene._live_namespace
        self.assertEqual(namespace['total'], 2.0)
        self.assertIn(namespace['circle'], self.scene.mobjects)
        self.assertAlmostEqual(namespace['circle'].get_center()[0], 0.5)
        self.assertAlmostEqual(namespace['circle'].get_center()[1], 0.5)

    def test_one_scene_runs_and_the_declaration_is_it(self):
        self.run.close()
        self.run = HeadlessScene(FLAT.replace("Scene()\n", "s = Scene()\n", 1), NAME)
        self.scene = self.run.scene
        self.run.run_all()
        self.assertIsNone(self.scene._unit_error)
        self.assertIs(self.scene._live_namespace['s'], self.scene)
        for checkpoint in self.scene.animation_checkpoints:
            self.assertIs(checkpoint['namespace'].get('s', self.scene), self.scene)

    def test_qualified_animation_import_uses_the_same_scene_and_cell_stops(self):
        source = textwrap.dedent("""\
            from manimcanvas import Circle, RIGHT
            import manimcanvas.animation as anim
            s = anim.Scene()
            circle = Circle()
            anim.add(circle)
            # %%
            anim.play(circle.animate.shift(RIGHT), run_time=0.05)
            anim.pause()
        """)
        run = HeadlessScene(source, NAME)
        self.addCleanup(run.close)
        run.run_all()
        scene = run.scene
        self.assertIsNone(scene._unit_error)
        self.assertIs(scene._live_namespace["s"], scene)
        self.assertAlmostEqual(scene._live_namespace["circle"].get_center()[0], 1.0)
        self.assertEqual([bool(cp.get("stop")) for cp in scene.animation_checkpoints],
                         [False, True, False, True])

    def test_right_runs_a_cell_and_rests_at_its_end(self):
        stops = []
        for _ in range(3):
            self.scene.advance_to_next_pausepoint()
            stops.append(self.scene.current_animation_index)
        self.assertEqual(stops, [1, 4, 6])
        self.assertTrue(self.scene.animation_checkpoints[4].get('stop'))

    def test_an_edit_replays_from_the_unit_it_touched(self):
        self.run.run_all()
        edited = FLAT.replace("shift(UP * step)", "shift(UP * step * 2)")
        self.run.save(edited, 16)
        self.assertEqual(self.scene.current_animation_index, 3)
        self.assertEqual(
            [cp['unit_index'] for cp in self.scene.animation_checkpoints], [-1, 0, 1, 2])
        circle = self.scene._live_namespace['circle']
        self.assertAlmostEqual(circle.get_center()[1], 1.0)

    def test_an_edit_is_seen_though_the_source_was_mapped_since_the_save(self):
        # The viewer maps the source for its rail between a save and the
        # watcher's poll: the edit is read against the units the
        # checkpoints were made from, not against whatever was mapped last
        self.run.run_all()
        self.run.write(FLAT.replace("shift(UP * step)", "shift(UP * step * 2)"))
        self.scene._get_source_units()
        self.scene._on_file_changed({'earliest_changed_line': 16})
        self.scene._file_changed_flag = False
        self.scene._handle_file_change()
        self.assertEqual(self.scene.current_animation_index, 3)
        self.assertAlmostEqual(self.scene._live_namespace['circle'].get_center()[1], 1.0)

    def test_an_edit_to_the_first_cell_replays_from_the_start(self):
        self.run.run_all()
        self.run.save(FLAT.replace("step = 0.5", "step = 1.0"), 5)
        self.assertEqual(self.scene.current_animation_index, 1)
        self.assertEqual(self.scene._live_namespace['step'], 1.0)
        self.run.run_all()
        self.assertAlmostEqual(self.scene._live_namespace['circle'].get_center()[0], 1.0)

    def test_a_save_that_moves_only_marks_and_outputs_replays_nothing(self):
        self.run.run_all()
        before = [cp['serial'] for cp in self.scene.animation_checkpoints]
        marked = FLAT.replace("# %%\ncircle", "# %% [1]\ncircle")
        marked = marked.replace("add(circle)\n", "add(circle)\n#-> drawn\n")
        self.run.save(marked, 10)
        self.assertEqual(
            [cp['serial'] for cp in self.scene.animation_checkpoints], before)
        self.assertEqual(self.scene.current_animation_index, 7)
        # The lines moved under the units, and the next edit still lands
        self.run.save(marked.replace("Square()", "Square().scale(2)"), 20)
        self.assertEqual(self.scene.current_animation_index, 5)
        self.assertAlmostEqual(self.scene._live_namespace['square'].get_width(), 4.0)

    def test_a_save_while_presenting_is_handled_on_leaving(self):
        # The watcher is off meanwhile, and starts again from the version
        # presented: the edit is read against its units, as at any save
        viewer, toggle = SimpleNamespace(scene=self.scene), {'type': 'present'}
        with patch.object(SimpleFileWatcher, 'start', poll):
            WebViewer._handle_event(viewer, toggle)
            self.run.write(FLAT.replace("shift(UP * step)", "shift(UP * step * 2)"))
            WebViewer._handle_event(viewer, toggle)
        self.assertTrue(self.scene._file_changed_flag, "the save was not reported")
        self.scene._handle_file_change()
        self.assertEqual(self.scene.current_animation_index, 3)
        self.assertAlmostEqual(self.scene._live_namespace['circle'].get_center()[1], 1.0)


class FlatViewerE2E(_ViewerHarness, unittest.TestCase):
    """A flat file in the real viewer, over its socket: the right arrow
    steps cell by cell, and the watcher follows saves by what the code
    says, not by what the marks and stored outputs say."""

    SOURCE = FLAT
    SCENE = "flat_viewer_scene"
    FILENAME = "flat_viewer_scene.py"

    @staticmethod
    def _press(ws, key):
        ws.send(json.dumps({"type": "key", "action": "down", "key": key}))
        ws.send(json.dumps({"type": "key", "action": "up", "key": key}))

    def _last_state(self, ws, seconds):
        _, messages = self._collect(ws, seconds)
        states = [m for m in messages if m.get("type") == "state"]
        return states[-1] if states else None

    def _save(self, source):
        with open(os.path.join(self.tmpdir.name, self.FILENAME), "w") as f:
            f.write(source)

    def test_cells_step_and_saves_follow_the_code(self):
        with self._connect() as ws:
            state = self._last_state(ws, 1.0)
            self.assertEqual((state["current"], state["count"]), (0, 1))
            stops = []
            for _ in range(3):
                self._press(ws, "ArrowRight")
                state = self._last_state(ws, 1.5) or state
                stops.append(state["current"])
            self.assertEqual(stops, [1, 4, 6])

            # A run number, a title and a stored output: nothing replays
            marked = FLAT.replace("# %%\ncircle", "# %% Circle [1]\ncircle")
            marked = marked.replace("add(circle)\n", "add(circle)\n#-> drawn\n")
            self._save(marked)
            quiet = self._last_state(ws, 2.5)
            if quiet is not None:
                self.assertEqual((quiet["current"], quiet["count"]), (6, 7))

            # An edit to the second play of the third cell replays from it
            self._save(marked.replace("shift(UP * step)", "shift(UP * step * 2)"))
            deadline = time.time() + 6
            state = None
            while time.time() < deadline:
                state = self._last_state(ws, 0.5) or state
                if state is not None and state["count"] == 4:
                    break
            self.assertIsNotNone(state, "no state after the edit")
            self.assertEqual((state["current"], state["count"]), (3, 4))


if __name__ == '__main__':
    unittest.main()
