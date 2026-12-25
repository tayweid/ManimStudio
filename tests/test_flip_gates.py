"""benchmarks.flip_gates (docs/phase_b4_plan.md, "The flips"): the stacks
it serializes are the other harnesses' variants, its serializers take turns
on a real headless scene, and the complete frame, the verdict and the pixel
pick on stand-in reports. No episode, no TeX, no GPU."""

import json
import tempfile
import textwrap
from pathlib import Path
import unittest

from unittest.mock import patch

import numpy as np

from benchmarks import browser_frames, episode_frames, flip_gates, gpu_borders
from tests import surface_fixtures
from tests.phase_a import requires_lyon


class Stacks(unittest.TestCase):
    def test_a_flip_is_the_variant_the_other_harnesses_measure(self):
        pairs = {name: (image, reference) for name, image, reference in episode_frames.PIXEL_PAIRS}
        for flip, (browser, frames) in flip_gates.FLIPS.items():
            with self.subTest(flip=flip):
                self.assertIn(browser, browser_frames.ENVIRONMENTS)
                self.assertIn(frames, episode_frames.VARIANTS)
                self.assertEqual(pairs[flip_gates.PIXEL_PAIRS[flip]][0], frames)
                for pair in flip_gates.REPORTED_PAIRS.get(flip, ()):
                    self.assertEqual(pairs[pair], (frames, "gpu_border"))
                (a, a_renderer, _), (b, b_renderer, environment) = flip_gates.stacks(flip)
                self.assertEqual((a, a_renderer), ("phase_a", "phase_a"))
                if flip == "phase_b":
                    # The viewer's forced Phase B, its patch source taken
                    # out as the selection's is, its plays recording GPU
                    # programs; judged against Phase A, its pixels against
                    # the stack with nets and no programs.
                    self.assertEqual((b, b_renderer), ("phase_b_forced", "phase_b"))
                    self.assertIsNone(environment["MANIMS_PATCH_SOURCE"])
                    self.assertEqual(gpu_borders.ROUTES[episode_frames.SAMPLED_AS[frames]], "phase_b")
                    self.assertEqual(pairs[flip_gates.PIXEL_PAIRS[flip]], (frames, "nets"))
                    continue
                self.assertEqual((b, b_renderer), (browser, "triangles"))
                self.assertEqual(pairs[flip_gates.PIXEL_PAIRS[flip]], (frames, "gpu_border"))
                # The stack episode_frames draws the flip's pixels and GPU with.
                for key, value in gpu_borders.SWITCHES[frames].items():
                    self.assertEqual(environment[key], value, key)
        self.assertEqual(flip_gates.PHASE_A, ("phase_a", "gpu_border"))
        self.assertEqual(gpu_borders.ROUTES["gpu_border"], "phase_a")

    def test_phase_b_as_the_default_measures_the_stack_without_programs_beside_it(self):
        names = [name for name, _, _ in flip_gates.stacks("phase_b", diagnostics=True)]
        self.assertEqual(names, ["phase_a", "phase_b_forced", "nets"])
        _, renderer, environment = flip_gates.stacks("phase_b", diagnostics=True)[2]
        self.assertEqual(renderer, "triangles")
        # The surfaces as nets and no programs, whatever the defaults say.
        for key, value in gpu_borders.SWITCHES["nets"].items():
            self.assertEqual(environment[key], value, key)
        self.assertEqual(flip_gates.stacks("nets", diagnostics=True), flip_gates.stacks("nets"))
        self.assertEqual(flip_gates.PLAY_ENVIRONMENTS["phase_b_forced"], {"MANIMS_PROGRAMS": "gpu"})
        self.assertIn("navigations", flip_gates.FLIP_SWITCHES["phase_b"])

    def test_the_fixtures_draw_nets_as_the_harnesses_do(self):
        self.assertEqual(surface_fixtures.NETS, browser_frames.ENVIRONMENTS["nets"])


SCENE = textwrap.dedent('''\
    from manimcanvas import *

    class Flips(Scene):
        def construct(self):
            square = Square(fill_opacity=1)
            self.play(FadeIn(square), run_time=0.2)
            self.pause()
            clock = ValueTracker(0)
            dot = Dot().add_updater(lambda d, dt: d.shift(RIGHT * dt))
            self.add(clock, dot)
            self.play(square.animate.shift(RIGHT), run_time=0.3)
            self.pause()
    ''')


class Serialize(unittest.TestCase):
    """The four serializers on a real headless scene: a still pausepoint,
    a ticked one, their camera moves and plays. Phase A's need the Lyon
    helper."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        path = Path(self.tmpdir.name) / "flips.py"
        path.write_text(SCENE)
        self.scene, error = episode_frames.load_episode(path, "Flips")
        self.assertIsNone(error)

    def tearDown(self):
        self.scene.camera.release()
        self.tmpdir.cleanup()

    @requires_lyon
    def test_the_serializers_take_turns_per_class(self):
        scene = self.scene
        indices = episode_frames.select_frames(scene.animation_checkpoints)
        frames = flip_gates.measure_serialize(scene, indices, "patches", samples=2, warmups=1, replays=1,
                                              tick_updaters=True, play_frames=True, camera_moves=True)
        keys = ["phase_a_f7", "phase_a_f8", "phase_a_patches_f7", "phase_a_patches_f8"]
        still, ticked = frames
        self.assertEqual((still["class"], ticked["class"]), ("pausepoint", "ticked"))
        for frame in frames:
            block = frame[frame["class"]]
            self.assertEqual(list(block), keys)
            self.assertTrue(all(block[key]["n"] == 2 for key in keys))
            self.assertEqual(list(frame["camera"]), keys)
            self.assertTrue(all(frame["camera"][key]["n"] == 2 * 3 for key in keys), "two rounds of three moves")
            play = frame["play"]
            self.assertEqual(play["checkpoint"], frame["checkpoint"] - 1)
            for key in keys:
                self.assertEqual(len(play[key]["per_frame_p50"]), len(play["measured_frames"]))
                self.assertEqual(play[key]["n"], len(play["measured_frames"]))
        # A still frame sends a negotiated page nothing, a full frame each
        # round otherwise; a tick moves the dot, and a camera move is a delta.
        for name in ("phase_a", "phase_a_patches"):
            self.assertEqual((still["pausepoint"][name + "_f8"]["sent"], still["pausepoint"][name + "_f7"]["sent"]),
                             (0, 2), name)
            self.assertEqual(ticked["ticked"][name + "_f8"]["sent"], 2, name)
            self.assertEqual(still["camera"][name + "_f8"]["sent"], 6, name)
        by_frame = flip_gates.serialize_by_frame(frames, "phase_a_patches_f8")
        self.assertEqual(sorted(by_frame), sorted([(still["checkpoint"], "pausepoint"), (still["checkpoint"], "camera"),
                                                   (still["checkpoint"], "play"), (ticked["checkpoint"], "ticked"),
                                                   (ticked["checkpoint"], "camera"), (ticked["checkpoint"], "play")]))


    @requires_lyon
    def test_a_navigation_and_the_recorded_streams(self):
        """B5.10: a step from the frame measured before, each serializer
        restoring for itself, its first round a warmup; every message each
        serializer made recorded in order as its stream, the Phase B plays
        recording programs and the diagnostic stack beside them."""
        scene = self.scene
        indices = episode_frames.select_frames(scene.animation_checkpoints)
        record = {(name, fmt): [] for name, _, _ in flip_gates.stacks("phase_b", diagnostics=True)
                  for fmt in flip_gates.FORMATS}
        frames = flip_gates.measure_serialize(scene, indices, "phase_b", samples=2, warmups=1, replays=1,
                                              tick_updaters=True, play_frames=True, camera_moves=True,
                                              navigations=3, record=record, diagnostics=True)
        keys = [flip_gates.key_name(*key) for key in record]
        self.assertEqual(len(keys), 6)
        still, ticked = frames
        self.assertNotIn("navigation", still, "the first frame has no frame before it")
        navigation = ticked["navigation"]
        self.assertEqual(sorted(navigation), sorted(keys))
        for key in keys:
            self.assertEqual((navigation[key]["n"], len(navigation[key]["per_round_ms"])), (2, 3))
            self.assertEqual(navigation[key]["first_ms"], navigation[key]["per_round_ms"][0])
            self.assertEqual(navigation[key]["previous"], still["checkpoint"])
        for name in ("phase_a", "phase_b_forced", "nets"):
            self.assertEqual(navigation[name + "_f8"]["sent"], 2, "a step between frames sends a delta")
            self.assertIn((ticked["checkpoint"], "navigation"), flip_gates.serialize_by_frame(frames, name + "_f8"))
        for (name, fmt), messages in record.items():
            entries = [fields for _, fields in messages]
            classes = [entry["cls"] for entry in entries]
            self.assertEqual(classes[0], "seek")
            self.assertEqual(classes.count("navigation"), 3)
            self.assertEqual(classes.count("navigation_base"), 3)
            self.assertEqual([entry["warmup"] for entry in entries if entry["cls"] == "navigation"],
                             [True, False, False])
            self.assertEqual(classes.count("camera"), 3 * 3 * 2, "three moves a round, two frames")
            if fmt == 7:
                self.assertTrue(all(message is not None for message, _ in messages))
            else:
                self.assertTrue(any(message is None for message, fields in messages if fields["cls"] == "pausepoint"))
        # Each stream is the stack it names: Phase A fills with meshes, the
        # engine with patches, and only the forced Phase B's frames say so.
        from manimcanvas.web.geometry import parse_geometry_message

        def drawn(name):
            headers = [parse_geometry_message(message)[0] for message, _ in record[(name, 7)]]
            return ({header["renderer"] for header in headers},
                    {batch["pipeline"] for header in headers for batch in header["batches"]})

        self.assertEqual(drawn("phase_a"), ({"triangles"}, {"surface", "stroke"}))
        self.assertEqual(drawn("phase_b_forced"), ({"phase_b"}, {"patch", "stroke"}))
        self.assertEqual(drawn("nets"), ({"triangles"}, {"patch", "stroke"}))
        # The Phase B plays record GPU programs (format 8: a program run's
        # scalars op), Phase A's and the nets stack's none.
        def programs(name):
            found = 0
            for message, fields in record[(name, 8)]:
                if message is not None and fields["cls"] == "play":
                    header, _ = parse_geometry_message(message)
                    found += len(header.get("scalars", ())) + sum(bool(batch.get("program"))
                                                                  for splice in header.get("splices", ())
                                                                  for batch in splice[2])
            return found

        self.assertGreater(programs("phase_b_forced"), 0)
        self.assertEqual((programs("phase_a"), programs("nets")), (0, 0))
        with tempfile.TemporaryDirectory() as tmp:
            streams = flip_gates.write_streams(Path(tmp), scene, record)
            self.assertEqual(sorted(streams), sorted(keys))
            meta = json.loads((Path(tmp) / "phase_b_forced_f8" / "scene.json").read_text())
            self.assertEqual(meta["format_version"], 8)
            self.assertEqual([entry["index"] for entry in meta["frames"]], list(range(len(record[("phase_b_forced", 8)]))))
            self.assertEqual(sum(entry["len"] for entry in meta["frames"]), streams["phase_b_forced_f8"]["bytes"])


    def test_a_first_visit_is_measured_by_a_serializer_alone(self):
        """B5.10: a step from each measured frame to the next, restored for
        the first time, for one serializer; the seek and the steps' bases
        are warmups."""
        scene = self.scene
        indices = episode_frames.select_frames(scene.animation_checkpoints)
        name, renderer, environment = flip_gates.stacks("phase_b")[1]
        record = {(name, 8): []}
        frames = flip_gates.measure_first_visits(scene, indices, {(name, 8): (renderer, environment, {})},
                                                 record=record)
        self.assertEqual(len(frames), len(indices) - 1)
        frame = frames[0]
        self.assertEqual((frame["checkpoint"], frame["previous"]), (indices[1], indices[0]))
        self.assertEqual(list(frame["first_visit"]), ["phase_b_forced_f8"])
        self.assertTrue(frame["first_visit"]["phase_b_forced_f8"]["sent"], "a step between frames sends a delta")
        self.assertEqual([(fields["cls"], fields["warmup"]) for _, fields in record[(name, 8)]],
                         [("seek", True), ("first_visit_base", True), ("first_visit", False)])

    @requires_lyon
    def test_the_first_visits_run_a_process_a_serializer_and_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "first"
            flip_gates.main(["serialize", "--flip", "phase_b", "--scene", str(Path(self.tmpdir.name) / "flips.py"),
                             "Flips", "--first-visits", "--record", "--output", str(out)])
            report = json.loads((out / "report.json").read_text())
            keys = ["phase_a_f7", "phase_a_f8", "phase_b_forced_f7", "phase_b_forced_f8"]
            self.assertTrue(report["first_visits"])
            self.assertEqual(sorted(report["processes"]), keys)
            self.assertEqual(sorted(report["streams"]), keys)
            self.assertEqual(sorted(report["frames"][0]["first_visit"]), keys)
            self.assertTrue(report["source_files_unchanged_during_run"])
            streams = flip_gates.recorded_streams(out, report)
            self.assertEqual([entry["cls"] for entry in streams["phase_a_f7"]],
                             ["seek", "first_visit_base", "first_visit"])
            measured = flip_gates.measured_of({"flip": "phase_b", "frames": []}, report)
            self.assertEqual((measured["first_visits"], measured["classes"]), (True, ["first_visit"]))


def browser_rows(checkpoint, cls, page, sent=True, count=3):
    phase = {"ticked": "pausepoint", "pausepoint": "pausepoint"}.get(cls, cls)
    return [{"checkpoint": checkpoint, "phase": phase, "warmup": False, "cold": False,
             "updaters_ticked": cls == "ticked", "page_ms": page, "sent": sent} for _ in range(count)]


def gpu_report(values, column="gpu_total_ms"):
    """An episode_frames report: {(checkpoint, phase, ticked): [ms, ...]}
    per variant, as ``column`` (an attribution run's gpu_total_ms, or a
    flag-off run's wall clock)."""
    frames, variants = {}, {}
    for variant, rows in values.items():
        samples = []
        for (checkpoint, phase, ticked), gpus in rows.items():
            frame = frames.setdefault(checkpoint, {"checkpoint": checkpoint, "updaters_ticked": False})
            if phase == "pausepoint":
                frame["updaters_ticked"] = ticked
            samples += [{"checkpoint": checkpoint, "phase": phase, "warmup": False, column: gpu} for gpu in gpus]
            samples.append({"checkpoint": checkpoint, "phase": phase, "warmup": True, column: 99.})
        variants[variant] = {"samples": samples}
    return {"frames": list(frames.values()), "variants": variants}


class Complete(unittest.TestCase):
    """Two frames, a still (2) and a ticked one (5, with its play): per
    frame serialize + page + sent GPU, then the class's median."""

    def reports(self):
        def serialize_block(ms):
            return {name: {"p50": value, "min": value, "n": 12, "sent": 12} for name, value in ms.items()}

        serialize = {"frames": [
            {"checkpoint": 2, "class": "pausepoint",
             "pausepoint": serialize_block({"phase_a_f7": 1., "phase_a_f8": 1., "nets_f7": 2.,
                                            "nets_f8": 2.})},
            {"checkpoint": 5, "class": "ticked",
             "ticked": serialize_block({"phase_a_f7": 3., "phase_a_f8": 3., "nets_f7": 3., "nets_f8": 3.}),
             "play": {name: {"per_frame_p50": [4., 6.]} for name in
                      ("phase_a_f7", "phase_a_f8", "nets_f7", "nets_f8")}}]}
        browser = {"variants": {}}
        for name, page in (("phase_a", .5), ("nets", .5)):
            browser["variants"][name] = {"rows": browser_rows(2, "pausepoint", page) + browser_rows(5, "ticked", page)
                                         + browser_rows(5, "play", 1.)}
            # Format 8: the still is not sent, the ticked frame is.
            browser["variants"][name + "_delta"] = {"rows": browser_rows(2, "pausepoint", 0., sent=False)
                                                    + browser_rows(5, "ticked", .2) + browser_rows(5, "play", .8)}
        gpu = [gpu_report({"gpu_border": {(2, "pausepoint", False): [2., 2., 4.], (5, "pausepoint", True): [3.],
                                          (5, "play", False): [5.]},
                           "nets": {(2, "pausepoint", False): [3., 3., 1.], (5, "pausepoint", True): [3.],
                                    (5, "play", False): [5.]}})]
        return serialize, browser, gpu

    def test_the_complete_frame_is_serialize_page_and_the_gpu_of_what_was_sent(self):
        serialize, browser, gpu = self.reports()
        complete = flip_gates.complete_frames(serialize, browser, gpu, "nets")
        still = complete["7"]["phase_a"]["pausepoint"]
        self.assertEqual((still["frames"], still["complete_ms"]), (1, 1. + .5 + 2.))
        self.assertEqual(still["gpu_min_ms"], 2.)
        self.assertEqual(complete["7"]["nets"]["pausepoint"]["complete_ms"], 2. + .5 + 3.)
        # Format 8 sends the still nothing: its serialize alone.
        self.assertEqual(complete["8"]["phase_a"]["pausepoint"]["complete_ms"], 1.)
        self.assertEqual(complete["8"]["phase_a"]["ticked"]["complete_ms"], 3. + .2 + 3.)
        play = complete["8"]["nets"]["play"]
        self.assertEqual((play["frames"], play["checkpoints"]), (2, 1))
        self.assertEqual([frame["complete_ms"] for frame in play["per_frame"]], [4. + .8 + 5., 6. + .8 + 5.])
        self.assertEqual(play["complete_ms"], 5. + .8 + 5.)
        self.assertNotIn("camera", complete["7"]["phase_a"])

        judged = flip_gates.verdict(complete, "nets", 1.05)
        self.assertAlmostEqual(judged["7"]["pausepoint"]["ratio"], 5.5 / 3.5)
        self.assertFalse(judged["7"]["pausepoint"]["within_limit"])
        self.assertAlmostEqual(judged["8"]["pausepoint"]["ratio"], 2.)
        self.assertTrue(judged["8"]["ticked"]["within_limit"])
        self.assertTrue(judged["8"]["play"]["within_limit"])
        table = flip_gates.markdown_table({"flip": "nets", "limit": 1.05, "complete": complete, "verdict": judged,
                                           "pixels": None})
        self.assertEqual(len(table.splitlines()), 2 + 6)
        self.assertIn("**no**", table)

    def test_the_flag_off_check_reads_the_wall_clock_of_the_runs_without_stamps(self):
        # The nets' play frame reads 5 ms of GPU stamped and 4 by the flag-off
        # wall clock: the check charges the frame what the flag-off run took.
        serialize, browser, _ = self.reports()
        flag_off = [gpu_report({"gpu_border": {(2, "pausepoint", False): [2.], (5, "pausepoint", True): [3.],
                                               (5, "play", False): [5.]},
                                "nets": {(2, "pausepoint", False): [3.], (5, "pausepoint", True): [3.],
                                         (5, "play", False): [4.]}}, column=flip_gates.FLAG_OFF_GPU)]
        checked = flip_gates.complete_frames(serialize, browser, flag_off, "nets", flip_gates.FLAG_OFF_GPU)
        self.assertEqual([frame["complete_ms"] for frame in checked["8"]["nets"]["play"]["per_frame"]],
                         [4. + .8 + 4., 6. + .8 + 4.])
        self.assertEqual(flip_gates.complete_frames(serialize, browser, flag_off, "nets"), {"7": {
            "phase_a": {}, "nets": {}}, "8": {"phase_a": {}, "nets": {}}}, "no stamps, no frames")
        judged = flip_gates.verdict(checked, "nets", 1.05)
        self.assertAlmostEqual(judged["8"]["play"]["ratio"], (5. + .8 + 4.) / (5. + .8 + 5.))
        summary = {"flip": "nets", "limit": 1.05, "complete": checked, "verdict": judged, "pixels": None,
                   "flag_off_check": judged}
        self.assertIn("ratio, GPU part flag off", flip_gates.markdown_table(summary))

    def test_a_browser_report_without_the_format_8_stream_is_refused(self):
        serialize, browser, gpu = self.reports()
        del browser["variants"]["nets_delta"]
        with self.assertRaisesRegex(ValueError, "--deltas"):
            flip_gates.complete_frames(serialize, browser, gpu, "nets")

    def test_the_pixel_verdict_is_the_worst_frame_each_frame_counted_once(self):
        def frame(checkpoint, still, play, target, inside):
            return {"checkpoint": checkpoint, "pixels": {"nets_vs_gpu_border": pair(still)},
                    "play": {"checkpoint": target, "pixel_frames": inside,
                             "pixels": {"nets_vs_gpu_border": {**pair(play), "play_frame": inside[-1]}}}}

        def pair(fraction):
            return {"fraction_pixels_rgb_over24": fraction, "max_rgba": 30.}

        # Two pausepoints after one play (a pause between them) share its
        # frames; a second run over the same frames adds none.
        report = {"frames": [frame(2, .001, .004, 1, [3, 4, 5]), frame(3, .002, .004, 1, [3, 4, 5]),
                             frame(6, .0, .0, 5, [0, 1])]}
        pixels = flip_gates.pixels_of([report, report], "nets")
        self.assertEqual((pixels["frames"], pixels["pausepoints"], pixels["play_frames"]), (3 + 5, 3, 5))
        self.assertEqual((pixels["worst"]["checkpoint"], pixels["worst"]["phase"], pixels["worst"]["play_frame"]),
                         (2, "play", 5))
        self.assertTrue(pixels["passes"])
        pixels = flip_gates.pixels_of([{"frames": [frame(2, .001, .006, 1, [0])]}], "nets")
        self.assertFalse(pixels["passes"])

    def test_the_command_refuses_pixels_of_a_plays_last_sampled_frame(self):
        serialize, browser, gpu = self.reports()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = {"frames": [{"checkpoint": 5, "play": {"checkpoint": 4, "pixels": {}}}]}
            for name, report in (("serialize", serialize), ("browser", browser),
                                 ("gpu", {**gpu[0], "gpu_timestamps": True}), ("pixels", old)):
                (root / name).mkdir()
                report = {**report, "scene": {"measured_checkpoints": [2, 5]}, "git": {}}
                (root / name / "report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(SystemExit, "landing"):
                flip_gates.main(["complete", "--flip", "nets", "--serialize", str(root / "serialize"),
                                 "--browser", str(root / "browser"), "--gpu", str(root / "gpu"),
                                 "--pixels", str(root / "pixels"), "--limit", "1.05", "--output", str(root / "out")])

    def test_the_command_records_what_the_serialize_run_measured_and_the_inputs_sources(self):
        # What the gate command reads of a run: the serialize run's switches
        # and classes, and the sources its inputs hashed (one of them
        # hashed a.py otherwise).
        serialize, browser, gpu = self.reports()
        serialize = {**serialize, "tick_updaters": True, "play_frames": True, "camera_moves": False,
                     "source_files_sha256": {"a.py": "1", "b.py": "2"}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, report in (("serialize", serialize), ("browser", {**browser, "source_files_sha256": {"a.py": "1"}}),
                                 ("gpu", {**gpu[0], "gpu_timestamps": True, "source_files_sha256": {"a.py": "9"}})):
                (root / name).mkdir()
                report = {**report, "scene": {"measured_checkpoints": [2, 5]}, "git": {"commit": "c0ffee"}}
                (root / name / "report.json").write_text(json.dumps(report))
            with patch("sys.stdout"):
                flip_gates.main(["complete", "--flip", "nets", "--serialize", str(root / "serialize"),
                                 "--browser", str(root / "browser"), "--gpu", str(root / "gpu"), "--limit", "1.05",
                                 "--output", str(root / "out")])
            summary = json.loads((root / "out" / "summary.json").read_text())
        self.assertEqual(summary["measured"], {"tick_updaters": True, "play_frames": True, "camera_moves": False,
                                               "classes": ["pausepoint", "ticked", "play"]})
        self.assertEqual((summary["source_files_sha256"], summary["source_files_disagree"]),
                         ({"a.py": "1", "b.py": "2"}, ["a.py"]))
        commits = summary["input_commits"]
        self.assertEqual({state["commit"] for state in (commits["serialize"], commits["browser"], *commits["gpu"])},
                         {"c0ffee"})

    def test_the_command_refuses_reports_of_other_frames(self):
        serialize, browser, gpu = self.reports()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, report, frames in (("serialize", serialize, [2, 5]), ("browser", browser, [2, 5]),
                                         ("gpu", {**gpu[0], "gpu_timestamps": True}, [2, 6])):
                (root / name).mkdir()
                report = {**report, "scene": {"measured_checkpoints": frames}, "git": {}}
                (root / name / "report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(SystemExit, "other frames"):
                flip_gates.main(["complete", "--flip", "nets", "--serialize", str(root / "serialize"),
                                 "--browser", str(root / "browser"), "--gpu", str(root / "gpu"), "--limit", "1.05",
                                 "--output", str(root / "out")])


class Device(unittest.TestCase):
    """B5.10's complete frame from a recorded stream played on the device:
    each message's serialize, its page and GPU on the device over every
    run (the page a median over the plain rounds, the GPU a mean over the
    stamped ones), per unit and then per class, with an interval from
    resampling the units, the rounds and the runs; an unsent message costs
    its serialize alone."""

    @staticmethod
    def stream(serialize, gpu, page=.1, done=2., sent=True, runs=1, scale=(1.,)):
        """Entries and device rows (``runs`` of them a message, the GPU of
        run r scaled by ``scale[r]``): a still frame at 2 (two warmup
        rounds, two measured, the second unsent under ``sent`` False), a
        camera move, a play of two frames over two replays and a
        navigation of three rounds (the first a warmup), and a first visit
        to 3."""
        entries, played = [], {}

        def add(fields, ms, gpus, length=100):
            index = len(entries)
            entries.append({"index": index, "len": length, "serialize_ms": ms, **fields})
            if length:
                played[index] = [{"index": index, "page": [page, page * 3, page], "done": [done] * 3,
                                  "gpu": [value * scale[run % len(scale)] for value in gpus],
                                  "passes": [2] * len(gpus)} for run in range(runs)]

        add({"checkpoint": 2, "cls": "seek", "warmup": True}, 50., [9.])
        add({"checkpoint": 2, "cls": "pausepoint", "warmup": True}, 9., [9.])
        add({"checkpoint": 2, "cls": "pausepoint", "warmup": False}, serialize, gpu)
        add({"checkpoint": 2, "cls": "pausepoint", "warmup": False}, serialize, gpu, 100 if sent else 0)
        add({"checkpoint": 2, "cls": "camera", "warmup": False, "move": "pan"}, 2 * serialize, gpu)
        for replay in range(2):
            for k in (4, 5):
                add({"checkpoint": 2, "cls": "play", "warmup": False, "play_frame": k, "replay": replay},
                    serialize + k, gpu)
        for turn in range(3):
            add({"checkpoint": 3, "cls": "navigation_base", "warmup": True, "round": turn}, 7., [9.])
            add({"checkpoint": 3, "cls": "navigation", "warmup": turn == 0, "round": turn}, 4. if turn else 8., gpu)
        add({"checkpoint": 3, "cls": "first_visit_base", "warmup": True}, 7., [9.])
        add({"checkpoint": 3, "cls": "first_visit", "warmup": False}, 11., gpu)
        return entries, played

    def test_a_class_is_its_units_each_the_mean_of_its_messages_device_parts(self):
        entries, played = self.stream(1., [1., 1.262144, 1.])
        classes = flip_gates.device_classes(entries, played)
        self.assertEqual(sorted(classes), ["camera", "first_visit", "navigation", "pausepoint", "play"])
        still = classes["pausepoint"]
        self.assertEqual((still["frames"], still["per_frame"][0]["messages"]), (1, 2), "warmups left out")
        self.assertAlmostEqual(still["gpu_ms"], 3.262144 / 3, msg="the mean of the stamped rounds")
        self.assertAlmostEqual(still["page_ms"], .1, msg="the median of the plain rounds")
        self.assertAlmostEqual(still["complete_ms"], 1. + .1 + 3.262144 / 3)
        self.assertAlmostEqual(still["complete_done_ms"], 1. + .1 + 2.)
        play = classes["play"]
        self.assertEqual((play["frames"], play["checkpoints"]), (2, 1))
        self.assertEqual([frame["serialize_ms"] for frame in play["per_frame"]], [5., 6.])
        self.assertEqual(classes["navigation"]["serialize_ms"], 4., "a revisit: the rounds after the first")
        self.assertEqual(classes["first_visit"]["serialize_ms"], 11.)
        # A format 8 frame the stream did not send: its serialize, no page
        # or GPU, and the unit's parts are the means over its messages.
        entries, played = self.stream(1., [2., 2., 2.], sent=False)
        still = flip_gates.device_classes(entries, played)["pausepoint"]
        self.assertEqual((still["sent"], still["gpu_ms"], still["page_ms"]), (.5, 1., .05))
        # A sent message the device did not time, in any run, is an error.
        del played[2]
        with self.assertRaisesRegex(ValueError, "did not time"):
            flip_gates.device_classes(entries, played)
        entries, played = self.stream(1., [2.], runs=2)
        played[2][1] = None
        with self.assertRaisesRegex(ValueError, "every run"):
            flip_gates.device_classes(entries, played)

    def test_the_runs_are_pooled_and_the_interval_spans_them(self):
        # Three runs whose GPU reads 1x, 2x and 1x: the message's GPU is the
        # mean over every stamped round of every run, and the interval over
        # the runs spans what one run alone would have read.
        entries, played = self.stream(1., [1., 1., 1.], runs=3, scale=(1., 2., 1.))
        classes = flip_gates.device_classes(entries, played)
        self.assertAlmostEqual(classes["pausepoint"]["gpu_ms"], 4 / 3)
        reference_entries, reference_played = self.stream(1., [1., 1., 1.], runs=3)
        samples = {name: flip_gates.class_samples(entries_, played_, "pausepoint")
                   for name, (entries_, played_) in (("b", (entries, played)),
                                                     ("a", (reference_entries, reference_played)))}
        units, serialize, page, gpu = samples["b"]
        self.assertEqual(units, [(2,)])
        self.assertEqual(page.shape, (1, 2, 3, 3))
        self.assertFalse(np.isnan(page).any(), "two messages, three runs of three plain rounds")
        # The resample that draws every unit, run and round once is the point.
        every = np.arange(3)
        point = flip_gates.resampled_complete(samples["b"], np.arange(1), every, np.tile(every, (3, 1)),
                                              np.tile(every, (3, 1)))
        self.assertAlmostEqual(point, classes["pausepoint"]["complete_ms"])
        interval = flip_gates.ratio_interval(samples["b"], samples["a"], resamples=400)
        ratio = classes["pausepoint"]["complete_ms"] / flip_gates.device_classes(
            reference_entries, reference_played)["pausepoint"]["complete_ms"]
        self.assertLess(interval[0], ratio)
        self.assertGreater(interval[1], ratio)
        self.assertAlmostEqual(interval[0], (1 + .1 + 1) / 2.1, msg="every run drawn one that read 1x")
        # Its top: two or three of the draws the run that read 2x (a draw
        # of three runs is all three that run once in 27).
        self.assertGreater(interval[1], (1 + .1 + 5 / 3) / 2.1)
        self.assertLessEqual(interval[1], (1 + .1 + 2) / 2.1 + 1e-12)
        self.assertEqual(interval, flip_gates.ratio_interval(samples["b"], samples["a"], resamples=400), "seeded")
        self.assertIsNone(flip_gates.ratio_interval(None, samples["a"]))

    def device_report(self, runs=3, gpus=None):
        streams, device = {}, {"streams": {}}
        for name, (serialize, gpu) in (gpus or {"phase_a": (1., [1.]), "phase_b_forced": (1., [2.]),
                                                 "nets": (1., [1.5])}).items():
            for fmt in flip_gates.FORMATS:
                entries, played = self.stream(serialize, gpu, runs=runs)
                streams[flip_gates.key_name(name, fmt)] = entries
                device["streams"][flip_gates.key_name(name, fmt)] = {"runs": [
                    {"run": run, "messages": [rows[run] for rows in played.values()]} for run in range(runs)]}
        return streams, device

    def test_the_flip_is_judged_on_the_device_with_its_diagnostics_beside(self):
        streams, device = self.device_report()
        self.assertEqual(flip_gates.device_runs(device), 3)
        complete = flip_gates.device_complete(streams, device, "phase_b")
        self.assertEqual(sorted(complete["8"]), ["nets", "phase_a", "phase_b_forced"])
        self.assertNotIn("first_visit", complete["8"]["phase_a"], "first visits come from their own runs")
        intervals = flip_gates.device_intervals(streams, device, "phase_b", resamples=50)
        self.assertEqual(sorted(intervals["8"]), ["nets/phase_a", "phase_b_forced/nets", "phase_b_forced/phase_a"])
        judged = flip_gates.verdict(complete, "phase_b", 1.25, intervals)
        self.assertAlmostEqual(judged["8"]["pausepoint"]["ratio"], (1. + .1 + 2.) / (1. + .1 + 1.))
        self.assertFalse(judged["8"]["pausepoint"]["within_limit"])
        self.assertEqual(len(judged["8"]["pausepoint"]["interval_95"]), 2)
        self.assertNotIn("first_visit", judged["8"])
        diagnostics = flip_gates.diagnostic_ratios(complete, "phase_b", intervals)["8"]["nets"]["pausepoint"]
        self.assertAlmostEqual(diagnostics["flip_over_other"], 3.1 / 2.6)
        self.assertAlmostEqual(diagnostics["other_over_phase_a"], 2.6 / 2.1)
        self.assertEqual(len(diagnostics["flip_over_other_95"]), 2)
        # The first visits, each serializer's stream from a process of its
        # own, played on the device apart: their class beside the rest.
        first_streams, first_device = self.device_report(gpus={"phase_a": (2., [1.]), "phase_b_forced": (1., [1.])})
        complete = flip_gates.device_complete(streams, device, "phase_b", first_streams, first_device)
        first = flip_gates.verdict(complete, "phase_b", 1.25)["8"]["first_visit"]
        self.assertAlmostEqual(first["ratio"], (11. + .1 + 1.) / (11. + .1 + 1.))
        self.assertNotIn("first_visit", complete["8"]["nets"])
        del first_streams["phase_b_forced_f8"]
        with self.assertRaisesRegex(ValueError, "first visits"):
            flip_gates.device_complete(streams, device, "phase_b", first_streams, first_device)
        # The diagnostic stack is optional; the two judged stacks are not.
        del streams["nets_f7"], streams["nets_f8"]
        self.assertEqual(sorted(flip_gates.device_complete(streams, device, "phase_b")["7"]),
                         ["phase_a", "phase_b_forced"])
        del streams["phase_a_f8"]
        with self.assertRaisesRegex(ValueError, "phase_a_f8"):
            flip_gates.device_complete(streams, device, "phase_b")
        # A report of one run holds its messages alone.
        entries, played = self.stream(1., [1.])
        self.assertEqual(flip_gates.device_played({"streams": {"s": {"messages": [rows[0] for rows in played.values()]}}},
                                                  "s")[2], played[2])

    def test_every_stream_is_served_with_its_parts(self):
        # The page reads parts.json for every stream: the whole stream one
        # part, or a stream too large for one buffer (the lattice's Phase A
        # is 2.18 GB of messages) in parts of whole messages, the bytes the
        # recording's.
        import gzip
        from benchmarks import device_frames

        messages = [bytes([index]) * length for index, length in enumerate((5, 0, 7, 3, 9, 0, 4))]
        with tempfile.TemporaryDirectory() as tmp:
            stream, served = Path(tmp) / "stream", Path(tmp) / "served"
            stream.mkdir()
            with gzip.open(stream / "scene.bin.gz", "wb") as file:
                file.write(b"".join(messages))
            (stream / "scene.json").write_text(json.dumps({"frames": [{"len": len(m)} for m in messages]}))
            with patch.object(device_frames, "PART_BYTES", 10):
                device_frames.split_stream(stream, served)
            parts = json.loads((served / "parts.json").read_text())
            self.assertEqual([(part["first"], part["end"]) for part in parts], [(0, 2), (2, 4), (4, 6), (6, 7)])
            for part in parts:
                with gzip.open(served / part["file"]) as file:
                    self.assertEqual(file.read(), b"".join(messages[part["first"]:part["end"]]))
            small = Path(tmp) / "small"
            device_frames.split_stream(stream, small)
            self.assertTrue((small / "scene.bin.gz").is_symlink())
            self.assertEqual(json.loads((small / "parts.json").read_text()),
                             [{"first": 0, "end": 7, "file": "scene.bin.gz"}])

    def test_the_gpu_is_waited_for_until_it_reads_quiet(self):
        from benchmarks import device_frames

        readings, clock = iter([40, 0, 0, 5, 0, 12, 3, 4, 9]), [0.]

        def sleep(seconds):
            clock[0] += seconds

        quiet = device_frames.quiet_gpu(read=lambda: next(readings), sleep=sleep, clock=lambda: clock[0])
        self.assertEqual((quiet["quiet"], quiet["gpu_percent"]), (True, [3, 4, 9]))
        self.assertEqual(quiet["waited_s"], 16.)
        busy = device_frames.quiet_gpu(limit=10, read=lambda: 50, sleep=sleep, clock=lambda: clock[0])
        self.assertFalse(busy["quiet"])
        self.assertGreater(busy["waited_s"], 10)

    def test_a_scenes_runs_are_collected_with_their_quiet_readings(self):
        from benchmarks import device_frames

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            serialize, serve = root / "serialize", root / "serve"
            entries, played = self.stream(1., [1.])
            names = ["phase_a_f8", "phase_b_forced_f8"]
            for name in names:
                (serialize / "streams" / name).mkdir(parents=True)
                (serialize / "streams" / name / "scene.json").write_text(json.dumps({"frames": entries}))
                (serialize / "streams" / name / "scene.bin.gz").write_bytes(name.encode())
            (serialize / "report.json").write_text(json.dumps({"scene": {"name": "S"},
                                                               "streams": {name: {} for name in names}}))
            (serve / "results").mkdir(parents=True)
            (serve / "sources.json").write_text(json.dumps({"served": {}, "tree": {}}))
            (serve / "campaign.json").write_text(json.dumps([{"scene": "S", "streams": names, "rounds": 3, "run": run}
                                                             for run in range(2)]))
            self.assertEqual(device_frames.next_job(serve)["run"], 0)

            def result(run, name, **extra):
                return {"userAgent": "u", "adapter": {}, "timestamps": True, "crossOriginIsolated": True,
                        "rounds": 3, "modes": [], "overflow": 0, "errors": [], "seconds": 1., "started": "s",
                        "finished": "f", "order": names[::1 - 2 * (run % 2)],
                        "messages": [rows[0] for rows in played.values()], **extra}

            for run in range(2):
                for name in names:
                    (serve / "results" / f"S__run{run}__{name}.json").write_text(json.dumps(result(run, name)))
            (serve / "results" / "S__run0__quiet.json").write_text(json.dumps({"quiet": True, "gpu_percent": [0]}))
            self.assertIsNone(device_frames.next_job(serve))
            report = device_frames.collect(serve, "S", serialize, root / "out")
            self.assertEqual([run["run"] for run in report["runs"]], [0, 1])
            self.assertEqual(report["runs"][0]["quiet"]["quiet"], True)
            self.assertIsNone(report["runs"][1]["quiet"])
            self.assertEqual(report["runs"][1]["order"], names[::-1])
            self.assertEqual(flip_gates.device_runs(report), 2)
            self.assertEqual(len(flip_gates.device_played(report, "phase_a_f8")[2]), 2)
            (serve / "results" / "S__run1__phase_a_f8.json").write_text(json.dumps(result(1, "x", adapter={"a": 1})))
            with self.assertRaisesRegex(SystemExit, "another browser"):
                device_frames.collect(serve, "S", serialize, root / "out")


# A move along an arc is no program (a blend is the straight path between its
# two ends), so the first play records the ring's alone and the second none.
PLAYS = textwrap.dedent('''\
    from manimcanvas import *

    class Plays(Scene):
        def construct(self):
            ring = Circle(radius=1, stroke_width=6)
            square = Square(fill_opacity=1).shift(2 * RIGHT)
            self.add(square)
            self.play(ShowCreation(ring), square.animate(path_arc=PI / 2).shift(UP), run_time=0.3)
            self.play(square.animate(path_arc=PI / 2).shift(DOWN), run_time=0.2)
    ''')


class Accuracy(unittest.TestCase):
    """The accuracy and fixtures commands' reductions (B5.9), on stand-in
    frames."""

    @staticmethod
    def frame(grids, nets, *, phase="pausepoint", checkpoint=1, within=True, apart=None, net_defined=0, **where):
        """A frame's accuracy: ``apart``, the pixels over 24/255 between
        grids and nets (by default the difference of their counts; 0 is a
        tie)."""
        pair = lambda count: {"pixels_rgb_over24": count, "fraction_pixels_rgb_over24": count / 100}
        apart = abs(grids - nets) if apart is None else apart
        return {"checkpoint": checkpoint, "phase": phase, **where, "resolution": [10, 10],
                "grids": pair(grids), "nets": pair(nets), "nets_vs_grids": pair(apart),
                "reference_orders": pair(0),
                "where_they_differ": {"pixels": 3, "nets_nearer": 2, "grids_nearer": 1, "equal": 0},
                "reference": {"within_tolerance": within, "error_px": .03, "net_defined": net_defined},
                "tie": apart == 0, "passes": apart == 0 or nets <= grids}

    def test_a_scene_passes_on_its_frames_summed(self):
        frames = [self.frame(10, 4), self.frame(3, 5, phase="play", play_checkpoint=1, play_frame=5),
                  self.frame(0, 0, checkpoint=2)]
        summary = flip_gates.accuracy_summary(frames)
        self.assertEqual((summary["frames"], summary["pausepoints"], summary["play_frames"]), (3, 2, 1))
        self.assertEqual((summary["grids"]["pixels_rgb_over24"], summary["nets"]["pixels_rgb_over24"]), (13, 9))
        self.assertAlmostEqual(summary["nets"]["fraction_pixels_rgb_over24"], 9 / 300)
        self.assertTrue(summary["passes"])
        self.assertEqual(summary["frames_nets_further"],
                         [{"checkpoint": 1, "phase": "play", "play_checkpoint": 1, "play_frame": 5, "nets": 5,
                           "grids": 3}])
        self.assertEqual(summary["where_they_differ"], {"pixels": 9, "nets_nearer": 6, "grids_nearer": 3, "equal": 0})
        self.assertTrue(summary["reference_within_tolerance"])
        self.assertEqual((summary["tie_frames"], summary["judged"]), (1, {"frames": 2, "grids": 13, "nets": 9}))
        self.assertFalse(flip_gates.accuracy_summary(frames + [self.frame(1, 6)])["passes"])
        self.assertFalse(flip_gates.accuracy_summary([self.frame(1, 1, within=False)])["reference_within_tolerance"])
        self.assertIn("nets no further: yes", flip_gates.accuracy_table(summary))

    def test_a_frame_where_grids_and_nets_agree_is_a_tie(self):
        """Grids and nets nowhere more than 24/255 apart are one picture by
        the gate's threshold: their counts against their references differ
        by noise at its edge (the orbit demo: 596 against 589), which the
        gate does not judge."""
        noise = self.frame(596, 589, apart=0, phase="play", play_checkpoint=1, play_frame=17)
        self.assertTrue(noise["tie"])
        summary = flip_gates.accuracy_summary([self.frame(72, 70), noise])
        self.assertEqual((summary["tie_frames"], summary["judged"]), (1, {"frames": 1, "grids": 72, "nets": 70}))
        self.assertEqual((summary["grids"]["pixels_rgb_over24"], summary["nets"]["pixels_rgb_over24"]), (668, 659))
        self.assertTrue(summary["passes"])
        # A tie's nets further than its grids do not fail the scene either.
        summary = flip_gates.accuracy_summary([self.frame(72, 70), self.frame(589, 596, apart=0)])
        self.assertTrue(summary["passes"])
        self.assertEqual(summary["frames_nets_further"], [])
        self.assertIn("1 ties", flip_gates.accuracy_table(summary))
        self.assertIn("(a tie)", flip_gates.accuracy_line("frame", {**self.frame(3, 5, apart=0),
                                                                    "reference": {"error_px": .03, "triangles": 9}}))

    def test_a_plays_frames_are_spread_strictly_inside_it(self):
        self.assertEqual(flip_gates.play_picks(30, 30, 1.0, 3), [7, 14, 21])
        # The landing (alpha 1) is the pausepoint's own picture.
        self.assertEqual(flip_gates.play_picks(2, 30, 2 / 30, 3), [0])
        self.assertEqual(flip_gates.play_picks(30, 30, 1.0, 0), [])

    def test_the_fixtures_verdict_is_every_fixtures_accuracy(self):
        def result(grids, nets, apart):
            return {**self.frame(grids, nets), "nets_vs_grids": {"fraction_pixels_rgb_over24": apart}}

        report = flip_gates.fixture_report({"orbs": result(28, 10, .0028), "translucent": result(0, 0, .0008)})
        self.assertEqual((report["measure"], report["passes"], report["failing"]), ("accuracy", True, []))
        self.assertEqual(report["nets_vs_grids"]["worst"], "orbs")
        self.assertTrue(report["nets_vs_grids"]["within"])
        report = flip_gates.fixture_report({"orbs": result(28, 10, .0028), "translucent": result(3, 8, .0098)})
        self.assertEqual((report["passes"], report["failing"]), (False, ["translucent"]))
        self.assertFalse(report["nets_vs_grids"]["within"], "reported, not judged")
        # A reference that is no measure of the true surface fails the run,
        # however the stacks compare against it.
        bent = {**self.frame(28, 10, net_defined=1), "nets_vs_grids": {"fraction_pixels_rgb_over24": .0028}}
        report = flip_gates.fixture_report({"orbs": result(28, 10, .0028), "bent": bent})
        self.assertEqual((report["passes"], report["failing"]), (False, []))
        self.assertEqual(report["unsound"], {"bent": ["1 surface(s) of its reference drawn from their own net, "
                                                      "not their function"]})
        wide = {**self.frame(28, 10, within=False), "nets_vs_grids": {"fraction_pixels_rgb_over24": .0028}}
        self.assertFalse(flip_gates.fixture_report({"wide": wide})["passes"])


if __name__ == "__main__":
    unittest.main()
