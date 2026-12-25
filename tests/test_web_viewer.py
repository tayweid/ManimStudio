"""End-to-end test of the browser viewer (--web).

Launches a real scene subprocess in web mode, then acts as the browser:
fetches the client page over HTTP, connects to the WebSocket, and
asserts the full loop works — state on connect, a geometry payload once
the client reports its renderer, geometry streaming after a RIGHT-arrow
keypress, checkpoint state advancing, and click-to-inspect printing the
variable name to the terminal.

Headless (browser protocol only), so it runs un-gated like the other
integration suites.
"""

import inspect
import itertools
import json
import os
import signal
import subprocess
import sys
import threading
import time
import unittest
import urllib.request
from urllib.parse import urlsplit

from websockets.sync.client import connect as ws_connect


SCENE_SOURCE = """
from manim import *

class WebDemo(Scene):
    def construct(self):
        label = Text("web viewer").move_to(UP * 2)
        self.play(FadeIn(label))

        dot = Dot().move_to(ORIGIN)
        self.play(dot.animate.shift(RIGHT * 2))

        self.play(dot.animate.shift(LEFT * 4))
"""

UNSUPPORTED_GEOMETRY_SOURCE = """
from manim import *

class CustomCloud(PMobject):
    shader_folder = "true_dot"
    render_primitive = 0
    data_dtype = DotCloud.data_dtype

    def init_uniforms(self):
        super().init_uniforms()
        self.uniforms["glow_factor"] = 0.0
        self.uniforms["anti_alias_width"] = 2.0

    def init_points(self):
        self.set_points([[0, 0, 0]])

class UnsupportedDemo(Scene):
    def construct(self):
        self.add(CustomCloud())
        self.wait(.1)
"""

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# How long a wait may take, not how long one does: each ends when what it
# waits for arrives, so these are reached only where it never does.
STARTUP_TIMEOUT = 60
MESSAGE_TIMEOUT = 60


def is_state(arrived) -> bool:
    return isinstance(arrived, dict) and arrived.get("type") == "state"


class _ViewerHarness:
    """Launch one scene subprocess and act as the browser against it.

    Deliberately not a TestCase: suites mix this in, so no suite inherits
    another's tests. Subclasses vary the fixture through the three class
    attributes below.
    """

    SOURCE = SCENE_SOURCE
    SCENE = "WebDemo"
    FILENAME = "web_scene.py"

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmpdir.cleanup)
        scene_path = os.path.join(cls.tmpdir.name, cls.FILENAME)
        with open(scene_path, "w") as f:
            f.write(cls.SOURCE)

        cls.proc = subprocess.Popen(
            # Its own OS-assigned port, never the rendezvous range a person's
            # viewers bind: a tab left open on one of those ports reconnects
            # to whatever serves it next, joins the test as a second client
            # with a renderer up, and geometry flows that no test asked for.
            [sys.executable, "-m", "manimcanvas", scene_path, cls.SCENE,
             "--web", "--no-browser", "--port=0"],
            cwd=cls.tmpdir.name,
            env={**os.environ, "PYTHONPATH": REPO_ROOT,
                 "PYTHONUNBUFFERED": "1"},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            # Its own process group: an export the viewer spawned mid-test
            # would otherwise outlive the scene as an orphan rendering to
            # a temp folder nobody reads, competing with the rest of the
            # suite for the CPU.
            start_new_session=True,
        )
        # Now, not in a tearDownClass: unittest skips that when setUpClass
        # raises, and a start-up that timed out left the scene running.
        cls.addClassCleanup(cls._stop_scene)
        cls.stdout_lines = []
        cls._reader = threading.Thread(target=cls._read_stdout, daemon=True)
        cls._reader.start()

        def find_url():
            from manimcanvas.web.app import parse_viewer_launch_line
            for line in cls.stdout_lines:
                url = parse_viewer_launch_line(line)
                if url:
                    return url
        cls.capability_url = cls._wait_for(
            find_url, STARTUP_TIMEOUT, "server URL in stdout")
        parsed = urlsplit(cls.capability_url)
        cls.url = f"{parsed.scheme}://{parsed.netloc}/"
        cls.origin = f"http://localhost:{parsed.port}"
        # Page and socket are the same origin: one port, nothing to derive.
        cls.ws_url = f"ws://localhost:{parsed.port}/"

    @classmethod
    def _stop_scene(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            cls.proc.kill()
            cls.proc.wait(timeout=5)
        # Whatever the scene spawned (an export in flight) goes with it.
        try:
            os.killpg(cls.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, AttributeError):
            pass
        cls._reader.join(timeout=5)
        cls.proc.stdout.close()

    @classmethod
    def _read_stdout(cls):
        for line in cls.proc.stdout:
            cls.stdout_lines.append(line)

    @classmethod
    def _wait_for(cls, get, timeout, what):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if cls.proc.poll() is not None:
                raise AssertionError(
                    "scene process died:\n" + "".join(cls.stdout_lines))
            value = get()
            if value:
                return value
            time.sleep(0.05)
        raise AssertionError("timed out waiting for %s:\n%s" % (
            what, "".join(cls.stdout_lines)))

    def _until(self, ws, wanted, missing, logs=None, seconds=MESSAGE_TIMEOUT):
        """Gather (binary_frames, messages) up to the first thing that
        `wanted` accepts, a frame (bytes) or a message. `missing` is what
        the test says if none comes; None only listens, for `seconds`.

        Console output shares this socket, so log messages are separated out
        rather than left to masquerade as the last state.
        """
        frames, messages = [], []
        deadline = time.monotonic() + seconds
        while (left := deadline - time.monotonic()) > 0:
            try:
                arrived = ws.recv(timeout=left)
            except TimeoutError:
                break
            if isinstance(arrived, bytes):
                frames.append(arrived)
            else:
                arrived = json.loads(arrived)
                if arrived.get("type") != "log":
                    messages.append(arrived)
                elif logs is not None:
                    logs.extend(arrived["lines"])
            if wanted(arrived):
                return frames, messages
        if missing is None:
            return frames, messages
        self.fail(f"{missing}. In {seconds} s: {len(frames)} frames, "
                  f"{len(messages)} messages, the last of them {messages[-3:]}\n"
                  + "".join(self.stdout_lines[-20:]))

    def _state(self, ws, wanted=lambda state: True,
               missing="no state message after connect"):
        """The next state that `wanted` accepts."""
        return self._until(
            ws, lambda arrived: is_state(arrived) and wanted(arrived), missing)[1][-1]

    def _frames(self, ws, count, missing, logs=None):
        """`_until` `count` frames have come."""
        frames, messages = [], []
        while len(frames) < count:
            more, said = self._until(
                ws, lambda arrived: isinstance(arrived, bytes), missing, logs)
            frames += more
            messages += said
        return frames, messages

    def _listen(self, ws, seconds, logs=None):
        """What comes in the next `seconds`, nothing being asked."""
        return self._until(ws, lambda arrived: False, None, logs, seconds)

    _questions = itertools.count()

    def _settle(self, ws, seconds=0, logs=None):
        """Everything the viewer sends for what it was told so far, however
        long it takes over it: what is not here was not sent. The last
        message is a state.

        The viewer takes its messages in order, each to its end, a whole
        play included. So it is asked for something, and read as far as
        the answer: a package nobody offered to install, which it answers
        by name, installs nothing, and says its state again (and draws it
        again, in format 7). Twice, because the frame that answers may
        end by closing a move.

        The state comes because it was asked for, so a test of whether
        the viewer says it unasked waits for that first (`_until`).
        The answer comes at once, so what the viewer would send later by
        itself is not in it: a test that something stays as it is, or
        silent, listens for `seconds` first.
        """
        frames, messages = self._listen(ws, seconds, logs)
        for _ in range(2):
            name = f"not-offered-{next(self._questions)}"
            ws.send(json.dumps({"type": "install", "distribution": name}))
            for wanted in (lambda arrived: isinstance(arrived, dict)
                           and arrived.get("step") == f"Downloading {name}", is_state):
                more, said = self._until(ws, wanted, "the viewer stopped answering", logs)
                frames += more
                messages += [m for m in said if m.get("type") != "install_progress"]
        return frames, messages

    def _land(self, ws, current, missing, logs=None, seconds=0):
        """A move to its end: the frames up to the state that stands at
        checkpoint `current`, the frames after it, and every message, the
        viewer settled after `seconds` more."""
        frames, messages = self._until(
            ws, lambda arrived: is_state(arrived) and arrived["current"] == current,
            missing, logs)
        later, more = self._settle(ws, seconds, logs)
        return frames, later, messages + more

    @staticmethod
    def _press(ws, key):
        ws.send(json.dumps({"type": "key", "action": "down", "key": key}))
        ws.send(json.dumps({"type": "key", "action": "up", "key": key}))

    def _connect(self):
        # No pings: the library hangs up when an answer to one is 20 s late.
        ws = ws_connect(self.ws_url, max_size=2**24, origin=self.origin,
                        open_timeout=MESSAGE_TIMEOUT, ping_interval=None)
        response = json.loads(ws.recv(timeout=MESSAGE_TIMEOUT))
        self.assertEqual(response["type"], "ready")
        self.assertEqual(set(response["capabilities"]), {"export", "restart", "install"})
        return ws


class StartUpTests(unittest.TestCase):
    def test_a_start_up_that_times_out_leaves_no_scene_running(self):
        from unittest.mock import patch

        class NeverServes(_ViewerHarness, unittest.TestCase):
            SOURCE = "import time\ntime.sleep(60)\n"

            def test_nothing(self):
                pass

        result = unittest.TestResult()
        with patch(f"{__name__}.STARTUP_TIMEOUT", 0.2):
            unittest.TestSuite([NeverServes("test_nothing")]).run(result)
        self.assertEqual((len(result.errors), result.testsRun), (1, 0))
        self.assertIn("timed out waiting for server URL", result.errors[0][1])
        self.assertIsNotNone(NeverServes.proc.poll(), "the scene outlived its start-up")


class RailAnchorTests(unittest.TestCase):
    """While a stretch is crossed, the rail stands at the last stop
    checkpoint — interior play saves must not walk the position ring."""

    @staticmethod
    def anchor_fn(pause_anchored, checkpoints):
        from types import SimpleNamespace
        from manimcanvas.web.viewer import WebViewer
        viewer = SimpleNamespace(scene=SimpleNamespace(
            _pause_anchored=lambda: pause_anchored,
            animation_checkpoints=checkpoints))
        return lambda i: WebViewer._rail_anchor(viewer, i)

    def test_holds_at_the_last_stop(self):
        anchor = self.anchor_fn(True, [
            {}, {}, {"stop": True}, {}, {}, {"stop": True}])
        self.assertEqual(anchor(4), 2)   # mid-stretch -> the stop it left
        self.assertEqual(anchor(5), 5)   # parked on a stop
        self.assertEqual(anchor(1), 0)   # before the first stop -> Start
        self.assertEqual(anchor(0), 0)

    def test_plain_files_anchor_everywhere(self):
        anchor = self.anchor_fn(False, [{}, {}, {}])
        self.assertEqual(anchor(2), 2)


class StaleKeyTests(unittest.TestCase):
    """Animation-overlap input has an explicit bounded-intent policy.

    The drain only runs between animations, so every key event carries an
    arrival stamp. At settle, the latest queued arrow survives and older
    arrows are coalesced; stale non-navigation keys still die.
    """

    @staticmethod
    def make_viewer():
        from types import SimpleNamespace
        from manimcanvas.web.viewer import WebViewer
        pressed = []
        viewer = SimpleNamespace(
            scene=SimpleNamespace(
                on_key_press=lambda s, m: pressed.append(s),
                on_key_release=lambda s, m: None,
            ),
            pressed_keys=set(), _keys_settled_at=0.0,
            _dirty=False, _has_undrawn_event=False,
            _map_key=WebViewer._map_key, _map_mods=WebViewer._map_mods,
            _settle_interrupt=lambda: None,
        )
        return viewer, (lambda e: WebViewer._handle_event(viewer, e)), pressed

    @staticmethod
    def dispatch(events, *, advance_settle_on_press=False):
        from types import SimpleNamespace
        from manimcanvas.web.viewer import WebViewer
        pressed = []
        holder = {}

        def on_press(symbol, mods):
            pressed.append(symbol)
            if advance_settle_on_press:
                holder["viewer"]._keys_settled_at = 200.0

        viewer = SimpleNamespace(
            scene=SimpleNamespace(
                on_key_press=on_press,
                on_key_release=lambda s, m: None,
            ),
            server=SimpleNamespace(pop_events=lambda: list(events)),
            pressed_keys=set(), _keys_settled_at=100.0,
            _coalesced_navigation_events=0,
            _dirty=False, _has_undrawn_event=False,
            _map_key=WebViewer._map_key, _map_mods=WebViewer._map_mods,
            _is_stale_navigation_press=lambda event:
                WebViewer._is_stale_navigation_press(viewer, event),
            _settle_interrupt=lambda: None,
            _handle_event=lambda event: WebViewer._handle_event(viewer, event),
        )
        holder["viewer"] = viewer
        viewer._dispatch_events = lambda: WebViewer._dispatch_events(viewer)
        WebViewer.dispatch_events(viewer)
        return viewer, pressed

    def test_latest_stale_arrow_is_retained_and_older_arrows_coalesce(self):
        viewer, pressed = self.dispatch([
            {"type": "key", "action": "down", "key": "ArrowRight",
             "_received": 90.0},
            {"type": "key", "action": "down", "key": "ArrowLeft",
             "_received": 91.0},
            {"type": "key", "action": "down", "key": "ArrowUp",
             "_received": 92.0},
        ])

        self.assertEqual(pressed, [viewer._map_key("ArrowUp")])
        self.assertEqual(viewer._coalesced_navigation_events, 2)

    def test_settle_change_during_dispatch_does_not_reclassify_batch(self):
        viewer, pressed = self.dispatch([
            {"type": "key", "action": "down", "key": "ArrowRight",
             "_received": 101.0},
            {"type": "key", "action": "down", "key": "ArrowLeft",
             "_received": 102.0},
        ], advance_settle_on_press=True)

        self.assertEqual(pressed, [
            viewer._map_key("ArrowRight"), viewer._map_key("ArrowLeft")])
        self.assertEqual(viewer._coalesced_navigation_events, 0)

    def test_a_press_stamped_before_the_settle_dies(self):
        viewer, handle, pressed = self.make_viewer()
        viewer._keys_settled_at = 100.0
        handle({"type": "key", "action": "down",
                "key": "ArrowRight", "_received": 99.0})
        self.assertEqual(pressed, [], "a stale press fired after the settle")
        handle({"type": "key", "action": "down",
                "key": "ArrowRight", "_received": 101.0})
        self.assertEqual(len(pressed), 1, "a fresh press must still fire")

    def test_a_stale_release_still_clears_the_key(self):
        """Down before the animation, up during it: dropping the release
        would wedge pressed_keys with a key that is no longer held."""
        viewer, handle, pressed = self.make_viewer()
        handle({"type": "key", "action": "down",
                "key": "ArrowRight", "_received": 99.0})
        viewer._keys_settled_at = 100.0
        handle({"type": "key", "action": "up",
                "key": "ArrowRight", "_received": 99.5})
        self.assertEqual(viewer.pressed_keys, set())

    def test_an_unstamped_event_passes(self):
        """Events without an arrival stamp (tests, other frontends) keep
        the old behavior rather than being silently swallowed."""
        viewer, handle, pressed = self.make_viewer()
        viewer._keys_settled_at = 100.0
        handle({"type": "key", "action": "down", "key": "ArrowRight"})
        self.assertEqual(len(pressed), 1)


class WebViewerE2E(_ViewerHarness, unittest.TestCase):
    def test_present_toggle_prebuilds_and_stops_the_watcher(self):
        """The Present button flips the running scene into present mode:
        every unit pre-run, rewound to the start, watcher off — and back."""
        with self._connect() as ws:
            self._state(ws)
            ws.send(json.dumps({"type": "present"}))
            on_state = self._state(
                ws, lambda s: s.get("present") and s.get("presentation_ready"),
                "present mode never engaged")
            self.assertEqual(on_state["current"], 0, "did not rewind to start")
            on_state = self._settle(ws, 1)[1][-1]
            self.assertEqual(on_state["current"], 0, "did not stay at the start")
            self.assertGreaterEqual(on_state["count"], 4,
                                    "checkpoints were not all pre-built")
            ws.send(json.dumps({"type": "present"}))   # toggle back off
            off_state = self._state(ws, lambda s: not s.get("present"),
                                    "present mode never disengaged")
            self.assertFalse(off_state.get("presentation_ready"))

    def test_present_bundle_serving_freshness_and_ranges(self):
        """media/<Scene>_present is mounted at /present/ with single-range
        support (video seeking), and the state reports whether the bundle
        matches the scene file as it is now."""
        import hashlib
        from urllib.request import Request, urlopen

        scene_file = os.path.join(self.tmpdir.name, self.FILENAME)
        with open(scene_file, "rb") as f:
            good_hash = hashlib.blake2b(f.read(), digest_size=16).hexdigest()
        media = os.path.join(self.tmpdir.name, "media")
        os.makedirs(media, exist_ok=True)
        with open(os.path.join(media, f"{self.SCENE}.mp4"), "wb") as f:
            f.write(b"0123456789abcdef")
        table = os.path.join(media, f"{self.SCENE}.pausepoints.json")
        meta = {"format": 1, "source": {"hash": good_hash}, "checkpoints": []}
        with open(table, "w") as f:
            json.dump(meta, f)

        with self._connect() as ws:
            self._state(ws, lambda s: s.get("present_bundle") and s.get("present_fresh"),
                        "state never advertised the bundle, or a matching hash was stale")
            state = self._settle(ws, 1)[1][-1]
            self.assertTrue(state["present_bundle"] and state["present_fresh"],
                            "a matching hash went stale")

            request = Request(self.url + "present/scene.mp4",
                              headers={"Range": "bytes=4-7"})
            with urlopen(request, timeout=MESSAGE_TIMEOUT) as response:
                self.assertEqual(response.status, 206)
                self.assertEqual(response.read(), b"4567")
                self.assertEqual(response.headers["Content-Range"],
                                 "bytes 4-7/16")

            # a table baked from different source reports stale
            meta["source"]["hash"] = "0" * 32
            with open(table, "w") as f:
                json.dump(meta, f)
            self._state(ws, lambda s: s.get("present_bundle") and s.get("present_fresh") is False,
                        "hash mismatch still reported fresh")

    def test_app_relay_answers_scene_output_folders(self):
        """Through the app, the page lives on the app's origin and fetches
        /scene/<id>/present|baked/* — the app must answer those from the
        scene process backing the id, Range included, or Present cannot
        find the bundle it is standing next to."""
        from types import SimpleNamespace
        from manimcanvas.web.app import AppServer

        media = os.path.join(self.tmpdir.name, "media")
        os.makedirs(media, exist_ok=True)
        with open(os.path.join(media, f"{self.SCENE}.pausepoints.json"), "w") as f:
            json.dump({"format": 1, "checkpoints": []}, f)
        with open(os.path.join(media, f"{self.SCENE}.mp4"), "wb") as f:
            f.write(b"0123456789")
        with self._connect() as ws:
            self._state(ws)   # a state broadcast mounts present_dir

        from websockets.datastructures import Headers
        stub = SimpleNamespace(
            _scenes_by_id={"abc": SimpleNamespace(
                url=self.url, alive=lambda: True)},
            _SCENE_ASSET=AppServer._SCENE_ASSET,
        )

        def relay(path, headers=()):
            request = SimpleNamespace(
                method="GET", path=path, headers=Headers(list(headers)))
            return AppServer._relay_scene_asset(stub, request)

        answer = relay("/scene/abc/present/present.json")
        self.assertEqual(answer.status_code, 200)
        self.assertEqual(json.loads(answer.body)["format"], 1)

        partial = relay("/scene/abc/present/scene.mp4",
                        [("Range", "bytes=2-5")])
        self.assertEqual(partial.status_code, 206)
        self.assertEqual(partial.body, b"2345")

        missing = relay("/scene/nope/present/present.json")
        self.assertEqual(missing.status_code, 404)
        self.assertIsNone(relay("/other/path"))

    def test_baked_export_is_served_on_the_same_origin(self):
        """media/<Scene>_web is mounted read-only at /baked/ on the one
        port; escaping the folder is contained."""
        from urllib.request import urlopen
        from urllib.error import HTTPError

        baked = os.path.join(self.tmpdir.name, "media", f"{self.SCENE}_web")
        os.makedirs(baked, exist_ok=True)
        with open(os.path.join(baked, "index.html"), "w") as f:
            f.write("<title>baked</title>")
        with self._connect() as ws:
            # a state broadcast sets server.baked_dir and carries the flag
            self._state(ws, lambda s: s.get("baked"),
                        "state never advertised the baked export")
            with urlopen(self.url + "baked/", timeout=MESSAGE_TIMEOUT) as response:
                self.assertIn(b"baked", response.read())
            with self.assertRaises(HTTPError) as caught:
                urlopen(self.url + "baked/../" + self.FILENAME, timeout=MESSAGE_TIMEOUT)
            self.assertEqual(caught.exception.code, 404)

    def test_full_loop(self):
        # The client page is served
        page = urllib.request.urlopen(self.url, timeout=MESSAGE_TIMEOUT).read().decode()
        self.assertIn("<canvas", page)

        with self._connect() as ws:
            # On connect: checkpoint state, and nothing to look at until the
            # client says it has a renderer
            frames, _ = self._until(ws, is_state, "no state message after connect")
            frames += self._settle(ws, 2)[0]
            self.assertEqual(frames, [], "a picture was sent before any "
                             "client renderer existed to draw it")
            # The browser's WebGPU is up: one full geometry payload follows
            ws.send(json.dumps({"type": "mode", "geometry": True}))
            frames, states = self._until(ws, is_state, "no state once the renderer came up")
            self.assertTrue(frames, "no payload after the renderer came up")
            self.assertEqual(frames[0][0], 0x03, "first frame should be geometry")
            start_state = states[-1]
            # Nothing has run: the scene waits at checkpoint 0 until asked.
            resting = self._settle(ws, 2)[1][-1]
            self.assertEqual((resting["current"], resting["count"]), (0, 1))
            self.assertEqual(start_state["count"], 1)
            self.assertEqual(start_state["current"], 0)
            self.assertTrue(start_state["future"], "no units left to run")
            self.assertEqual(start_state["file"], "web_scene.py")
            # The file itself, for the name pill's folder and the shell's
            # `document`: absolute (this harness loads the file directly;
            # under the app the path arrives already resolved).
            self.assertEqual(
                start_state["path"],
                os.path.abspath(os.path.join(self.tmpdir.name, self.FILENAME)))

            # RIGHT arrow: the next unit runs and streams geometry frames
            ws.send(json.dumps(
                {"type": "key", "action": "down", "key": "ArrowRight"}))
            printed = []
            frames, later, states = self._land(
                ws, start_state["current"] + 1, "no state update after RIGHT", printed, seconds=2)
            # Whatever the scene said on the way reaches the console. In app
            # mode this socket is the only place it can be seen at all: the
            # child's stdout is a pipe into the app process.
            self.assertTrue(printed, "no console output from a running unit")
            self.assertTrue(
                any("animation" in line["text"].lower() for line in printed),
                printed)
            geometry = [f for f in frames if f[0] == 0x03]
            self.assertGreater(len(geometry), 3, "expected streamed geometry")
            self.assertEqual(set(f[0] for f in frames + later), {0x03},
                             "only geometry payloads travel this socket")
            # The move-close trails the landing state on the wire, so take
            # the last STATE message, not the last JSON message.
            landed = [s for s in states if is_state(s)]
            self.assertEqual(
                landed[-1]["current"], start_state["current"] + 1)

            # Click on the label: inspect prints its variable name
            ws.send(json.dumps({"type": "pointer", "action": "down",
                                "button": 0, "x": 0.5, "y": 0.75}))
            ws.send(json.dumps({"type": "pointer", "action": "up",
                                "button": 0, "x": 0.5, "y": 0.75}))
            self._wait_for(
                lambda: any("label" in l for l in self.stdout_lines),
                MESSAGE_TIMEOUT, "click-to-inspect output")

            # DOWN arrow: jump back; state should retreat
            ws.send(json.dumps(
                {"type": "key", "action": "down", "key": "ArrowDown"}))
            _, _, states = self._land(
                ws, start_state["current"], "no state update after DOWN", seconds=2)
            retreated = [s for s in states if is_state(s)]
            self.assertEqual(
                retreated[-1]["current"], start_state["current"])

    def test_a_departed_renderer_does_not_speak_for_the_next_client(self):
        """Readiness belongs to the clients that reported it. A page that
        reloads is a new client with no renderer yet, so it gets state and
        no picture until it says otherwise."""
        with self._connect() as ws:
            self._state(ws)
            ws.send(json.dumps({"type": "mode", "geometry": True}))
            frames, _ = self._until(ws, is_state, "no state once the renderer came up")
            self.assertTrue(frames, "no payload after the renderer came up")
        with self._connect() as ws:
            frames, _ = self._until(ws, is_state, "no state message after connect")
            frames += self._settle(ws, 2)[0]
            self.assertEqual(frames, [], "the last client's renderer was "
                             "taken for this one's")

    def test_geometry_snapshot(self):
        import numpy as np
        from manimcanvas.web.geometry import FULL_FRAME_FORMAT_VERSION, parse_geometry_message
        with self._connect() as ws:
            # Make the test self-contained: when run alone this executes the
            # first frontier unit; after test_full_loop it replays that
            # already-visited animation.
            ws.send(json.dumps(
                {"type": "key", "action": "down", "key": "ArrowRight"}))
            self._settle(ws)
            ws.send(json.dumps(
                {"type": "mode", "geometry": True}))
            ws.send(json.dumps({"type": "geometry_request"}))
            frames, _ = self._until(
                ws, lambda arrived: isinstance(arrived, bytes) and arrived[0] == 0x03,
                "no geometry message")
            header, vertex_bytes = parse_geometry_message(frames[-1])
            self.assertGreater(len(header["batches"]), 0)
            self.assertEqual(header["unsupported"], [])
            self.assertEqual(header["renderer"], "triangles")
            # A client that announced no format is sent format 7 full frames.
            self.assertEqual(header["format_version"], FULL_FRAME_FORMAT_VERSION)
            spans, pipelines = [], set()

            def span(offset, size, label):
                self.assertIs(type(offset), int, label)
                self.assertIs(type(size), int, label)
                self.assertGreaterEqual(offset, 0, label)
                self.assertGreaterEqual(size, 0, label)
                self.assertLessEqual(offset + size, len(vertex_bytes), label)
                spans.append((offset, size, label))

            for batch in header["batches"]:
                self.assertEqual(batch["kind"], "generated")
                # This connection had no renderer until the request above:
                # its first snapshot must define every referenced resource.
                self.assertFalse(batch.get("cached"), "initial snapshot reused unknown geometry")
                fill_count = batch.get("fill_num_verts", batch["num_verts"])
                pipelines.add(batch["pipeline"])
                # A patch and a stroke name their paths' rows and paints:
                # nine float32 columns a row, and one paint or one a row.
                self.assertEqual(len(batch.get("rows", ())), len(batch.get("row_paints", ())))
                for key, paint in zip(batch.get("rows", ()), batch.get("row_paints", ())):
                    rows, odd = divmod(header["program_data"][key]["nbytes"], 36)
                    self.assertEqual((odd, rows % 2), (0, 1), "two rows a curve and the last point")
                    self.assertIn(header["program_data"][paint]["nbytes"], (32, 32 * rows))
                if batch["pipeline"] == "patch":
                    # No vertex travels: the driver makes the fill and the
                    # border strips of each object from its rows.
                    border, objects, layout = batch["border"], batch["objects"], batch["border"]["layout"]
                    self.assertGreater(border["num_curves"], 0)
                    self.assertEqual((batch["stride"], fill_count, batch["index_count"]), (40, 0, 0))
                    capacity = border["capacity"]
                    self.assertIn(capacity, range(4, 65, 2))
                    self.assertEqual(batch["num_verts"], capacity * border["num_curves"])
                    # The cover: six vertices a curve, and the strip of each
                    # curve of a bordered object.
                    self.assertEqual(batch["count"], sum(curves * (6 + bordered * 6 * (capacity // 2 - 1))
                                                         for curves, bordered, _ in layout))
                    self.assertEqual(sum(part[0] for part in layout), border["num_curves"])
                    self.assertEqual((objects["count"], len(batch["rows"])), (len(layout), len(layout)))
                    self.assertEqual(header["object_data"][objects["hash"]]["nbytes"], 32 * len(layout))
                    for (curves, _, _), key in zip(layout, batch["rows"]):
                        self.assertEqual(2 * curves + 1, header["program_data"][key]["nbytes"] // 36)
                self.assertFalse(batch["indexed"], "neither patches nor strokes have an index")
                span(batch["offset"], fill_count * batch["stride"], "uploaded primitive vertices")
                if "paint_hash" in batch:
                    self.assertIn(batch["paint_hash"], header["paint_data"])
                for key in batch.get("textures", {}).values():
                    self.assertIn(key, header["texture_data"])

            for table in ("paint_data", "border_data", "object_data", "net_data", "program_data",
                          "texture_data"):
                for info in header.get(table, {}).values():
                    span(info["offset"], info["nbytes"], table)
                    if table != "texture_data":
                        self.assertEqual(info["nbytes"] % 4, 0)
                        coefficients = np.frombuffer(vertex_bytes, dtype="<f4", count=info["nbytes"] // 4,
                                                     offset=info["offset"])
                        self.assertTrue(np.isfinite(coefficients).all(), table)

            self.assertIn("patch", pipelines, "the text's fills")
            self.assertEqual(header["border_data"], {}, "rows are sent in place of curve records")
            # Every byte belongs to one declared section. This detects missing
            # definitions, overlap, gaps and accidental transmission of the
            # vertices only the GPU makes.
            end = 0
            for offset, size, label in sorted(spans):
                self.assertEqual(offset, end, f"gap or overlap before {label}")
                end += size
            self.assertEqual(end, len(vertex_bytes))

    def test_future_chips(self):
        with self._connect() as ws:
            state = self._state(ws)
            # Un-run play-units appear as future chips with source lines
            if not state["future"]:
                self.skipTest("scene already fully run by test ordering")
            target = state["future"][-1]
            self.assertIn("unit", target)
            self.assertIn("line", target)

            # Clicking a future chip runs the scene forward to that unit
            ws.send(json.dumps({"type": "chip_future", "unit": target["unit"]}))
            landed = self._state(
                ws, lambda update: update["count"] > state["count"]
                and update["current"] > state["current"] and not update["future"],
                "no completed navigation after future-chip click")
            self.assertGreater(landed["count"], state["count"])
            self.assertGreater(landed["current"], state["current"])
            self.assertEqual(landed["future"], [])

    def test_untrusted_origin_is_rejected(self):
        with self.assertRaises(Exception):
            with ws_connect(
                    self.ws_url, origin="https://attacker.invalid",
                    open_timeout=3):
                pass

    def test_a_client_that_sends_no_origin_is_rejected(self):
        """Browsers always send one; anything that does not is not the page
        this viewer served, and the handshake is where that is decided."""
        with self.assertRaises(Exception):
            with ws_connect(self.ws_url, open_timeout=3):
                pass


class GeometryStreamingE2E(_ViewerHarness, unittest.TestCase):
    """Geometry streaming needs fresh frontier animations.

    Keep it in its own process: WebViewerE2E intentionally shares scene
    history across tests, and its future-chip test advances to the end.
    These checks should exercise first execution independently of replay.
    """

    def test_frontier_animations_stream_geometry(self):
        with self._connect() as ws:
            self._state(ws)

            ws.send(json.dumps({"type": "mode", "geometry": True}))
            ws.send(json.dumps(
                {"type": "key", "action": "down", "key": "ArrowRight"}))
            frames, later, _ = self._land(ws, 1, "no state after RIGHT", seconds=2)
            geometry_frames = [f for f in frames if f[0] == 0x03]
            self.assertGreater(
                len(geometry_frames), 3,
                f"expected streamed geometry, got {len(geometry_frames)}")
            self.assertEqual(set(f[0] for f in frames + later), {0x03},
                             "nothing but geometry travels this socket")

            # A client without a renderer (or one asleep behind recorded
            # playback) gets state, not pictures.
            ws.send(json.dumps({"type": "mode", "geometry": False}))
            self._settle(ws)
            ws.send(json.dumps(
                {"type": "key", "action": "down", "key": "ArrowRight"}))
            frames, later, _ = self._land(
                ws, 2, "state must still flow without a renderer", seconds=2)
            self.assertEqual(frames + later, [], "frames sent with no renderer")


class RightReplayE2E(_ViewerHarness, unittest.TestCase):
    """RIGHT replays visited animations; UP/DOWN keep instant navigation."""

    SOURCE = """
from manim import *

class RightReplayDemo(Scene):
    def construct(self):
        dot = Dot()
        self.add(dot)
        self.play(dot.animate.shift(RIGHT), run_time=0.4)
        for _ in range(2):
            self.play(dot.animate.shift(UP), run_time=0.4)
"""
    SCENE = "RightReplayDemo"
    FILENAME = "right_replay_scene.py"

    def test_visited_right_streams_but_up_and_down_jump(self):
        logs = []

        def press(ws, key, current, count, animated=False):
            self._press(ws, key)
            frames, _, messages = self._land(
                ws, current, f"no checkpoint {current} after {key}", logs, seconds=.5)
            states = [m for m in messages if is_state(m)]
            self.assertEqual(states[-1]["current"], current)
            self.assertEqual(states[-1]["count"], count)
            starts = [m for m in messages
                      if m.get("type") == "move" and m["from"] is not None]
            if animated:
                geometry = [frame for frame in frames if frame[0] == 0x03]
                self.assertGreater(len(geometry), 3,
                                   "RIGHT restored an endpoint without streaming")
                self.assertTrue(starts, "RIGHT did not announce an animation")
                self.assertTrue(all(not m["back"] for m in starts))
            else:
                # A forced geometry snapshot is fine; a jump must not open
                # the rail's animation indicator.
                self.assertEqual(starts, [], f"{key} unexpectedly animated")
            return starts

        with self._connect() as ws:
            ws.send(json.dumps({"type": "mode", "geometry": True}))
            self._settle(ws, logs=logs)

            press(ws, "ArrowRight", 1, 2, animated=True)
            press(ws, "ArrowLeft", 0, 2)
            replay = press(ws, "ArrowRight", 1, 2, animated=True)
            self.assertEqual([(m["from"], m["to"]) for m in replay], [(0, 1)])

            # First execution reaches both checkpoints within the loop.
            press(ws, "ArrowRight", 3, 4, animated=True)
            press(ws, "ArrowLeft", 2, 4)
            replay = press(ws, "ArrowRight", 3, 4, animated=True)
            self.assertEqual([(m["from"], m["to"]) for m in replay], [(2, 3)],
                             "replaying inside a loop animated an earlier play")

            press(ws, "ArrowDown", 2, 4)
            press(ws, "ArrowUp", 3, 4)
            self.assertNotRegex(
                "\n".join(line["text"] for line in logs),
                r"(?i)\b(?:traceback|error|exception|ledgerstale)\b",
            )


class CurveRedrawStreamingE2E(_ViewerHarness, unittest.TestCase):
    """Dense, scalar-callback plots redraw through the live scene protocol."""

    SOURCE = """
from manim import *

class CurveRedrawDemo(Scene):
    def construct(self):
        axes = Axes(
            x_range=(0, 100, 100), y_range=(0, 100, 100),
            width=7, height=7,
        ).scale(0.7)
        alpha = ValueTracker(1)

        def bowed(x):
            a = alpha.get_value()
            return (100**a - x**a)**(1 / a)

        curves = always_redraw(lambda: VGroup(
            axes.plot(lambda x: 100 - x, x_range=(0, 100)),
            axes.plot(bowed, x_range=(0, 100, 0.1)),
        ))
        self.add(axes, curves)
        self.play(alpha.animate.set_value(1.5), run_time=0.5)
        self.play(alpha.animate.set_value(1.2), run_time=0.5)
"""
    SCENE = "CurveRedrawDemo"
    FILENAME = "curve_redraw_scene.py"

    def test_two_redraw_animations_stream_and_save_checkpoints(self):
        from manimcanvas.web.geometry import parse_geometry_message

        with self._connect() as ws:
            logs = []
            _, initial = self._until(ws, is_state, "no initial checkpoint state", logs=logs)
            self.assertEqual(initial[-1]["current"], 0)

            ws.send(json.dumps({"type": "mode", "geometry": True}))
            self._settle(ws, logs=logs)
            for checkpoint in (1, 2):
                self._press(ws, "ArrowRight")
                frames, later, messages = self._land(
                    ws, checkpoint, "redraw animation did not publish its checkpoint", logs)
                geometry = [frame for frame in frames if frame[0] == 0x03]
                self.assertGreater(
                    len(geometry), 3,
                    f"redraw animation {checkpoint} did not stream geometry")
                self.assertEqual(set(frame[0] for frame in frames + later), {0x03})
                headers = [parse_geometry_message(frame)[0] for frame in frames + later]
                self.assertTrue(any(
                    sum(batch["num_verts"] for batch in header["batches"]) >= 2000
                    for header in headers[:len(frames)]
                ), "streamed frames did not contain the densely sampled curves")
                self.assertTrue(all(not header["unsupported"] for header in headers))
                landed = [m for m in messages if is_state(m)]
                self.assertEqual(landed[-1]["current"], checkpoint)
                self.assertEqual(landed[-1]["count"], checkpoint + 1)
            self.assertEqual(landed[-1]["future"], [])
            self.assertNotRegex(
                "\n".join(line["text"] for line in logs),
                r"(?i)\b(?:traceback|error|exception|ledgerstale)\b",
            )


class UnsupportedGeometryE2E(_ViewerHarness, unittest.TestCase):
    """Rejected frames remain explicit while navigation and recovery stay live."""

    SOURCE = UNSUPPORTED_GEOMETRY_SOURCE
    SCENE = "UnsupportedDemo"
    FILENAME = "unsupported_scene.py"

    def test_unsupported_frame_reports_error_and_valid_checkpoint_recovers(self):
        from manimcanvas.web.geometry import parse_geometry_message

        with self._connect() as ws:
            ws.send(json.dumps({"type": "mode", "geometry": True}))
            self._settle(ws)   # the pictures of the empty scene, all valid
            self._press(ws, "ArrowRight")
            frames, later, messages = self._land(ws, 1, "no checkpoint after RIGHT", seconds=1)
            failures = [m["error"] for m in messages if m.get("type") == "render_error" and m.get("error")]
            self.assertTrue(failures, "no explicit error for unsupported scene")
            self.assertIn("CustomCloud", failures[-1]["message"])
            self.assertEqual(failures[-1]["renderer"], "triangles")
            self.assertFalse(frames + later, "rejected frame must not publish a partial picture")
            states = [m for m in messages if is_state(m)]
            self.assertIsNotNone(states[-1]["render_error"])
            self.assertIsNone(self.proc.poll(), "render error killed the viewer")
            # Going back to the valid empty checkpoint must clear the error and
            # produce a full frame, without restarting the scene or renderer.
            self._press(ws, "ArrowLeft")
            frames, later, messages = self._land(ws, 0, "no checkpoint after LEFT")
            self.assertTrue(frames, "valid checkpoint did not resume rendering")
            self.assertEqual(parse_geometry_message((frames + later)[-1])[0]["unsupported"], [])
            self.assertTrue(any(m.get("type") == "render_error" and m.get("error") is None
                                for m in messages))
            states = [m for m in messages if is_state(m)]
            self.assertEqual(states[-1]["current"], 0)
            self.assertIsNone(states[-1]["render_error"])
            landed = next(s for s in states if s["current"] == 0)
            self.assertIsNone(landed["render_error"], "the landing still said the error")


class StreamPolicyTests(unittest.TestCase):
    """What the streaming policy does with time, checked by arithmetic or on
    a clock of the test's own — a rate assertion against a real process
    would be exactly the flaky test nobody trusts."""

    def viewer(self, *events):
        """A viewer without its process, on a scene whose updater moves
        nothing, taking `events` in its first frame."""
        from unittest.mock import Mock
        from manimcanvas import Dot, Scene
        from manimcanvas.web.geometry import GeometryCache
        from manimcanvas.web.viewer import LogBuffer, WebViewer
        viewer = WebViewer.__new__(WebViewer)
        viewer.scene = Scene(window=None, camera_config={"resolution": (32, 18)})
        dot = Dot()
        dot.add_updater(lambda m: None)
        viewer.scene.add(dot)
        viewer.logs, viewer.server = LogBuffer(), Mock()
        viewer.server.clients.return_value = frozenset({1})
        viewer.server.pop_events.side_effect = itertools.chain([[*events]], itertools.repeat([]))
        viewer._current_state = lambda: {"type": "state"}
        viewer._geometry_cache, viewer._client_formats = GeometryCache(), {}
        viewer._renderer_mode, viewer._geometry_mode = "triangles", False
        viewer._dispatching = viewer._dirty = viewer._animating = viewer._move_open = False
        viewer._needs_refresh = viewer._input_held = False
        viewer._last_state = viewer._last_move = None
        viewer._keys_settled_at = viewer._last_send_time = viewer._last_clock_time = 0.0
        return viewer

    def test_a_page_that_comes_up_and_asks_at_once_is_sent_one_full_frame(self):
        viewer = self.viewer({"type": "mode", "geometry": True, "format": 8, "_client": 1},
                             {"type": "geometry_request", "_client": 1})
        for _ in range(3):
            viewer.on_frame_rendered()
        self.assertEqual(viewer.server.broadcast.call_count, 1)

    def test_an_idle_updaters_frames_are_sent_at_the_throttles_rate(self):
        from unittest.mock import patch
        from manimcanvas.web.viewer import MIN_SEND_INTERVAL
        viewer = self.viewer({"type": "mode", "geometry": True, "_client": 1})
        now = 100.0
        with patch("manimcanvas.web.viewer.time.monotonic", lambda: now):
            for _ in range(100):   # a second
                viewer.on_frame_rendered()
                now += .01
        self.assertGreater(viewer.server.broadcast.call_count, .5 / MIN_SEND_INTERVAL)
        self.assertLess(viewer.server.broadcast.call_count, 1.5 / MIN_SEND_INTERVAL)

    def test_the_throttle_does_not_alias_with_the_frame_rate(self):
        """A throttle equal to the frame period sits exactly on the boundary
        each rendered frame arrives at, so jitter decides whether each one
        passes: about half are skipped and the survivors land one or two
        frame-periods apart. Constant-velocity motion visibly wobbles and a
        transition shows its intermediate shapes instead of moving. Measured
        at 1/30 against a 30fps scene: 16.5fps delivered, gaps averaging
        62ms with a 12ms deviation; with a margin, 30.6fps and 1.7ms.
        """
        from manimcanvas.camera.camera import Camera
        from manimcanvas.web.viewer import MIN_SEND_INTERVAL

        frame_period = 1 / inspect.signature(Camera).parameters["fps"].default
        self.assertLess(
            MIN_SEND_INTERVAL, frame_period,
            "the throttle would drop rendered frames outright")
        self.assertLessEqual(
            MIN_SEND_INTERVAL, frame_period * 0.9,
            "the throttle is close enough to the frame period to alias "
            "against it once real timing jitter is involved")

    def test_live_browser_skips_native_before_connect_and_without_gpu(self):
        from types import SimpleNamespace
        from manimcanvas.web.viewer import WebViewer

        writer = SimpleNamespace(write_to_movie=False, save_last_frame=False)
        viewer = SimpleNamespace(scene=SimpleNamespace(file_writer=writer))
        self.assertTrue(WebViewer.can_skip_native_capture(viewer))
        writer.write_to_movie = True
        self.assertFalse(WebViewer.can_skip_native_capture(viewer))
        writer.write_to_movie = False
        writer.save_last_frame = True
        self.assertFalse(WebViewer.can_skip_native_capture(viewer))
        viewer.scene = None
        self.assertFalse(WebViewer.can_skip_native_capture(viewer))


class ExportRoutingTests(unittest.TestCase):
    """Each export format runs its own CLI mode in its own subprocess.

    The checkpoint stills are the point of the split: one full-size PNG
    per checkpoint is far more disk than the movie beside it, so they are
    written only when their own button asks for them.
    """

    def _mode_for(self, export_format):
        import tempfile
        import threading
        from types import SimpleNamespace
        from unittest.mock import patch
        from manimcanvas.web.viewer import WebViewer

        class Tiny:
            pass

        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "tiny_scene.py")
            with open(source, "w") as f:
                f.write("# scene\n")
            scene = Tiny()
            scene._scene_filepath = source
            viewer = SimpleNamespace(
                scene=scene,
                _export_lock=threading.Lock(),
                _export_process=None,
                server=SimpleNamespace(broadcast_json=lambda payload: None),
            )
            viewer._relay_export_progress = lambda *args: None
            viewer._finish_export = lambda *args: None
            with patch("subprocess.Popen") as popen:
                WebViewer._start_export(viewer, export_format)
            if not popen.called:
                return None
            return popen.call_args[0][0]

    def test_each_format_runs_its_own_mode(self):
        self.assertIn("--export-present", self._mode_for("video"))
        self.assertIn("--export", self._mode_for("web"))
        self.assertIn("--export-checkpoints", self._mode_for("checkpoints"))
        self.assertEqual(self._mode_for("print")[-2:], ["--export-checkpoints", "--print"])

    def test_the_video_export_writes_no_checkpoint_stills(self):
        self.assertNotIn("--export-checkpoints", self._mode_for("video"))

    def test_only_the_known_formats_reach_an_export(self):
        """The wire picks a format, never a command line."""
        from types import SimpleNamespace
        from manimcanvas.web.viewer import WebViewer

        started = []
        viewer = SimpleNamespace(
            scene=object(),
            _dirty=True,
            _has_undrawn_event=True,
            _start_export=started.append,
        )
        for fmt in ("video", "web", "checkpoints", "transparent", "print",
                    "--render", "--print", None):
            WebViewer._handle_event(viewer, {"type": "export", "format": fmt})
        self.assertEqual(started, ["video", "web", "checkpoints", "transparent", "print"])


RAIL_SOURCE = """
from manim import *

class RailDemo(Scene):
    def construct(self):
        dot = Dot()
        self.play(FadeIn(dot))

        for _ in range(3):
            self.play(dot.animate.shift(RIGHT * 0.5), run_time=0.2)

        self.play(FadeOut(dot))
"""


class TimelineRailE2E(_ViewerHarness, unittest.TestCase):
    """What the rail is told, over the real socket.

    Two things the timeline needs and used to lack: which stretch an
    animation is crossing while it crosses it, and an honest answer about
    units whose pausepoint count is not knowable before they run.
    """

    SOURCE = RAIL_SOURCE
    SCENE = "RailDemo"
    FILENAME = "rail_scene.py"

    @staticmethod
    def _moves(states):
        return [m for m in states if m.get("type") == "move"]

    def test_a_loop_unit_says_it_holds_an_unknown_number(self):
        with self._connect() as ws:
            future = self._state(ws)["future"]
            if not future:
                self.skipTest("scene already fully run by test ordering")
            # Keyed by unit index, so the assertion survives whatever the
            # tests sharing this scene process have already run.
            many = {u["unit"]: u["many"] for u in future}
            self.assertTrue(any(many.values()), "the loop unit is missing")
            for unit, unknown in many.items():
                self.assertEqual(unknown, unit == 1,
                                 f"unit {unit} claims the wrong certainty")

    def test_a_forward_play_lights_the_stretch_it_crosses(self):
        """The rail must hear about the move when the play starts, not when
        the checkpoint lands — waiting for the checkpoint is what made
        stepping read as a jump."""
        with self._connect() as ws:
            self._state(ws)
            self._press(ws, "ArrowRight")
            _, states = self._until(
                ws, lambda arrived: isinstance(arrived, dict)
                and arrived.get("type") == "move" and arrived["from"] is None,
                "the move was never cleared")
            states += self._settle(ws)[1]
            moves = self._moves(states)
            self.assertTrue(moves, "no move message for a forward play")
            self.assertEqual(moves[0]["from"], 0)
            self.assertEqual(moves[0]["to"], 1)
            self.assertFalse(moves[0]["back"])
            self.assertIsNone(moves[-1]["from"], "the move was never cleared")
            # The stretch is all it says: an animation's progress is on
            # screen already, and a claim would have to survive reverse
            # morphs and fast-forwards too.
            self.assertEqual(set(moves[0]),
                             {"type", "from", "to", "back", "unit"})
            # The landing state must be on the wire BEFORE the close: the
            # client pends states while the move is open and lands the last
            # one when the close arrives. A close that outruns the landing
            # sends the ring back to the chip being left, which then
            # visibly hops dot-to-dot instead of the dash handing off to
            # the new pausepoint's dot.
            close_at = max(i for i, m in enumerate(states)
                           if m.get("type") == "move" and m["from"] is None)
            landed_at = [i for i, m in enumerate(states)
                         if m.get("type") == "state" and m.get("current", 0) > 0]
            self.assertTrue(landed_at, "no landing state seen")
            self.assertLess(min(landed_at), close_at,
                            "the move closed before the landing state")

    def test_state_says_which_statement_each_checkpoint_came_from(self):
        """Without it the rail cannot keep a loop's checkpoints in the one
        chip that stood for them before it ran — it would only see a run of
        new checkpoints and draw a chip each."""
        with self._connect() as ws:
            state = self._state(ws)
            # Run forward until the loop unit has been through, wherever the
            # tests sharing this scene process left it.
            for _ in range(4):
                if state["future"]:
                    self._press(ws, "ArrowRight")
                    self._state(ws, missing="no state after RIGHT")
                    state = self._settle(ws)[1][-1]
            self.assertEqual(state["future"], [], "the loop unit never ran")
            self.assertEqual(len(state["units"]), state["count"])
            runs = [u for u in state["units"] if u is not None]
            self.assertNotEqual(len(runs), len(set(runs)),
                                "the loop's checkpoints must share a unit")

    def test_sitting_still_is_not_moving(self):
        """wait() runs through the same pre_play/post_play hooks a play does,
        but a pause is not a crossing to the next pausepoint: lighting the
        rail for it would say a move was under way through every wait."""
        with self._connect() as ws:
            self._settle(ws)
            self._press(ws, "ArrowRight")
            _, states = self._settle(ws, 8)
            starts = [m for m in self._moves(states) if m["from"] is not None]
            # The fixture's first unit is one play; its wait is a separate
            # unit, and neither may report more than that play's own move.
            self.assertLessEqual(len(starts), 1, "a wait reported a move")

    def test_left_is_an_instant_jump_and_announces_no_move(self):
        """Backward navigation is a jump (DECISIONS.md, "Backward
        navigation is a jump"): the state lands directly on the target and
        no move message fires — `back` stays reserved for the
        recorded-playback layer."""
        with self._connect() as ws:
            current = self._state(ws)["current"]
            if current == 0:
                # a fresh scene: move off the start so there is somewhere
                # to jump back to (tests share this scene process, so it
                # may already be mid-scene)
                self._press(ws, "ArrowRight")
                self._land(ws, 1, "no checkpoint after RIGHT")
                current = 1
            self._press(ws, "ArrowLeft")
            _, _, states = self._land(
                ws, current - 1, "LEFT did not land one checkpoint back", seconds=2)
            moves = [m for m in self._moves(states) if m["from"] is not None]
            self.assertFalse(moves, "a jump must not announce a move")
            self.assertEqual(states[-1]["current"], current - 1,
                             "LEFT did not stay one checkpoint back")

    def test_home_is_an_instant_jump_to_the_start_that_keeps_the_rail(self):
        """Home (the transport pod's Start) is the Start chip's own jump,
        as a key: checkpoint 0, no move announced, and the built history
        kept — the count does not change, and RIGHT from there replays the
        first stretch rather than running it anew."""
        with self._connect() as ws:
            # Two stretches in, wherever the tests sharing this scene
            # process left it (replays count as much as first runs here).
            for _ in range(2):
                self._press(ws, "ArrowRight")
                state = self._settle(ws)[1][-1]
            count = state["count"]
            self.assertGreater(state["current"], 0)
            self.assertGreater(count, 1)

            self._press(ws, "Home")
            _, _, states = self._land(ws, 0, "Home did not land on the start", seconds=2)
            moves = [m for m in self._moves(states) if m["from"] is not None]
            self.assertFalse(moves, "a jump must not announce a move")
            self.assertEqual(states[-1]["current"], 0,
                             "Home did not stay on the start")
            self.assertEqual(states[-1]["count"], count,
                             "Home dropped the built history")

            # The frontier survived: RIGHT replays the retained first
            # stretch (a move from Start) and saves nothing new.
            self._press(ws, "ArrowRight")
            _, _, states = self._land(ws, 1, "no checkpoint after RIGHT")
            starts = [m for m in self._moves(states) if m["from"] is not None]
            self.assertEqual([(m["from"], m["to"]) for m in starts[:1]], [(0, 1)])
            self.assertEqual(states[-1]["count"], count)
            self.assertEqual(states[-1]["current"], 1)


MULTI_SCENE_SOURCE = """
from manim import *

class AlphaScene(Scene):
    def construct(self):
        self.play(FadeIn(Text("alpha")))

class BetaScene(Scene):
    def construct(self):
        self.play(FadeIn(Text("beta")))

class GammaScene(Scene):
    def construct(self):
        self.play(FadeIn(Text("gamma")))
"""


class SceneSwitchE2E(_ViewerHarness, unittest.TestCase):
    """Switching scenes reuses one viewer: same server, same
    connection. Its own subprocess, because switching changes which scene the
    process serves."""

    SOURCE = MULTI_SCENE_SOURCE
    SCENE = "AlphaScene"
    FILENAME = "multi_scene.py"

    def _switch(self, ws, scene):
        """Pick a scene: its first state, and the one it settles in."""
        ws.send(json.dumps({"type": "switch_scene", "scene": scene}))
        first = self._state(ws, lambda s: s["scene"] == scene, f"no state of {scene} after the switch")
        return first, self._settle(ws)[1][-1]

    def test_state_lists_every_scene_in_the_file(self):
        with self._connect() as ws:
            state = self._state(ws)
            self.assertEqual(state["scene"], "AlphaScene")
            self.assertEqual(
                state["scenes"], ["AlphaScene", "BetaScene", "GammaScene"])

    def test_switching_scene_keeps_the_same_connection(self):
        with self._connect() as ws:
            self._state(ws)
            self.assertEqual(self._switch(ws, "GammaScene")[-1]["scene"], "GammaScene")
            # And back again, on the very same socket.
            self.assertEqual(self._switch(ws, "AlphaScene")[-1]["scene"], "AlphaScene")

    def test_presenting_carries_across_a_switch(self):
        """Switching scenes in class: the next scene starts presenting,
        pre-run (silently) and ready, as the Present button would."""
        with self._connect() as ws:
            self._state(ws)
            ws.send(json.dumps({"type": "present"}))
            self._state(ws, lambda s: s.get("present") and s.get("presentation_ready"),
                        "present mode never engaged")
            ws.send(json.dumps({"type": "switch_scene", "scene": "BetaScene"}))
            switched = self._state(ws, lambda s: s.get("scene") == "BetaScene"
                                   and s.get("presentation_ready"),
                                   "the next scene was not presenting")
            self.assertTrue(switched["present"])
            self.assertEqual(switched["current"], 0)
            self.assertGreaterEqual(switched["count"], 2)
            # The process is shared by the class: leave it as found,
            # presenting off and on AlphaScene.
            ws.send(json.dumps({"type": "present"}))
            self._state(ws, lambda s: not s.get("present"), "present mode never disengaged")
            for state in self._switch(ws, "AlphaScene"):
                self.assertFalse(state.get("present"))

    def test_unknown_scene_name_is_ignored(self):
        """The name selects a class to instantiate, so it must be checked
        against the file rather than trusted from the wire."""
        with self._connect() as ws:
            before = self._state(ws)
            ws.send(json.dumps(
                {"type": "switch_scene", "scene": "NotAScene"}))
            after = self._settle(ws)[1][-1]
            self.assertEqual(after["scene"], before["scene"])
            self.assertTrue(self.proc.poll() is None, "process died")


class RestartE2E(_ViewerHarness, unittest.TestCase):
    """Restart on a bare scene process (`manimcanvas file.py Scene`, nothing
    above it to replace the process): a fresh instance of the same scene
    on the same socket, parked at checkpoint 0 with no history, exactly
    as the scene picker builds another class. Its own process, since a
    restart resets the scene the other suites share."""

    FILENAME = "restart_scene.py"

    def test_restart_is_a_fresh_scene_at_the_start(self):
        def right(ws, current):
            self._press(ws, "ArrowRight")
            state = self._land(ws, current, "no checkpoint after RIGHT")[2][-1]
            self.assertEqual((state["current"], state["count"]), (current, current + 1))

        with self._connect() as ws:
            right(ws, 1)
            right(ws, 2)

            ws.send(json.dumps({"type": "restart"}))
            restarted = self._state(ws, lambda s: s.get("count") == 1,
                                    "the restart never landed")
            self.assertEqual(restarted["current"], 0)
            self.assertEqual(restarted["scene"], self.SCENE)
            self.assertTrue(restarted["future"], "the units to run are gone")
            self.assertIsNone(self.proc.poll(), "the restart killed the process")

            # And it is the live scene again: RIGHT runs the first unit.
            right(ws, 1)


class RendererSwitchE2E(_ViewerHarness, unittest.TestCase):
    SOURCE = """
from manim import *
class RendererDemo(Scene):
    def setup(self):
        self.add(Square(fill_opacity=1, stroke_width=2))
    def construct(self):
        self.wait(.1)
"""
    SCENE = "RendererDemo"

    def test_rejoining_tab_adopts_server_selection_even_with_geometry_off(self):
        from manimcanvas.web.geometry import parse_geometry_message

        def receive(ws, predicate):
            deadline = time.monotonic() + MESSAGE_TIMEOUT
            while time.monotonic() < deadline:
                try:
                    message = ws.recv(timeout=max(.01, deadline - time.monotonic()))
                except TimeoutError:
                    break
                if isinstance(message, bytes):
                    value, _ = parse_geometry_message(message)
                    value = {**value, "type": "geometry"}
                else:
                    value = json.loads(message)
                if predicate(value):
                    return value
            self.fail("no matching renderer handshake message")

        def state(ws, mode):
            result = receive(ws, lambda message: message.get("type") == "state"
                             and message.get("renderer") == mode)
            self.assertEqual(result["current"], 0)
            self.assertEqual(result["scene"], "RendererDemo")
            return result

        def ready_frame(ws, mode):
            # This is readiness, not a renderer selection. A reloaded page
            # must receive authoritative state before sending it.
            ws.send(json.dumps({"type": "mode", "geometry": True}))
            frame = receive(ws, lambda message: message.get("type") == "geometry"
                            and message.get("renderer") == mode)
            self.assertTrue(frame["batches"])
            self.assertFalse(any(batch.get("cached") for batch in frame["batches"]))
            return [batch["hash"] for batch in frame["batches"]]

        with self._connect() as first:
            first.send(json.dumps({"type": "mode", "geometry": False, "renderer": "winding",
                                   "renderer_origin": "first-tab", "renderer_request": 1}))
            receive(first, lambda message: message.get("type") == "renderer"
                    and message.get("origin") == "first-tab" and message.get("request") == 1)
            state(first, "winding")
            with self._connect() as reloaded:
                # The server emits state without waiting for geometry=True.
                state(reloaded, "winding")
                before = ready_frame(reloaded, "winding")
                state(first, "winding")
                first.send(json.dumps({"type": "mode", "geometry": True, "renderer": "winding",
                                       "renderer_origin": "first-tab", "renderer_request": 2}))
                same_mode = receive(first, lambda message: message.get("type") == "renderer"
                                    and message.get("request") == 2)
                self.assertEqual(same_mode["renderer"], "winding")
            with self._connect() as reconnected:
                state(reconnected, "winding")
                self.assertEqual(ready_frame(reconnected, "winding"), before)
                first.send(json.dumps({"type": "mode", "geometry": False, "renderer": "triangles"}))
                state(first, "triangles")
                state(reconnected, "triangles")
                ready_frame(reconnected, "triangles")

    def test_renderer_switch_returns_full_geometry_at_the_same_checkpoint(self):
        from manimcanvas.web.geometry import parse_geometry_message

        with self._connect() as ws:
            self._state(ws)
            for mode in ("triangles", "winding", "phase_b", "triangles"):
                ws.send(json.dumps({"type": "mode", "geometry": True, "renderer": mode}))
                header, state = None, None
                deadline = time.monotonic() + MESSAGE_TIMEOUT
                while time.monotonic() < deadline and (header is None or state is None):
                    try:
                        message = ws.recv(timeout=max(.01, deadline - time.monotonic()))
                    except TimeoutError:
                        break
                    if isinstance(message, bytes):
                        candidate, _ = parse_geometry_message(message)
                        if candidate["renderer"] == mode and header is None:
                            header = candidate
                    else:
                        candidate = json.loads(message)
                        if candidate.get("type") == "state" and candidate.get("renderer") == mode:
                            state = candidate
                self.assertIsNotNone(header, "no frame for " + mode)
                self.assertTrue(header["batches"], "fixture must draw a shape")
                self.assertFalse(any(batch.get("cached") for batch in header["batches"]))
                self.assertIsNotNone(state, "no state for " + mode)
                self.assertEqual(state["current"], 0)
                self.assertEqual(state["scene"], "RendererDemo")


class DeltaStreamE2E(_ViewerHarness, unittest.TestCase):
    """Format 8 (docs/phase_b4_plan.md, B4.8) over the socket: a client
    whose mode message announces it is sent a full frame, then deltas, and
    nothing at all while no byte changes; a tab that has not announced it
    has everyone sent format 7 full frames, one broadcast for both.

    The scene's updater writes its dot where it already is on every idle
    frame, as most of an episode's updaters do: the viewer serializes the
    scene at its send rate, and the bytes never change."""

    SOURCE = """
from manim import *
class StreamDemo(Scene):
    def setup(self):
        dot = Dot().shift(RIGHT)
        dot.add_updater(lambda m: m.move_to(RIGHT))
        self.add(Square(fill_opacity=1, stroke_width=2), dot)
    def construct(self):
        self.wait(.1)
"""
    SCENE = "StreamDemo"
    NEGOTIATED = {"type": "mode", "geometry": True, "format": 8}

    @staticmethod
    def headers(frames):
        """(header, size) of each geometry message."""
        from manimcanvas.web.geometry import parse_geometry_message
        return [(parse_geometry_message(frame)[0], len(frame)) for frame in frames if frame[0] == 0x03]

    def geometry(self, ws, seconds=1, sent=0):
        """The geometry messages sent for what the viewer was told, and by
        its idle frames for ``seconds`` more: (header, size). The first
        ``sent`` are waited for before it is asked to settle, which draws a
        frame by itself."""
        frames, _ = self._frames(ws, sent, "no frame was sent for it")
        return self.headers(frames + self._settle(ws, seconds)[0])

    def assertFull(self, header, epoch_after=None):
        self.assertEqual(header["format_version"], 8)
        self.assertNotIn("base", header)
        self.assertEqual(header["frame"], 0)
        self.assertTrue(header["batches"])
        if epoch_after is not None:
            self.assertGreater(header["epoch"], epoch_after, "every reset opens an epoch")

    def test_a_negotiated_client_is_sent_changes_only(self):
        with self._connect() as ws:
            self._settle(ws)
            # Connect: the page's renderer comes up and asks for a snapshot.
            # The page says both at once, which is one full frame if no
            # frame of the scene comes between them (StreamPolicyTests);
            # apart, each is a full frame of its own.
            ws.send(json.dumps(self.NEGOTIATED))
            frames = self.geometry(ws, sent=1)
            self.assertEqual(len(frames), 1, "the updater ticked and changed no byte: nothing after the full frame")
            up = frames[0][0]
            self.assertFull(up)
            ws.send(json.dumps({"type": "geometry_request"}))
            frames = self.geometry(ws, sent=1)
            self.assertEqual(len(frames), 1, "the updater ticked and changed no byte: nothing after the full frame")
            full = frames[0][0]
            self.assertFull(full, epoch_after=up["epoch"])
            # Still, the updater ticking: nothing is sent.
            self.assertEqual(self.geometry(ws, .6), [])
            # A pan (a drag from empty space): a delta against the full
            # frame, the camera in it and no batch, under a kilobyte.
            for event in ({"action": "down", "button": 0, "x": .02, "y": .02},
                          {"action": "move", "buttons": 1, "x": .05, "y": .02, "dx": .03, "dy": 0},
                          {"action": "up", "button": 0, "x": .05, "y": .02}):
                ws.send(json.dumps({"type": "pointer", **event}))
            frames = self.geometry(ws, sent=1)
            self.assertEqual(len(frames), 1)
            delta, size = frames[0]
            self.assertEqual((delta["epoch"], delta["frame"], delta["base"]), (full["epoch"], 1, 0))
            self.assertIn("camera", delta)
            self.assertEqual((delta["splices"], delta["scalars"]), ([], []))
            self.assertNotIn("batches", delta)
            self.assertLess(size, 1024)
            # A zoom: the next delta, whatever the zoom made again.
            ws.send(json.dumps({"type": "pointer", "action": "wheel", "x": .5, "y": .5, "wx": 0, "wy": 40}))
            frames = self.geometry(ws, sent=1)
            self.assertEqual(len(frames), 1)
            delta = frames[0][0]
            self.assertEqual((delta["epoch"], delta["frame"], delta["base"]), (full["epoch"], 2, 1))
            self.assertIn("camera", delta)
            # A renderer switch: a full frame of the new renderer.
            ws.send(json.dumps({**self.NEGOTIATED, "renderer": "phase_b"}))
            frames = self.geometry(ws, sent=1)
            self.assertEqual(len(frames), 1)
            switched = frames[0][0]
            self.assertEqual(switched["renderer"], "phase_b")
            self.assertFull(switched, epoch_after=delta["epoch"])
            # A name the engine does not know, as Phase A's is (it is the
            # tests', tests/phase_a): no frame, no answer, no other state.
            state = self._settle(ws)[1][-1]
            ws.send(json.dumps({**self.NEGOTIATED, "renderer": "phase_a", "renderer_origin": "tab",
                                "renderer_request": 1}))
            self.assertEqual(self._listen(ws, 1), ([], []))
            frames, messages = self._settle(ws)
            self.assertEqual((frames, [m for m in messages if m != state]), ([], []))
            # Back to the default: a full frame of a new epoch, its own.
            ws.send(json.dumps({**self.NEGOTIATED, "renderer": "triangles"}))
            frames = self.geometry(ws, sent=1)
            self.assertEqual(len(frames), 1)
            default = frames[0][0]
            self.assertEqual(default["renderer"], "triangles")
            self.assertFull(default, epoch_after=switched["epoch"])
            # A client's geometry_reset: a full frame, every batch sent whole.
            ws.send(json.dumps({"type": "geometry_reset"}))
            frames = self.geometry(ws, sent=1)
            self.assertEqual(len(frames), 1)
            reset = frames[0][0]
            self.assertEqual(reset["renderer"], "triangles")
            self.assertFull(reset, epoch_after=default["epoch"])
            self.assertFalse(any(batch.get("cached") for batch in reset["batches"]))

    def test_a_tab_that_has_not_negotiated_has_both_sent_full_frames(self):
        with self._connect() as first:
            self._settle(first)
            first.send(json.dumps(self.NEGOTIATED))
            frames = self.geometry(first, sent=1)
            self.assertEqual(len(frames), 1)
            self.assertFull(frames[0][0])
            with self._connect() as second:
                second.send(json.dumps({"type": "mode", "geometry": True}))
                for ws in (first, second):
                    frames, _ = self._frames(
                        ws, 4, "the updater's frames are sent while a tab reads format 7")
                    frames += self._listen(ws, 1)[0]
                    self.assertEqual({(header["format_version"], "epoch" in header)
                                      for header, _ in self.headers(frames)}, {(7, False)})
            # The tab gone, the stream resumes with a full frame, and then
            # nothing (format 7 frames already on their way may come first).
            frames, _ = self._until(
                first, lambda arrived: isinstance(arrived, bytes)
                and self.headers([arrived])[0][0]["format_version"] == 8, "the stream never resumed")
            self.assertFull(self.headers(frames)[-1][0])
            self.assertEqual(self.geometry(first), [])


if __name__ == "__main__":
    unittest.main()


EDIT_REPLAY_SOURCE = """
import os
from manim import *

class EditReplayDemo(Scene):
    def construct(self):
        dot = Dot()
        self.add(dot)
        self.play(dot.animate.shift(RIGHT), run_time=0.2)
        self.pause()
        self.play(dot.animate.shift(UP), run_time=0.4)
        self.pause()
        self.play(dot.animate.shift(LEFT), run_time=0.2)
        self.pause()
        self.play(dot.animate.shift(DOWN), run_time=0.2)
        self.pause()
"""


class EditReplayE2E(_ViewerHarness, unittest.TestCase):
    """A key pressed while the watcher replays an edit waits for the replay.

    The replay runs from the interact loop, not from a handler, so until
    2026-10-11 a RIGHT arriving mid-replay was dispatched from inside the
    replay's own frames and ran units nested in it: the unit being
    replayed was executed again, its checkpoints saved twice, and what
    the duplicate re-added or re-shifted stayed (the edit-time ghosts
    dogfood kept reporting while an AI edited the file on screen).
    """

    SOURCE = EDIT_REPLAY_SOURCE
    SCENE = "EditReplayDemo"
    FILENAME = "edit_replay_scene.py"

    def test_a_right_during_an_edit_replay_waits_for_it(self):
        logs = []
        with self._connect() as ws:
            ws.send(json.dumps({"type": "mode", "geometry": True}))
            self._settle(ws, logs=logs)
            for pausepoint in (2, 4, 6):
                self._press(ws, "ArrowRight")
                _, _, messages = self._land(ws, pausepoint, "no state after RIGHT", logs, seconds=1)
            self.assertEqual(messages[-1]["current"], 6)
            self.assertEqual(messages[-1]["count"], 7)

            # The edit: the second play waits for a file. Its unit replays
            # from the pausepoint before it, after the watcher's next poll
            # (within a second), and goes on once the presses are made, so
            # they land while it plays however slow the machine is: at
            # fixed delays from the write, a poll that came early ended the
            # replay before the last press, which then rightly moved on
            # from the pausepoint the others had reached.
            path = os.path.join(self.tmpdir.name, self.FILENAME)
            with open(path, "w") as f:
                f.write(self.SOURCE.replace(
                    "        self.play(dot.animate.shift(UP)",
                    "        while not os.path.exists('pressed'):\n"
                    "            self.wait(0.1)\n"
                    "        self.play(dot.animate.shift(UP)"))
            self._frames(ws, 9, "the edit never replayed", logs=logs)
            for _ in range(3):
                self._press(ws, "ArrowRight")
                self._listen(ws, .3, logs)
            open(os.path.join(self.tmpdir.name, "pressed"), "w").close()
            self._until(ws, is_state, "no state after the edit", logs=logs)
            # A unit nested in the replay would answer while the replay
            # still plays, so wait for every unit that began to end too.
            def ended():
                said = "".join(self.stdout_lines)
                return 0 < said.count("Running animation") == said.count(" complete")
            self._settle(ws, logs=logs)
            self._wait_for(ended, MESSAGE_TIMEOUT, "every unit that began to end")
            final = self._settle(ws, logs=logs)[1][-1]
            # The state's units are chip units: a play and the pause it
            # leads to share one, so each may stand twice, never more, and
            # never after a later one.
            units = final["units"]
            self.assertEqual(units, sorted(units),
                             f"a unit ran nested in the replay: {units}")
            self.assertLessEqual(max(units.count(u) for u in units), 2,
                                 f"a checkpoint was saved twice: {units}")
            # The replay lands on the edited unit's checkpoint (3); the
            # presses made during it coalesce to one RIGHT from there, to
            # the pausepoint after it (4), never further.
            self.assertIn(final["current"], (3, 4))
            self.assertLessEqual(final["count"], 9)
            self.assertNotRegex(
                "\n".join(line["text"] for line in logs),
                r"(?i)\b(?:traceback|error|exception|ledgerstale)\b",
            )
