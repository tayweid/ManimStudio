"""End-to-end test of the manimcanvas app shell.

Launches `manimcanvas app` in a temp directory containing a scene file, then acts
as the browser: fetches the landing page over HTTP, drives the control
WebSocket *on the same port* to list and open scenes, and confirms the scene
process serves its own viewer and streams a frame — one origin per process,
page and socket together.
"""

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import unittest
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as ws_connect


SCENE_SOURCE = """
from manim import *

class AppDemo(Scene):
    def construct(self):
        self.play(FadeIn(Dot()))
"""

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STARTUP_TIMEOUT = 60


class AppShellE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmpdir.cleanup)
        cls.outside_tmpdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.outside_tmpdir.cleanup)
        with open(os.path.join(cls.tmpdir.name, "app_scene.py"), "w") as f:
            f.write(SCENE_SOURCE)

        cls.proc = subprocess.Popen(
            # This suite owns its server and root: port 0, never a
            # terminal's 8685.
            [sys.executable, "-c",
             "import sys; from manimcanvas.web.cli import run_app; "
             # A short grace: the suite closes windows and waits for it.
             "run_app(sys.argv[1], open_browser=False, port=0, scene_grace=1.0)",
             cls.tmpdir.name],
            env={**os.environ, "PYTHONPATH": REPO_ROOT,
                 "PYTHONUNBUFFERED": "1",
                 "MANIMS_RECENTS_PATH": os.path.join(
                     cls.tmpdir.name, "recents.json")},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        # Now, not in a tearDownClass: unittest skips that when setUpClass
        # raises, and an app that was slow to start stayed running.
        cls.addClassCleanup(cls._stop_app)
        cls.lines = []
        cls._reader = threading.Thread(
            target=lambda: [cls.lines.append(l) for l in cls.proc.stdout],
            daemon=True)
        cls._reader.start()

        deadline = time.time() + STARTUP_TIMEOUT
        cls.url = None
        while time.time() < deadline and cls.url is None:
            if cls.proc.poll() is not None:
                raise AssertionError(
                    "app died:\n" + "".join(cls.lines))
            for line in cls.lines:
                match = re.search(r"manimcanvas app: (http://localhost:(\d+)/)", line)
                if match:
                    cls.url = match.group(1)
                    cls.port = int(match.group(2))
                    break
            time.sleep(0.05)
        assert cls.url, "no app URL:\n" + "".join(cls.lines)

    @classmethod
    def _stop_app(cls):
        cls.proc.terminate()
        try:
            # It stops its scenes first: time for a busy machine.
            cls.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            # Each scene is a process group of its own, which outlives it.
            scenes = subprocess.run(["pgrep", "-P", str(cls.proc.pid)],
                                    capture_output=True, text=True).stdout.split()
            cls.proc.kill()
            cls.proc.wait(timeout=5)
            for pid in scenes:
                try:
                    os.killpg(int(pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        cls._reader.join(timeout=5)
        cls.proc.stdout.close()

    @classmethod
    def _control_url(cls):
        # The page's own address: one port serves the page and its socket.
        return f"ws://localhost:{cls.port}/"

    @classmethod
    @contextmanager
    def _control(cls, origin=None):
        """A control socket, opened exactly as the page opens one."""
        with ws_connect(
                cls._control_url(),
                origin=origin or cls.url.rstrip("/"),
                open_timeout=STARTUP_TIMEOUT) as ws:
            yield ws

    @classmethod
    def _request(cls, ws, op, timeout=STARTUP_TIMEOUT, **extra):
        ws.send(json.dumps({"op": op, "id": 1, **extra}))
        deadline = time.time() + timeout
        while time.time() < deadline:
            message = json.loads(ws.recv(timeout=timeout))
            if message.get("type") in ("ready", "progress"):
                continue
            return message
        raise AssertionError(f"no response to {op}")

    def test_open_scene_from_landing(self):
        # The landing page comes off the same port the socket listens on.
        page = urllib.request.urlopen(self.url, timeout=STARTUP_TIMEOUT).read().decode()
        self.assertIn("manimcanvas", page)

        scene_path = os.path.join(self.tmpdir.name, "app_scene.py")
        with self._control() as ws:
            opened = self._request(ws, "open", path=scene_path, scene="AppDemo")
            self.assertIn("url", opened, opened.get("error"))
            # The page is never sent to another port: one port is the app's
            # whole origin (the shell's window stays on it), so a scene opens
            # inside it.
            self.assertEqual(
                opened["viewer_url"], f"viewer.html?scene={opened['scene_id']}")

            # Re-opening the same scene reuses the live process (same URL)
            reopened = self._request(ws, "open", path=scene_path, scene="AppDemo")
            self.assertEqual(reopened["url"], opened["url"])

        # Everything the browser touches is this one origin: the viewer page,
        # and a socket the app relays to the process running the scene.
        viewer = urllib.request.urlopen(
            self.url + opened["viewer_url"], timeout=STARTUP_TIMEOUT).read().decode()
        self.assertIn("<canvas", viewer)
        with self._page(f"{self._control_url()}scene/{opened['scene_id']}") as ws:
            ready = json.loads(ws.recv(timeout=STARTUP_TIMEOUT))
            self.assertEqual(ready["type"], "ready")
            # Geometry is sent only after the browser announces a renderer.
            ws.send(json.dumps({"type": "mode", "geometry": True, "renderer": "triangles"}))
            deadline = time.time() + STARTUP_TIMEOUT
            got_frame = False
            while time.time() < deadline and not got_frame:
                try:
                    message = ws.recv(timeout=1)
                except TimeoutError:
                    continue
                got_frame = isinstance(message, bytes)
            self.assertTrue(got_frame, "no frame relayed from opened scene")
            # The scene's console rides the same relayed socket: in app mode
            # the child's stdout is a pipe into the app, so this is the only
            # place its output can be seen at all.
            ws.send(json.dumps({"type": "key", "action": "down", "key": "ArrowRight"}))
            deadline = time.time() + STARTUP_TIMEOUT
            logged = []
            while time.time() < deadline and not logged:
                try:
                    message = ws.recv(timeout=1)
                except TimeoutError:
                    continue
                if isinstance(message, bytes):
                    continue
                data = json.loads(message)
                if data.get("type") == "log":
                    logged.extend(line["text"] for line in data.get("lines", []))
            self.assertTrue(any("animation" in line.lower() for line in logged),
                            f"no console output relayed after RIGHT: {logged}")

    def test_restart_respawns_the_scene_process_under_the_same_id(self):
        """The viewer's Restart under the app is a new scene process: the
        relay takes the message, the app replaces the process behind the
        id with a fresh one under the SAME id, so the page's reconnect loop
        finds it at /scene/<id> — and the new ready carries a new boot id,
        which is what makes the page reload itself."""
        scene_path = os.path.join(self.tmpdir.name, "app_scene.py")
        with self._control() as control:
            opened = self._request(control, "open", path=scene_path, scene="AppDemo")
            self.assertIn("url", opened, opened.get("error"))
        relay_url = f"{self._control_url()}scene/{opened['scene_id']}"

        with self._page(relay_url) as ws:
            first_ready, _ = self._ready_and_first_state(ws)
            # Move off the start, so the restart has history to drop.
            self._advance(ws)
            ws.send(json.dumps({"type": "restart"}))
            self._assert_closed(ws)

        # The same id answers again, from a fresh process: a new boot id,
        # parked at checkpoint 0 with nothing run.
        with self._page(relay_url) as ws:
            second_ready, state = self._ready_and_first_state(ws)
        self.assertNotEqual(second_ready["boot"], first_ready["boot"],
                            "the restarted scene is the old process")
        self.assertEqual((state["current"], state["count"]), (0, 1))
        self.assertTrue(state["future"], "the restarted scene lost its units")

        # The page is gone (the socket above closed): opening the file
        # again is a fresh session under a new id, closing having cleared
        # the old one, grace or no grace.
        with self._control() as control:
            reopened = self._request(control, "open", path=scene_path, scene="AppDemo")
        self.assertNotEqual(reopened["scene_id"], opened["scene_id"],
                            "a closed window's scene was reused")

    def test_a_closed_window_ends_its_scene_after_the_grace(self):
        """Closing clears the session: once no page has held a scene's
        socket for the grace, its process is stopped and its id refused;
        the next open starts fresh."""
        scene_path = os.path.join(self.tmpdir.name, "app_scene.py")
        with self._control() as control:
            opened = self._request(control, "open", path=scene_path, scene="AppDemo")
            self.assertIn("url", opened, opened.get("error"))
        relay_url = f"{self._control_url()}scene/{opened['scene_id']}"
        with self._page(relay_url) as ws:
            self._ready_and_first_state(ws)
            self._advance(ws)
        deadline = time.time() + STARTUP_TIMEOUT
        while time.time() < deadline and not any(
                "closed, scene stopped" in line for line in self.lines):
            time.sleep(0.1)
        self.assertTrue(any("closed, scene stopped" in line for line in self.lines),
                        "the scene outlived its window:\n" + "".join(self.lines)[-600:])
        with self._page(relay_url) as ws:
            with self.assertRaises(ConnectionClosed):
                ws.recv(timeout=STARTUP_TIMEOUT)
        with self._control() as control:
            reopened = self._request(control, "open", path=scene_path, scene="AppDemo")
        self.assertNotEqual(reopened["scene_id"], opened["scene_id"])
        with self._page(f"{self._control_url()}scene/{reopened['scene_id']}") as ws:
            _ready, state = self._ready_and_first_state(ws)
        self.assertEqual((state["current"], state["count"]), (0, 1))

    def test_a_page_back_within_the_grace_keeps_its_scene(self):
        """A reload of the page (its own after a Restart, or the user's)
        reconnects to the same id within the grace: the same process, its
        history kept."""
        scene_path = os.path.join(self.tmpdir.name, "app_scene.py")
        with self._control() as control:
            opened = self._request(control, "open", path=scene_path, scene="AppDemo")
            self.assertIn("url", opened, opened.get("error"))
        relay_url = f"{self._control_url()}scene/{opened['scene_id']}"
        with self._page(relay_url) as ws:
            first_ready, _ = self._ready_and_first_state(ws)
            self._advance(ws)
        with self._page(relay_url) as ws:
            again_ready, state = self._ready_and_first_state(ws)
        self.assertEqual(again_ready["boot"], first_ready["boot"])
        self.assertEqual(state["current"], 1, "the reconnect lost the scene's position")

    def test_restart_while_the_file_does_not_load_keeps_the_scene(self):
        """A Restart while the scene file does not load (a syntax error
        mid-edit) must not lose the scene. The replacement process dies at
        import, so the app keeps the process it has and forwards the
        restart to it: the scene restarts from the code that last loaded,
        as a terminal restart does — on the same socket, from the same
        boot, parked at the start. Once the file loads again a restart is
        a new process, as always."""
        scene_path = os.path.join(self.tmpdir.name, "app_scene.py")
        with self._control() as control:
            opened = self._request(control, "open", path=scene_path, scene="AppDemo")
            self.assertIn("url", opened, opened.get("error"))
        relay_url = f"{self._control_url()}scene/{opened['scene_id']}"

        with self._page(relay_url) as ws:
            first_ready, _ = self._ready_and_first_state(ws)
            self._advance(ws)
            try:
                with open(scene_path, "w") as f:
                    # An unfinished def: the mid-edit kind of syntax error.
                    f.write(SCENE_SOURCE + "def mid_edit(\n")
                ws.send(json.dumps({"type": "restart"}))
                # Not a close, not a timeout: a state from the scene the
                # page was on, back at the start with nothing run.
                state = self._state_where(
                    ws, lambda data: data.get("current") == 0)
                self.assertEqual((state["current"], state["count"]), (0, 1))
            finally:
                with open(scene_path, "w") as f:
                    f.write(SCENE_SOURCE)
            # The file loads again: a restart is a new process, and the
            # socket closes for the page to reconnect to it.
            ws.send(json.dumps({"type": "restart"}))
            self._assert_closed(ws)

        with self._page(relay_url) as ws:
            second_ready, state = self._ready_and_first_state(ws)
        self.assertNotEqual(second_ready["boot"], first_ready["boot"],
                            "the fixed file did not restart as a new process")
        self.assertEqual((state["current"], state["count"]), (0, 1))
        self.assertTrue(state["future"], "the restarted scene lost its units")

    def _page(self, address):
        """The socket a page holds to its scene. Without the client's pings:
        it would hang up on an app that is stuck, and that would pass for
        the app's own refusal."""
        return ws_connect(address, max_size=2**24, origin=self.url.rstrip("/"),
                          open_timeout=STARTUP_TIMEOUT, ping_interval=None)

    def _ready_and_first_state(self, ws):
        """A relay socket's opening: the scene's ready, then its first
        state."""
        ready = json.loads(ws.recv(timeout=STARTUP_TIMEOUT))
        self.assertEqual(ready["type"], "ready")
        return ready, self._state_where(ws, lambda data: True)

    def _state_where(self, ws, condition, timeout=STARTUP_TIMEOUT):
        """The next state message satisfying `condition`; frames and other
        messages in between are skipped."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            message = ws.recv(timeout=timeout)
            if isinstance(message, bytes):
                continue
            data = json.loads(message)
            if data.get("type") == "state" and condition(data):
                return data
        self.fail("no state satisfying the condition")

    def _advance(self, ws):
        """RIGHT, and the state that shows it moved the scene."""
        ws.send(json.dumps({"type": "key", "action": "down", "key": "ArrowRight"}))
        self._state_where(ws, lambda data: data.get("current") == 1)

    def _assert_closed(self, ws):
        """The relay closes the page's socket: a close, specifically — a
        recv that merely timed out would mean the page was left on the
        process it had. The close comes once the replacement serves and
        the old process is stopped, so a process start-up bounds the
        wait."""
        with self.assertRaises(ConnectionClosed):
            while True:
                ws.recv(timeout=STARTUP_TIMEOUT)

    def test_relay_refuses_a_scene_it_is_not_running(self):
        with ws_connect(
                f"{self._control_url()}scene/not-a-scene",
                origin=self.url.rstrip("/"), open_timeout=STARTUP_TIMEOUT) as ws:
            with self.assertRaises(Exception):
                ws.recv(timeout=5)

    def test_viewer_page_is_served_by_the_app_too(self):
        # The app serves the whole static directory, so a viewer opened from
        # a bookmark on this origin still finds its assets.
        page = urllib.request.urlopen(
            self.url + "viewer.html", timeout=STARTUP_TIMEOUT).read().decode()
        self.assertIn("<canvas", page)

    def test_served_pages_restrict_themselves_to_this_origin(self):
        with urllib.request.urlopen(self.url, timeout=STARTUP_TIMEOUT) as response:
            policy = response.headers["Content-Security-Policy"]
        self.assertIn("connect-src 'self'", policy)
        self.assertIn("default-src 'self'", policy)

    def test_a_missing_import_uv_lacks_is_offered_as_a_download(self):
        """The scene dies on an import, the engine tries to add its package
        from uv's cache, and, finding nothing, offers the download: the
        page's button sends `install`. The file is left as it was."""
        from manimcanvas.environment import find_uv
        source = ("import not_a_real_module_xyz\n"
                  "from manim import *\n"
                  "class Broken(Scene):\n"
                  "    def construct(self): pass\n")
        broken = os.path.join(self.tmpdir.name, "broken_scene.py")
        with open(broken, "w") as f:
            f.write(source)
        with self._control() as ws:
            data = self._request(ws, "open", path=broken, scene="Broken")
        self.assertEqual(data.get("error"), "scene failed to start")
        hint = data.get("hint") or ""
        self.assertIn("not_a_real_module_xyz", hint,
                      f"hint missing; log tail: {data.get('log', '')[-500:]}")
        if find_uv() is None:
            self.assertIn(sys.executable, hint)
            self.assertNotIn("install", data)
            return
        self.assertEqual(data.get("install"), {
            "path": str(Path(broken).resolve()), "scene": "Broken",
            "module": "not_a_real_module_xyz",
            "distribution": "not_a_real_module_xyz"})
        self.assertEqual(Path(broken).read_text(), source)
        # The download, asked for: no such package anywhere, said in a line
        # (or, with no network, uv's own words); never the viewer.
        with self._control() as ws:
            data = self._request(ws, "install", timeout=90, **data["install"])
        self.assertIn("error", data)
        self.assertNotIn("viewer_url", data)
        self.assertEqual(Path(broken).read_text(), source)

    def test_a_missing_import_uv_has_is_added_and_the_scene_starts(self):
        """A package uv already holds on this Mac goes into the file's
        header, pinned, and the scene starts in the same request: the
        scene process layers the header's environment on its own."""
        from manimcanvas.environment import find_uv, parse_header, pinned_version
        from tests.uv_fixtures import cached, importable
        if find_uv() is None:
            self.skipTest("uv is not installed")
        if importable("colorama"):
            self.skipTest("colorama is installed in the engine")
        if not cached("colorama"):
            self.skipTest("colorama could not be put in uv's cache")
        path = os.path.join(self.tmpdir.name, "cached_scene.py")
        with open(path, "w") as f:
            f.write("import colorama\n"
                    "from manim import *\n"
                    "class Cached(Scene):\n"
                    "    def construct(self):\n"
                    "        self.play(FadeIn(Dot()))\n")
        with self._control() as ws:
            data = self._request(ws, "open", timeout=90, path=path, scene="Cached")
        self.assertIn("viewer_url", data, data)
        text = Path(path).read_text()
        header = parse_header(text)
        self.assertIsNotNone(header, text)
        self.assertRegex(pinned_version(text, "colorama") or "", r"^\d")
        self.assertTrue(text.endswith(
            "import colorama\n"
            "from manim import *\n"
            "class Cached(Scene):\n"
            "    def construct(self):\n"
            "        self.play(FadeIn(Dot()))\n"), text)
        self.assertTrue(any("added colorama" in line for line in self.lines),
                        "".join(self.lines)[-800:])

    def test_an_import_added_while_the_viewer_is_open_is_installed_on_reload(self):
        """The watcher's reload, not the landing page: the scene process
        itself adds the package uv has to the file's header and reloads,
        and the page's next state shows the rebuilt checkpoints on the
        new line numbers (the header above shifts them)."""
        from manimcanvas.environment import find_uv, pinned_version
        from tests.uv_fixtures import cached, importable
        if find_uv() is None:
            self.skipTest("uv is not installed")
        if importable("colorama"):
            self.skipTest("colorama is installed in the engine")
        if not cached("colorama"):
            self.skipTest("colorama could not be put in uv's cache")
        path = os.path.join(self.tmpdir.name, "reload_scene.py")
        Path(path).write_text(SCENE_SOURCE)
        with self._control() as control:
            opened = self._request(control, "open", path=path, scene="AppDemo")
            self.assertIn("url", opened, opened.get("error"))
        relay_url = f"{self._control_url()}scene/{opened['scene_id']}"
        edited = "import colorama\n" + SCENE_SOURCE
        with self._page(relay_url) as ws:
            _ready, state = self._ready_and_first_state(ws)
            self.assertIsNone(state.get("load_error"))
            # Off the start, so the rebuild has a checkpoint with a line.
            ws.send(json.dumps({"type": "key", "action": "down", "key": "ArrowRight"}))
            before = self._state_where(ws, lambda data: data.get("current") == 1)["lines"]
            Path(path).write_text(edited)  # the watcher polls once a second
            self._state_where(
                ws, lambda data: data.get("lines") != before
                and data.get("load_error") is None)
        text = Path(path).read_text()
        self.assertRegex(pinned_version(text, "colorama") or "", r"^\d")
        self.assertTrue(text.endswith(edited), text[-300:])

    def test_an_import_uv_lacks_is_offered_in_the_viewer(self):
        """The reload stops with the offer in the page's state; the page's
        install message runs the add with the network, and the state after
        says how it ended — here, that there is no such package."""
        from manimcanvas.environment import find_uv
        if find_uv() is None:
            self.skipTest("uv is not installed")
        path = os.path.join(self.tmpdir.name, "reload_scene_lacking.py")
        Path(path).write_text(SCENE_SOURCE)
        with self._control() as control:
            opened = self._request(control, "open", path=path, scene="AppDemo")
            self.assertIn("url", opened, opened.get("error"))
        relay_url = f"{self._control_url()}scene/{opened['scene_id']}"
        broken = "import not_a_real_module_xyz\n" + SCENE_SOURCE
        with self._page(relay_url) as ws:
            self._ready_and_first_state(ws)
            Path(path).write_text(broken)
            offered = self._state_where(
                ws, lambda data: bool((data.get("load_error") or {}).get("download")))["load_error"]
            self.assertEqual(offered["distribution"], "not_a_real_module_xyz")
            self.assertIn("not_a_real_module_xyz", offered["hint"])
            self.assertEqual(Path(path).read_text(), broken)
            ws.send(json.dumps({"type": "install", "distribution": "not_a_real_module_xyz"}))
            answered = self._state_where(
                ws, lambda data: (data.get("load_error") or {}).get("download") is False,
                timeout=120)["load_error"]
        self.assertIn("hint", answered)
        self.assertEqual(Path(path).read_text(), broken)

    def test_a_foreign_origin_cannot_start_scenes(self):
        """The Origin check is the boundary: a page on any other origin —
        which is every website — is refused before it can say anything."""
        marker = os.path.join(self.tmpdir.name, "unauthorized-marker")
        scene_path = os.path.join(self.tmpdir.name, "unauthorized_scene.py")
        with open(scene_path, "w") as f:
            f.write(
                f"from pathlib import Path\nPath({marker!r}).touch()\n"
                "from manim import *\nclass Unauthorized(Scene): pass\n")
        with self.assertRaises(Exception):
            with ws_connect(
                    self._control_url(), origin="https://attacker.invalid",
                    open_timeout=3) as ws:
                ws.send(json.dumps(
                    {"op": "open", "id": 1,
                     "path": scene_path, "scene": "Unauthorized"}))
                ws.recv(timeout=3)
        time.sleep(0.5)
        self.assertFalse(os.path.exists(marker))

    def test_outside_root_and_unknown_scene_are_rejected_before_import(self):
        outside_marker = os.path.join(
            self.outside_tmpdir.name, "outside-marker")
        outside_scene = os.path.join(
            self.outside_tmpdir.name, "outside_scene.py")
        with open(outside_scene, "w") as f:
            f.write(
                f"from pathlib import Path\nPath({outside_marker!r}).touch()\n"
                "from manim import *\nclass Outside(Scene): pass\n")

        inside_marker = os.path.join(self.tmpdir.name, "unknown-marker")
        inside_scene = os.path.join(self.tmpdir.name, "unknown_scene.py")
        with open(inside_scene, "w") as f:
            f.write(
                f"from pathlib import Path\nPath({inside_marker!r}).touch()\n"
                "from manim import *\nclass Known(Scene): pass\n")

        with self._control() as ws:
            outside = self._request(
                ws, "open", path=outside_scene, scene="Outside")
            self.assertIn("error", outside)
            unknown = self._request(
                ws, "open", path=inside_scene, scene="NotDiscovered")
            self.assertIn("error", unknown)

        self.assertFalse(os.path.exists(outside_marker))
        self.assertFalse(os.path.exists(inside_marker))

    def test_control_websocket_rejects_untrusted_origin(self):
        with self.assertRaises(Exception):
            with ws_connect(
                    self._control_url(),
                    origin="https://attacker.invalid", open_timeout=3):
                pass

    def test_control_websocket_rejects_a_missing_origin(self):
        """A non-browser client sends no Origin at all; the handshake must
        refuse that rather than treat it as same-origin."""
        with self.assertRaises(Exception):
            with ws_connect(self._control_url(), open_timeout=3):
                pass


class StartUpTests(unittest.TestCase):
    def test_a_start_up_that_times_out_leaves_no_app_running(self):
        from unittest.mock import patch

        class NeverServes(AppShellE2E):
            pass

        result = unittest.TestResult()
        with patch(f"{__name__}.STARTUP_TIMEOUT", 0):
            unittest.TestSuite([NeverServes("test_viewer_page_is_served_by_the_app_too")]).run(result)
        self.assertEqual((len(result.errors), result.testsRun), (1, 0))
        self.assertIn("no app URL", result.errors[0][1])
        self.assertIsNotNone(NeverServes.proc.poll(), "the app outlived its start-up")


class SearchPathTests(unittest.TestCase):
    """run_app widens a bare PATH (a Finder or launchd launch) to the usual
    tool folders so a scene's latex, dvisvgm or ffmpeg is found; it only
    ever adds somewhere to look (the test the agent module carried)."""

    def test_search_path_only_ever_adds_somewhere_to_look(self):
        from manimcanvas.web import cli

        base = os.pathsep.join(["/usr/bin", "/bin"])
        result = cli.search_path(base).split(os.pathsep)
        self.assertEqual(result[:2], ["/usr/bin", "/bin"])
        self.assertEqual(len(result), len(set(result)), result)
        for extra in result[2:]:
            self.assertIn(extra, list(cli.TOOL_DIRS))
            self.assertTrue(os.path.isdir(extra), extra)


class PortFallbackTests(unittest.TestCase):
    """The default port is a rendezvous, not a requirement: a second `manimcanvas
    app` from a terminal must still come up on a working port of its own.
    (ManimStudio.app's engine is started on the shell's port and never
    competes.)"""

    def test_a_taken_port_falls_back_to_an_assigned_one(self):
        import tempfile
        from manimcanvas.web.app import DEFAULT_APP_PORT, AppServer

        with tempfile.TemporaryDirectory() as tmpdir:
            holder = AppServer(tmpdir, port=0)
            self.addCleanup(holder.shutdown)
            occupied = holder.port
            self.assertNotEqual(occupied, 0)

            second = AppServer(tmpdir, port=occupied)
            self.addCleanup(second.shutdown)
            self.assertNotEqual(
                second.port, occupied,
                "second server bound a port already in use")
            self.assertGreater(second.port, 0)
            # Each server's page is confined to its own origin, in both
            # loopback spellings (the Claerbout shell loads 127.0.0.1).
            self.assertEqual(
                second.allowed_origins,
                {second.origin, f"http://127.0.0.1:{second.port}"})

        self.assertEqual(DEFAULT_APP_PORT, 8685)


class IdleExitTests(unittest.TestCase):
    """ManimStudio.app starts the engine and nothing else will stop it: with
    idle_exit the server stops once no window has held a socket to it for that
    long, while a window that stays open keeps it up however long it idles."""

    def _serving(self, idle_exit, first_window=0):
        import tempfile
        from manimcanvas.web.app import AppServer

        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        server = AppServer(tmpdir.name, port=0, idle_exit=idle_exit)
        self.addCleanup(server.shutdown)
        server._idle_since += first_window   # the time a busy machine may take to open one
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread

    def test_an_engine_no_window_opens_stops_itself(self):
        _, thread = self._serving(0.3)
        thread.join(timeout=STARTUP_TIMEOUT)
        self.assertFalse(thread.is_alive(), "an engine nobody opened kept serving")

    def test_an_open_window_keeps_it_serving_until_it_closes(self):
        server, thread = self._serving(0.3, first_window=STARTUP_TIMEOUT)
        with ws_connect(f"ws://localhost:{server.port}/", origin=server.origin,
                        open_timeout=STARTUP_TIMEOUT) as ws:
            self.assertEqual(json.loads(ws.recv())["type"], "ready")
            server._idle_since = time.monotonic()
            thread.join(timeout=1.5)
            self.assertTrue(thread.is_alive(), "stopped with a window open")
        thread.join(timeout=STARTUP_TIMEOUT)
        self.assertFalse(thread.is_alive(), "kept serving after the last window closed")

    def test_without_idle_exit_it_serves_until_stopped(self):
        _, thread = self._serving(None)
        thread.join(timeout=1.0)
        self.assertTrue(thread.is_alive())

    def test_run_app_returns_when_idle(self):
        import tempfile
        from manimcanvas.web.cli import run_app

        self.addCleanup(os.environ.__setitem__, "PATH", os.environ.get("PATH", ""))
        with tempfile.TemporaryDirectory() as tmpdir:
            thread = threading.Thread(target=run_app, daemon=True, kwargs=dict(
                root=tmpdir, open_browser=False, port=0, idle_exit=0.3))
            thread.start()
            thread.join(timeout=STARTUP_TIMEOUT)
            self.assertFalse(thread.is_alive(), "run_app outlived its idle exit")


class BusySceneTests(unittest.TestCase):
    """Closing a window clears its session however busy the scene is. The
    page was counted out once the scene had answered the closing of its own
    socket, which one at work can take seconds over, and an open in between
    was given the session the window had closed."""

    def test_an_open_after_the_window_closed_is_a_fresh_session(self):
        import socket
        import tempfile
        from unittest import mock
        from websockets.utils import accept_key
        from manimcanvas.web import app, library

        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        path = os.path.join(tmpdir.name, "app_scene.py")
        Path(path).write_text(SCENE_SOURCE)
        listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(listener.close)
        port, held = listener.getsockname()[1], []
        self.addCleanup(lambda: [conn.close() for conn in held])

        def take_a_page_and_say_no_more():
            conn, _ = listener.accept()
            held.append(conn)
            key = re.search(rb"(?i)sec-websocket-key: (\S+)", conn.recv(65536)).group(1)
            conn.sendall(
                b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                b"Connection: Upgrade\r\nSec-WebSocket-Accept: "
                + accept_key(key.decode()).encode() + b"\r\n\r\n\x81\x05hello")

        class BusyScene:
            url, ws_url, lines = f"http://localhost:{port}/", f"ws://127.0.0.1:{port}/", ()

            def __init__(self, path, scene, identifier=""):
                self.path, self.scene, self.id = path, scene, identifier
                self.pages, self.closed_at = 0, None

            def wait_for_url(self, timeout=25.0):
                return self.url

            def alive(self):
                return True

            def stop(self):
                pass

        for patch in (
                mock.patch.object(app, "SceneProcess", BusyScene),
                mock.patch.object(library, "RECENTS_PATH", os.path.join(tmpdir.name, "recents.json"))):
            patch.start()
            self.addCleanup(patch.stop)
        server = app.AppServer(tmpdir.name, port=0)
        self.addCleanup(server.shutdown)
        threading.Thread(target=take_a_page_and_say_no_more, daemon=True).start()
        address = f"ws://localhost:{server.port}/"

        def opened():
            with ws_connect(address, origin=server.origin, open_timeout=STARTUP_TIMEOUT) as control:
                return AppShellE2E._request(control, "open", path=path, scene="AppDemo")["scene_id"]

        first = opened()
        self.assertEqual(opened(), first)   # no page has reached it yet
        with ws_connect(f"{address}scene/{first}", origin=server.origin,
                        open_timeout=STARTUP_TIMEOUT) as page:
            self.assertEqual(page.recv(timeout=STARTUP_TIMEOUT), "hello")
        self.assertNotEqual(opened(), first, "a closed window's scene was reused")


class NativeDialogGrantTests(unittest.TestCase):
    """The Open action hands over a file the user picked in the native
    dialog. A file with several scenes cannot be opened directly, so it
    must still be reachable from the landing page as a granted recent."""

    def setUp(self):
        import tempfile
        from unittest import mock
        from manimcanvas.web import library
        from manimcanvas.web.app import AppServer

        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.outside = tempfile.TemporaryDirectory()
        self.addCleanup(self.outside.cleanup)
        recents = mock.patch.object(
            library, "RECENTS_PATH", os.path.join(self.tmpdir.name, "recents.json"))
        recents.start()
        self.addCleanup(recents.stop)
        # grant_file resolves; macOS hands out /var paths that resolve to
        # /private/var, so compare against the resolved form.
        self.multi = str(
            Path(os.path.join(self.tmpdir.name, "two_scenes.py")).resolve()
        )
        with open(self.multi, "w") as f:
            f.write(
                "from manim import *\n"
                "class AlphaScene(Scene): pass\n"
                "class BetaScene(Scene): pass\n"
            )
        self.server = AppServer(self.tmpdir.name, port=0)
        self.addCleanup(self.server.shutdown)

    def test_multi_scene_file_opens_at_its_first_scene(self):
        """Most course files hold a dozen scenes. Refusing to open them meant
        an extra click for nothing, since the viewer's own picker switches
        scenes in the same process."""
        result = self.server.open_payload({"path": self.multi})
        self.assertIn("viewer_url", result, result.get("error"))
        self.assertIn((self.multi, "AlphaScene"), self.server.processes)

    def test_a_file_with_no_scenes_still_says_so(self):
        empty = os.path.join(self.tmpdir.name, "no_scenes.py")
        with open(empty, "w") as f:
            f.write("value = 1\n")
        result = self.server.open_payload({"path": empty})
        self.assertIn("no Manim scene classes", result.get("error", ""))
        self.assertNotIn("viewer_url", result)

    def test_a_granted_file_is_listed_as_recent(self):
        self.assertEqual(self.server.grant_file(self.multi), self.multi)
        listed = {
            entry["path"]: entry["name"]
            for entry in self.server.recents_payload()["recents"]
        }
        self.assertEqual(listed.get(self.multi), "two_scenes.py")

    def test_a_recent_stays_openable_in_a_later_session(self):
        """Recents are the landing page's only discovery surface, so a file
        picked through the OS dialog has to survive a restart. A fresh server
        on the same recents file seeds its grants from it."""
        from manimcanvas.web.app import AppServer

        outside = Path(self.outside.name) / "elsewhere.py"
        outside.write_text("from manim import *\nclass Far(Scene): pass\n")
        self.assertEqual(
            self.server.grant_file(str(outside)), str(outside.resolve()))

        later = AppServer(self.tmpdir.name, port=0)
        self.addCleanup(later.shutdown)
        self.assertIn(str(outside.resolve()), later._granted_files)
        listed = [e["path"] for e in later.recents_payload()["recents"]]
        self.assertIn(str(outside.resolve()), listed)

    def test_grant_file_refuses_a_path_that_is_not_a_python_file(self):
        other = os.path.join(self.tmpdir.name, "notes.txt")
        with open(other, "w") as f:
            f.write("not a scene\n")
        self.assertIsNone(self.server.grant_file(other))
        self.assertIsNone(self.server.grant_file(
            os.path.join(self.tmpdir.name, "missing.py")))

    def test_the_dialog_starts_in_the_folder_of_the_file_the_window_holds(self):
        """Open from a viewer starts the dialog beside the scene it shows
        (Taylor, 2026-10-28), wherever that is; the landing page, holding
        no file, and a path that is gone start at the root as before."""
        outside = Path(self.outside.name, "lecture", "episode.py").resolve()
        outside.parent.mkdir()
        outside.write_text("from manim import *\nclass Ep(Scene): pass\n")
        root = str(Path(self.tmpdir.name).resolve())
        self.assertEqual(self.server.dialog_start(self.multi), root)
        self.assertEqual(self.server.dialog_start(str(outside)), str(outside.parent))
        self.assertEqual(self.server.dialog_start(str(outside.parent)), str(outside.parent))
        for none in (None, "", 7, str(Path(self.outside.name, "gone", "x.py"))):
            self.assertEqual(self.server.dialog_start(none), root, none)

    def test_choose_shows_the_dialog_where_the_request_says(self):
        """The `choose` op carries `near`, the viewer's state path; what is
        granted is still only the file picked in the dialog."""
        import manimcanvas.web.app as app_module

        outside = Path(self.outside.name, "episode.py").resolve()
        outside.write_text("from manim import *\nclass Ep(Scene): pass\n")
        starts = []

        def fake_dialog(initial_directory):
            starts.append(str(initial_directory))
            return self.multi

        original = app_module.choose_python_file
        app_module.choose_python_file = fake_dialog
        self.addCleanup(setattr, app_module, "choose_python_file", original)
        payload = self.server.choose_payload({"op": "choose", "near": str(outside)})
        self.assertEqual(payload["file"]["path"], self.multi)
        self.assertEqual(starts, [str(outside.parent)])
        self.server.choose_payload()
        self.assertEqual(starts[-1], str(Path(self.tmpdir.name).resolve()))


if __name__ == "__main__":
    unittest.main()
