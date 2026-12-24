"""Renderer dogfood selection preserves sources and serializes GPU lifetimes."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import unittest
from unittest.mock import Mock, patch

import numpy as np

from manimcanvas import Scene, Square
from manimcanvas.web import geometry
from manimcanvas.web.geometry import GeometryCache
from manimcanvas.web.viewer import WebViewer
from tests.phase_a import requires_lyon

# What an environment may say of the default stack; a test that reads the
# defaults takes them out.
SWITCHES = ("MANIMS_SURFACE", "MANIMS_PROGRAMS", "MANIMS_PATCH_SOURCE")


class RendererSelectionProtocol(unittest.TestCase):
    def viewer(self):
        viewer = WebViewer.__new__(WebViewer)
        viewer.scene = Scene(window=None, camera_config={"resolution": (32, 18)})
        viewer.scene.add(Square(fill_opacity=1))
        viewer.server = Mock()
        viewer.server.clients.return_value = frozenset()
        viewer._renderer_mode = "triangles"
        viewer._geometry_mode = True
        viewer._geometry_cache = GeometryCache()
        viewer._client_formats = {}
        viewer._geometry_cache.sent.add("old-delta")
        viewer._last_state = {"old": True}
        return viewer

    def test_switch_resends_current_scene_without_mutating_source_or_checkpoint(self):
        viewer = self.viewer()
        scene = viewer.scene
        mob = scene.mobjects[-1]
        before = mob.data.copy()
        revision = mob.revision
        checkpoint = scene.current_animation_index
        for selected in ("winding", "triangles"):
            viewer._geometry_cache.sent.add("old-delta")
            viewer._handle_event({"type": "mode", "geometry": True, "renderer": selected})
            self.assertEqual(viewer._renderer_mode, selected)
            self.assertFalse(viewer._geometry_cache.sent)
            self.assertTrue(viewer._needs_refresh)
            self.assertIsNone(viewer._last_state)
            with patch("manimcanvas.web.geometry.serialize_scene", return_value=b"fresh") as serialize:
                viewer._handle_event({"type": "geometry_request"})
            serialize.assert_called_once_with(scene, viewer._geometry_cache, renderer=selected)
            viewer.server.broadcast.assert_called_with(b"fresh")
            self.assertEqual(scene.current_animation_index, checkpoint)
            self.assertEqual(mob.revision, revision)
            np.testing.assert_array_equal(mob.data, before)
        self.assertIsNone(scene.camera._renderer)

    def test_rejected_frame_resets_cache_reports_error_and_valid_frame_recovers(self):
        viewer = self.viewer()
        with patch("manimcanvas.web.geometry.serialize_scene", side_effect=ValueError("unsupported shape")):
            viewer._send_geometry()
            viewer._send_geometry()
        self.assertFalse(viewer._geometry_cache.sent)
        viewer.server.broadcast.assert_not_called()
        viewer.server.broadcast_json.assert_called_once()
        self.assertEqual(viewer._render_error["message"], "unsupported shape")
        with patch("manimcanvas.web.geometry.serialize_scene", return_value=b"full frame"):
            viewer._send_geometry()
        self.assertIsNone(viewer._render_error)
        viewer.server.broadcast.assert_called_once_with(b"full frame")
        viewer.server.broadcast_json.assert_called_with({"type": "render_error", "error": None})

    def test_invalid_selection_does_not_change_renderer_or_cache(self):
        # Phase A is the tests' (tests/phase_a), so "phase_a" is a name the
        # engine does not know, like any other: whichever renderer is
        # selected stays so, with its plays' programs, and nothing in the
        # message is acted on.
        from manimcanvas.utils import programs
        self.addCleanup(programs.set_override, None)
        for standing, override in (("triangles", None), ("phase_b", "gpu"), ("winding", None)):
            viewer = self.viewer()
            viewer._renderer_mode = standing
            programs.set_override(override)
            for selected in ("phase_a", "pixel", {}, None):
                with self.subTest(standing=standing, selected=selected):
                    viewer._handle_event({"type": "mode", "geometry": False, "renderer": selected, "format": 8,
                                          "_client": 1, "renderer_origin": "tab", "renderer_request": 1})
                    self.assertEqual(viewer._renderer_mode, standing)
                    self.assertEqual(viewer._geometry_cache.sent, {"old-delta"})
                    self.assertEqual((viewer._geometry_mode, viewer._client_formats, viewer._last_state),
                                     (True, {}, {"old": True}))
                    self.assertEqual(programs._override, override)
            viewer.server.broadcast_json.assert_not_called()

    def test_old_clients_enable_default_and_playback_pause_keeps_selection(self):
        viewer = self.viewer()
        viewer._handle_event({"type": "mode", "geometry": True})
        self.assertEqual(viewer._renderer_mode, "triangles")
        self.assertIsNone(viewer._last_state, "initial renderer enable needs a fresh state snapshot")
        viewer._handle_event({"type": "mode", "geometry": True, "renderer": "winding"})
        viewer._handle_event({"type": "mode", "geometry": False})
        self.assertEqual(viewer._renderer_mode, "winding")
        self.assertFalse(viewer._geometry_mode)

    def test_explicit_same_mode_request_is_acknowledged_but_readiness_is_not(self):
        viewer = self.viewer()
        viewer._handle_event({"type": "mode", "geometry": False, "renderer": "triangles",
                              "renderer_origin": "first-tab", "renderer_request": 17})
        viewer.server.broadcast_json.assert_called_once_with({
            "type": "renderer", "renderer": "triangles", "origin": "first-tab", "request": 17})
        viewer.server.broadcast_json.reset_mock()
        viewer._handle_event({"type": "mode", "geometry": True})
        viewer.server.broadcast_json.assert_not_called()
        viewer._handle_event({"type": "mode", "geometry": False, "renderer": "winding",
                              "renderer_origin": "second-tab", "renderer_request": 18})
        viewer.server.broadcast_json.assert_called_once_with({
            "type": "renderer", "renderer": "winding", "origin": "second-tab", "request": 18})

    def test_deltas_only_while_every_client_announced_format_8(self):
        """Format 8 (docs/phase_b4_plan.md, B4.8) is negotiated per client:
        the viewer's one cache streams deltas only while every client
        connected has said, in its last mode message, that it reads them.
        A change starts an epoch, so the next frame is a full frame."""
        from manimcanvas.web.viewer import LogBuffer
        viewer = self.viewer()
        viewer.logs = LogBuffer()
        viewer.server.clients.return_value = frozenset({1, 2})
        viewer._handle_event({"type": "_connect", "alone": True, "client": 1})
        viewer._handle_event({"type": "_connect", "alone": False, "client": 2})
        viewer._handle_event({"type": "mode", "geometry": True, "format": 8, "_client": 1})
        self.assertFalse(viewer._deltas_negotiated(), "client 2 has not spoken")
        viewer._handle_event({"type": "mode", "geometry": True, "_client": 2})
        self.assertFalse(viewer._deltas_negotiated(), "client 2 reads format 7")
        viewer._handle_event({"type": "mode", "geometry": True, "format": 8, "_client": 2})
        self.assertTrue(viewer._deltas_negotiated())
        cache = viewer._geometry_cache
        epoch = cache.epoch
        with patch("manimcanvas.web.geometry.serialize_scene", return_value=b"frame"):
            viewer._send_geometry()
        self.assertTrue(cache.deltas)
        self.assertEqual(cache.epoch, epoch + 1)
        # A client that says otherwise, or a third that joins, ends it.
        viewer._handle_event({"type": "mode", "geometry": True, "format": 7, "_client": 1})
        self.assertFalse(viewer._deltas_negotiated())
        viewer._handle_event({"type": "mode", "geometry": True, "format": 8, "_client": 1})
        viewer.server.clients.return_value = frozenset({1, 2, 3})
        self.assertFalse(viewer._deltas_negotiated())
        # The one that had not announced it leaves: the rest still read it.
        viewer.server.clients.return_value = frozenset({1, 2})
        self.assertTrue(viewer._deltas_negotiated())
        viewer.server.clients.return_value = frozenset({2})
        self.assertTrue(viewer._deltas_negotiated())
        self.assertEqual(set(viewer._client_formats), {2})
        viewer.server.clients.return_value = frozenset()
        self.assertFalse(viewer._deltas_negotiated(), "no client, no stream")
        # A new client at an empty viewer inherits nothing.
        viewer.server.clients.return_value = frozenset({4})
        viewer._handle_event({"type": "_connect", "alone": True, "client": 4})
        self.assertFalse(viewer._deltas_negotiated())

    def test_a_frame_that_changes_nothing_is_not_broadcast(self):
        from manimcanvas.performance import performance
        viewer = self.viewer()
        with patch("manimcanvas.web.geometry.serialize_scene", return_value=None), \
                patch.object(performance, "increment") as increment:
            viewer._send_geometry()
        viewer.server.broadcast.assert_not_called()
        increment.assert_called_once_with("transport.geometry_skipped")

    def test_invalid_renderer_request_id_does_not_change_selection(self):
        for request_id in (True, 0, -1, 1.5, "1", 2**53):
            with self.subTest(request_id=request_id):
                viewer = self.viewer()
                viewer._handle_event({"type": "mode", "geometry": True, "renderer": "winding",
                                      "renderer_request": request_id})
                self.assertEqual(viewer._renderer_mode, "triangles")
                self.assertEqual(viewer._geometry_cache.sent, {"old-delta"})
                viewer.server.broadcast_json.assert_not_called()

    @staticmethod
    def header_of(message):
        import json
        length = int.from_bytes(message[1:5], "little")
        return json.loads(message[5:5 + length])

    @staticmethod
    def stack(cache):
        return cache.surface_generator, cache.program_mode, cache.patch_source

    def test_phase_b_is_the_whole_stack_and_only_while_selected(self):
        """The dropdown's Phase B: nets and GPU programs regardless of the
        environment, stamped as its own renderer so the client draws it; the
        default's environment rules and the export path are untouched, and
        the program override goes when the selection does."""
        from manimcanvas.utils import programs
        viewer = self.viewer()
        scene = viewer.scene
        with patch.dict("os.environ"):
            for name in SWITCHES:
                os.environ.pop(name, None)
            try:
                viewer._handle_event({"type": "mode", "geometry": True, "renderer": "phase_b"})
                self.assertEqual(viewer._renderer_mode, "phase_b")
                self.assertEqual(programs.mode(), "gpu")
                self.assertEqual(programs.env_mode(), programs.DEFAULT_MODE)
                message = geometry.serialize_scene(scene, viewer._geometry_cache, renderer="phase_b")
                self.assertEqual(self.header_of(message)["renderer"], "phase_b")
                self.assertEqual(self.stack(viewer._geometry_cache), ("nets", "gpu", geometry.DEFAULT_PATCH_SOURCE))
                # An export or checkpoint still made meanwhile is the
                # default stack, not the on-screen selection
                plain = geometry.GeometryCache()
                self.assertEqual(self.header_of(geometry.serialize_scene(scene, plain))["renderer"],
                                 "triangles")
                self.assertEqual(self.stack(plain), (geometry.DEFAULT_SURFACE, programs.DEFAULT_MODE,
                                                     geometry.DEFAULT_PATCH_SOURCE))
                viewer._handle_event({"type": "mode", "geometry": True, "renderer": "triangles"})
                self.assertEqual(programs.mode(), programs.DEFAULT_MODE)
                viewer._handle_event({"type": "mode", "geometry": True, "renderer": "nonsense"})
                self.assertEqual(viewer._renderer_mode, "triangles")
            finally:
                programs.set_override(None)

    def test_phase_b_is_phase_b_whatever_the_environment_or_the_defaults(self):
        """The dropdown's Phase B (docs/phase_b4_plan.md, "The flips"): the
        same bytes, and plays that write GPU programs, whatever the
        environment or the defaults say of the surfaces and the programs,
        while the default ("triangles") follows the environment and, where
        no flag speaks, the defaults."""
        from manimcanvas.utils import programs
        viewer = self.viewer()
        scene = viewer.scene
        other = {"MANIMS_SURFACE": "grids", "MANIMS_PROGRAMS": "off"}
        flipped = {"DEFAULT_SURFACE": "grids"}
        source = geometry.DEFAULT_PATCH_SOURCE
        self.addCleanup(programs.set_override, None)
        with patch.dict("os.environ"):
            for name in SWITCHES:
                os.environ.pop(name, None)
            reference = geometry.serialize_scene(scene, GeometryCache(), renderer="phase_b")
            with patch.multiple(geometry, **flipped), patch.object(programs, "DEFAULT_MODE", "off"):
                with patch.dict("os.environ", other):
                    viewer._handle_event({"type": "mode", "geometry": True, "renderer": "phase_b"})
                    self.assertEqual(viewer._renderer_mode, "phase_b")
                    self.assertEqual((programs.mode(), programs.env_mode()), ("gpu", "off"))
                    message = geometry.serialize_scene(scene, viewer._geometry_cache, renderer="phase_b")
                    self.assertEqual(message, reference)
                    self.assertEqual(self.header_of(message)["renderer"], "phase_b")
                    self.assertEqual(self.stack(viewer._geometry_cache), ("nets", "gpu", source))
                    viewer._handle_event({"type": "mode", "geometry": True, "renderer": "triangles"})
                    self.assertIsNone(programs._override)
                    self.assertEqual(programs.mode(), "off")
                    self.assertFalse(viewer._geometry_cache.sent, "a switch from Phase B to the default resets")
                    message = geometry.serialize_scene(scene, viewer._geometry_cache, renderer="triangles")
                    self.assertEqual(self.header_of(message)["renderer"], "triangles")
                    self.assertEqual(self.stack(viewer._geometry_cache), ("grids", "off", source))
                cache = GeometryCache()
                geometry.serialize_scene(scene, cache, renderer="triangles")
                self.assertEqual(self.stack(cache), ("grids", "off", source), "the defaults, where no flag speaks")
            # The environment over the defaults as they ship.
            with patch.dict("os.environ", other):
                cache = GeometryCache()
                geometry.serialize_scene(scene, cache, renderer="triangles")
                self.assertEqual(self.stack(cache), ("grids", "off", source))

    def test_the_package_draws_no_phase_a(self):
        """No name reaches the reference from the engine: not the viewer's
        (above), a caller's or the environment's."""
        scene = self.viewer().scene
        self.assertNotIn("phase_a", geometry.RENDERERS)
        refusal = "MANIMS_RENDERER must be one of triangles, phase_b, winding"
        with self.assertRaisesRegex(ValueError, refusal):
            geometry.serialize_scene(scene, GeometryCache(), renderer="phase_a")
        with patch.dict("os.environ", MANIMS_RENDERER="phase_a"), self.assertRaisesRegex(ValueError, refusal):
            geometry.serialize_scene(scene, GeometryCache())

    @requires_lyon
    def test_the_reference_is_phase_a_whatever_the_environment_or_the_defaults(self):
        """What the comparisons draw as Phase A (tests/phase_a): the same
        bytes whatever is said of the package's stacks, stamped "triangles"
        as its recordings are, meshes for fills; and a cache that goes back
        to the package's renderers starts afresh."""
        from manimcanvas.utils import programs
        from tests import phase_a
        scene = self.viewer().scene
        cache = phase_a.GeometryCache()
        reference = phase_a.serialize_scene(scene, phase_a.GeometryCache(), renderer="phase_a")
        for surface, mode, source in (("nets", "gpu", "rows"), ("grids", "off", "records")):
            stated = {"MANIMS_SURFACE": surface, "MANIMS_PROGRAMS": mode, "MANIMS_PATCH_SOURCE": source}
            with self.subTest(**stated), patch.dict("os.environ", stated), \
                    patch.multiple(geometry, DEFAULT_SURFACE=surface, DEFAULT_PATCH_SOURCE=source), \
                    patch.object(programs, "DEFAULT_MODE", mode):
                message = phase_a.serialize_scene(scene, cache, renderer="phase_a")
                self.assertEqual(message, reference)
                header = self.header_of(message)
                self.assertEqual(header["renderer"], "triangles")
                self.assertEqual({batch["pipeline"] for batch in header["batches"]}, {"surface", "stroke"})
                drawn = self.header_of(phase_a.serialize_scene(scene, cache, renderer="triangles"))
                self.assertEqual({batch["pipeline"] for batch in drawn["batches"]}, {"patch", "stroke"})
                self.assertFalse(any(batch.get("cached") for batch in drawn["batches"]))
                self.assertEqual(self.stack(cache), (surface, mode, source))

    def test_the_default_draws_surfaces_as_nets_and_phase_a_as_grids(self):
        """B5.9 (docs/phase_b4_plan.md, "The flips"; Taylor, 2026-09-29):
        the Default stack's surfaces are nets, and since 2026-10-07 its
        plays GPU programs (the whole Phase B stack, Taylor's call over
        B5.10's failed gate), so native capture (and the export recorder,
        which serializes the same "triangles") sends a Surface as its net;
        MANIMS_SURFACE=grids sends the grid, as Phase A (tests/phase_a)
        does."""
        from manimcanvas import Sphere, ThreeDScene
        from manimcanvas.utils import programs
        from tests import phase_a

        self.assertEqual((geometry.DEFAULT_SURFACE, programs.DEFAULT_MODE, geometry.DEFAULT_PATCH_SOURCE),
                         ("nets", "gpu", "rows"))
        scene = ThreeDScene(window=None, camera_config={"resolution": (64, 36)})
        scene.add(Sphere(radius=1, resolution=(12, 8)))
        with patch.dict("os.environ"):
            for name in SWITCHES:
                os.environ.pop(name, None)
            nets = lambda message: [batch for batch in self.header_of(message)["batches"] if "net" in batch]
            self.assertEqual(len(nets(geometry.serialize_scene(scene, GeometryCache()))), 1)
            self.assertEqual(nets(phase_a.serialize_scene(scene, phase_a.GeometryCache(), renderer="phase_a")), [])
            with patch.dict("os.environ", {"MANIMS_SURFACE": "grids"}):
                self.assertEqual(nets(geometry.serialize_scene(scene, GeometryCache())), [])
            scene.update_frame(force_draw=True)
            try:
                self.assertEqual(self.stack(scene.camera._geometry_cache), ("nets", "gpu", "rows"))
                self.assertGreater(np.count_nonzero(np.asarray(scene.get_image())[..., :3]), 50)
            finally:
                scene.camera.release()

    def test_a_default_net_is_drawn_in_its_own_order_whatever_the_sort(self):
        """Accepted with B5.9 (docs/phase_b4_plan.md, "The flips", B5.9): a
        net is drawn patch by patch in the order of its patches, so
        sort_faces_back_to_front (always_sort_to_camera's updater), which
        reorders the grid's triangle indices in place, reorders what grids
        draw and nothing a net draws. On the Default a translucent surface
        sorted back to front sends the bytes it sends unsorted; its sort is
        drawn under MANIMS_SURFACE=grids, and by Phase A (tests/phase_a)."""
        from manimcanvas import RIGHT, Sphere, ThreeDScene
        from tests import phase_a

        def frame(sort, serialize_scene=geometry.serialize_scene, new_cache=GeometryCache, renderer="triangles"):
            scene = ThreeDScene(window=None, camera_config={"resolution": (64, 36)})
            sphere = Sphere(radius=1, resolution=(12, 8)).set_opacity(.5)
            if sort:
                sphere.sort_faces_back_to_front(RIGHT)
                self.assertFalse(np.array_equal(sphere.get_triangle_indices(),
                                                Sphere(radius=1, resolution=(12, 8)).get_triangle_indices()))
            scene.add(sphere)
            return serialize_scene(scene, new_cache(), renderer=renderer)

        reference = (phase_a.serialize_scene, phase_a.GeometryCache, "phase_a")
        with patch.dict("os.environ"):
            for name in SWITCHES:
                os.environ.pop(name, None)
            sorted_net = frame(True)
            self.assertEqual(sum("net" in batch for batch in self.header_of(sorted_net)["batches"]), 1)
            self.assertEqual(sorted_net, frame(False), "a net draws no triangle indices")
            self.assertNotEqual(frame(True, *reference), frame(False, *reference), "a grid draws them")
            with patch.dict("os.environ", {"MANIMS_SURFACE": "grids"}):
                self.assertNotEqual(frame(True), frame(False))


class RendererSelectionPage(unittest.TestCase):
    def test_the_page_offers_the_renderers_the_engine_knows(self):
        page = (Path(geometry.__file__).parent / "static" / "viewer.html").read_text(encoding="utf-8")
        select = re.search(r'<select id="renderer-select".*?</select>', page, re.S).group(0)
        offered = re.findall(r'<option value="(\w+)"[^>]*>([^<]*)</option>', select)
        self.assertEqual(offered, [("triangles", "Default"), ("phase_b", "Phase B"), ("winding", "Original 2D")])
        self.assertEqual(tuple(name for name, _ in offered), geometry.RENDERERS)
        drivers = re.search(r"new ManimsRendererSelection\(canvas, \{(.*?)\}\)", page, re.S).group(1)
        self.assertEqual(re.findall(r"(\w+): (\w+)", drivers),
                         [("triangles", "ManimsWGPU"), ("phase_b", "ManimsWGPU"), ("winding", "ManimsWindingWGPU")])


@unittest.skipIf(shutil.which("node") is None, "node not available")
class RendererSelectionLifecycle(unittest.TestCase):
    def test_viewer_negotiates_reload_reconnect_and_multitab_selection_from_server_state(self):
        result = subprocess.run(["node", str(Path(__file__).with_name("renderer_negotiation.cjs"))],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_inflight_draw_switch_back_stale_payloads_and_failed_init(self):
        result = subprocess.run(["node", str(Path(__file__).with_name("renderer_selection.cjs"))],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
