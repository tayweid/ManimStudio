"""Regression tests for using ManimStudio without a desktop display."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]


class HeadlessImportTests(unittest.TestCase):
    def run_without_display(self, *args: str, **environ: str) -> subprocess.CompletedProcess:
        env = {**os.environ, **environ}
        for name in (
            "DISPLAY",
            "WAYLAND_DISPLAY",
            "MIR_SOCKET",
        ):
            env.pop(name, None)
        return subprocess.run(
            [sys.executable, *args],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def assert_succeeded(self, result: subprocess.CompletedProcess) -> None:
        self.assertEqual(
            result.returncode,
            0,
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )

    def test_package_and_star_import_touch_no_window_toolkit(self):
        # The pyglet window is retired (2026-09-02): importing manims must
        # not pull in pyglet or moderngl-window, which would try to reach
        # a display and are no longer dependencies.
        script = textwrap.dedent("""
            import sys
            import manims
            from manims import *

            assert "pyglet" not in sys.modules
            assert "moderngl_window" not in sys.modules
            assert not hasattr(manims, "Window")
            assert Scene.__module__ == "manims.scene.scene"
            """)
        self.assert_succeeded(self.run_without_display("-c", script))

    def test_the_renderer_loads_no_viewer(self):
        # A headless render, the checkpoint stills and native capture draw
        # with the renderer under manims.web and serve nothing. The package's
        # __init__ once imported the viewer, so importing any module beside
        # it loaded the viewer, its server and websockets
        # (docs/renderer_and_session_plan.md, 1a).
        script = textwrap.dedent("""
            import sys
            import manims.web.geometry
            import manims.web.wgpu_renderer

            loaded = [
                name for name in sys.modules
                if name == "websockets" or name.startswith("websockets.")
                or name in (
                    "manims.web.viewer", "manims.web.server",
                    "manims.web.app", "manims.web.assets",
                )
            ]
            assert not loaded, loaded
            """)
        self.assert_succeeded(self.run_without_display("-c", script))

    def test_host_flags_are_not_engine_flags(self):
        # The config is parsed when manims is imported, from manims's own
        # command line only. Under unittest discover's -t every scene the
        # suite built used to get --transparent's background.
        result = self.run_without_display(
            "-c", "from manims.config import manim_config; print(manim_config.camera.background_opacity)",
            "discover", "-s", "tests", "-t", ".", "-p", "test_x.py")
        self.assert_succeeded(result)
        self.assertEqual(result.stdout.split(), ["1.0"])

    def test_legacy_imports_share_classes_and_modules(self):
        for first in ("manims", "maniml"):
            with self.subTest(first=first):
                result = self.run_without_display("-c", f"""
import {first}
import maniml, manims
from maniml.scene.scene import Scene
from maniml.web import library
import maniml.web.library
import manims.web.library
assert maniml is manims
assert Scene is manims.Scene
assert maniml.web.library is library is manims.web.library
assert library.__spec__.name == "manims.web.library"
""")
                self.assert_succeeded(result)

    def test_legacy_environment_is_a_fallback(self):
        for current in (False, True):
            with self.subTest(current=current):
                result = self.run_without_display("-c", f"""
import os
os.environ.pop("MANIMS_RECENTS_PATH", None)
os.environ["MANIML_RECENTS_PATH"] = "old.json"
if {current}:
    os.environ["MANIMS_RECENTS_PATH"] = "new.json"
from manims.web.library import recents_path
assert recents_path() == ("new.json" if {current} else "old.json")
""")
                self.assert_succeeded(result)

    def test_cli_help_does_not_require_a_display(self):
        result = self.run_without_display("-m", "manims", "--help")
        self.assert_succeeded(result)
        self.assertIn("Usage: manims ", result.stdout)

    def test_module_and_console_scripts_parse_the_scene_command_line_at_import(self):
        # The app and the viewer launch a scene as ``python -m manims``,
        # a terminal as the console script; the config each builds at
        # import is the same one. The probe scene reports it as it is
        # loaded and stops there.
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe.py"
            probe.write_text(textwrap.dedent("""\
                from manims.config import manim_config
                print("PROBE", manim_config.run.file_name, *manim_config.run.scene_names)
                raise SystemExit(0)
                """))
            launches = {f"python -m {name}": ("-m", name) for name in ("manims", "maniml")}
            for name in ("manims", "maniml"):
                script = Path(tmp) / name
                script.write_text("import sys\nfrom manims.__main__ import main\nsys.exit(main())\n")
                launches[name] = (str(script),)
            for launch, command in launches.items():
                with self.subTest(launch):
                    result = self.run_without_display(*command, str(probe), "Probe",
                                                      PYTHONPATH=str(REPO_ROOT))
                    self.assert_succeeded(result)
                    reports = [line.split()[1:] for line in result.stdout.splitlines()
                               if line.startswith("PROBE ")]
                    self.assertEqual(reports, [[str(probe), "Probe"]])


class CliArguments(unittest.TestCase):
    """manims.config parses manims's own command line, never the program
    that imported it."""

    def arguments(self, argv, orig_argv=(), **main):
        from manims.config import cli_arguments
        with patch.dict(sys.modules, {"__main__": SimpleNamespace(**main)}), \
                patch.object(sys, "argv", argv), patch.object(sys, "orig_argv", list(orig_argv)):
            return cli_arguments()

    def test_python_m_names_the_module_only_in_the_interpreters_command_line(self):
        # The state runpy imports a package in: argv[0] is "-m", and no
        # __main__ has a spec or a file yet.
        self.assertEqual(self.arguments(["-m", "scene.py", "Demo"],
                                        orig_argv=["python", "-X", "dev", "-m", "manims", "scene.py", "Demo"]),
                         ["scene.py", "Demo"])
        self.assertEqual(self.arguments(["-m", "--fps", "30"],
                                        orig_argv=["python", "-m", "benchmarks.episode_frames", "--fps", "30"]), [])

    def test_another_programs_flags_are_left_alone(self):
        self.assertEqual(self.arguments(["python -m unittest", "discover", "-s", "tests", "-t", "."],
                                        __spec__=SimpleNamespace(name="unittest.__main__")), [])
        self.assertEqual(self.arguments(["-c", "-t"]), [])
        self.assertEqual(self.arguments(["bench.py", "-t"], __file__="/work/bench.py"), [])


if __name__ == "__main__":
    unittest.main()
