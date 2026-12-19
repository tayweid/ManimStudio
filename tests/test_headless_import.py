"""Regression tests for using ManimStudio without a desktop display."""

import os
from pathlib import Path
import shutil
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

    def test_named_graphics_imports_and_stills_never_load_the_runtime(self):
        script = textwrap.dedent("""
            import sys
            import manims as m
            from manims import Circle, RIGHT, VGroup, lm, plot

            assert "Scene" in dir(m) and "plot" in dir(m)
            assert "manimpango" not in sys.modules
            drawing = VGroup(Circle(), Circle().shift(RIGHT))
            assert "<path" in drawing.to_svg()
            figure = plot(lm("y ~ x", {"x": range(8), "y": range(8)}))
            assert isinstance(figure, VGroup)
            assert "<svg" in figure._repr_svg_()
            assert plot is m.plotting.plot and lm is m.plotting.lm
            for name in m._GRAPHICS:
                getattr(m, name)
            forbidden = (
                "manims.animation", "manims.camera", "manims.scene", "manims.rendering",
                "manims.web", "pydub", "wgpu", "websockets", "mapbox_earcut", "isosurfaces",
            )
            loaded = [n for n in sys.modules if n.startswith(forbidden)]
            assert not loaded, loaded

            # The very same mobject can enter a full scene after display.
            from manims.animation import Scene, Create
            scene = Scene(window=None)
            try:
                scene.skip_animations = True
                scene.add(figure)
                scene.play(figure.line.animate.set_color(m.RED), run_time=0.05)
                assert any(obj is figure for obj in scene.mobjects)
                assert Create(figure.line).mobject is figure.line
            finally:
                scene.camera.release()
        """)
        self.assert_succeeded(self.run_without_display("-c", script))

    def test_the_star_import_and_stills_need_none_of_the_studio_extra(self):
        # The basic install is this package with the studio extra's
        # dependencies absent. None in sys.modules is an absent module to
        # both the import statement and find_spec.
        with tempfile.TemporaryDirectory() as tmp:
            script = textwrap.dedent("""
                import sys
                from pathlib import Path
                extra = ("manimpango", "wgpu", "websockets", "pydub", "mapbox_earcut")
                sys.modules.update(dict.fromkeys(extra))
                import manims
                from manims import *

                assert Scene is manims.Scene and callable(play)
                assert "<path" in Circle().shift(UP).to_svg()
                assert callable(lm) and callable(plot)
                assert "<path" in Text("Wages").to_svg()
                assert "<path" in Code("print(42)").to_svg()
                assert "<path" in MathTex(r"y = \\beta_0 + \\beta_1 x").to_svg()
                p = plot("y ~ x", {"x": range(6), "y": range(6)})
                p.save(Path(sys.argv[1], "figure.svg"))
                # Describing and simulating a change draws nothing.
                scene = Scene(window=None)
                scene.skip_animations = True
                scene.add(p)
                scene.play(p.line.animate.set_color(RED), run_time=0.05)
                assert p.line.get_color() == RED
                try:
                    Circle().get_triangulation()
                except ImportError as exc:
                    assert "manims[studio]" in str(exc)
                else:
                    raise AssertionError("triangulated without Earcut")
                assert all(sys.modules[name] is None for name in extra)
            """)
            self.assert_succeeded(self.run_without_display("-c", script, tmp))
            self.assertIn("<svg", Path(tmp, "figure.svg").read_text())

    def test_animation_first_and_studio_star_import_share_real_exports(self):
        script = textwrap.dedent("""
            import manims.animation as anim
            from manims.animation import *
            import manims as m
            from manims import *
            from manims import compatibility, ce_config
            from manims.config import manim_config
            from manims.mobject.geometry import Circle as RealCircle

            assert all(getattr(anim, name) is globals()[name] for name in anim.__all__)
            assert Circle is RealCircle and Scene is MovingCameraScene
            assert config is ce_config.config
            assert plot is m.plot and lm is m.lm
            assert Write is compatibility.Write and Rotate is compatibility.Rotate
            assert Uncreate is compatibility.Uncreate and Unwrite is compatibility.Unwrite
        """)
        self.assert_succeeded(self.run_without_display("-c", script))

    def test_scene_loader_resolves_implicit_names_before_any_star_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp, "implicit.py")
            probe.write_text(textwrap.dedent("""
                class Implicit(Scene):
                    def construct(self):
                        play(Create(Circle()))

                exports = (np, TexText, FlickerIn, ShowPassingFlashCreation, plot, lm)
            """))
            script = textwrap.dedent("""
                import sys
                from manims.__main__ import load_scene_module
                scene = load_scene_module(sys.argv[1])
                import manims, manim, maniml
                assert scene.Implicit.__bases__ == (manims.Scene,)
                assert scene.play is manim.play is maniml.play
                assert scene.exports == (manims.np, manims.TexText, manims.FlickerIn,
                                         manims.ShowPassingFlashCreation, manims.plot, manims.lm)
            """)
            self.assert_succeeded(self.run_without_display("-c", script, str(probe)))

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
