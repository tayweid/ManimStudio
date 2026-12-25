"""The scene file's environment (manimcanvas/environment.py): the header, the
missing-import reading, and, with uv on the machine, the environment uv
builds from a header and the layering of it onto this interpreter."""

import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from manimcanvas import environment as env
from tests.uv_fixtures import cached

REPO_ROOT = Path(__file__).resolve().parent.parent

HEADER = """# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "seaborn==0.13.2",
#     "numpy>=2",
# ]
#
# [tool.uv]
# exclude-newer = "2026-10-01T00:00:00Z"
# ///

from manim import *
"""


class HeaderTests(unittest.TestCase):
    def test_the_floor_is_the_packages_own(self):
        with open(REPO_ROOT / "pyproject.toml", "rb") as f:
            floor = tomllib.load(f)["project"]["requires-python"]
        self.assertEqual(env.REQUIRES_PYTHON, floor)

    def test_a_file_without_a_header_gets_one_above_its_code(self):
        text, created = env.with_header("from manim import *\n")
        self.assertTrue(created)
        self.assertTrue(text.startswith("# /// script\n"))
        self.assertTrue(text.endswith("# ///\n\nfrom manim import *\n"), text)
        header = env.parse_header(text)
        self.assertEqual(header["requires_python"], env.REQUIRES_PYTHON)
        self.assertEqual(header["dependencies"], [])
        self.assertRegex(header["exclude_newer"], r"^\d{4}-\d{2}-\d{2}T00:00:00Z$")
        again, created = env.with_header(text)
        self.assertFalse(created)
        self.assertEqual(again, text)

    def test_a_header_reads_back_its_pins_and_its_stamp(self):
        self.assertEqual(env.find_header(HEADER), (0, 9))
        header = env.parse_header(HEADER)
        self.assertEqual(header["requires_python"], ">=3.11")
        self.assertEqual(header["dependencies"], ["seaborn==0.13.2", "numpy>=2"])
        self.assertEqual(header["exclude_newer"], "2026-10-01T00:00:00Z")
        self.assertEqual(env.pinned_version(HEADER, "seaborn"), "0.13.2")
        self.assertEqual(env.pinned_version(HEADER, "Seaborn"), "0.13.2")
        self.assertIsNone(env.pinned_version(HEADER, "numpy"))  # a range, not a pin
        self.assertIsNone(env.pinned_version(HEADER, "pandas"))

    def test_a_block_broken_by_code_is_no_header(self):
        self.assertIsNone(env.find_header("# /// script\nimport x\n# ///\n"))
        self.assertIsNone(env.find_header("from manim import *\n"))
        self.assertIsNone(env.parse_header(""))

    def test_a_header_that_is_not_toml_is_reported_not_raised(self):
        header = env.parse_header('# /// script\n# dependencies = [\n# ///\n')
        self.assertIn("error", header)
        self.assertEqual(header["dependencies"], [])


class MissingImportTests(unittest.TestCase):
    TRACEBACK = (
        "Traceback (most recent call last):\n"
        '  File "scene.py", line 1, in <module>\n'
        "    import seaborn.palettes\n"
        "\x1b[31mModuleNotFoundError\x1b[0m: No module named 'seaborn.palettes'\n"
    )

    def test_the_top_level_module_is_read_through_colour_codes(self):
        self.assertEqual(env.missing_module(self.TRACEBACK), "seaborn")
        self.assertIsNone(env.missing_module("SyntaxError: invalid syntax"))

    def test_a_distribution_is_the_import_name_unless_listed(self):
        self.assertEqual(env.distribution_for("seaborn"), "seaborn")
        self.assertEqual(env.distribution_for("sklearn"), "scikit-learn")
        self.assertEqual(env.distribution_for("PIL"), "pillow")

    def test_a_package_imported_by_its_own_name_gets_the_import_name(self):
        self.assertIn("PIL", env.import_name_hint("pillow"))
        self.assertIn("sklearn", env.import_name_hint("scikit_learn"))
        self.assertIsNone(env.import_name_hint("seaborn"))

    def test_only_a_package_name_may_reach_uv(self):
        self.assertTrue(env.is_package_name("seaborn"))
        self.assertTrue(env.is_package_name("scikit-learn"))
        self.assertTrue(env.is_package_name("python_dateutil"))
        for bad in ("--index-url", "-e", "", "seaborn>=1", "a b", None, 3):
            self.assertFalse(env.is_package_name(bad), bad)

    def test_the_terminal_hint_names_the_add_command_or_the_import(self):
        if env.find_uv() is None:
            self.skipTest("uv is not installed")
        hint = env.terminal_hint("/tmp/scene.py", "sklearn")
        self.assertIn("uv add --script /tmp/scene.py --bounds exact scikit-learn", hint)
        self.assertIn("imported as PIL", env.terminal_hint("/tmp/scene.py", "pillow"))


class AddingWhileTheFileIsEdited(unittest.TestCase):
    """uv writes back all of the text it read as it started. What was saved
    while it looked for a package, or downloaded one, was gone."""

    PLAIN = "from manim import *\n\nx = 1\n"
    HEADED = "\n".join(env.new_header(stamp="2026-01-01T00:00:00Z")) + "\n\n" + PLAIN

    def add(self, text, saves=(), refuses=None, broken=None):
        """What add_dependency answers and leaves, with a uv that finds
        version 1.0 of anything and at its nth step meets `saves[n]`, a change
        the user makes to the file. `refuses` names the step uv says no at, and
        `broken` the one at which there is no uv."""
        with tempfile.TemporaryDirectory() as folder:
            path, steps = Path(folder, "scene.py"), []
            path.write_bytes(text.encode())

            def uv(args, cwd=None, on_progress=None):
                step, script = args[0], Path(args[args.index("--script") + 1])
                self.assertTrue(script.exists())
                if len(steps) < len(saves):
                    path.write_bytes(saves[len(steps)](path.read_bytes().decode()).encode())
                steps.append((step, script.parent == path.parent))
                if broken == step:
                    raise FileNotFoundError("uv is not installed")
                if step == "add" and refuses != "add":
                    found = script.read_bytes().decode()
                    script.write_bytes(found.replace("dependencies = [", f'dependencies = ["{args[-1]}==1.0", ', 1).encode())
                return subprocess.CompletedProcess(args, refuses == step, "", f"error: {script} will not do")

            with mock.patch.object(env, "run_uv", uv):
                answer = env.add_dependency(str(path), "colorama")
            self.assertEqual(os.listdir(folder), ["scene.py"])
            return answer, path.read_bytes().decode(), steps

    @staticmethod
    def typed(text):
        return text.replace("x = 1", "x = 2")

    def test_a_save_made_meanwhile_is_kept(self):
        for name, text in (("no header", self.PLAIN), ("a header", self.HEADED), ("Windows line ends", self.PLAIN.replace("\n", "\r\n"))):
            for when, saves in (("while it looks", [self.typed]), ("while it installs", [str, self.typed])):
                with self.subTest(name, when=when):
                    (ok, reason, _), left, _ = self.add(text, saves)
                    self.assertTrue(ok, reason)
                    self.assertEqual(env.pinned_version(left, "colorama"), "1.0")
                    self.assertTrue(left.endswith(self.typed(self.PLAIN if "\r" not in text else text)), left)
                for refuses in ("add", "sync"):
                    with self.subTest(name, when=when, refuses=refuses):
                        (ok, reason, _), left, _ = self.add(text, saves, refuses)
                        self.assertFalse(ok)
                        self.assertIn("scene.py will not do", reason)
                        self.assertEqual(left, self.typed(text) if refuses == "sync" or when == "while it looks" else text)

    def test_without_uv_the_file_is_as_it_was(self):
        for text in (self.PLAIN, self.HEADED, ""):
            for step in ("add", "sync"):
                with self.subTest(text[:12], step=step):
                    (ok, reason, _), left, _ = self.add(text, broken=step)
                    self.assertEqual((ok, reason, left), (False, "uv could not run: uv is not installed", text))

    def test_a_header_edited_meanwhile_is_asked_about_again(self):
        def pinned(text):
            return text.replace("dependencies = []", 'dependencies = ["numpy==2.0"]')

        (ok, _, _), left, steps = self.add(self.HEADED, [pinned])
        self.assertTrue(ok)
        self.assertEqual([step for step, _ in steps], ["add", "add", "sync"])
        self.assertEqual((env.pinned_version(left, "colorama"), env.pinned_version(left, "numpy")), ("1.0", "2.0"))

    def test_uv_works_beside_the_file_only_where_its_header_may_name_a_path(self):
        source = self.HEADED.replace("# [tool.uv]", '# [tool.uv.sources]\n# mine = { path = "./mine" }\n#\n# [tool.uv]')
        self.assertEqual(self.add(self.HEADED)[2], [("add", False), ("sync", True)])
        self.assertEqual(self.add(source)[2], [("add", True), ("sync", True)])


@unittest.skipIf(env.find_uv() is None, "uv is not installed")
class EnvironmentTests(unittest.TestCase):
    """Real uv: a header with no packages builds in a moment and needs no
    network, which is enough to see the environment land on this
    interpreter and on sys.path."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.path = os.path.join(self.tmpdir.name, "env_scene.py")
        self._path_before = list(sys.path)
        self.addCleanup(self._restore_path)

    def _restore_path(self):
        sys.path[:] = self._path_before
        env._activated.pop(os.path.abspath(self.path), None)

    def _write(self, text):
        Path(self.path).write_text(text, encoding="utf-8")

    def test_a_file_without_a_header_runs_on_the_engine_alone(self):
        self._write("from manim import *\n")
        built = env.ensure_environment(self.path)
        self.assertFalse(built.managed)
        self.assertEqual(built.reason, "no environment header")
        self.assertEqual(built.python, sys.executable)
        activated = env.activate(self.path, on_progress=lambda step: None)
        self.assertFalse(activated.managed)
        self.assertEqual(sys.path, self._path_before)

    def test_a_header_builds_on_this_interpreter_and_lands_on_sys_path(self):
        text, _ = env.with_header("from manim import *\n")
        self._write(text)
        steps = []
        built = env.ensure_environment(self.path, on_progress=steps.append)
        self.assertTrue(built.managed, built.reason)
        self.assertTrue(os.path.isdir(built.site_packages), built.site_packages)
        if os.name == "posix":
            self.assertIn(
                f"python{sys.version_info.major}.{sys.version_info.minor}",
                built.site_packages)
        # Layered first, once, and gone again with the header.
        activated = env.activate(self.path, on_progress=steps.append)
        self.assertEqual(sys.path[0], activated.site_packages)
        env.activate(self.path, on_progress=steps.append)
        self.assertEqual(sys.path.count(activated.site_packages), 1)
        self._write("from manim import *\n")
        plain = env.activate(self.path, on_progress=steps.append)
        self.assertFalse(plain.managed)
        self.assertNotIn(activated.site_packages, sys.path)

    def test_an_offline_add_of_what_uv_lacks_offers_a_download(self):
        self._write("from manim import *\n")
        ok, reason, download = env.add_dependency(
            self.path, "manimcanvas-no-such-package-xyz", offline=True)
        self.assertFalse(ok)
        self.assertIsNone(reason)
        self.assertTrue(download)
        # The file is as it was: no header written for a package not added.
        self.assertEqual(Path(self.path).read_text(), "from manim import *\n")

    def test_an_offline_add_of_what_uv_has_pins_it(self):
        if not cached("colorama"):
            self.skipTest("colorama could not be put in uv's cache")
        self._write("from manim import *\n")
        ok, reason, _ = env.add_dependency(self.path, "colorama", offline=True)
        self.assertTrue(ok, reason)
        text = Path(self.path).read_text()
        self.assertRegex(env.pinned_version(text, "colorama"), r"^\d")
        self.assertTrue(text.endswith("# ///\n\nfrom manim import *\n"), text)

    def test_an_add_refuses_anything_but_a_package_name(self):
        self._write("from manim import *\n")
        ok, reason, download = env.add_dependency(self.path, "--index-url")
        self.assertFalse(ok)
        self.assertIn("not a package name", reason)
        self.assertFalse(download)


if __name__ == "__main__":
    unittest.main()
