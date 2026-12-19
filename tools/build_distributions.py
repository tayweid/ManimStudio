# /// script
# requires-python = ">=3.11"
# dependencies = ["tomli-w==1.2.0"]
# ///
"""Build the student and Studio distributions from the same source tree.

The app and editable checkout keep the complete package. Release builds use
two fresh source trees, so no prebuilt helper or stale build directory can
enter the portable wheel. Each sdist can be rebuilt by ordinary Python tools.
"""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import tomllib

import tomli_w


ROOT = Path(__file__).resolve().parents[1]
STUDIO = {
    "animation", "camera", "cli", "rendering", "scene", "web",
    "__main__.py", "compatibility.py", "desktop.py", "environment.py",
}
STUDIO_DEPS = {
    "audioop-lts", "pydub", "mapbox-earcut", "manimpango", "websockets", "wgpu",
}


def metadata(studio: bool) -> dict:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = config["project"]
    version = project["version"]
    project["dependencies"] = [
        dep for dep in project["dependencies"]
        if (re.split(r"[<>=; ]", dep)[0] in STUDIO_DEPS) == studio
    ]
    build = config["build-system"]
    tools = {"setuptools": config["tool"]["setuptools"]}
    if studio:
        project["name"] = "manims-studio"
        # ManimPango updates can change glyph paths and intermediate Write
        # frames. Use the same version as the installed desktop application.
        lock = tomllib.loads((ROOT / "uv.lock").read_text())
        pango, = [p["version"] for p in lock["package"] if p["name"] == "manimpango"]
        project["dependencies"] = [
            f"manimpango=={pango}" if dep.startswith("manimpango") else dep
            for dep in project["dependencies"]
        ]
        project["dependencies"].append(f"manims=={version}")
        del project["optional-dependencies"]
        tools["setuptools-rust"] = config["tool"]["setuptools-rust"]
    else:
        project["description"] = "Mathematical graphics and statistical plots for notebooks and Python"
        # Until upstream ships PyEmscripten wheels, select our build of the
        # same binding at install time. All platforms get this one manims wheel.
        deps = project["dependencies"]
        binding, = [dep for dep in deps if dep.startswith("quickjs-ng==")]
        deps.remove(binding)
        deps.extend([
            binding + "; sys_platform != 'emscripten'",
            binding.replace("quickjs-ng", "manims-quickjs") + "; sys_platform == 'emscripten'",
        ])
        project["license-files"] = ["LICENSE", "LICENSE.community"]
        del project["scripts"]
        extras = project["optional-dependencies"]
        for name in ("studio", "webgpu", "gl"):
            extras.setdefault(name, []).append(f"manims-studio=={version}")
        build["requires"] = [dep for dep in build["requires"] if not dep.startswith("setuptools-rust")]
    return {"build-system": build, "project": project, "tool": tools}


def stage(directory: Path, studio: bool) -> None:
    # An explicit inventory also excludes local .so files and private scenes.
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "manims", "maniml", "tools/lyon_fill", "tools/mathjax"],
        cwd=ROOT, text=True,
    ).split("\0")
    sources = [Path("LICENSE"), Path("LICENSE.community"), Path("README.md")]
    for path in filter(None, paths):
        source = Path(path)
        package, part = source.parts[:2]
        runtime = package == "maniml" or part in STUDIO or part == "lyon_fill"
        if runtime == studio:
            sources.append(source)
    for path in sources:
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, directory / path)
    (directory / "pyproject.toml").write_text(tomli_w.dumps(metadata(studio)))
    manifest = (ROOT / "MANIFEST.in").read_text().splitlines()
    (directory / "MANIFEST.in").write_text("\n".join(
        line for line in manifest if ("tools/lyon_fill" if studio else "tools/mathjax") in line
    ) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphics-only", action="store_true", help="build without Rust or Studio")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist" / "packages")
    args = parser.parse_args()
    for studio in ([False] if args.graphics_only else [False, True]):
        with TemporaryDirectory(prefix="manims-build-") as tmp:
            stage(Path(tmp), studio)
            subprocess.run(["uv", "build", "--out-dir", args.out_dir.resolve()], cwd=tmp, check=True)


if __name__ == "__main__":
    main()
