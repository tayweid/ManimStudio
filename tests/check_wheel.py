"""Validate the manimstudio wheel: one, for every platform, with no compiled code."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tomllib
from configparser import ConfigParser
from email.message import Message
from email.parser import BytesParser
from glob import glob
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.utils import InvalidWheelFilename, canonicalize_name, parse_wheel_filename


GRAPHICS_ASSETS = {
    "manimstudio/__init__.py",
    "manimstudio/default_config.yml",
    "manimstudio/tex_templates.yml",
    "manimstudio/event_constants.py",
    "manimstudio/event_handler/event_dispatcher.py",
    "manimstudio/mobject/mobject.py",
    "manimstudio/mobject/svg/portable_math.py",
    "manimstudio/mobject/svg/portable_text.py",
    "manimstudio/plotting/model.py",
    "manimstudio/plotting/plot.py",
    "manimstudio/stills.py",
    "manimstudio/utils/safe_text_cache.py",
    "manimstudio/fonts/README.txt",
    "manimstudio/fonts/STIXTwoMath-Regular.ttf",
    "manimstudio/fonts/STIXTwoMath-LICENSE.txt",
    "manimstudio/fonts/mathjax/tex-svg.js",
    "manimstudio/fonts/mathjax/LICENSE.txt",
    "manimstudio/fonts/mathjax/NOTICE.txt",
    "manimstudio/fonts/Tinos-LICENSE.txt",
    "manimstudio/fonts/GoMono-LICENSE.txt",
    "manimstudio/fonts/Tinos-Regular.ttf",
    "manimstudio/fonts/Tinos-Italic.ttf",
    "manimstudio/fonts/Tinos-Bold.ttf",
    "manimstudio/fonts/Tinos-BoldItalic.ttf",
    "manimstudio/fonts/GoMono-Regular.ttf",
    "manimstudio/fonts/GoMono-Regular-Italic.ttf",
    "manimstudio/fonts/GoMono-Bold.ttf",
    "manimstudio/fonts/GoMono-Bold-Italic.ttf",
}

# The frontend must ship with the matching engine, down to its shaders.
STUDIO_ASSETS = {
    "manimstudio/__main__.py",
    "manimstudio/compatibility.py",
    "manimstudio/desktop.py",
    "manimstudio/environment.py",
    "manimstudio/animation/animation.py",
    "manimstudio/camera/camera.py",
    "manimstudio/scene/scene.py",
    "manimstudio/web/static/app.html",
    "manimstudio/web/static/shell.css",
    "manimstudio/web/static/viewer.html",
    # The bar both pages share: its menus, the folder, the update tile.
    "manimstudio/web/static/bar.js",
    "manimstudio/web/static/player.html",
    "manimstudio/web/static/player.js",
    "manimstudio/web/static/geometry_recording.js",
    "manimstudio/web/static/webgpu.js",
    "manimstudio/web/static/winding_webgpu.js",
    "manimstudio/web/static/renderer_selection.js",
    "manimstudio/web/winding_geometry.py",
    "manimstudio/web/border_geometry.py",
    "manimstudio/web/fill_paint.py",
    "manimstudio/web/static/wgsl/paint.wgsl",
    "manimstudio/web/static/wgsl/border_compute.wgsl",
    "manimstudio/web/gpu_border_geometry.py",
    "manimstudio/web/static/wgsl/resolve2.wgsl",
    "manimstudio/web/generated_geometry.py",
    "manimstudio/web/triangle_scene.py",
    "manimstudio/web/triangle_geometry.py",
    "manimstudio/web/wgpu_renderer.py",
    # sw.js is the kill switch for the worker the engine served until
    # 2026-10-01: a browser that installed it keeps running it until a
    # worker at the same URL retires it, so the file must ship. The icons
    # are the page's favicon and the shell's app icon.
    "manimstudio/web/static/sw.js",
    "manimstudio/web/static/icons/manimstudio-192.png",
    "manimstudio/web/static/icons/manimstudio-512.png",
}
STUDIO_ASSETS.update(
    f"manimstudio/web/static/winding_wgsl/{name}.wgsl"
    for name in ("common", "fill", "blit", "composite", "stroke",
                 "surface", "image", "texsurface", "dot")
)
GRAPHICS_DEPS = {
    "numpy", "pillow", "colour", "pygments", "pyyaml", "addict", "validators",
    "appdirs", "svgelements", "fonttools", "isosurfaces",
}
STUDIO_DEPS = {"pydub", "websockets", "wgpu", "mapbox-earcut", "manimpango"}
LOCK = tomllib.loads((Path(__file__).resolve().parents[1] / "uv.lock").read_text())
LOCKED = {p["name"]: p["version"] for p in LOCK["package"]}
RETIRED_ASSETS = {
    "manimstudio/web/static/gl.js",
    # The login agent and the installable page, retired 2026-10-01: a build/
    # tree setuptools reuses could ship them again.
    "manimstudio/agent.py",
    "manimstudio/web/static/manifest.webmanifest",
}
RETIRED_PREFIXES = ("manimstudio/web/static/glsl/",)


def check_dependencies(metadata: Message, kind: str) -> None:
    """Check what installers would resolve, including extras and environment markers."""
    extras = set(metadata.get_all("Provides-Extra", []))
    if extras != {"animation"}:
        raise SystemExit(f"{kind}: unexpected public extras {sorted(extras)}")
    requirements = [Requirement(value) for value in metadata.get_all("Requires-Dist", [])]
    for req in requirements:
        name = canonicalize_name(req.name)
        if name in {"quickjs-ng", "manimpango"}:
            if str(req.specifier) != "==" + LOCKED[name] or req.extras:
                raise SystemExit(f"{kind}: expected {name}=={LOCKED[name]} to match the app lock")
        if name == "manimstudio":
            raise SystemExit(f"{kind}: no extra names the package itself, found {req}")

    def check(expected: set[str], extra: str = "", python: str = "3.13", platform: str = "linux") -> None:
        environment = {"sys_platform": platform, "python_version": python, "extra": extra}
        actual = {
            canonicalize_name(req.name) for req in requirements
            if req.marker is None or req.marker.evaluate(environment)
        }
        if expected != actual:
            raise SystemExit(
                f"{kind} {extra or 'default'} on {platform} Python {python}: "
                f"missing dependencies {sorted(expected - actual)}, "
                f"unexpected dependencies {sorted(actual - expected)}"
            )

    # The basic install: stills, with nothing compiled of ours and no GPU.
    # Browser Python has no QuickJS build yet, so it installs without one.
    base = GRAPHICS_DEPS | {"quickjs-ng"}
    check(base)
    for python in ("3.13", "3.14"):
        check(GRAPHICS_DEPS, python=python, platform="emscripten")
    check(base | STUDIO_DEPS, "animation", python="3.11")
    check(base | STUDIO_DEPS | {"audioop-lts"}, "animation")


def check_wheel(path: Path) -> None:
    try:
        name, version, _, tags = parse_wheel_filename(path.name)
    except InvalidWheelFilename as exc:
        raise SystemExit(str(exc)) from exc
    kinds = {(tag.interpreter, tag.abi) for tag in tags}
    platforms = {tag.platform for tag in tags}
    if name != "manimstudio" or kinds != {("py3", "none")}:
        raise SystemExit(f"unexpected distribution or tags: {path}")
    if platforms != {"any"}:
        raise SystemExit(f"{path}: manimstudio ships one universal wheel, not a platform's")
    kind = "universal"

    with ZipFile(path) as wheel:
        names = {n for n in wheel.namelist() if not n.endswith("/")}
        records = [n for n in names if n.endswith(".dist-info/METADATA")]
        if len(records) != 1:
            raise SystemExit(f"{path}: expected exactly one METADATA")
        info = records[0].removesuffix("METADATA")
        metadata = BytesParser().parsebytes(wheel.read(records[0]))
        wheel_info = BytesParser().parsebytes(wheel.read(info + "WHEEL"))
        if canonicalize_name(metadata["Name"]) != name or metadata["Version"] != str(version):
            raise SystemExit(f"{path}: filename and distribution metadata disagree")
        if metadata["Requires-Python"] != ">=3.11":
            raise SystemExit(f"{path}: unexpected Python requirement {metadata['Requires-Python']}")
        if wheel_info["Root-Is-Purelib"] != "true":
            raise SystemExit(f"{path}: unexpected Root-Is-Purelib flag")
        if set(wheel_info.get_all("Tag", [])) != {str(tag) for tag in tags}:
            raise SystemExit(f"{path}: filename and platform tags disagree")
        files = {n for n in names if not n.startswith(info)}
        licenses = {Path(n).name for n in names if n.startswith(info + "licenses/")}
        check_dependencies(metadata, kind)
        entries = ConfigParser()
        if info + "entry_points.txt" in names:
            entries.read_string(wheel.read(info + "entry_points.txt").decode())
        expected = {cmd: "manimstudio.__main__:main" for cmd in ("manimstudio",)}
        scripts = dict(entries["console_scripts"]) if "console_scripts" in entries else {}
        if scripts != expected:
            raise SystemExit(f"{path}: unexpected console scripts")

    required = STUDIO_ASSETS | GRAPHICS_ASSETS
    if required - files:
        raise SystemExit(f"{path}: missing packaged assets {sorted(required - files)}")
    binaries = {n for n in files if n.endswith((".so", ".pyd", ".dylib", ".dll", ".wasm"))}
    required_licenses = {"LICENSE", "LICENSE.community"}
    leaked = {n for n in files if not n.startswith("manimstudio/")}
    if binaries:
        raise SystemExit(f"{path}: the wheel carries no compiled code, found {sorted(binaries)}")
    leaked.update(n for n in files if n in RETIRED_ASSETS or n.startswith(RETIRED_PREFIXES))
    if leaked:
        raise SystemExit(f"{path}: unexpected files {sorted(leaked)[:5]}")
    if required_licenses - licenses:
        raise SystemExit(f"{path}: missing license notices {sorted(required_licenses - licenses)}")


WGPU_CHECK = r'''
import importlib.abc
import os
import pathlib
import sys
import numpy as np
root = pathlib.Path(sys.argv[1]).resolve()
class RejectDevelopmentImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("tests", "benchmarks"):
            raise AssertionError("wheel capture imported development code: " + fullname)
sys.meta_path.insert(0, RejectDevelopmentImports())
sys.path.insert(0, str(root))
import manimstudio
from manimstudio import Camera, Circle, Scene
from manimstudio.web import gpu_border_geometry, wgpu_renderer
assert pathlib.Path(manimstudio.__file__).resolve().is_relative_to(root)
assert pathlib.Path(gpu_border_geometry.__file__).resolve().is_relative_to(root)
assert pathlib.Path(wgpu_renderer.__file__).resolve().is_relative_to(root)
assert Scene.camera_class is Camera
assert "MANIMS_BORDER_GENERATOR" not in os.environ
assert "MANIMS_LYON_LIBRARY" not in os.environ
shape = Circle(radius=.9, fill_color="#FF0000", fill_opacity=.5,
               fill_border_width=48, stroke_width=0)
fields = ("point", "fill_rgba", "fill_border_width", "stroke_rgba", "stroke_width")
source = [shape.data[name].tobytes() for name in fields]
phase_b = ("patches", "nets", "gpu")

gpu = Camera(resolution=(256, 144), background_opacity=0)
try:
    gpu.capture(shape)
    cache = gpu._geometry_cache
    actual = (cache.fill_generator, cache.surface_generator, cache.program_mode)
    assert actual == phase_b, actual
    assert cache.border_generator == "gpu"
    assert cache.triangle_tessellator.library_path is None
    pixels = np.array(gpu.get_image())
    assert pixels.shape == (144, 256, 4), pixels.shape
    np.testing.assert_allclose(pixels[72, 128], [255, 0, 0, 128], rtol=0, atol=1)
    np.testing.assert_array_equal(pixels[0, 0], [0, 0, 0, 0])
    gpu.capture(shape.copy().set_fill(border_width=0))
    interior = np.asarray(gpu.get_image())
    added_coverage = pixels[..., 3].astype(int) - interior[..., 3].astype(int)
    assert np.count_nonzero(added_coverage > 16) > 20, added_coverage.max()
    assert [shape.data[name].tobytes() for name in fields] == source
finally:
    gpu.release()
print("extracted wheel, default WebGPU (Phase B): borders, straight alpha and source retention OK")

# The wheel carries no Lyon helper: a mesh fill says so instead of drawing.
from manimstudio.web.triangle_geometry import TessellationError
os.environ["MANIMS_FILL"] = "meshes"
meshes = Camera(resolution=(256, 144), background_opacity=0)
try:
    meshes.capture(shape)
except TessellationError as error:
    assert "tools/lyon_fill/build.py" in str(error), error
else:
    raise AssertionError("a mesh fill drew with no Lyon helper")
finally:
    meshes.release()
assert not any(name.split(".")[0] in ("tests", "benchmarks") for name in sys.modules)
print("extracted wheel: a mesh fill names the helper it lacks")
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="distribution directory, wheel path or glob (default dist/packages/)")
    parser.add_argument("--load-wgpu", action="store_true", help="capture native WebGPU frames")
    args = parser.parse_intermixed_args()
    paths = set()
    default = "dist/packages" if Path("dist/packages").is_dir() else "dist"
    for pattern in args.paths or [default]:
        matches = [Path(path) for path in glob(pattern)]
        if not matches:
            parser.error(f"No match for {pattern}")
        for path in matches:
            if path.is_dir():
                paths.update(path.glob("*.whl"))
            else:
                paths.add(path)

    if len(paths) != 1:
        parser.error(f"expected exactly one manimstudio wheel, found {sorted(map(str, paths))}")
    wheel_path = next(iter(paths))
    check_wheel(wheel_path)

    if args.load_wgpu:
        # Run outside the checkout, with no requested renderer or helper path
        # inherited from the host.
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith("MANIMS_")}
        with TemporaryDirectory(prefix="manimstudio-wheels-") as directory:
            with ZipFile(wheel_path) as wheel:
                wheel.extractall(directory)
            subprocess.run([sys.executable, "-I", "-c", WGPU_CHECK, directory],
                           cwd=directory, env=environment, check=True)

    print("wheel contents OK:", wheel_path)


if __name__ == "__main__":
    main()
