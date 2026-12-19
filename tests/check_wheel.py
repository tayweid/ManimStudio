"""Validate the graphics wheel, its Studio companion and optional QuickJS builds."""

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
    "manims/__init__.py",
    "manims/default_config.yml",
    "manims/tex_templates.yml",
    "manims/event_constants.py",
    "manims/event_handler/event_dispatcher.py",
    "manims/mobject/mobject.py",
    "manims/mobject/svg/portable_math.py",
    "manims/mobject/svg/portable_text.py",
    "manims/plotting/model.py",
    "manims/plotting/plot.py",
    "manims/stills.py",
    "manims/utils/safe_text_cache.py",
    "manims/_compat.py",
    "manims/fonts/README.txt",
    "manims/fonts/STIXTwoMath-Regular.ttf",
    "manims/fonts/STIXTwoMath-LICENSE.txt",
    "manims/fonts/mathjax/tex-svg.js",
    "manims/fonts/mathjax/LICENSE.txt",
    "manims/fonts/mathjax/NOTICE.txt",
    "manims/fonts/Tinos-LICENSE.txt",
    "manims/fonts/GoMono-LICENSE.txt",
    "manims/fonts/Tinos-Regular.ttf",
    "manims/fonts/Tinos-Italic.ttf",
    "manims/fonts/Tinos-Bold.ttf",
    "manims/fonts/Tinos-BoldItalic.ttf",
    "manims/fonts/GoMono-Regular.ttf",
    "manims/fonts/GoMono-Regular-Italic.ttf",
    "manims/fonts/GoMono-Bold.ttf",
    "manims/fonts/GoMono-Bold-Italic.ttf",
}

# The frontend must ship with the matching engine, down to its shaders.
STUDIO_ASSETS = {
    "maniml/__init__.py",
    "manims/__main__.py",
    "manims/compatibility.py",
    "manims/desktop.py",
    "manims/environment.py",
    "manims/animation/animation.py",
    "manims/camera/camera.py",
    "manims/scene/scene.py",
    "manims/web/static/app.html",
    "manims/web/static/shell.css",
    "manims/web/static/viewer.html",
    # The bar both pages share: its menus, the folder, the update tile.
    "manims/web/static/bar.js",
    "manims/web/static/player.html",
    "manims/web/static/player.js",
    "manims/web/static/geometry_recording.js",
    "manims/web/static/webgpu.js",
    "manims/web/static/winding_webgpu.js",
    "manims/web/static/renderer_selection.js",
    "manims/web/winding_geometry.py",
    "manims/web/border_geometry.py",
    "manims/web/fill_paint.py",
    "manims/web/static/wgsl/paint.wgsl",
    "manims/web/static/wgsl/border_compute.wgsl",
    "manims/web/gpu_border_geometry.py",
    "manims/web/static/wgsl/resolve2.wgsl",
    "manims/web/generated_geometry.py",
    "manims/web/triangle_scene.py",
    "manims/web/triangle_geometry.py",
    "manims/web/wgpu_renderer.py",
    "manims/camera/native_gl_camera.py",
    "manims/rendering/shader_wrapper.py",
    "manims/rendering/gl_shaders.py",
    # sw.js is the kill switch for the worker the engine served until
    # 2026-10-01: a browser that installed it keeps running it until a
    # worker at the same URL retires it, so the file must ship. The icons
    # are the page's favicon and the shell's app icon.
    "manims/web/static/sw.js",
    "manims/web/static/icons/manims-192.png",
    "manims/web/static/icons/manims-512.png",
}
STUDIO_ASSETS.update(
    f"manims/web/static/winding_wgsl/{name}.wgsl"
    for name in ("common", "fill", "blit", "composite", "stroke",
                 "surface", "image", "texsurface", "dot")
)
STUDIO_ASSETS.update(
    f"manims/rendering/shaders/{folder}/{stage}.glsl"
    for folder, stages in (
        ("image", ("vert", "frag")),
        ("surface", ("vert", "frag")),
        ("textured_surface", ("vert", "frag")),
        ("true_dot", ("vert", "geom", "frag")),
        ("mandelbrot_fractal", ("vert", "frag")),
        ("newton_fractal", ("vert", "frag")),
        ("quadratic_bezier/fill", ("vert", "geom", "frag")),
        ("quadratic_bezier/stroke", ("vert", "geom", "frag")),
        ("quadratic_bezier/depth", ("vert", "geom", "frag")),
    )
    for stage in stages
)
STUDIO_ASSETS.update(
    f"manims/rendering/shaders/{name}.glsl"
    for name in ("simple_vert", "inserts/get_xyz_to_uv", "inserts/get_unit_normal",
                 "inserts/finalize_color", "inserts/complex_functions",
                 "inserts/emit_gl_Position")
)
STUDIO_PREFIXES = (
    "maniml/", "manims/animation/", "manims/camera/", "manims/cli/",
    "manims/rendering/", "manims/scene/", "manims/web/",
)
GRAPHICS_DEPS = {
    "numpy", "pillow", "colour", "pygments", "pyyaml", "addict", "validators",
    "appdirs", "svgelements", "fonttools", "isosurfaces",
}
STUDIO_DEPS = {"manims", "pydub", "websockets", "wgpu", "mapbox-earcut", "manimpango"}
BROWSER_BINDING = {"quickjs/__init__.py", "_quickjs.abi3.so"}
BROWSER_TAGS = {f"cp310-abi3-pyemscripten_{year}_0_wasm32" for year in (2025, 2026)}
LOCK = tomllib.loads((Path(__file__).resolve().parents[1] / "uv.lock").read_text())
LOCKED = {p["name"]: p["version"] for p in LOCK["package"]}
RETIRED_ASSETS = {
    "manims/web/static/gl.js",
    # The login agent and the installable page, retired 2026-10-01: a build/
    # tree setuptools reuses could ship them again.
    "manims/agent.py",
    "manims/web/static/manifest.webmanifest",
}
RETIRED_PREFIXES = ("manims/web/static/glsl/",)


def check_dependencies(metadata: Message, kind: str) -> None:
    """Check what installers would resolve, including extras and environment markers."""
    extras = set(metadata.get_all("Provides-Extra", []))
    if extras != (set() if kind == "studio" else {"gl", "studio", "webgpu"}):
        raise SystemExit(f"{kind}: unexpected public extras {sorted(extras)}")
    requirements = [Requirement(value) for value in metadata.get_all("Requires-Dist", [])]
    for req in requirements:
        name = canonicalize_name(req.name)
        if name in {"quickjs-ng", "manims-quickjs", "manimpango"}:
            version = LOCKED["manimpango" if name == "manimpango" else "quickjs-ng"]
            if str(req.specifier) != "==" + version or req.extras:
                raise SystemExit(f"{kind}: expected {name}=={version} to match the app lock")
        if name in {"manims", "manims-studio"}:
            if str(req.specifier) != "==" + metadata["Version"] or req.extras:
                raise SystemExit(f"{kind}: expected an exact matching version for {req}")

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

    if kind == "studio":
        check(STUDIO_DEPS, python="3.11")
        check(STUDIO_DEPS | {"audioop-lts"})
    else:
        base = GRAPHICS_DEPS | {"quickjs-ng"}
        check(base)
        for python in ("3.13", "3.14"):
            check(GRAPHICS_DEPS | {"manims-quickjs"}, python=python, platform="emscripten")
        for extra in extras:
            gl = {"moderngl", "pyopengl"} if extra == "gl" else set()
            check(base | {"manims-studio"} | gl, extra)


def check_wheel(path: Path) -> tuple[str, str, set[str]]:
    try:
        name, version, _, tags = parse_wheel_filename(path.name)
    except InvalidWheelFilename as exc:
        raise SystemExit(str(exc)) from exc
    if name == "manims-studio" and all(tag.platform != "any" for tag in tags):
        kind = "studio"
    elif name == "manims" and {str(tag) for tag in tags} == {"py3-none-any"}:
        kind = "graphics"
    elif name == "manims-quickjs" and len(tags) == 1 and str(next(iter(tags))) in BROWSER_TAGS:
        kind = "binding"
    else:
        raise SystemExit(f"unexpected distribution or platform: {path}")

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
        python = "<4.0,>=3.10" if kind == "binding" else ">=3.11"
        if metadata["Requires-Python"] != python:
            raise SystemExit(f"{path}: unexpected Python requirement {metadata['Requires-Python']}")
        if wheel_info["Root-Is-Purelib"] != ("true" if kind == "graphics" else "false"):
            raise SystemExit(f"{path}: unexpected Root-Is-Purelib flag")
        if set(wheel_info.get_all("Tag", [])) != {str(tag) for tag in tags}:
            raise SystemExit(f"{path}: filename and platform tags disagree")
        files = {n for n in names if not n.startswith(info)}
        licenses = {Path(n).name for n in names if n.startswith(info + "licenses/")}
        if kind == "binding":
            if str(version) != LOCKED["quickjs-ng"]:
                raise SystemExit(f"{path}: QuickJS version differs from the app lock")
            if metadata["Requires-Dist"] or metadata["Provides-Extra"] or info + "entry_points.txt" in names:
                raise SystemExit(f"{path}: unexpected dependencies, extras or entry points")
            if files != BROWSER_BINDING or not wheel.read("_quickjs.abi3.so").startswith(b"\0asm"):
                raise SystemExit(f"{path}: expected only the WebAssembly QuickJS binding")
            if (licenses != {"LICENSE.quickjs-ng", "LICENSE.quickjs-ng-python"}
                    or licenses != set(metadata.get_all("License-File", []))):
                raise SystemExit(f"{path}: expected both QuickJS license notices")
            return wheel_info["Tag"], str(version), files

        check_dependencies(metadata, kind)
        entries = ConfigParser()
        if info + "entry_points.txt" in names:
            entries.read_string(wheel.read(info + "entry_points.txt").decode())
        expected = {cmd: "manims.__main__:main" for cmd in ("maniml", "manims")}
        scripts = dict(entries["console_scripts"]) if "console_scripts" in entries else {}
        if scripts != (expected if kind == "studio" else {}):
            raise SystemExit(f"{path}: unexpected console scripts")

    required = STUDIO_ASSETS if kind == "studio" else GRAPHICS_ASSETS
    if required - files:
        raise SystemExit(f"{path}: missing packaged assets {sorted(required - files)}")
    binaries = {n for n in files if n.endswith((".so", ".pyd", ".dylib", ".dll", ".wasm"))}
    required_licenses = {"LICENSE", "LICENSE.community"}
    studio_files = {n for n in files if n in STUDIO_ASSETS or n.startswith(STUDIO_PREFIXES)}
    if kind == "studio":
        leaked = files - studio_files
        required_licenses.update({"THIRD_PARTY_LICENSES.txt", "RUST_STANDARD_LIBRARY_LICENSES.html"})
        if len(binaries) != 1 or not next(iter(binaries)).startswith("manims/web/manims_lyon_fill"):
            raise SystemExit(f"{path}: expected exactly one packaged Lyon helper")
    else:
        leaked = studio_files | {n for n in files if not n.startswith("manims/")}
        if binaries:
            raise SystemExit(f"{path}: unexpected libraries in graphics wheel {binaries}")
    leaked.update(n for n in files if n in RETIRED_ASSETS or n.startswith(RETIRED_PREFIXES))
    if leaked:
        raise SystemExit(f"{path}: unexpected files {sorted(leaked)[:5]}")
    if required_licenses - licenses:
        raise SystemExit(f"{path}: missing license notices {sorted(required_licenses - licenses)}")
    return kind, str(version), files


NATIVE_CHECK = r'''
import importlib.util
import pathlib
import sys
import numpy as np
module_path = pathlib.Path(sys.argv[1]).resolve() / "manims/web/triangle_geometry.py"
spec = importlib.util.spec_from_file_location("wheel_triangle_geometry", module_path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
tessellator = module.LyonFillTessellator()
assert pathlib.Path(tessellator.library_path).parent == module_path.parent
points = np.array([[0,0],[2,0],[4,0],[4,2],[4,4],[2,4],[0,4],[0,2],[0,0]], dtype=float)
points.flags.writeable = False
for width, expected in ((0,16), (1,24.5)):
    mesh = tessellator.tessellate([points], border_width=width)
    triangles = mesh.positions[mesh.indices.reshape(-1,3)].astype(float)
    ab = triangles[:,1] - triangles[:,0]
    ac = triangles[:,2] - triangles[:,0]
    area = np.abs(ab[:,0] * ac[:,1] - ab[:,1] * ac[:,0]).sum() / 2
    assert abs(area - expected) < 1e-5, (area,expected)
print("extracted packaged Lyon loader: fill and border OK")
'''

GL_CHECK = r'''
import importlib.abc
import pathlib
import sys
import numpy as np
root = pathlib.Path(sys.argv[1]).resolve()
class RejectTests(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "tests" or fullname.startswith("tests."):
            raise AssertionError("packaged GL must not import tests: " + fullname)
sys.meta_path.insert(0, RejectTests())
sys.path.insert(0, str(root))
import maniml
import manims
assert maniml is manims
from manims import Camera, NativeGLCamera, Scene, ShaderWrapper, Square
from manims.rendering.shader_wrapper import ShaderWrapper as RealShaderWrapper
assert pathlib.Path(manims.__file__).resolve().is_relative_to(root)
assert ShaderWrapper is RealShaderWrapper
assert Scene.camera_class is Camera
camera = NativeGLCamera(resolution=(96, 64))
try:
    camera.capture(Square(fill_color="#FF0000", fill_opacity=1, stroke_width=0))
    image = np.asarray(camera.get_image())
    assert image.shape == (64, 96, 4), image.shape
    np.testing.assert_allclose(image[32, 48], [255, 0, 0, 255], atol=1)
    np.testing.assert_array_equal(image[0, 0], [0, 0, 0, 255])
finally:
    camera.release()
assert not any(name == "tests" or name.startswith("tests.") for name in sys.modules)
print("extracted packaged native GL: capture OK")
'''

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
import manims
from manims import Camera, Circle, Scene
from manims.web import gpu_border_geometry, wgpu_renderer
assert pathlib.Path(manims.__file__).resolve().is_relative_to(root)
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
phase_a = ("meshes", "grids", "off")


def check_stack(camera, expected):
    cache = camera._geometry_cache
    actual = (cache.fill_generator, cache.surface_generator, cache.program_mode)
    assert actual == expected, (actual, expected)


def check_gpu(expected):
    gpu = Camera(resolution=(256, 144), background_opacity=0)
    try:
        gpu.capture(shape)
        check_stack(gpu, expected)
        assert gpu._geometry_cache.border_generator == "gpu"
        # Phase B can generate borders directly from path rows. Only the
        # mesh path needs a separate border source buffer and Lyon helper.
        if expected == phase_a:
            assert gpu._renderer._border_sources and gpu._renderer._border_outputs
            assert "border_compute" in gpu._renderer._modules
            helper = pathlib.Path(gpu._geometry_cache.triangle_tessellator.library_path).resolve()
            assert helper.parent == root / "manims/web", helper

        pixels = np.array(gpu.get_image())
        assert pixels.shape == (144, 256, 4), pixels.shape
        np.testing.assert_allclose(pixels[72, 128], [255, 0, 0, 128], rtol=0, atol=1)
        np.testing.assert_array_equal(pixels[0, 0], [0, 0, 0, 0])

        # Both paths must produce visible border coverage.
        gpu.capture(shape.copy().set_fill(border_width=0))
        interior = np.asarray(gpu.get_image())
        added_coverage = pixels[..., 3].astype(int) - interior[..., 3].astype(int)
        assert np.count_nonzero(added_coverage > 16) > 20, added_coverage.max()
        if expected == phase_a:
            assert not gpu._renderer._border_sources and not gpu._renderer._border_outputs
        assert [shape.data[name].tobytes() for name in fields] == source
        return pixels
    finally:
        gpu.release()


check_gpu(phase_b)
print("extracted packaged default WebGPU (Phase B): borders, straight alpha and source retention OK")

# Native capture reads the stack switches directly. Use the same mesh fill
# for both captures so only the border generator differs.
os.environ["MANIMS_FILL"], os.environ["MANIMS_SURFACE"], os.environ["MANIMS_PROGRAMS"] = phase_a
pixels = check_gpu(phase_a)
os.environ["MANIMS_BORDER_GENERATOR"] = "cpu"
cpu = Camera(resolution=(256, 144), background_opacity=0)
try:
    cpu.capture(shape)
    check_stack(cpu, phase_a)
    reference = np.asarray(cpu.get_image())
    assert cpu._geometry_cache.border_generator == "cpu"
    assert not cpu._renderer._border_sources and not cpu._renderer._border_outputs
    np.testing.assert_allclose(pixels, reference, rtol=0, atol=1)
    assert [shape.data[name].tobytes() for name in fields] == source
finally:
    cpu.release()
assert not any(name.split(".")[0] in ("tests", "benchmarks") for name in sys.modules)
maximum = np.abs(pixels.astype(int) - reference.astype(int)).max()
print(f"extracted packaged WebGPU (Phase A): GPU/CPU border max RGBA difference {maximum}")
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="distribution directory, wheel path or glob (default dist/packages/)")
    parser.add_argument("--graphics-only", action="store_true", help="allow the Studio wheel to be absent")
    parser.add_argument("--require-pyodide", action="store_true", help="require both WebAssembly dependencies")
    parser.add_argument("--load-native", action="store_true", help="exercise the packaged Lyon helper")
    parser.add_argument("--load-gl", action="store_true", help="capture a native GL frame")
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

    wheels = {}
    versions = set()
    contents = {}
    for path in sorted(paths):
        kind, version, files = check_wheel(path)
        if kind in wheels:
            parser.error(f"multiple {kind} wheels: {wheels[kind]}, {path}")
        wheels[kind] = path
        contents[kind] = files
        if kind not in BROWSER_TAGS:
            versions.add(version)
    if "graphics" not in wheels:
        parser.error("expected the universal manims wheel")
    if "studio" not in wheels and not args.graphics_only:
        parser.error("expected the manims-studio companion wheel")
    if len(versions) != 1:
        parser.error(f"wheel versions disagree: {sorted(versions)}")
    graphics = contents["graphics"]
    overlap = graphics & contents.get("studio", set())
    if overlap:
        parser.error(f"both distributions own {sorted(overlap)[:5]}")
    if args.require_pyodide and BROWSER_TAGS - wheels.keys():
        parser.error(f"missing QuickJS wheels for {sorted(BROWSER_TAGS - wheels.keys())}")

    if args.load_native or args.load_gl or args.load_wgpu:
        if "studio" not in wheels:
            parser.error("native checks require both the graphics and Studio wheels")
        # Merge both distributions exactly as pip would. Run outside the checkout,
        # with no requested renderer or helper path inherited from the host.
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith(("MANIMS_", "MANIML_"))}
        with TemporaryDirectory(prefix="manims-wheels-") as directory:
            for kind in ("graphics", "studio"):
                with ZipFile(wheels[kind]) as wheel:
                    wheel.extractall(directory)
            for enabled, program in ((args.load_native, NATIVE_CHECK),
                                     (args.load_gl, GL_CHECK),
                                     (args.load_wgpu, WGPU_CHECK)):
                if enabled:
                    subprocess.run([sys.executable, "-I", "-c", program, directory],
                                   cwd=directory, env=environment, check=True)

    print("wheel contents OK:", *wheels.values())


if __name__ == "__main__":
    main()
