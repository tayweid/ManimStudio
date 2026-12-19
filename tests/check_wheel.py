"""Validate the contents and core metadata of a built manims wheel."""

from __future__ import annotations

import sys
import os
import subprocess
from email.parser import Parser
from glob import glob
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

# The frontend ships inside the wheel: that is what makes engine/UI skew
# impossible, so a wheel missing any of it is broken rather than merely thin.
REQUIRED_ASSETS = {
    "maniml/__init__.py",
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
    "manims/utils/safe_text_cache.py",
}
REQUIRED_ASSETS.update(
    f"manims/web/static/winding_wgsl/{name}.wgsl"
    for name in ("common", "fill", "blit", "composite", "stroke",
                 "surface", "image", "texsurface", "dot")
)
REQUIRED_ASSETS.update(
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
REQUIRED_ASSETS.update(
    f"manims/rendering/shaders/{name}.glsl"
    for name in ("simple_vert", "inserts/get_xyz_to_uv", "inserts/get_unit_normal",
                 "inserts/finalize_color", "inserts/complex_functions",
                 "inserts/emit_gl_Position")
)
REQUIRED_LICENSES = {"LICENSE", "LICENSE.community", "THIRD_PARTY_LICENSES.txt",
                     "RUST_STANDARD_LIBRARY_LICENSES.html"}
RETIRED_ASSETS = {
    "manims/web/static/gl.js",
    # The login agent and the installable page, retired 2026-10-01: a build/
    # tree setuptools reuses could ship them again.
    "manims/agent.py",
    "manims/web/static/manifest.webmanifest",
}
RETIRED_PREFIXES = ("manims/web/static/glsl/",)


def check_wheel(path: Path) -> None:
    if path.suffix != ".whl" or not path.is_file():
        raise SystemExit(f"not a wheel: {path}")

    with ZipFile(path) as wheel:
        names = set(wheel.namelist())
        missing = sorted(REQUIRED_ASSETS - names)
        if missing:
            raise SystemExit(f"wheel is missing packaged assets: {missing}")
        native_helpers = [name for name in names
                          if name.startswith("manims/web/manims_lyon_fill")
                          and name.endswith((".so", ".pyd", ".dylib"))]
        if len(native_helpers) != 1:
            raise SystemExit("wheel must contain exactly one packaged Lyon helper")
        retired = sorted(
            name for name in names
            if name in RETIRED_ASSETS or name.startswith(RETIRED_PREFIXES)
        )
        if retired:
            raise SystemExit(f"wheel contains retired assets: {retired[:5]}")
        leaked = sorted(
            name for name in names if name.startswith(("tests/", "example_scenes/"))
        )
        if leaked:
            raise SystemExit(f"wheel contains development files: {leaked[:5]}")
        licenses = {Path(name).name for name in names if ".dist-info/licenses/" in name}
        missing_licenses = sorted(REQUIRED_LICENSES - licenses)
        if missing_licenses:
            raise SystemExit(f"wheel is missing license notices: {missing_licenses}")
        metadata_names = [
            name for name in names if name.endswith(".dist-info/METADATA")
        ]
        if len(metadata_names) != 1:
            raise SystemExit("wheel must contain exactly one METADATA file")
        metadata = Parser().parsestr(wheel.read(metadata_names[0]).decode("utf-8"))

    if metadata["Name"] != "manims":
        raise SystemExit(f"unexpected package name: {metadata['Name']}")
    if metadata["Requires-Python"] != ">=3.11":
        raise SystemExit(
            f"unexpected Python requirement: {metadata['Requires-Python']}"
        )
    if sorted(metadata.get_all("Provides-Extra") or []) != ["gl", "webgpu"]:
        raise SystemExit(
            f"unexpected public extras: {metadata.get_all('Provides-Extra')}"
        )

    dependencies = [value.lower() for value in metadata.get_all("Requires-Dist", [])]
    for required in ("audioop-lts", "pydub", "websockets", "wgpu", "fonttools", "quickjs-ng"):
        if not any(value.startswith(required) for value in dependencies):
            raise SystemExit(f"wheel is missing dependency metadata for {required}")
    # The trim (2026-09-30): nothing the app's window never uses, and
    # nothing that pulls in a package the size of the rest.
    for gone in ("scipy", "matplotlib", "screeninfo", "rich", "tqdm", "ziamath"):
        if any(value.startswith(gone) for value in dependencies):
            raise SystemExit(f"wheel still depends on {gone}")
    for extra in ("moderngl", "pyopengl"):
        if not any(value.startswith(extra) and 'extra == "gl"' in value for value in dependencies):
            raise SystemExit(f"wheel is missing {extra} under the gl extra")
    if any(value.startswith("diskcache") for value in dependencies):
        raise SystemExit("wheel still depends on unsafe pickle cache diskcache")


def check_native_loader(path: Path) -> None:
    """Run the extracted adapter/helper, never this checkout or an env override.

    This optional smoke test requires a wheel built for the executing host and
    NumPy in the interpreter's environment. It performs no install or rebuild.
    """
    with TemporaryDirectory(prefix="manims-wheel-native-") as directory:
        with ZipFile(path) as wheel:
            for name in wheel.namelist():
                if name == "manims/web/triangle_geometry.py" or (
                    name.startswith("manims/web/manims_lyon_fill")
                    and name.endswith((".so", ".pyd", ".dylib"))
                ):
                    wheel.extract(name, directory)
        module = Path(directory) / "manims/web/triangle_geometry.py"
        # -I removes cwd/PYTHONPATH imports. Loading this single module by its
        # extracted filename also avoids the installed manims package entirely.
        program = r'''
import importlib.util
import pathlib
import sys
import numpy as np
spec = importlib.util.spec_from_file_location("wheel_triangle_geometry", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
tessellator = module.LyonFillTessellator()
assert pathlib.Path(tessellator.library_path).parent == pathlib.Path(sys.argv[1]).resolve().parent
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
        environment = os.environ.copy()
        environment.pop("MANIMS_LYON_LIBRARY", None)
        subprocess.run([sys.executable, "-I", "-c", program, str(module)],
                       cwd=directory, env=environment, check=True)


def check_native_gl(path: Path) -> None:
    """Capture with packaged GL from an extracted wheel, with tests unavailable."""
    with TemporaryDirectory(prefix="manims-wheel-gl-") as directory:
        with ZipFile(path) as wheel:
            wheel.extractall(directory)
        program = r'''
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
        environment = os.environ.copy()
        environment.pop("MANIMS_LYON_LIBRARY", None)
        subprocess.run([sys.executable, "-I", "-c", program, directory],
                       cwd=directory, env=environment, check=True)


def check_native_wgpu(path: Path) -> None:
    """Check default Phase B pixels and Phase A GPU/CPU border parity in the wheel."""
    with TemporaryDirectory(prefix="manims-wheel-wgpu-") as directory:
        with ZipFile(path) as wheel:
            wheel.extractall(directory)
        program = r'''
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
        # Test the shipped defaults even when a developer has set overrides
        # under the current or legacy prefix (translated at import time).
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith(("MANIMS_", "MANIML_"))}
        subprocess.run([sys.executable, "-I", "-c", program, directory],
                       cwd=directory, env=environment, check=True)


if __name__ == "__main__":
    load_native = "--load-native" in sys.argv[1:]
    load_gl = "--load-gl" in sys.argv[1:]
    load_wgpu = "--load-wgpu" in sys.argv[1:]
    patterns = [argument for argument in sys.argv[1:]
                if argument not in ("--load-native", "--load-gl", "--load-wgpu")]
    candidates = [Path(path) for pattern in patterns for path in glob(pattern)]
    if not patterns:
        candidates = list(Path("dist").glob("*.whl"))
    if len(candidates) != 1:
        raise SystemExit("expected exactly one wheel: check_wheel.py [--load-native] [--load-gl] [--load-wgpu] [PATH_TO_WHEEL]")
    check_wheel(candidates[0])
    if load_native:
        check_native_loader(candidates[0])
    if load_gl:
        check_native_gl(candidates[0])
    if load_wgpu:
        check_native_wgpu(candidates[0])
    print(f"wheel contents OK: {candidates[0]}")
