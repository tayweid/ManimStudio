"""Smoke-test an installed manimstudio, always with python -I outside the checkout.

Without a flag: the basic install (`pip install manimstudio`), which must import
everything and draw stills with none of the animation dependencies present.
--studio: the same package with the animation extra, which must run a scene.
"""

import argparse
from importlib import metadata, util
from pathlib import Path
import sys
from xml.etree import ElementTree

import manimstudio as m

STUDIO_MODULES = ("manimpango", "wgpu", "mapbox_earcut", "pydub", "websockets")


def is_svg(obj):
    svg = obj._repr_svg_()
    assert ElementTree.fromstring(svg).tag.endswith("svg")
    assert "<path" in svg and "<text" not in svg


def drawing():
    data = {
        "years": [10, 12, 13, 14, 15, 16, 18, 20],
        "wage": [14, 17, 19, 18, 21, 20, 22, 28],
    }
    figure = m.plot(m.lm("wage ~ years", data))
    for obj in [figure, m.Text("Wages"), m.ImplicitFunction(lambda x, y: x*x + y*y - 1)]:
        is_svg(obj)
    slope = r"\hat{\beta}_1"
    source = r"\hat{y}_i = \hat{\beta}_0 + \hat{\beta}_1 x_i"
    equation = m.MathTex(source, isolate=slope)
    equation.get_part_by_tex(slope).set_color(m.YELLOW)
    assert len(equation.get_part_by_tex(slope)) == 3
    is_svg(equation)
    try:
        m.MathTex(r"\notacommand x")
    except ValueError as exc:
        assert "portable LaTeX" in str(exc)
    else:
        raise AssertionError("an unknown command drew")
    return figure


def everything_resolves():
    exports = {}
    exec("from manimstudio import *", exports)
    assert exports["plot"] is m.plot and exports["Scene"] is m.Scene
    assert not set(m.__all__) - exports.keys()
    assert {e.name for e in metadata.distribution("manimstudio").entry_points} == {"manimstudio"}


def basic():
    for module in STUDIO_MODULES + ("matplotlib",):
        assert util.find_spec(module) is None, module
    everything_resolves()
    assert "quickjs" not in sys.modules
    figure = drawing()
    # Equations ran in QuickJS, or in the page's own engine in browser Python.
    assert ("quickjs" in sys.modules) != (sys.platform == "emscripten")
    # Describing a change needs no graphics device, and neither does a
    # scene that draws nothing.
    from manimstudio.animation import Scene
    scene = Scene(window=None)
    scene.skip_animations = True
    scene.add(figure)
    scene.play(figure.line.animate.set_color(m.RED), run_time=0.05)
    assert figure.line.get_color() == m.RED
    # What the extra adds is asked for where it is used, by name.
    for operation in (m.Circle().get_triangulation, m.Circle3D):
        try:
            operation()
        except ImportError as exc:
            assert "manimstudio[animation]" in str(exc)
        else:
            raise AssertionError(f"{operation} ran without the animation extra")
    assert not [module for module in STUDIO_MODULES if module in sys.modules]


def studio():
    from manimstudio.animation import Scene, Write
    from manimstudio.web.triangle_geometry import LyonFillTessellator

    assert Scene is m.Scene and Write is m.Write
    for module in STUDIO_MODULES:
        assert util.find_spec(module) is not None, module
    everything_resolves()
    assert LyonFillTessellator(lazy=True).library_path is None  # none ships
    assert len(m.Circle().get_triangulation())
    with m.portable_text():
        figure = drawing()
    scene = Scene(window=None)
    try:
        scene.skip_animations = True
        scene.add(figure)
        scene.play(figure.line.animate.set_color(m.RED), run_time=0.05)
        assert figure.line.get_color() == m.RED
        assert figure in scene.get_state().mobjects
    finally:
        scene.camera.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio", action="store_true")
    args = parser.parse_args()
    assert Path(m.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), m.__file__
    if args.studio:
        studio()
    else:
        basic()
    print("Installed package OK", m.__file__)
