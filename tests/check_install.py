"""Smoke-test an installed distribution, always with python -I outside the checkout."""

import argparse
from importlib import metadata, util
from pathlib import Path
import sys
from xml.etree import ElementTree

import manims as m


def drawing():
    data = {
        "years": [10, 12, 13, 14, 15, 16, 18, 20],
        "wage": [14, 17, 19, 18, 21, 20, 22, 28],
    }
    figure = m.plot(m.lm("wage ~ years", data))
    slope = r"\hat{\beta}_1"
    equation = m.MathTex(
        r"\hat{y}_i = \hat{\beta}_0 + \hat{\beta}_1 x_i", isolate=slope,
    )
    equation.get_part_by_tex(slope).set_color(m.YELLOW)
    assert len(equation.get_part_by_tex(slope)) == 3
    for obj in [figure, equation, m.Text("Wages"), m.ImplicitFunction(lambda x, y: x*x + y*y - 1)]:
        svg = obj._repr_svg_()
        assert ElementTree.fromstring(svg).tag.endswith("svg")
        assert "<path" in svg and "<text" not in svg
    return figure


def graphics():
    assert not m._HAS_STUDIO
    assert not set(m._ANIMATION).intersection(m.__all__)
    exports = {}
    exec("from manims import *", exports)
    assert exports["plot"] is m.plot
    assert "quickjs" not in sys.modules
    assert not metadata.distribution("manims").entry_points
    for module in ("animation", "scene", "web", "rendering", "camera", "compatibility"):
        assert util.find_spec(f"manims.{module}") is None, module
    figure = drawing()
    assert "quickjs" in sys.modules
    for operation in (lambda: figure.line.animate, m.Circle().get_triangulation, m.Circle3D):
        try:
            operation()
        except ImportError as exc:
            assert "manims[studio]" in str(exc)
        else:
            raise AssertionError(f"Studio operation succeeded in graphics install: {operation}")
    assert figure.line.target is None
    for module in ("manimpango", "wgpu", "mapbox_earcut", "pydub", "websockets", "matplotlib"):
        assert util.find_spec(module) is None, module


def studio():
    import maniml
    from manims.animation import Scene, Write

    assert m._HAS_STUDIO and maniml is m
    assert Scene is m.Scene and Write is m.Write
    assert metadata.version("manims") == metadata.version("manims-studio")
    assert {e.name for e in metadata.distribution("manims-studio").entry_points} == {"manims", "maniml"}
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
    (studio if args.studio else graphics)()
    print("Installed package OK", m.__file__)
