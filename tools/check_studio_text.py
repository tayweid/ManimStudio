"""Check legacy Studio typography before and after a change on the same host.

Use one Python environment, GPU, font installation and TeX distribution.
Run each command from the repository root, with the respective code present.
The reference directory must be new. No platform-specific images go in Git.

    python -m tools.check_studio_text --record /tmp/studio-text-before
    python -m tools.check_studio_text /tmp/studio-text-before

Each run starts with an empty text cache. Check both pixels (including
alpha) and SVG path output, so even subpixel shifts can be detected.
"""

import argparse
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

import manimstudio as m
from manimstudio.camera.camera import Camera
from manimstudio.config import manim_config
from manimstudio.stills import to_svg
from manimstudio.utils.tex_file_writing import get_tex_config


def pictures():
    yield "plain", m.Text("Wages & education  −4.5%  $32.50", font_size=48)
    yield "accent", m.Text("AVATAR office fi  •  Café naïve ñ Å  Ω β σ", font_size=43)
    yield "style", m.Text(
        "Policy effects in 2026", t2c={"effects": m.BLUE},
        t2w={"Policy": "BOLD"}, t2s={"2026": "ITALIC"},
    )
    yield "multi", m.Text("Before tax\nAfter tax  −12.5%", font_size=45, alignment="RIGHT")
    yield "markup", m.MarkupText(
        '<b>Income</b>  <i>after tax</i>  <span color="#7adbd4">r<sup>2</sup></span>'
    )
    yield "tex", m.Tex(r"Income and $\Delta P$ in \textbf{2026}")
    yield "math", m.MathTex(
        r"\hat{y}_i = \beta_0 + \frac{\beta_1 x_i}{\sqrt{n}} + \epsilon_i",
        t2c={r"\beta_1": m.YELLOW},
    )
    data = {"education": [10, 12, 13, 14, 15, 16, 18, 20],
            "wage": [14, 17, 19, 18, 21, 20, 22, 28]}
    yield "plot", m.plot(m.lm("wage ~ education", data))

    # Glyph order can change a Write animation even when the final frame matches.
    line = m.Text("The returns to education", font_size=52)
    animation = m.Write(line)
    animation.begin()
    for percent in (20, 50, 80):
        animation.interpolate(percent / 100)
        yield f"write{percent}", line
    animation.finish()
    yield "write100", line

    # Updating in place and rebuilding the digit list both reuse cached glyphs.
    number = m.DecimalNumber(-3245.50, unit=r"^\circ", include_sign=True)
    yield "decimal", number
    number.set_value(8734.2)
    yield "decimal_update", number
    number.set_value(-1)
    yield "decimal_shorter", number
    yield "integer", m.Integer(3112)
    yield "code", m.Code("wage = 20.45")


def check(camera, reference, record):
    failed = False
    for name, mobject in pictures():
        if record and name == "plain" and "manimpango" not in sys.modules:
            raise RuntimeError("A Studio reference must use ManimPango")
        camera.capture(mobject)
        frame = camera.get_image()
        svg = to_svg(mobject).encode()
        png_path = reference / f"{name}.png"
        svg_path = reference / f"{name}.svg"
        if all(low == high for low, high in frame.getextrema()):
            raise RuntimeError(f"{name} produced an empty frame")
        if record:
            frame.save(png_path)
            svg_path.write_bytes(svg)
            print(f"{name} recorded")
            continue
        with Image.open(png_path) as expected:
            if (expected.size, expected.mode) != (frame.size, frame.mode):
                raise ValueError(f"{name} changed frame dimensions or color mode")
            changed = np.count_nonzero(np.any(np.asarray(frame) != np.asarray(expected), axis=2))
        same_svg = svg_path.read_bytes() == svg
        print(f"{name}  {changed} changed pixels  SVG {'identical' if same_svg else 'changed'}")
        if changed or not same_svg:
            failed = True
    return int(failed)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--record", action="store_true", help="save a new reference")
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print("Using", m.__file__)
    compiler, _ = get_tex_config()
    for tool in (compiler, "dvisvgm"):
        if not shutil.which(tool):
            parser.error(f"Studio comparison requires {tool} on PATH")
    if args.record:
        args.reference.mkdir()
    elif not args.reference.is_dir():
        parser.error("Record a reference directory with --record first")
    with tempfile.TemporaryDirectory() as cache:
        manim_config.directories.cache = cache
        camera = Camera(resolution=(1920, 1080), background_color="#1c1c1c")
        try:
            return check(camera, args.reference, args.record)
        finally:
            camera.release()


if __name__ == "__main__":
    raise SystemExit(main())
