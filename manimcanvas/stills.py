"""Mobjects drawn as a still picture, with no scene and no renderer.

    svg = to_svg(axes, dots)          # SVG text
    save_svg("figure.svg", plot)      # or plot.save("figure.svg")
    plot.save("figure.svg", light=True)   # the same, for a white page

A VMobject's points are quadratic Béziers stored anchor, handle, anchor,
which is SVG's ``Q`` path command one for one, so a flat figure needs
neither the GPU renderer nor the Lyon helper to be drawn
(docs/plot_package_plan.md). The picture is held to the renderer's by
tests/test_stills.py.

This module imports only the object layer (mobjects, constants, numpy),
never the scene, the camera or anything under manimcanvas.web: it is what a
later install without the renderer would draw with, and
tests/test_stills.py keeps its imports to that.
"""

from __future__ import annotations

from functools import lru_cache
from xml.sax.saxutils import escape

import numpy as np

# The renderer's own conversion from a stroke width to frame units
# (STROKE_WIDTH_CONVERSION in web/static/wgsl/stroke.wgsl): a still and
# the viewer agree on line weight because both use it.
STROKE_WIDTH_CONVERSION = 0.01

# What a frame unit is on a page, where the SVG gives its size in pixels
PIXELS_PER_UNIT = 100.0

DEFAULT_PADDING = 0.25

# The lightest ground the pictures are drawn on (the default config's is
# #1a1a1a, a plot's rings and halos are cut in #212121)
GROUND = 0x21 / 255

# A background nobody named: clear, or the page itself with light=True
_UNSET = object()

JOINS = {"auto": "miter", "miter": "miter", "bevel": "bevel", "no_joint": "bevel"}


class StillError(Exception):
    """Raised for a mobject a flat still cannot draw."""


def _number(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _hex(rgb) -> str:
    r, g, b = (int(round(float(np.clip(c, 0.0, 1.0)) * 255)) for c in rgb[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


@lru_cache(maxsize=4096)
def _on_white(color: str) -> str:
    """This colour as the print stills move it for a white page
    (utils/print_colors.py), but for the ground's own.

    A ring or a plate in the ground's colour is there to cut one mark
    from another and is not itself seen, so on a white page it is the
    page. The print rule turns a grey over by its lightness, which makes
    white of black alone: #212121 comes out a mid grey, and every ring an
    outline.
    """
    from manimcanvas.utils.print_colors import map_colors

    rgb = np.array([int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    if rgb.max() <= GROUND:
        return "#ffffff"
    return _hex(map_colors(rgb[None])[0])


def _light_hex(rgb) -> str:
    # By way of the eight bits the picture would hold, as the print stills
    # map a pixel, so that the two agree and a colour is worked out once
    return _on_white(_hex(rgb))


def _flat(points: np.ndarray, mobject) -> np.ndarray:
    if len(points) and np.abs(points[:, 2]).max() > 1e-6:
        raise StillError(
            f"{type(mobject).__name__} is not flat: a still draws the "
            f"z = 0 plane, and 3D needs the renderer")
    return points


def _path_data(mobject) -> str:
    """The SVG path of a VMobject: one subpath per manim subpath."""
    parts = []
    for subpath in mobject.get_subpaths():
        subpath = _flat(np.asarray(subpath, dtype=float), mobject)
        if len(subpath) < 3:
            continue
        x, y = subpath[:, 0], -subpath[:, 1]
        commands = [f"M{_number(x[0])} {_number(y[0])}"]
        for i in range(1, len(subpath) - 1, 2):
            commands.append(
                f"Q{_number(x[i])} {_number(y[i])} "
                f"{_number(x[i + 1])} {_number(y[i + 1])}")
        if np.allclose(subpath[0], subpath[-1], atol=1e-6):
            commands.append("Z")
        parts.append("".join(commands))
    return "".join(parts)


def _vmobject_element(mobject, ink) -> str | None:
    data = _path_data(mobject)
    if not data:
        return None
    attributes = [f'd="{data}"']

    fill_rgba = np.asarray(mobject.data["fill_rgba"][0], dtype=float)
    if fill_rgba[3] > 0:
        attributes.append(f'fill="{ink(fill_rgba)}"')
        if fill_rgba[3] < 1:
            attributes.append(f'fill-opacity="{_number(fill_rgba[3])}"')
    else:
        attributes.append('fill="none"')

    stroke_rgba = np.asarray(mobject.data["stroke_rgba"][0], dtype=float)
    width = float(np.max(mobject.data["stroke_width"])) * STROKE_WIDTH_CONVERSION
    if width > 0 and stroke_rgba[3] > 0:
        attributes.append(f'stroke="{ink(stroke_rgba)}"')
        attributes.append(f'stroke-width="{_number(width)}"')
        if stroke_rgba[3] < 1:
            attributes.append(f'stroke-opacity="{_number(stroke_rgba[3])}"')
        join = JOINS.get(getattr(mobject, "joint_type", "auto"), "miter")
        attributes.append(f'stroke-linejoin="{join}"')
        if getattr(mobject, "stroke_behind", False):
            attributes.append('paint-order="stroke"')
    elif fill_rgba[3] <= 0:
        return None   # nothing of it shows
    return f'<path {" ".join(attributes)}/>'


def _dot_cloud_elements(mobject, ink) -> list[str]:
    points = _flat(np.asarray(mobject.get_points(), dtype=float), mobject)
    radii = np.asarray(mobject.data["radius"], dtype=float).reshape(-1)
    rgbas = np.asarray(mobject.data["rgba"], dtype=float)
    elements = []
    for point, radius, rgba in zip(points, radii, rgbas):
        if rgba[3] <= 0 or radius <= 0:
            continue
        opacity = "" if rgba[3] >= 1 else f' fill-opacity="{_number(rgba[3])}"'
        elements.append(
            f'<circle cx="{_number(point[0])}" cy="{_number(-point[1])}" '
            f'r="{_number(radius)}" fill="{ink(rgba)}"{opacity}/>')
    return elements


def _elements(mobject, ink=_hex) -> list[str]:
    """The SVG elements of one mobject, its colours written by `ink`."""
    from manimcanvas.mobject.types.dot_cloud import DotCloud
    from manimcanvas.mobject.types.vectorized_mobject import VMobject

    if isinstance(mobject, VMobject):
        element = _vmobject_element(mobject, ink)
        return [element] if element else []
    if isinstance(mobject, DotCloud):
        return _dot_cloud_elements(mobject, ink)
    raise StillError(
        f"a still cannot draw {type(mobject).__name__} yet: it draws "
        f"VMobjects and dot clouds")


def _drawn(mobjects) -> list:
    """The family members that hold points, in the renderer's order:
    top-level mobjects stably sorted by z_index, and each one's family
    stably sorted by z_index within it (utils/family_ops.py)."""
    members = []
    for top in sorted(mobjects, key=lambda m: m.z_index):
        family = [m for m in top.get_family() if m.has_points()]
        members.extend(sorted(family, key=lambda m: m.z_index))
    return members


def _bounds(members, padding: float):
    lows, highs = [], []
    for member in members:
        points = np.asarray(member.get_points(), dtype=float)
        # A stroke reaches half its width past its points, and a dot its radius
        reach = 0.0
        names = member.data.dtype.names
        if "stroke_width" in names:
            reach = 0.5 * float(np.max(member.data["stroke_width"])) * STROKE_WIDTH_CONVERSION
        elif "radius" in names:
            reach = float(np.max(member.data["radius"]))
        lows.append(points[:, :2].min(axis=0) - reach)
        highs.append(points[:, :2].max(axis=0) + reach)
    low = np.min(lows, axis=0) - padding
    high = np.max(highs, axis=0) + padding
    return low, high


def to_svg(*mobjects, frame=None, padding: float = DEFAULT_PADDING,
           background=_UNSET, light: bool = False,
           title: str | None = None, description: str | None = None) -> str:
    """SVG text for these mobjects.

    The picture is cropped to what is drawn, `padding` frame units round
    it. `frame=(width, height)` draws that frame about the origin
    instead, as a scene's camera sees it (the default frame is
    FRAME_WIDTH by FRAME_HEIGHT). `background` is a colour to fill the
    picture with; left out, the picture is clear. `title` and
    `description` become the SVG's own, which is what a screen reader
    reads for the figure.

    `light=True` draws it for a white page. Mobjects are coloured for a
    dark ground, so each colour is moved by the print stills' rule
    (utils/print_colors.py: a grey turns over, a colour keeps its hue and
    is darkened until it reads on white; opacity is as it was), what is
    drawn in the ground's own colour becomes white, and the background
    left out is white. A background that is given is the page's own
    colour, used as it is; None is a clear one.
    """
    if background is _UNSET:
        background = "#ffffff" if light else None
    members = _drawn(mobjects)
    if frame is not None:
        width, height = (float(v) for v in frame)
        low = np.array([-width / 2, -height / 2])
        high = -low
    elif members:
        low, high = _bounds(members, padding)
    else:
        low, high = np.zeros(2), np.ones(2)
    width, height = high - low
    view = f"{_number(low[0])} {_number(-high[1])} {_number(width)} {_number(height)}"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}" '
        f'width="{_number(width * PIXELS_PER_UNIT)}" '
        f'height="{_number(height * PIXELS_PER_UNIT)}" role="img">'
    ]
    if title:
        lines.append(f"<title>{escape(title)}</title>")
    if description:
        lines.append(f"<desc>{escape(description)}</desc>")
    if background is not None:
        from manimcanvas.utils.color import color_to_rgb

        lines.append(
            f'<rect x="{_number(low[0])}" y="{_number(-high[1])}" '
            f'width="{_number(width)}" height="{_number(height)}" '
            f'fill="{_hex(color_to_rgb(background))}"/>')
    for member in members:
        lines.extend(_elements(member, _light_hex if light else _hex))
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def save_svg(path, *mobjects, **options) -> str:
    """Write these mobjects to `path` as an SVG file; returns the path."""
    path = str(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(to_svg(*mobjects, **options))
    return path
