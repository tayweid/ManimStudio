"""Random scenes and plays, drawn by the renderer and by Phase A.

The two share little but the drivers (tests/phase_a), so drawing at random
beside Phase A is how the renderer's faults have been found (DECISIONS.md,
"Shapes share a winding count only where it cannot cancel"). The test draws a
few seconds of it; before a change to how anything is filled lands, draw more
and look into every seed it names:

    MANIMS_TEST_GPU=1 python -m tests.test_reference_sweep 0 500
"""

import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

from manimcanvas import (
    BLUE, LEFT, RED, RIGHT, UP, YELLOW, Annulus, Arc, Arrow, Circle, Dot, DrawBorderThenFill, FadeIn,
    FadeOut, FadeTransform, GrowFromCenter, Indicate, LaggedStart, Polygon, Rectangle, Rotate, Scene, Sector,
    ShowCreation, Square, Star, Text, Transform, TransformMatchingShapes, Triangle, Uncreate, VFadeIn, VGroup,
    VMobject, Write,
)
from manimcanvas.web.geometry import parse_geometry_message
from tests.phase_a import GeometryCache, serialize_scene

FRAMES, RESOLUTION = 5, (400, 225)


def _shape(rng):
    """One shape somewhere on screen; some cross themselves, and most share
    a colour, since opaque shapes of one colour share a winding count."""
    size = rng.uniform(.5, 2)
    corners = [[*point, 0] for point in rng.uniform(-size, size, (int(rng.integers(4, 9)), 2))]
    text = "".join(rng.choice(list("ab08&@gQ%iB"), int(rng.integers(1, 5))))
    kinds = {
        "dot": lambda: Dot(radius=.5 * size), "circle": lambda: Circle(radius=size),
        "annulus": lambda: Annulus(inner_radius=size * rng.uniform(.2, .9), outer_radius=size),
        "square": lambda: Square(side_length=2 * size), "star": lambda: Star(int(rng.integers(4, 8)), outer_radius=size),
        "rectangle": lambda: Rectangle(width=2 * size, height=size), "triangle": lambda: Triangle().scale(size),
        "arc": lambda: Arc(radius=size, angle=rng.uniform(1, 6)), "arrow": lambda: Arrow(LEFT * size, RIGHT * size),
        "sector": lambda: Sector(radius=size, angle=rng.uniform(1, 5)), "text": lambda: Text(text, font_size=60 * size),
        "open": lambda: VMobject().set_points_as_corners(corners[:3]), "polygon": lambda: Polygon(*corners),
        "loop": lambda: VMobject().set_points_smoothly([*corners[:6], corners[0]]),
    }
    shape = kinds[rng.choice([*kinds, "polygon", "loop"])]().shift([rng.uniform(-3, 3), rng.uniform(-1.8, 1.8), 0])
    if rng.random() < .3:
        shape.rotate(rng.uniform(0, 6))
    colour = str(rng.choice([BLUE, BLUE, RED]))
    shape.set_fill(colour, float(rng.choice([1, 1, 1, .5])))
    shape.set_stroke(YELLOW if rng.random() < .3 else colour, float(rng.choice([0, 0, 4, 10])),
                     float(rng.choice([1, 1, .4])))
    if rng.random() < .1:
        shape.set_fill([RED, YELLOW, BLUE])
    if rng.random() < .25:
        shape.set_fill(border_width=float(rng.choice([1, 4])))
    if rng.random() < .2:
        shape.set_z_index(int(rng.integers(-1, 2)))
    if rng.random() < .15:
        shape.set_stroke(behind=True)
    return shape


def _play(rng, scene, shapes):
    """The animations of one play over the shapes on screen."""
    shape, other = shapes[int(rng.integers(len(shapes)))], _shape(rng)
    drift = lambda: [rng.uniform(-1, 1), rng.uniform(-1, 1), 0]
    arriving = {
        "create": lambda: [ShowCreation(shape)], "write": lambda: [Write(shape)],
        "draw": lambda: [DrawBorderThenFill(shape)], "fade in": lambda: [FadeIn(shape, shift=.5 * UP, scale=.3)],
        "vfade in": lambda: [VFadeIn(shape)], "grow": lambda: [GrowFromCenter(shape)],
    }
    plays = {
        **arriving, "fade out": lambda: [FadeOut(shape, shift=RIGHT)], "transform": lambda: [Transform(shape, other)],
        "arc": lambda: [Transform(shape, other, path_arc=rng.uniform(.5, 3))],
        "fade transform": lambda: [FadeTransform(shape, other)], "uncreate": lambda: [Uncreate(shape)],
        "indicate": lambda: [Indicate(shape)], "rotate": lambda: [Rotate(shape, rng.uniform(1, 5))],
        "matching": lambda: [TransformMatchingShapes(shape, other)],
        "animate": lambda: [shape.animate.scale(.4).set_opacity(.5)],
        "two": lambda: [ShowCreation(shape), shape.animate.shift(UP)],
        "lagged": lambda: [LaggedStart(*[each.animate.shift(drift()) for each in shapes], lag_ratio=.3)],
        "group": lambda: [Transform(VGroup(*shapes), VGroup(*[each.copy().shift(drift()) for each in shapes][::-1]))],
    }
    name = str(rng.choice(list(plays)))
    if name in arriving:
        scene.remove(shape)
    return name, plays[name]()


class _Recorder:
    """The scene's viewer: every frame it would show, as ``renderer``'s."""

    is_web_viewer = True

    def __init__(self, scene, renderer, driver):
        self.scene, self.renderer, self.driver = scene, renderer, driver
        self.cache, self.frames = GeometryCache(), []

    begin_animation = end_animation = lambda self: None

    def can_skip_native_capture(self):
        return True

    def on_frame_rendered(self):
        message = serialize_scene(self.scene, self.cache, renderer=self.renderer)
        self.frames.append(np.asarray(self.driver.render(*parse_geometry_message(message)), dtype=int))


def draw(seed, renderer, driver):
    """The name of scene ``seed``'s play and its frames, a still at either end."""
    rng = np.random.default_rng(seed)
    with patch.dict(os.environ, MANIMS_PROGRAMS="off" if renderer == "phase_a" else "gpu"):
        scene = Scene(camera_config=dict(resolution=RESOLUTION, fps=FRAMES))
        scene._find_animation_anchor = lambda: (None, None)  # no checkpoints
        recorder = scene._web_viewer = _Recorder(scene, renderer, driver)
        shapes = [_shape(rng) for _ in range(int(rng.integers(1, 6)))]
        scene.add(*shapes)
        scene.update_frame(force_draw=True)
        name, animations = _play(rng, scene, shapes)
        scene.play(*animations, run_time=1)
        scene.update_frame(force_draw=True)
    return name, recorder.frames


def differing(frame, expected):
    """How many pixels differ with their whole neighbourhood: an edge a
    fraction of a pixel away leaves none, a missing or extra region many."""
    off = np.abs(frame - expected).max(axis=2) > 24
    inside = np.ones(np.subtract(off.shape, 2), dtype=bool)
    for dy in range(3):
        for dx in range(3):
            inside &= off[dy:off.shape[0] - 2 + dy, dx:off.shape[1] - 2 + dx]
    return int(inside.sum())


def compare(seed, driver):
    """The play's name and, frame by frame, how far the two are apart."""
    name, frames = draw(seed, "triangles", driver)
    _, expected = draw(seed, "phase_a", driver)
    assert len(frames) == len(expected) >= FRAMES, (seed, len(frames), len(expected))
    return name, [differing(frame, reference) for frame, reference in zip(frames, expected)]


@unittest.skipUnless(os.environ.get("MANIMS_TEST_GPU") == "1", "GPU image comparison not requested")
class ReferenceSweep(unittest.TestCase):
    def test_random_plays_draw_as_phase_a_draws_them(self):
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        driver = WgpuRenderer()
        self.addCleanup(driver.close)
        # 70 and 161 are the first two whose shapes cancelled each other's
        # winding counts until 2026-12-24.
        for seed in (*range(30), 70, 161):
            with self.subTest(seed):
                name, apart = compare(seed, driver)
                self.assertEqual(max(apart), 0, (name, apart))


if __name__ == "__main__":
    from manimcanvas.web.wgpu_renderer import WgpuRenderer
    first, last = map(int, sys.argv[1:3])
    driver, found = WgpuRenderer(), 0
    for seed in range(first, last):
        try:
            name, apart = compare(seed, driver)
        except Exception as error:
            name, apart = f"{type(error).__name__}: {error}", [-1]
        if any(apart):
            found += 1
            print(seed, name, apart, flush=True)
    driver.close()
    print(f"{found} of {last - first} differ")
