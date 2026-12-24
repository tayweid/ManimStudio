"""Phase A, the renderer the package drew with before Phase B, as a reference.

It turned each filled path into a triangle mesh on the CPU (Lyon,
tools/lyon_fill) where the package has the GPU fill the path's own curves, so
the two share little but the drivers that draw them, and a picture they agree
on is right for two reasons. It left the package on 2026-12-24 (DECISIONS.md,
"Phase A is the tests'") and stays here for that comparison: serialize_scene
takes the name "phase_a" the package's serializer once knew and hands every
other renderer to the package, so a test or a benchmark draws either from one
call and one cache.

It is a reference for pictures and bytes, not for time: it prepares the whole
frame, every frame, without the draws the package keeps across frames.

Its imports are relative because unittest, told to look for tests in tests/
itself (CI's basic install), imports every package there under its own name.
"""

import os
import unittest

from manimcanvas.web import geometry as package
from .generated_geometry import serialize_generated_frame
from .triangle_geometry import LyonFillTessellator
from .triangle_scene import TriangleMeshCache, prepare_triangle_frame


RENDERERS = ("phase_a", *package.RENDERERS)

# For a test that draws the reference's fill meshes.
requires_lyon = unittest.skipUnless(os.environ.get("MANIMS_LYON_LIBRARY"),
                                    "the Lyon helper is not built (python tools/lyon_fill/build.py)")


class GeometryCache(package.GeometryCache):
    """The package's cache of what a receiver holds, with Phase A's meshes."""

    def __init__(self):
        super().__init__()
        self.phase_a_tessellator = None
        self.phase_a_meshes = None
        self.phase_a_borders = None


def serialize_scene(scene, cache=None, *, renderer=None):
    """``scene`` as Phase A's message where ``renderer`` is "phase_a", and as
    the package's own serializer writes it under any other name.

    MANIMS_BORDER_GENERATOR=cpu expands Phase A's fill borders on the CPU, by
    emit_border_triangles, where the drivers' border stage makes them."""
    if renderer != "phase_a":
        return package.serialize_scene(scene, cache, renderer=renderer)
    borders = os.environ.get("MANIMS_BORDER_GENERATOR", "gpu")
    if borders not in ("cpu", "gpu"):
        raise ValueError("MANIMS_BORDER_GENERATOR must be 'cpu' or 'gpu'")
    state = cache if cache is not None else GeometryCache()
    if state.renderer != "phase_a" or state.phase_a_borders != borders:
        state.reset()
        state.renderer, state.phase_a_borders = "phase_a", borders
        # The package's draws kept across frames must see every frame.
        state.retained_frame = None
        if state.phase_a_meshes is not None:
            state.phase_a_meshes.gpu_border_cache.clear()
    if state.phase_a_meshes is None:
        state.phase_a_tessellator = LyonFillTessellator(lazy=True)
        state.phase_a_meshes = TriangleMeshCache()
    # The package's stages, by its name for them, so a harness reads both alike.
    with package.performance.stage("geometry.triangle_prepare"):
        frame = prepare_triangle_frame(scene, state.phase_a_tessellator, mesh_cache=state.phase_a_meshes,
                                       fill_borders=True, gpu_borders=borders == "gpu")
        frame.samples = 4
        frame.supersample = 2
    with package.performance.stage("geometry.triangle_encode"):
        return serialize_generated_frame(frame, scene.camera.uniforms, cache)
