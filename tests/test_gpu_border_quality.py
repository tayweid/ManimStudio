"""Fill borders the GPU expands against the strips the CPU does, in pictures of
real source scenes: under Phase A's meshes (tests/phase_a), and as the engine
draws them, with the fill made from the same curves."""

import os
import unittest
from unittest.mock import patch

import numpy as np

from manimcanvas.mobject.geometry import Annulus
from manimcanvas.web.geometry import GeometryCache, parse_geometry_message, serialize_scene
from tests.phase_a.generated_geometry import serialize_generated_frame
from tests.phase_a.triangle_geometry import LyonFillTessellator
from tests.phase_a.triangle_scene import TriangleMeshCache, prepare_triangle_frame
from tests.renderer_fixtures import build_scene, closed_contours
from tests.renderer_quality_fixtures import build_quality_frame, _source_digest


@unittest.skipUnless(os.environ.get("MANIMS_TEST_GPU") == "1", "GPU image comparison not requested")
class GpuBorderQuality(unittest.TestCase):
    def phase_a(self, scene, **options):
        frame = prepare_triangle_frame(scene, LyonFillTessellator(), mesh_cache=TriangleMeshCache(),
                                       fill_borders=True, **options)
        frame.samples, frame.supersample = 4, 2
        return serialize_generated_frame(frame, scene.camera.uniforms, GeometryCache())

    def compare(self, *serializers):
        """Hold the two serializers' pictures of every quality scene together."""
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        drivers = (WgpuRenderer(), WgpuRenderer())
        try:
            for content in ("tex", "perspective", "hairlines", "border"):
                for view in ("normal", "zoom"):
                    with self.subTest(content=content, view=view):
                        quality = build_quality_frame(content, view, border_policy="production_default")
                        scene = quality.scene
                        source = _source_digest(scene.mobjects)
                        images = []
                        for serialize, driver in zip(serializers, drivers):
                            header, payload = parse_geometry_message(serialize(scene))
                            images.append(np.asarray(driver.render(header, payload), dtype=int))
                            self.assertEqual(_source_digest(scene.mobjects), source)
                        difference = np.abs(images[0] - images[1])
                        # Devices may move a float32 edge across one of sixteen
                        # final AA samples. Bound that quantum and the affected
                        # fraction within each ROI.
                        self.assertLessEqual(difference.max(), 17)
                        for roi in quality.rois:
                            left, top, right, bottom = roi.box
                            error = difference[top:bottom, left:right]
                            self.assertLessEqual(np.any(error != 0, axis=2).mean(), .002)
        finally:
            for driver in drivers:
                driver.close()

    def test_real_text_perspective_hairlines_and_translucent_borders(self):
        # Over one mesh. The local Metal run is pixel-exact for all eight.
        self.compare(lambda scene: self.phase_a(scene, gpu_borders=False),
                     lambda scene: self.phase_a(scene, gpu_borders=True))

    def test_the_engine_s_fills_and_borders_draw_those_scenes_alike(self):
        # The engine fills from the curves themselves, so the mesh is flattened
        # to a five-hundredth of a pixel to stand for them. At Phase A's own
        # quarter pixel the edges differ by up to 59/255, the mesh's coarseness.
        for source in ("rows", "records"):
            with self.subTest(patch_source=source), patch.dict(os.environ, MANIMS_PATCH_SOURCE=source):
                self.compare(lambda scene: self.phase_a(scene, gpu_borders=False, pixel_tolerance=.002),
                             lambda scene: serialize_scene(scene, GeometryCache(), renderer="triangles"))

    def test_a_translucent_object_paints_each_sample_once(self):
        # A wide border's strips lie over the fill and over each other at a
        # star's points, and nothing they mark is left for the ring around it.
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        style = dict(fill_opacity=.5, stroke_width=0)
        star = closed_contours([(np.cos(turn), np.sin(turn)) for turn in np.arange(5) * .8 * np.pi])
        scene = build_scene(star.set_style(fill_border_width=40, **style),
                            Annulus(inner_radius=1.6, outer_radius=2, **style), resolution=(192, 108))
        scene.camera.background_rgba = [0, 0, 0, 0]
        driver = WgpuRenderer()
        self.addCleanup(driver.close)
        header, payload = parse_geometry_message(serialize_scene(scene, GeometryCache(), renderer="triangles"))
        alpha = np.asarray(driver.render(header, payload), dtype=int)[..., 3]
        self.assertAlmostEqual(alpha.max(), 127.5, delta=.5)


if __name__ == "__main__":
    unittest.main()
