"""What a moving picture costs the renderer's cache, on real TeX: a zoom
reads no glyph again, and a fade sends colour alone. No GPU."""

import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from manimcanvas.utils.safe_text_cache import SafeTextCache
from manimcanvas.web.triangle_scene import LeafCache, prepare_triangle_frame
from tests.renderer_quality_fixtures import (
    QualityFixtureUnavailable, _source_digest, build_quality_frame, quality_sequence, require_tex_tools,
)


class RendererMotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            require_tex_tools()
        except QualityFixtureUnavailable as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cache = patch("manimcanvas.utils.cache._cache", SafeTextCache(
            cls.directory.name, size_limit=10_000_000))
        cache.start()
        cls.addClassCleanup(cache.stop)

    def test_fourfold_zoom_reserves_border_steps_and_reads_no_glyph_again(self):
        for rows in (False, True):
            with self.subTest(rows=rows):
                cache, capacities, zooms, source = LeafCache(), [], [], None
                for quality in quality_sequence("tex", "production_default", "zoom", 9, max_zoom=4.0):
                    frame = prepare_triangle_frame(quality.scene, leaf_cache=cache, patch_rows=rows)
                    draw, = frame.draws
                    if source is None:
                        source, first = _source_digest(quality.scene.mobjects), draw
                    self.assertEqual(_source_digest(quality.scene.mobjects), source)
                    # The counter is cumulative: each glyph was read once, in the first frame.
                    self.assertEqual(frame.cache_stats["gpu_border_source_updates"], len(draw.patch_layout))
                    for field in ("border_sources", "rows", "fill_objects"):
                        self.assertIs(getattr(draw, field), getattr(first, field))
                    capacities.append(draw.border_capacity)
                    zooms.append(quality.metadata["zoom"])
                self.assertEqual((len(zooms), zooms[4]), (9, 4))
                # The reservation grows on the way in and is kept on the way out.
                self.assertGreater(capacities[4], capacities[0])
                self.assertEqual(capacities, sorted(capacities))

    def test_a_fade_sends_paint_and_keeps_every_glyphs_geometry(self):
        scene = build_quality_frame("tex", border_policy="production_default").scene
        moving, cache = scene.mobjects[0], LeafCache()
        opacities = .2 + .8 * np.sin(np.pi * np.linspace(0, 1, 5))**2
        moving.set_fill(opacity=opacities[0])
        points = [(mob, mob.get_points().copy()) for obj in scene.mobjects
                  for mob in obj.get_family() if mob.has_points()]
        fading = sum(mob.has_points() for mob in moving.get_family())
        self.assertLess(fading, len(points))
        previous = prepare_triangle_frame(scene, leaf_cache=cache, patch_rows=True, coalesce=False)
        for opacity in opacities[1:]:
            moving.set_fill(opacity=opacity)
            frame = prepare_triangle_frame(scene, leaf_cache=cache, patch_rows=True, coalesce=False)
            repainted = 0
            for before, after in zip(previous.draws, frame.draws, strict=True):
                ((held, old_paint),), ((geometry, new_paint),) = before.row_parts, after.row_parts
                self.assertIs(geometry, held)
                repainted += not np.array_equal(old_paint, new_paint)
            self.assertEqual(repainted, fading)
            for mob, before in points:
                np.testing.assert_array_equal(mob.get_points(), before)
            previous = frame


class RendererTimingSummary(unittest.TestCase):
    def test_completion_modes_preserve_slow_samples_and_empty_state(self):
        from benchmarks.renderer_timing import completion_distribution
        summary = completion_distribution([1.4, 1.5, 12.7, 12.9])
        self.assertEqual(summary["samples"], 4)
        self.assertEqual(summary["min_ms"], 1.4)
        self.assertEqual(summary["fraction_under_3_ms"], .5)
        self.assertEqual(summary["fraction_over_10_ms"], .5)
        self.assertIsNone(completion_distribution([])["min_ms"])


if __name__ == "__main__":
    unittest.main()
