"""Regressions for border wire knowledge, cache budgets and renderer changes."""

from dataclasses import replace
import os
import unittest
from typing import Callable, NamedTuple
from unittest.mock import patch

from manimcanvas.mobject.geometry import Circle, Square
from manimcanvas.web.generated_geometry import serialize_generated_frame
from manimcanvas.web.geometry import GeometryCache, parse_geometry_message, serialize_scene
from manimcanvas.web.gpu_border_geometry import BorderRecipeCache, indices_per_curve, patch_draw_count, readonly
from manimcanvas.web.gpu_program_geometry import split_rows
from manimcanvas.web.triangle_scene import (
    LeafCache, TriangleDraw, TriangleFrame, _NO_VERTICES, prepare_triangle_frame,
)
from tests import phase_a
from tests.phase_a import requires_lyon
from tests.phase_a.gpu_border_geometry import BorderRecipeCache as PhaseABorderRecipeCache
from tests.phase_a.triangle_scene import TriangleDraw as PhaseADraw, TriangleFrame as PhaseAFrame
from tests.renderer_fixtures import build_scene
from tests.test_gpu_border_geometry import fill_part, patch_part


def patch_frame(rows):
    """A straight curve and its border as a patch run, its curve sent as a
    record or as the three rows a driver makes one of."""
    source, capacity, record, *flags = patch_part(rows=rows)
    source = source.copy()
    if rows:
        source[:, 0], source[:, 16], source[:, 15] = (-1, 0, 1), 20, 1
    else:
        source[0, [0, 12, 24]] = [-1, 0, 1]
        source[0, [7, 19, 31]] = 20
        source[0, [11, 23, 35]] = 1
    source = readonly(source)
    curves, capacity, layout, objects = BorderRecipeCache().assemble_patches(
        [(source, capacity, record, *flags)], rows=rows)
    draw = TriangleDraw("patch", _NO_VERTICES, {}, patch_draw_count(layout, capacity), border_capacity=capacity,
                        fill_objects=objects, patch_layout=layout,
                        **({"rows": curves, "row_parts": (split_rows(source),)} if rows
                           else {"border_sources": curves}))
    return TriangleFrame((64, 36), (0, 0, 0, 0), 1, draws=[draw])


def mesh_frame():
    """The reference's: the same record over a square's mesh."""
    vertices, indices, curves = fill_part()
    curves = curves.copy()
    curves[0, [0, 12, 24]] = [-1, 0, 1]
    curves[0, [7, 19, 31]] = 20
    curves[0, [11, 23, 35]] = 1
    vertices, indices, curves, capacity, layout = PhaseABorderRecipeCache().assemble(
        [(vertices, indices, readonly(curves), 64)])
    draw = PhaseADraw("surface", vertices, {}, indices=indices,
                      count=len(indices) + indices_per_curve(capacity) * len(curves),
                      border_sources=curves, border_capacity=capacity, border_layout=layout)
    return PhaseAFrame((64, 36), (0, 0, 0, 0), 1, draws=[draw])


def packed(draw, batch):
    """What a receiver is sent once for the draw of ``batch``: (its table,
    its name there) -> its bytes."""
    defined = {}
    if getattr(draw, "rows", None) is None:
        defined["border_data", batch["border"]["hash"]] = draw.border_sources.tobytes()
    else:
        (geometry, paint), = draw.row_parts
        defined["program_data", batch["rows"][0]] = geometry.tobytes()
        defined["program_data", batch["row_paints"][0]] = paint.tobytes()
    if "objects" in batch:
        defined["object_data", batch["objects"]["hash"]] = draw.fill_objects.tobytes()
    return defined


class Wire(NamedTuple):
    name: str
    frame: Callable     # () -> a frame of one object
    serialize: Callable
    memos: tuple        # the cache's digests of what it sent once


ENGINE = (Wire("records", lambda: patch_frame(False), serialize_generated_frame,
               ("generated_borders", "generated_objects")),
          Wire("rows", lambda: patch_frame(True), serialize_generated_frame, ("generated_rows", "generated_objects")))
WIRES = (*ENGINE, Wire("phase_a", mesh_frame, phase_a.serialize_generated_frame, ("generated_borders",)))
DEFINITIONS = ("paint_data", "border_data", "object_data", "net_data", "program_data")


class GpuBorderWireAudit(unittest.TestCase):
    def encode(self, wire, frame, cache):
        return parse_geometry_message(wire.serialize(frame, {}, cache))

    def knowledge(self, wire, cache):
        return cache.sent.copy(), [dict(getattr(cache, name)) for name in wire.memos]

    def test_skipped_recipe_never_teaches_receiver_an_unretained_definition(self):
        for wire in WIRES:
            for zero_field in ("count", "instances"):
                with self.subTest(wire=wire.name, zero_field=zero_field):
                    frame, cache = wire.frame(), GeometryCache()
                    skipped = replace(frame, draws=[replace(frame.draws[0], **{zero_field: 0})])
                    empty, raw = self.encode(wire, skipped, cache)
                    self.assertEqual(empty["batches"], [])
                    self.assertEqual([empty.get(table, {}) for table in DEFINITIONS], [{}] * len(DEFINITIONS))
                    self.assertEqual(raw, b"")
                    self.assertFalse(cache.sent)
                    self.assertFalse(any(getattr(cache, name) for name in wire.memos))

                    first, payload = self.encode(wire, frame, cache)
                    defined = packed(frame.draws[0], first["batches"][0])
                    self.assertEqual({(table, key) for table in DEFINITIONS for key in first.get(table, {})},
                                     set(defined))
                    for (table, key), raw in defined.items():
                        ref = first[table][key]
                        self.assertEqual(payload[ref["offset"]:ref["offset"] + ref["nbytes"]], raw)
                    self.assertTrue(all(getattr(cache, name) for name in wire.memos))
                    same, payload = self.encode(wire, frame, cache)
                    self.assertTrue(same["batches"][0]["cached"])
                    self.assertFalse(any(same.get(table) for table in DEFINITIONS))
                    self.assertEqual(payload, b"")

                    self.encode(wire, skipped, cache)
                    self.assertFalse(cache.sent)
                    self.assertFalse(any(getattr(cache, name) for name in wire.memos))
                    returning, _ = self.encode(wire, frame, cache)
                    for table, key in defined:
                        self.assertIn(key, returning[table], "a skipped frame retires receiver knowledge")
                    self.assertNotIn("cached", returning["batches"][0])

    def test_partial_border_ranges_fail_before_advancing_sender_knowledge(self):
        for wire in WIRES:
            frame, cache = wire.frame(), GeometryCache()
            self.encode(wire, frame, cache)
            known = self.knowledge(wire, cache)
            draw = frame.draws[0]
            if wire in ENGINE:
                other = draw.fill_objects.copy()
                other[0, 4] = 2
                partial = (replace(draw, patch_layout=((2, 1, 0),)), replace(draw, fill_objects=other))
            else:
                partial = (replace(draw, indices=draw.indices[:3], count=3),)
            for invalid in (replace(draw, count=draw.count - 3), *partial):
                with self.subTest(wire=wire.name, count=invalid.count):
                    with self.assertRaisesRegex(ValueError, "draw count|run layout"):
                        self.encode(wire, replace(frame, draws=[invalid]), cache)
                    self.assertEqual(self.knowledge(wire, cache), known)
            valid, payload = self.encode(wire, frame, cache)
            self.assertTrue(valid["batches"][0]["cached"])
            self.assertEqual(payload, b"")

    def test_reserved_words_are_rejected_without_caching_invalid_source(self):
        # Word 39 of a curve record and word 7 of an object's are for a driver
        # to come, which must find zeros in them.
        for wire in WIRES:
            frame, cache = wire.frame(), GeometryCache()
            self.encode(wire, frame, cache)
            known = self.knowledge(wire, cache)
            draw = frame.draws[0]
            for field, word, message in (("border_sources", 39, "border source values"),
                                         ("fill_objects", 7, "run layout")):
                if getattr(draw, field, None) is None:
                    continue
                invalid = getattr(draw, field).copy()
                invalid[0, word] = 1
                with self.subTest(wire=wire.name, field=field):
                    with self.assertRaisesRegex(ValueError, message):
                        self.encode(wire, replace(frame, draws=[replace(draw, **{field: invalid})]), cache)
                    self.assertEqual(self.knowledge(wire, cache), known)
                    valid, payload = self.encode(wire, frame, cache)
                    self.assertFalse(any(valid.get(table) for table in DEFINITIONS))
                    self.assertEqual(payload, b"")


def audit_scene(*, gradient=False):
    shapes = [Square(side_length=1, fill_opacity=.5 if gradient else 1,
                     stroke_width=0, fill_border_width=4).shift([index * 1.5 - 1.5, 0, 0])
              for index in range(3)]
    if gradient:
        shapes[0].data["fill_rgba"][1, 0] = .2
    return build_scene(*shapes, resolution=(160, 90))


class GpuBorderCacheAudit(unittest.TestCase):
    def test_a_budget_of_less_than_a_frame_preserves_the_returned_drawing(self):
        # A path is read, checked and drawn before the next one is, from the
        # source read last whatever its size, so a frame needs nothing of the
        # budget: what does not fit is read again on every frame.
        shapes = [Square(side_length=1, fill_opacity=1, stroke_width=0, fill_border_width=4),
                  Circle(fill_opacity=1, stroke_width=2, fill_border_width=4),
                  Circle(fill_opacity=.5, stroke_width=0, fill_border_width=4)]
        shapes[2].data["fill_rgba"][1, 0] = .2
        for rows in (False, True):
            warm = LeafCache()
            prepare_triangle_frame(build_scene(*shapes, resolution=(160, 90)), leaf_cache=warm, patch_rows=rows)
            sizes = [entry.nbytes for entry in warm.gpu_border_cache.sources.values()]
            self.assertGreater(warm.gpu_border_cache.nbytes, sum(sizes), "and a run")
            for budget in (0, max(sizes) - 1, max(sizes), sum(sizes) - 1, sum(sizes),
                           warm.gpu_border_cache.nbytes - 1):
                with self.subTest(rows=rows, budget=budget):
                    scene = build_scene(*shapes, resolution=(160, 90))
                    cache, roomy = LeafCache(max_bytes=budget), LeafCache()
                    for scale in (1, .95, 1.1, .1):
                        scene.camera.frame.scale(scale)
                        frame, whole = (prepare_triangle_frame(scene, leaf_cache=each, patch_rows=rows)
                                        for each in (cache, roomy))
                        self.assertEqual(serialize_generated_frame(frame, scene.camera.uniforms),
                                         serialize_generated_frame(whole, scene.camera.uniforms),
                                         "budget pressure must not remove or change visible objects")
                        actual = cache.gpu_border_cache.nbytes
                        self.assertLessEqual(actual, budget)
                        self.assertEqual(frame.cache_stats["retained_bytes"], actual)
                        self.assertEqual(frame.cache_stats["gpu_border_retained_bytes"], actual)
                    self.assertGreater(cache.gpu_border_cache.source_updates + cache.gpu_border_cache.assemblies,
                                       roomy.gpu_border_cache.source_updates + roomy.gpu_border_cache.assemblies)

    def test_a_budget_is_a_count_of_bytes(self):
        self.assertEqual(LeafCache(max_bytes=0).gpu_border_cache.max_bytes, 0)
        for cache in (LeafCache().gpu_border_cache, BorderRecipeCache()):
            self.assertEqual(cache.max_bytes, 64 << 20)
        for bad in (-1, 1.5, True, None, "64"):
            with self.subTest(max_bytes=bad), self.assertRaises(ValueError):
                LeafCache(max_bytes=bad)

    def test_original_renderer_retires_paint_border_memos_and_recipes(self):
        for source, sent in (("records", "border_data"), ("rows", "program_data")):
            with self.subTest(source=source), patch.dict(os.environ, MANIMS_PATCH_SOURCE=source):
                scene, cache = audit_scene(gradient=True), GeometryCache()
                initial, _ = parse_geometry_message(serialize_scene(scene, cache, renderer="triangles"))
                self.assertTrue(initial["paint_data"])
                self.assertTrue(initial[sent])
                self.assertTrue(cache.generated_payloads)
                self.assertTrue(cache.generated_paints)
                self.assertEqual(bool(cache.generated_borders), source == "records")
                self.assertGreater(cache.leaf_cache.gpu_border_cache.nbytes, 0)

                parse_geometry_message(serialize_scene(scene, cache, renderer="winding"))
                self.assertEqual(cache.renderer, "winding")
                self.assertFalse(cache.generated_payloads)
                self.assertFalse(cache.generated_paints)
                self.assertFalse(cache.generated_borders)
                self.assertFalse(cache.leaf_cache.gpu_border_cache.sources)
                self.assertFalse(cache.leaf_cache.gpu_border_cache.runs)
                self.assertEqual(cache.leaf_cache.gpu_border_cache.nbytes, 0)
                self.assertFalse(any(cache.leaf_cache.knows(shape) for shape in scene.mobjects))

                returned, _ = parse_geometry_message(serialize_scene(scene, cache, renderer="triangles"))
                self.assertTrue(returned["paint_data"])
                self.assertTrue(returned[sent])
                self.assertTrue(all(not batch.get("cached") for batch in returned["batches"]))


@requires_lyon
class PhaseABorderCacheAudit(unittest.TestCase):
    """The reference's budget, which its fill meshes and border sources share."""

    @classmethod
    def setUpClass(cls):
        cls.tessellator = phase_a.LyonFillTessellator()

    def prepare(self, scene, cache):
        return phase_a.prepare_triangle_frame(scene, self.tessellator, mesh_cache=cache,
                                              fill_borders=True, gpu_borders=True)

    def test_zero_bytes_or_zero_entries_disables_gpu_recipe_retention(self):
        for config in ({"max_bytes": 0}, {"max_bytes": 1 << 20, "max_entries": 0}):
            with self.subTest(config=config):
                scene, cache = audit_scene(), phase_a.TriangleMeshCache(**config)
                for scale in (1, .95):
                    scene.camera.frame.scale(scale)
                    frame = self.prepare(scene, cache)
                    self.assertTrue(any(draw.border_sources is not None for draw in frame.draws),
                                    "disabling retention must preserve the returned drawing")
                    self.assertTrue(all(
                        draw.count == len(draw.indices)
                        + indices_per_curve(draw.border_capacity) * len(draw.border_sources)
                        for draw in frame.draws))
                    self.assertFalse(cache._entries)
                    self.assertFalse(cache.gpu_border_cache.sources)
                    self.assertFalse(cache.gpu_border_cache.runs)
                    self.assertEqual(cache.stats["retained_bytes"], 0)
                    self.assertEqual(frame.mesh_cache_stats["retained_bytes"], 0)

    def test_completed_fill_and_recipe_retention_share_configured_budget(self):
        scene = audit_scene()
        warm = phase_a.TriangleMeshCache(max_bytes=1 << 20)
        self.prepare(scene, warm)
        fill = warm.stats["retained_fill_cache_bytes"]
        recipes = warm.stats["retained_gpu_recipe_bytes"]
        self.assertGreater(fill, 0)
        self.assertGreater(recipes, 0)
        budget = fill + recipes // 2  # Enough for the fills, forces recipe eviction.
        cache = phase_a.TriangleMeshCache(max_bytes=budget)
        for scale in (1, .95, 1.1):
            scene.camera.frame.scale(scale)
            frame = self.prepare(scene, cache)
            actual = cache._bytes + cache.gpu_border_cache.nbytes
            self.assertLessEqual(actual, budget)
            self.assertEqual(cache.stats["retained_bytes"], actual)
            self.assertEqual(frame.mesh_cache_stats["retained_bytes"], actual)
            self.assertEqual(cache.stats["retained_fill_cache_bytes"], cache._bytes)
            self.assertEqual(cache.stats["retained_gpu_recipe_bytes"], cache.gpu_border_cache.nbytes)
            self.assertEqual(frame.mesh_cache_stats["retained_gpu_recipe_bytes"], cache.gpu_border_cache.nbytes)
            self.assertTrue(frame.draws, "budget pressure must not remove visible objects")

    def test_original_renderer_retires_paint_border_memos_and_recipes(self):
        # The original renderer drops the memos of any generated frame; the
        # reference's own cache it does not know, and that is emptied when the
        # reference draws again.
        scene, cache = audit_scene(gradient=True), phase_a.GeometryCache()
        with patch.dict(os.environ, MANIMS_BORDER_GENERATOR="gpu"):
            initial, _ = parse_geometry_message(phase_a.serialize_scene(scene, cache, renderer="phase_a"))
            self.assertTrue(initial["paint_data"])
            self.assertTrue(initial["border_data"])
            self.assertTrue(cache.generated_payloads)
            self.assertTrue(cache.generated_paints)
            self.assertTrue(cache.generated_borders)
            self.assertGreater(cache.phase_a_meshes.gpu_border_cache.nbytes, 0)
            self.assertEqual(cache.phase_a_meshes.gpu_border_cache.source_updates, 3)

            parse_geometry_message(phase_a.serialize_scene(scene, cache, renderer="winding"))
            self.assertEqual(cache.renderer, "winding")
            self.assertFalse(cache.generated_payloads)
            self.assertFalse(cache.generated_paints)
            self.assertFalse(cache.generated_borders)

            returned, _ = parse_geometry_message(phase_a.serialize_scene(scene, cache, renderer="phase_a"))
            self.assertEqual(cache.phase_a_meshes.gpu_border_cache.source_updates, 6)
            self.assertTrue(returned["paint_data"])
            self.assertTrue(returned["border_data"])
            self.assertTrue(all(not batch.get("cached") for batch in returned["batches"]))


if __name__ == "__main__":
    unittest.main()
