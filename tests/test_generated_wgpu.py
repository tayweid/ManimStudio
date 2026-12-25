"""Generated-wire driver checks, with opt-in real WebGPU pixel assertions.

The batches are the engine's. The ones only an old recording carries, fill
meshes with their coverage, paint and border runs, are Phase A's
(tests/phase_a): both drivers still draw them.
"""

from copy import deepcopy
from functools import partial
from itertools import groupby, product
import importlib.util
import io
import hashlib
import os
import struct
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from manimcanvas.constants import FRAME_WIDTH
from manimcanvas.web.geometry import GeometryCache, SURFACE_DTYPE, parse_geometry_message, serialize_scene
from manimcanvas.web.generated_geometry import serialize_generated_frame
from tests.phase_a.generated_geometry import serialize_generated_frame as serialize_mesh_frame
from tests.renderer_fixtures import build_scene


def _mesh(color=(1, 0, 0, .5), *, pipeline="surface", uniforms=None):
    """A square as Phase A's meshes travel: four vertices and six indices."""
    vertices = np.zeros(4, dtype=SURFACE_DTYPE)
    vertices["point"] = [[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]]
    vertices["d_normal_point"] = vertices["point"] + [0, 0, .001]
    vertices["rgba"] = color
    indices = np.array([0, 1, 2, 0, 2, 3], dtype="u4")
    return SimpleNamespace(pipeline=pipeline, vertices=vertices, indices=indices,
                           count=6, instances=1, uniforms={} if uniforms is None else uniforms)


def _draw(color=(1, 0, 0, .5), *, pipeline="surface", uniforms=None):
    """The same two triangles as a surface's grid travels: six vertices."""
    draw = _mesh(color, pipeline=pipeline, uniforms=uniforms)
    draw.vertices, draw.indices = draw.vertices[draw.indices], None
    return draw


def _constant_paint(color):
    return [0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, *color, *([0] * 8)]


def _message(*draws, samples=1, cache=None, background=(0, 0, 0, 0), supersample=1,
             serialize=serialize_generated_frame):
    scene = build_scene(resolution=(64, 36))
    scene.camera.refresh_uniforms()
    frame = SimpleNamespace(draws=draws, resolution=(64, 36), samples=samples,
                            background=background, limitations=[])
    header, raw = parse_geometry_message(serialize(frame, scene.camera.uniforms, cache))
    header["supersample"] = supersample
    return header, raw


# The same frame as an old recording holds it: the engine's serializer
# refuses a mesh.
_mesh_message = partial(_message, serialize=serialize_mesh_frame)


def _binary_paint_message(*colors, samples=1):
    """Construct the material ABI independently of either serializer."""
    header, raw = _mesh_message(*(_mesh() for _ in colors), samples=samples)
    header["format_version"] = 4
    header["paint_data"] = {}
    raw += b"x"  # Deliberately unaligned float32 storage in the raw payload.
    for index, (batch, color) in enumerate(zip(header["batches"], colors)):
        paint_hash = f"{index + 1:032x}"
        batch.update(pipeline="paint", paint_hash=paint_hash)
        values = np.asarray(_constant_paint(color), dtype="<f4").tobytes()
        header["paint_data"][paint_hash] = {"offset": len(raw), "nbytes": len(values)}
        raw += values
    return header, raw


def _border_wire(*, curves=1, fill_count=4, copies=1, samples=4, capacity=None):
    """A mesh and its GPU borders, as an old recording holds them.
    ``capacity=None`` is the format 5 wire, whose complete index buffer
    travelled at 64 vertices per curve; a capacity makes the format 6 wire:
    fill indices plus the run layout."""
    from manimcanvas.web.gpu_border_geometry import indices_per_curve
    from tests.test_border_compute import source_records, strip_indices
    from tests.test_border_geometry import segment
    data = np.concatenate([segment(points=((-2, -2, 0), (0, -3, 0), (2, -2, 0)),
                           widths=(40, 40, 40)) for _ in range(curves)])
    data["fill_rgba"] = [1, 0, 0, .5]
    records = source_records(data)
    fill = np.resize(_mesh().vertices, fill_count)
    fill_indices = np.array([0, 1, 2, 0, 2, 3] if fill_count else [], dtype="<u4")
    if capacity is None:
        indices = np.concatenate([fill_indices,
            *(strip_indices().reshape(-1) + fill_count + 64 * i for i in range(curves))]).astype("<u4")
        border = {"hash": None, "num_curves": curves}
        version, vertex_count, count = 5, fill_count + 64 * curves, len(indices)
    else:
        indices = fill_indices
        border = {"hash": None, "num_curves": curves, "capacity": capacity,
                  "layout": [[len(indices), fill_count, curves]]}
        version = 6
        vertex_count = fill_count + capacity * curves
        count = len(indices) + indices_per_curve(capacity) * curves
    header, _ = _mesh_message(_mesh(), samples=samples, supersample=2)
    key = hashlib.blake2b(records.tobytes(), digest_size=16).hexdigest()
    border["hash"] = key
    raw = fill.tobytes() + indices.tobytes() + b"x"
    header.update(format_version=version, border_data={key: {"offset": len(raw), "nbytes": records.nbytes}})
    raw += records.tobytes()
    batch = header["batches"][0]
    batch.update(hash="border-fill", offset=0, index_offset=fill.nbytes,
        fill_num_verts=fill_count, num_verts=vertex_count,
        index_count=len(indices), count=count, border=border,
        coverage=True, uniforms={"flat_stroke": 0, "scale_stroke_with_zoom": 0})
    header["batches"] = [deepcopy(batch) for _ in range(copies)]
    return header, raw, data, fill


def _ramp(square, first, last):
    """Fill ``square`` with a colour that runs from ``first`` at its left
    edge to ``last`` at its right: the paint of an affine field."""
    x = square.data["point"][:, :1]
    along = (x - x.min()) / np.ptp(x)
    square.data["fill_rgba"] = (1 - along) * np.asarray(first) + along * np.asarray(last)
    square.note_changed_data()
    return square


def _ramp_pixel(column, first, last):
    """What ``column`` of a 64 x 36 picture reads over a square of side 4
    filled so, on a clear background: its colour at the pixel's centre."""
    along = .5 + (column + .5 - 32) * FRAME_WIDTH / 64 / 4
    color = (1 - along) * np.asarray(first) + along * np.asarray(last)
    return 255 * color * [color[3], color[3], color[3], 1]


def _engine_scene():
    """A scene that makes every kind of batch the engine writes: a painted
    fill and its stroke, two flat fills that join a run, a fill and a stroke
    that are depth tested, a line, two surfaces that join a run, a textured
    one, dots, an image, and a path and a surface mid Transform, sent as
    programs. Returns the scene, its mobjects by name and the Transforms,
    begun."""
    from manimcanvas.animation.transform import Transform
    from manimcanvas.constants import BLUE, DOWN, GREEN, LEFT, RED, RIGHT, UP, WHITE
    from manimcanvas.mobject.geometry import Circle, Line, Square
    from manimcanvas.mobject.three_dimensions import Sphere, Torus
    from manimcanvas.mobject.types.dot_cloud import DotCloud
    from manimcanvas.mobject.types.image_mobject import ImageMobject
    from manimcanvas.mobject.types.surface import TexturedSurface
    from tests.surface_fixtures import image_path
    ball = partial(Sphere, radius=.4, resolution=(5, 5))
    shapes = SimpleNamespace(
        painted=Square(side_length=1.2, stroke_color=WHITE, stroke_width=4, fill_border_width=4).shift(3 * LEFT)
        .set_fill([RED, BLUE], opacity=.8),
        left=Square(side_length=.8, fill_color=RED, fill_opacity=1, stroke_width=0, fill_border_width=3).shift(LEFT),
        right=Square(side_length=.8, fill_color=GREEN, fill_opacity=1, stroke_width=0, fill_border_width=3),
        deep=Circle(radius=.4, fill_color=BLUE, fill_opacity=1, stroke_color=RED, stroke_width=3,
                    fill_border_width=3).shift(RIGHT).apply_depth_test(),
        line=Line(3 * LEFT + 2 * DOWN, 3 * RIGHT + 2 * DOWN, stroke_width=5),
        ball=ball().shift(2 * LEFT + 2 * UP), other=ball().shift(LEFT + 2 * UP),
        textured=TexturedSurface(ball(), image_path()).shift(2 * UP),
        dots=DotCloud(points=np.array([[1., 2., 0.], [1.5, 2., 0.]]), radius=.1),
        image=ImageMobject(image_path(), height=.6).shift(2.2 * RIGHT + 2 * UP),
        path=Circle(radius=.5, fill_color=BLUE, fill_opacity=.6, stroke_color=RED, stroke_width=4,
                    fill_border_width=3).shift(2 * RIGHT),
        surface=ball().shift(3 * RIGHT + 2 * UP))
    square = Square(side_length=.9, fill_color=GREEN, fill_opacity=.9, stroke_color=BLUE, stroke_width=6,
                    fill_border_width=3).shift(3 * RIGHT)
    moves = [Transform(shapes.path, square),
             Transform(shapes.surface, Torus(resolution=(5, 5)).scale(.2).shift(3 * RIGHT + DOWN))]
    for move in moves:
        move.begin()
    return build_scene(*vars(shapes).values(), resolution=(480, 270), samples=4), shapes, moves


# What _engine_scene's frame is sent as, in order.
ENGINE_BATCHES = ["patch", "stroke", "patch", "patch_depth", "stroke_depth", "stroke", "surface_depth",
                  "texsurface_depth", "dot", "image", "patch", "stroke", "surface_depth"]


class _Buffer:
    def __init__(self, data, events):
        self.data = bytes(data)
        self.size = len(data)
        self.events = events
        self.destroyed = False

    def destroy(self):
        self.destroyed = True
        self.events.append(("destroy", self))


class _Pass:
    def __init__(self, events):
        self.events = events

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.events.append((name, *args))


class _Encoder:
    def __init__(self, events):
        self.events = events

    def begin_render_pass(self, **descriptor):
        self.events.append(("begin_render_pass", descriptor))
        return _Pass(self.events)

    def begin_compute_pass(self):
        self.events.append(("begin_compute_pass",))
        return _Pass(self.events)

    def copy_buffer_to_buffer(self, source, source_offset, target, target_offset, size):
        self.events.append(("copy_buffer_to_buffer", source, source_offset, target, target_offset, size))

    def finish(self):
        self.events.append(("finish",))
        return self


class _Device:
    def __init__(self):
        self.events, self.buffers = [], []
        self.limits = {}
        self.queue = SimpleNamespace(
            write_texture=Mock(),
            submit=lambda commands: self.events.append(("submit", commands)),
            write_buffer=self._write_buffer,
            read_texture=lambda source, layout, size: bytes(size[0] * size[1] * 4))

    def create_command_encoder(self):
        return _Encoder(self.events)

    def _write_buffer(self, buffer, offset, data):
        data = bytes(data)
        buffer.data = buffer.data[:offset] + data + buffer.data[offset + len(data):]
        self.events.append(("write_buffer", buffer, offset, data))

    def create_buffer_with_data(self, *, data, usage):
        buffer = _Buffer(data, self.events)
        buffer.usage = usage
        self.buffers.append(buffer)
        return buffer

    def create_buffer(self, *, size, usage):
        return self.create_buffer_with_data(data=bytes(size), usage=usage)

    def create_compute_pipeline(self, **descriptor):
        return SimpleNamespace(name="border_compute", get_bind_group_layout=lambda group: ("compute", group))

    def create_bind_group_layout(self, **descriptor):
        return ("layout", len(descriptor["entries"]))

    def create_pipeline_layout(self, **descriptor):
        return ("pipeline_layout", len(descriptor["bind_group_layouts"]))

    def create_bind_group(self, **descriptor):
        return descriptor

    def create_texture(self, **descriptor):
        return SimpleNamespace(create_view=lambda: descriptor, destroy=Mock(), size=descriptor["size"])

    def create_render_pipeline(self, **descriptor):
        return SimpleNamespace(name="spatial_resolve", get_bind_group_layout=lambda group: group)


@unittest.skipUnless(importlib.util.find_spec("wgpu"), "optional WebGPU dependency unavailable")
class GeneratedWgpuCommands(unittest.TestCase):
    def setUp(self):
        from manimcanvas.web.wgpu_renderer import MODULE_SOURCES, WgpuRenderer
        self.renderer = WgpuRenderer.__new__(WgpuRenderer)
        self.renderer.device = _Device()
        self.renderer._generated_geometry = {}
        self.renderer._generated_uniforms = {}
        self.renderer._generated_textures = {}
        self.renderer._generated_paints = {}
        self.renderer._generated_paint_bindings = {}
        self.renderer._border_sources = {}
        self.renderer._border_outputs = {}
        self.renderer._border_compute_pipeline = None
        self.renderer._object_tables = {}
        self.renderer._patch_uniforms = {}
        self.renderer._patch_layouts = None
        self.renderer._net_sources = {}
        self.renderer._net_outputs = {}
        self.renderer._net_compute_pipeline = None
        self.renderer._net_scratch = {}
        self.renderer._net_patterns = {}
        self.renderer._program_sources = {}
        self.renderer._program_outputs = {}
        self.renderer._program_pipelines = {}
        self.renderer._row_outputs = {}
        self.renderer._row_sources = {}
        self.renderer._row_scratch = {}
        self.renderer._row_finalize_pipeline = None
        self.renderer._stale_index_buffers = []
        self.renderer.texture_cache = {}
        self.renderer.sampler = object()
        self.renderer._ensure_targets = Mock()
        self.renderer._modules = {name: object() for name in MODULE_SOURCES}
        self.renderer._spatial_pipeline = None
        self.renderer._spatial_texture = None
        self.renderer._spatial_binding = None
        self.renderer.resolve_texture = None
        self.renderer.out_texture = self.renderer.device.create_texture(size=(128, 72, 1))
        self.renderer.out_view = self.renderer.out_texture.create_view()
        self.renderer.depth_view = object()
        self.renderer._pipeline = Mock(side_effect=lambda name, samples: SimpleNamespace(
            name=name, get_bind_group_layout=lambda group: (name, samples, group)))
        self.renderer._patch_pipeline = lambda kind, depth, samples: SimpleNamespace(name=("patch", kind, depth))

    def test_one_pass_preserves_plain_and_uniform_draw_order(self):
        self.check_one_pass(_message(_draw(), _draw(uniforms={"is_fixed_in_frame": 1}),
                                     _draw(pipeline="surface_depth"), background=(.4, .2, .8, .25)),
                            [("draw", 6, 1)] * 3)

    def test_one_pass_preserves_indexed_plain_and_uniform_draw_order(self):
        # An old recording's meshes and grids in one frame.
        self.check_one_pass(_mesh_message(_mesh(), _draw(uniforms={"is_fixed_in_frame": 1}),
                                          _mesh(pipeline="surface_depth"), background=(.4, .2, .8, .25)),
                            [("draw_indexed", 6, 1), ("draw", 6, 1), ("draw_indexed", 6, 1)])

    def check_one_pass(self, message, draws):
        from manimcanvas.web.wgpu_renderer import UNIFORM_FIELDS
        self.renderer.render(*message)
        events = self.renderer.device.events
        passes = [event for event in events if event[0] == "begin_render_pass"]
        self.assertEqual(len(passes), 1)
        self.assertEqual(passes[0][1]["color_attachments"][0]["clear_value"], (.1, .05, .2, .25))
        self.assertEqual([event for event in events if event[0] in ("draw", "draw_indexed")], draws)
        self.assertEqual([event[1].name for event in events if event[0] == "set_pipeline"],
                         ["generated_surface", "generated_surface", "generated_surface_depth"])
        self.renderer._ensure_targets.assert_called_once_with((64, 36), 1)
        offset = sum(count for name, count, default in
                     UNIFORM_FIELDS[:[field[0] for field in UNIFORM_FIELDS].index("premultiplied_output")])
        for buffer, group in self.renderer._generated_uniforms.values():
            self.assertEqual(np.frombuffer(buffer.data, dtype="f4")[offset], 1)
        self.assertFalse(hasattr(self.renderer, "batch_cache"))

    def test_same_geometry_can_have_different_uniforms_without_buffer_mutation(self):
        header, data = _message(_draw(), _draw(uniforms={"is_fixed_in_frame": 1}))
        self.assertEqual(header["batches"][0]["hash"], header["batches"][1]["hash"])
        self.renderer.render(header, data)
        self.assertEqual(len(self.renderer._generated_geometry), 1)
        self.assertEqual(len(self.renderer._generated_uniforms), 2)
        values = [buffer.data for buffer, group in self.renderer._generated_uniforms.values()]
        self.assertNotEqual(*values)

    def test_delta_reuses_resources_and_absent_entries_retire_after_submit(self):
        self.check_reuse_and_retirement(_message, _draw)

    def test_a_meshs_indices_are_reused_and_retire_with_its_vertices(self):
        self.check_reuse_and_retirement(_mesh_message, _mesh)

    def check_reuse_and_retirement(self, message, draw):
        from manimcanvas.web.geometry import GeometryCache
        cache = GeometryCache()
        header, data = message(draw(), cache=cache)
        self.renderer.render(header, data)
        buffers = list(self.renderer.device.buffers)
        header, data = message(draw(), cache=cache)
        self.assertEqual(data, b"")
        self.renderer.render(header, data)
        self.assertEqual(self.renderer.device.buffers, buffers)
        header, data = message(cache=cache)
        self.renderer.device.events.clear()
        self.renderer.render(header, data)
        events = self.renderer.device.events
        submitted = next(index for index, event in enumerate(events) if event[0] == "submit")
        self.assertTrue(all(index > submitted for index, event in enumerate(events) if event[0] == "destroy"))
        self.assertTrue(all(buffer.destroyed for buffer in buffers))
        self.assertFalse(self.renderer._generated_geometry)
        self.assertFalse(self.renderer._generated_uniforms)
        returning, data = message(draw(), cache=cache)
        self.assertNotIn("cached", returning["batches"][0])
        self.renderer.render(returning, data)
        self.assertEqual(len(self.renderer._generated_geometry), 1)

    def test_missing_delta_and_invalid_payload_fail_without_submission(self):
        for indexed, (header, data) in ((False, _message(_draw())), (True, _mesh_message(_mesh()))):
            for change, message in ((lambda batch: batch.update(cached=True), "cache miss"),
                                    (lambda batch: batch.update(offset=len(data) + 1), "beyond payload"),
                                    (lambda batch: batch.update(stride=12), "vertex layout")):
                with self.subTest(message=message, indexed=indexed):
                    bad = deepcopy(header)
                    change(bad["batches"][0])
                    with self.assertRaisesRegex((KeyError, ValueError), message):
                        self.renderer.render(bad, data)
        self.assertFalse(any(event[0] == "submit" for event in self.renderer.device.events))

    def test_generated_pipeline_blend_and_depth_use_shared_scene_target(self):
        from manimcanvas.web.wgpu_renderer import PREMULTIPLIED_BLEND, PIPELINE_SPECS
        self.assertTrue(all(name.startswith("generated_") for name in PIPELINE_SPECS))
        for base in ("surface", "paint", "stroke", "dot", "image", "texsurface"):
            for suffix in ("", "_depth"):
                spec = PIPELINE_SPECS["generated_" + base + suffix]
                self.assertEqual(spec[3:5], ("out", PREMULTIPLIED_BLEND))
                self.assertEqual(spec[-1], bool(suffix))

    def test_legacy_wire_is_rejected_without_submission(self):
        header, raw = _message(_draw())
        header.pop("renderer")
        with self.assertRaisesRegex(ValueError, "requires generated triangle"):
            self.renderer.render(header, raw)
        self.assertFalse(self.renderer.device.events)

    def test_paint_updates_reuse_geometry_and_retire_only_unused_materials(self):
        from manimcanvas.web.geometry import GeometryCache
        cache = GeometryCache()
        first = _mesh(pipeline="paint")
        first.paint = _constant_paint([1, 0, 0, .5])
        second = deepcopy(first)
        second.paint = _constant_paint([0, 0, 1, .75])
        header, raw = _mesh_message(first, second, cache=cache)
        self.renderer.render(header, raw)
        self.assertEqual(len(self.renderer._generated_geometry), 1)
        self.assertEqual(len(self.renderer._generated_paints), 2)
        geometry = next(iter(self.renderer._generated_geometry.values()))["buffer"]
        materials = list(self.renderer._generated_paints.values())
        header, raw = _mesh_message(second, cache=cache)
        self.assertEqual(raw, b"")
        self.renderer.render(header, raw)
        self.assertIs(next(iter(self.renderer._generated_geometry.values()))["buffer"], geometry)
        self.assertTrue(materials[0][0].destroyed)
        self.assertFalse(materials[1][0].destroyed)

    def test_binary_paint_reuses_storage_across_pipeline_layouts_and_sample_counts(self):
        header, raw = _binary_paint_message((1, 0, 0, .5), (0, 0, 1, .75), samples=4)
        depth = deepcopy(header["batches"][0])
        depth.update(hash="separate-depth-layout", pipeline="paint_depth", coverage=True)
        header["batches"].append(depth)
        self.renderer.render(header, raw)
        self.assertEqual(len(self.renderer._generated_paints), 2)
        self.assertEqual(len(self.renderer._generated_paint_bindings), 4)
        red_key = ("hash", header["batches"][0]["paint_hash"])
        red = self.renderer._generated_paints[red_key][0]
        groups = [group for key, group in self.renderer._generated_paint_bindings.items() if key[2] == red_key]
        self.assertEqual(len(groups), 3)
        self.assertTrue(all(group["entries"][0]["resource"]["buffer"] is red for group in groups))
        np.testing.assert_array_equal(np.frombuffer(red.data, dtype="<f4")[12:16], [1, 0, 0, .5])
        count = len(self.renderer.device.buffers)
        header["paint_data"] = {}
        for batch in header["batches"]:
            batch["cached"] = True
        self.renderer.render(header, b"")
        self.assertEqual(len(self.renderer.device.buffers), count)
        header["samples"] = 1
        header["batches"] = header["batches"][:1]
        self.renderer.render(header, b"")
        self.assertIs(self.renderer._generated_paints[red_key][0], red)
        self.assertEqual(len(self.renderer._generated_paint_bindings), 1)
        header["batches"] = []
        self.renderer.device.events.clear()
        self.renderer.render(header, b"")
        events = self.renderer.device.events
        submitted = next(i for i, event in enumerate(events) if event[0] == "submit")
        self.assertTrue(all(i > submitted for i, event in enumerate(events) if event[0] == "destroy"))
        self.assertTrue(red.destroyed)
        self.assertFalse(self.renderer._generated_paints)
        self.assertFalse(self.renderer._generated_paint_bindings)
        returning, raw = _binary_paint_message((1, 0, 0, .5))
        self.renderer.render(returning, raw)
        self.assertIsNot(self.renderer._generated_paints[red_key][0], red)

    def test_binary_paint_rejects_malformed_missing_and_redefined_materials_without_cache_poisoning(self):
        original, raw = _binary_paint_message((1, 0, 0, .5))
        self.renderer.render(original, raw)
        material = next(iter(self.renderer._generated_paints.values()))[0]
        previous_bindings = self.renderer._generated_paint_bindings.copy()
        def check(header, payload, message="paint"):
            self.renderer.device.events.clear()
            with self.assertRaisesRegex((KeyError, ValueError), message):
                self.renderer.render(header, payload)
            self.assertFalse(any(event[0] == "submit" for event in self.renderer.device.events))
            self.assertFalse(material.destroyed)
            self.assertEqual(len(self.renderer._generated_paints), 1)
            self.assertEqual(self.renderer._generated_paint_bindings, previous_bindings)
        missing = deepcopy(original)
        missing["paint_data"] = {}
        missing["batches"][0].update(cached=True, paint_hash="f" * 32)
        check(missing, b"", "paint cache miss")
        ref = next(iter(original["paint_data"].values()))
        for index, value in ((3, 0), (3, -1), (3, np.inf), (7, .5), (7, 4097),
                             (11, 2), (11, 1), (15, np.nan)):
            bad = bytearray(raw)
            bad[ref["offset"] + 4 * index:ref["offset"] + 4 * (index + 1)] = np.float32(value).tobytes()
            check(original, bad)
        for offset, size in ((-1, 96), (.5, 96), (False, 96), (0, -1), (0, 100000), (ref["offset"], 92)):
            bad = deepcopy(original)
            next(iter(bad["paint_data"].values())).update(offset=offset, nbytes=size)
            check(bad, raw)
        for records in (None, [], 1, True, "definitions"):
            bad = deepcopy(original)
            bad["paint_data"] = records
            check(bad, raw, "paint definitions")
        for span in (None, [], 1, True, "span"):
            bad = deepcopy(original)
            bad["paint_data"][bad["batches"][0]["paint_hash"]] = span
            check(bad, raw, "paint definition span")
        for inline in (None, 1, True, "paint", {}, [_constant_paint([1, 0, 0, .5])],
                       [*([0] * 12), "1", *([0] * 11)], [*([0] * 12), True, *([0] * 11)]):
            bad = deepcopy(original)
            bad.update(format_version=3, paint_data={})
            bad["batches"][0].pop("paint_hash")
            bad["batches"][0]["paint"] = inline
            check(bad, raw, "inline paint")
        changed, different_raw = _binary_paint_message((0, 0, 1, .5))
        check(changed, different_raw, "redefined")
        failed, payload = _binary_paint_message((0, 0, 1, .5))
        old_hash = failed["batches"][0]["paint_hash"]
        failed["paint_data"]["b" * 32] = failed["paint_data"].pop(old_hash)
        failed["batches"][0]["paint_hash"] = "b" * 32
        failed["batches"].append({"kind": "generated", "pipeline": "invalid"})
        check(failed, payload, "unsupported generated pipeline")
        failed["batches"].pop()
        self.renderer.render(failed, payload)
        self.assertTrue(material.destroyed)
        self.assertEqual(len(self.renderer._generated_paints), 1)

    def test_historical_inline_paint_remains_readable(self):
        header, raw = _mesh_message(_mesh())
        header["format_version"] = 3
        header["batches"][0].update(pipeline="paint", paint=_constant_paint([1, .5, 0, .75]))
        self.renderer.render(header, raw)
        values = np.frombuffer(next(iter(self.renderer._generated_paints.values()))[1], dtype="<f4")
        np.testing.assert_array_equal(values[12:16], [1, .5, 0, .75])

    def test_gpu_border_retains_source_fill_and_separate_occurrence_outputs(self):
        header, raw, _, _ = _border_wire(curves=3, fill_count=40, copies=2)
        self.renderer.device.limits["max-compute-workgroups-per-dimension"] = 2
        header["batches"][1]["uniforms"]["camera_position"] = [0, -10, 10]
        self.renderer.render(header, raw)
        self.assertEqual(len(self.renderer._generated_geometry), 1)
        self.assertEqual(len(self.renderer._border_sources), 1)
        self.assertEqual(len(self.renderer._border_outputs), 2)
        outputs = [resource["buffer"] for resource in self.renderer._border_outputs.values()]
        self.assertIsNot(*outputs)
        events = self.renderer.device.events
        self.assertEqual([event[1] for event in events if event[0] == "dispatch_workgroups"], [2, 1, 2, 1])
        first_scene = next(i for i, event in enumerate(events) if event[0] == "begin_render_pass")
        self.assertTrue(all(i < first_scene for i, event in enumerate(events) if event[0] == "dispatch_workgroups"))
        copies = [event for event in events if event[0] == "copy_buffer_to_buffer"]
        self.assertEqual(len(copies), 2)
        self.assertEqual(copies[0][-1], 40 * 40)
        for resource in self.renderer._border_outputs.values():
            view = resource["binding"]["entries"][1]["resource"]
            self.assertEqual(view["offset"], 1280)
            self.assertEqual(view["size"], (8 + 3 * 64) * 40)
        header["border_data"] = {}
        for batch in header["batches"]:
            batch["cached"] = True
        self.renderer.device.events.clear()
        self.renderer.render(header, b"")
        self.assertFalse(any(event[0] in ("dispatch_workgroups", "copy_buffer_to_buffer") for event in self.renderer.device.events))
        header["camera"]["frame_scale"] *= .95
        self.renderer.device.events.clear()
        self.renderer.render(header, b"")
        self.assertEqual([event[1] for event in self.renderer.device.events if event[0] == "dispatch_workgroups"], [2, 1, 2, 1])
        self.assertEqual([resource["buffer"] for resource in self.renderer._border_outputs.values()], outputs)
        header["batches"] = []
        self.renderer.render(header, b"")
        self.assertFalse(self.renderer._border_sources)
        self.assertFalse(self.renderer._border_outputs)
        self.assertTrue(all(buffer.destroyed for buffer in outputs))

    def test_a_border_follows_the_cameras_position_unless_its_stroke_is_flat_or_fixed(self):
        """A stroke that faces the camera is built toward where it stands,
        so a move of the camera makes that border again, from the new
        position. A flat one and one fixed in the frame do not read it."""
        header, raw, _, _ = _border_wire(copies=3, capacity=8)
        for batch, uniforms in zip(header["batches"], ({}, {"flat_stroke": 1}, {"is_fixed_in_frame": 1})):
            batch["uniforms"].update(uniforms)
        self.draw((header, raw))
        facing, _, _ = self.renderer._border_outputs.values()
        header["border_data"] = {}
        for batch in header["batches"]:
            batch["cached"] = True
        for position in ([1, 0, 10], [1, 2, 10], [1, 2, 11], [1, 2, 11]):
            moved = position != header["camera"]["camera_position"]
            header["camera"]["camera_position"] = position
            groups = [event[1:] for event in self.draw((header, b"")) if event[0] == "set_bind_group"
                      and event[2]["layout"] in (("compute", 0), ("compute", 1))]
            with self.subTest(position=position, moved=moved):
                self.assertEqual([index for index, _ in groups], [0, 1] * moved, "one border, or none")
                if moved:
                    (_, read), (_, written) = groups
                    self.assertIs(written, facing["binding"])
                    camera = np.frombuffer(read["entries"][0]["resource"]["buffer"].data, dtype="<f4")
                    self.assertEqual(camera[20:23].tolist(), position)

    def test_format_6_border_runs_expand_indices_locally_and_rekey_by_occurrence(self):
        import struct
        from manimcanvas.web.gpu_border_geometry import expand_run_indices, indices_per_curve
        header, raw, _, _ = _border_wire(curves=3, fill_count=40, capacity=8)
        batch = header["batches"][0]
        self.assertEqual(batch["index_count"], 6)
        self.assertEqual(batch["count"], 6 + 3 * indices_per_curve(8))
        self.renderer.render(header, raw)
        resources = self.renderer._generated_geometry["border-fill"]
        fill_indices = np.array([0, 1, 2, 0, 2, 3], dtype="<u4")
        self.assertEqual(resources["fill_indices"], fill_indices.tobytes())
        self.assertNotIn("index_buffer", resources)
        (capacity, index_buffer), = resources["index_buffers"].items()
        self.assertEqual(capacity, 8)
        expected = expand_run_indices(fill_indices, [[6, 40, 3]], 40, 8)
        self.assertEqual(len(expected), batch["count"])
        self.assertEqual(index_buffer.data, expected.tobytes())
        self.assertEqual(int(expected.max()), 40 + 3 * 8 - 1)
        events = self.renderer.device.events
        self.assertEqual([e[1] for e in events if e[0] == "draw_indexed"], [batch["count"]])
        self.assertIs(next(e[1] for e in events if e[0] == "set_index_buffer"), index_buffer)
        params = next(e[2]["entries"][1]["resource"] for e in events
                      if e[0] == "set_bind_group" and e[1] == 0 and e[2]["layout"] == ("compute", 0))
        self.assertEqual(params["size"], 32)
        self.assertEqual(struct.unpack("<IIIfIIII", params["buffer"].data)[4], 8)
        output, = self.renderer._border_outputs.values()
        self.assertEqual(output["buffer"].size, (40 + 3 * 8) * 40)
        vertex_buffer = resources["buffer"]
        # A larger reservation on a cached batch uploads nothing: the fill
        # bytes stay, the index buffer and output are rebuilt at the new
        # capacity, and the old ones go only after the frame is submitted.
        header["border_data"] = {}
        batch["cached"] = True
        batch["border"]["capacity"] = 16
        batch["num_verts"] = 40 + 3 * 16
        batch["count"] = 6 + 3 * indices_per_curve(16)
        self.renderer.device.events.clear()
        self.renderer.render(header, b"")
        events = self.renderer.device.events
        self.assertIs(self.renderer._generated_geometry["border-fill"]["buffer"], vertex_buffer)
        (capacity, grown), = resources["index_buffers"].items()
        self.assertEqual(capacity, 16)
        self.assertEqual(grown.data, expand_run_indices(fill_indices, [[6, 40, 3]], 40, 16).tobytes())
        self.assertTrue(index_buffer.destroyed)
        self.assertTrue(output["buffer"].destroyed)
        submit = next(i for i, e in enumerate(events) if e[0] == "submit")
        for retired in (index_buffer, output["buffer"]):
            self.assertGreater(next(i for i, e in enumerate(events) if e[0] == "destroy" and e[1] is retired), submit)
        new_output, = self.renderer._border_outputs.values()
        self.assertEqual(new_output["buffer"].size, (40 + 3 * 16) * 40)
        self.assertEqual([e[1] for e in events if e[0] == "draw_indexed"], [batch["count"]])
        self.assertEqual(len([e for e in events if e[0] == "copy_buffer_to_buffer"]), 1)
        # Outputs are keyed by occurrence of the same geometry, so an
        # unrelated object inserted earlier in the frame rekeys nothing.
        plain = {"kind": "generated", "pipeline": "surface", "hash": "plain", "num_verts": 3, "stride": 40,
                 "uniforms": {}, "count": 3, "instances": 1, "indexed": False, "offset": 0}
        header["batches"] = [plain, batch]
        self.renderer.device.events.clear()
        self.renderer.render(header, bytes(3 * 40))
        events = self.renderer.device.events
        self.assertEqual(list(self.renderer._border_outputs.values()), [new_output])
        self.assertFalse(any(e[0] in ("dispatch_workgroups", "copy_buffer_to_buffer") for e in events))
        self.assertEqual([e[1] for e in events if e[0] == "draw_indexed"], [batch["count"]])
        # Layout and capacity are validated before any resource is touched.
        for field, value in (("capacity", 66), ("capacity", "16"), ("layout", [[6, 40]]),
                             ("layout", [[3, 40, 3]]), ("layout", [[6, 40, 0]]), ("layout", [])):
            bad = deepcopy(header)
            bad["batches"][1]["border"][field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "[Bb]order"):
                self.renderer.render(bad, bytes(3 * 40))
        for field, value in (("count", batch["count"] - 3), ("num_verts", batch["num_verts"] + 1)):
            bad = deepcopy(header)
            bad["batches"][1][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "[Bb]order"):
                self.renderer.render(bad, bytes(3 * 40))
        header["batches"] = []
        self.renderer.render(header, b"")
        self.assertTrue(grown.destroyed)
        self.assertTrue(new_output["buffer"].destroyed)

    def test_gpu_border_validates_spans_counts_widths_indices_and_failed_generation_state(self):
        header, raw, _, _ = _border_wire(fill_count=40)
        # Whole output exceeds this fake storage limit; its aligned tail fits.
        self.renderer.device.limits.update({"max-storage-buffer-binding-size": 3000, "max-buffer-size": 5000})
        self.renderer.render(header, raw)
        old_sources, old_outputs = self.renderer._border_sources.copy(), self.renderer._border_outputs.copy()
        def reject(bad, payload, message="border"):
            self.renderer.device.events.clear()
            with self.assertRaisesRegex((ValueError, KeyError), message):
                self.renderer.render(bad, payload)
            self.assertFalse(any(event[0] == "submit" for event in self.renderer.device.events))
            self.assertEqual(self.renderer._border_sources, old_sources)
            self.assertEqual(self.renderer._border_outputs, old_outputs)
        for field, value in (("fill_num_verts", -1), ("num_verts", 1), ("count", 1), ("index_offset", len(raw)),
                             ("offset", len(raw)), ("instances", True)):
            bad = deepcopy(header); bad["batches"][0][field] = value
            reject(bad, raw)
        for field, value in ((7, -1), (36, -1), (37, .5), (38, .5), (39, 1), (0, np.nan)):
            payload = bytearray(raw)
            ref = next(iter(header["border_data"].values()))
            payload[ref["offset"] + 4 * field:ref["offset"] + 4 * (field + 1)] = np.float32(value).tobytes()
            reject(header, payload)
        bad = deepcopy(header); bad["batches"][0]["border"]["hash"] = "f" * 32; bad["border_data"] = {}
        reject(bad, raw, "border cache miss")
        # Failed encoding after dispatch never commits the new camera state.
        bad = deepcopy(header); bad["batches"][0]["uniforms"]["frame_scale"] = .9
        bad["batches"].append({"kind": "generated", "pipeline": "invalid"})
        state = next(iter(old_outputs.values()))["state"]
        reject(bad, raw, "unsupported generated pipeline")
        self.assertEqual(next(iter(old_outputs.values()))["state"], state)
        for index in range(5):
            late = deepcopy(bad)
            late["batches"][0]["hash"] = f"failed-fill-{index}"
            resident = [buffer for buffer in self.renderer.device.buffers if not buffer.destroyed]
            reject(late, raw, "unsupported generated pipeline")
            self.assertEqual([buffer for buffer in self.renderer.device.buffers if not buffer.destroyed], resident)
        bad["batches"].pop()
        self.renderer.device.events.clear(); self.renderer.render(bad, raw)
        self.assertTrue(any(event[0] == "dispatch_workgroups" for event in self.renderer.device.events))
        self.assertNotEqual(next(iter(old_outputs.values()))["state"], state)

    def test_spatial_resolve_preserves_wire_uniforms_and_final_output_size(self):
        header, raw = _message(_draw(uniforms={"pixel_size": .02, "anti_alias_width": 1.25}),
                                supersample=2)
        before = deepcopy(header)
        image = self.renderer.render(header, raw)
        self.assertEqual(image.size, (64, 36))
        self.renderer._ensure_targets.assert_called_once_with((128, 72), 1)
        self.assertEqual(self.renderer._spatial_texture.size, (64, 36, 1))
        passes = [event for event in self.renderer.device.events if event[0] == "begin_render_pass"]
        self.assertEqual(len(passes), 2)
        packed = np.frombuffer(next(iter(self.renderer._generated_uniforms.values()))[0].data, dtype="f4")
        self.assertAlmostEqual(float(packed[27]), .01)
        self.assertEqual(float(packed[31]), 2.5)
        self.assertEqual(header, before)

    def test_spatial_resolve_scales_a_patchs_uniforms_as_any_draws(self):
        from manimcanvas.mobject.geometry import Square
        square = Square(fill_opacity=1, stroke_width=0, fill_border_width=4)
        header, raw = parse_geometry_message(serialize_scene(build_scene(square), GeometryCache(), renderer="triangles"))
        batch, = header["batches"]
        self.assertEqual(batch["pipeline"], "patch")
        batch["uniforms"].update(pixel_size=.02, anti_alias_width=1.25)
        for supersample in (1, 2):
            header["supersample"] = supersample
            before = deepcopy(header)
            self.draw((header, raw))
            # What its marks and its cover read, and what its strips' do.
            for name, count in (("_patch_uniforms", 1), ("_generated_uniforms", 2)):
                bound = getattr(self.renderer, name).values()
                self.assertEqual(len(bound), count)
                for buffer, _ in bound:
                    packed = np.frombuffer(buffer.data, dtype="f4")
                    with self.subTest(supersample=supersample, read_by=name):
                        self.assertAlmostEqual(float(packed[27]), .02 / supersample)
                        self.assertEqual(float(packed[31]), 1.25 * supersample)
            self.assertEqual(header, before)

    def test_coverage_rollover_loads_color_and_depth_and_replays_depth_only(self):
        draw = _mesh(pipeline="surface_depth")
        draw.coverage = True
        header, raw = _mesh_message(*([draw] * 256))
        self.renderer.render(header, raw)
        events = self.renderer.device.events
        passes = [event[1] for event in events if event[0] == "begin_render_pass"]
        self.assertEqual(len(passes), 2)
        self.assertEqual(passes[0]["depth_stencil_attachment"]["stencil_load_op"], "clear")
        self.assertEqual(passes[1]["color_attachments"][0]["load_op"], "load")
        self.assertEqual(passes[1]["depth_stencil_attachment"]["depth_load_op"], "load")
        self.assertEqual(passes[1]["depth_stencil_attachment"]["stencil_load_op"], "clear")
        refs = [event[1] for event in events if event[0] == "set_stencil_reference"]
        self.assertEqual(refs, [*range(1, 256), 1])
        names = [event[1].name for event in events if event[0] == "set_pipeline"]
        self.assertEqual(names, ["generated_surface_depth_coverage", "generated_surface_depth_depth_only"] * 256)
        self.assertEqual(len(self.renderer._generated_geometry), 1)
        self.assertEqual(len(self.renderer._generated_uniforms), 2)

    def test_a_patch_after_coverage_starts_on_a_clear_stencil(self):
        """A patch counts its winding on the stencil that an old recording's
        meshes leave their references on, so it opens a pass over the same
        colour and depth with the stencil cleared. A patch after a patch,
        and a mesh after one, draw on in the same pass."""
        from manimcanvas.mobject.geometry import Square
        covered = _mesh()
        covered.coverage = True
        mesh, drawn = _mesh_message(covered)
        square = Square(fill_opacity=1, stroke_width=0, fill_border_width=0)
        header, raw = parse_geometry_message(serialize_scene(build_scene(square), GeometryCache(), renderer="triangles"))
        (mesh,), (fill,) = mesh["batches"], header["batches"]
        self.assertEqual(fill["pipeline"], "patch")
        for offset in ("offset", "index_offset"):
            mesh[offset] += len(raw)
        header.update(batches=[deepcopy(batch) for batch in (mesh, mesh, fill, fill, mesh, fill)], supersample=1)
        passes = []
        for name, *args in self.draw((header, raw + drawn)):
            if name == "begin_render_pass":
                passes.append((args[0], [], []))
            elif passes and name == "set_pipeline":
                passes[-1][1].append(args[0].name)
            elif passes and name == "set_stencil_reference":
                passes[-1][2].append(args[0])
        mesh, fill = ["generated_surface_coverage"], [("patch", kind, False) for kind in ("mark_fan", "mark_patch", "cover")]
        self.assertEqual([names for _, names, _ in passes], [2 * mesh, 2 * fill + mesh, fill])
        self.assertEqual([references for _, _, references in passes], [[1, 2], [0, 0, 1], [0]])
        for number, (descriptor, _, _) in enumerate(passes):
            target = descriptor["depth_stencil_attachment"]
            with self.subTest(number=number):
                self.assertEqual(target["stencil_load_op"], "clear")
                self.assertEqual({target["depth_load_op"], descriptor["color_attachments"][0]["load_op"]},
                                 {"load" if number else "clear"})

    def test_texture_storage_and_bindings_retire_on_empty_frame_then_rehydrate(self):
        from PIL import Image
        encoded = io.BytesIO()
        Image.new("RGBA", (2, 2), "red").save(encoded, format="PNG")
        png = encoded.getvalue()
        header, _ = _message(_draw())
        batch = header["batches"][0]
        batch.update(pipeline="image", hash="image", stride=24, num_verts=3,
                     count=3, textures={"Texture": "red"})
        raw = bytes(72) + png
        header["texture_data"] = {"red": {"offset": 72, "nbytes": len(png)}}
        self.renderer.render(header, raw)
        original = self.renderer.texture_cache["red"]
        binding = next(iter(self.renderer._generated_textures.values()))
        self.renderer.render({**header, "texture_data": {}}, raw[:72])
        self.assertIs(self.renderer.texture_cache["red"], original)
        self.assertIs(next(iter(self.renderer._generated_textures.values())), binding)
        original.destroy.assert_not_called()
        self.renderer.render({**header, "batches": [], "texture_data": {}}, b"")
        original.destroy.assert_called_once()
        self.assertFalse(self.renderer.texture_cache)
        self.assertFalse(self.renderer._generated_textures)
        self.renderer.render(header, raw)
        self.assertIsNot(self.renderer.texture_cache["red"], original)
        self.assertIsNot(next(iter(self.renderer._generated_textures.values())), binding)

    def engine_frames(self, source):
        """_engine_scene, and message(alpha, cache): its frame as a viewer is
        sent it, the Transforms at ``alpha``, fills and strokes as ``source``."""
        self.enterContext(patch.dict(os.environ, MANIMS_PATCH_SOURCE=source, MANIMS_SURFACE="nets",
                                     MANIMS_NET_RUNS="1", MANIMS_PROGRAMS="gpu"))
        scene, shapes, moves = _engine_scene()

        def message(alpha, cache):
            for move in moves:
                move.interpolate(alpha)
            header, raw = parse_geometry_message(serialize_scene(scene, cache, renderer="triangles"))
            self.assertEqual([batch["pipeline"] for batch in header["batches"]],
                             ENGINE_BATCHES if scene.mobjects else [])
            return header, raw
        return scene, shapes, message

    def held(self):
        """What the driver retains, table by table."""
        return {name: dict(getattr(self.renderer, name)) for name in (
            "_generated_geometry", "_generated_uniforms", "_generated_textures", "_generated_paints",
            "_generated_paint_bindings", "_border_sources", "_border_outputs", "_object_tables", "_patch_uniforms",
            "_net_sources", "_net_outputs", "_net_patterns", "_net_scratch", "_program_sources",
            "_program_outputs", "_row_sources", "_row_outputs", "_row_scratch", "texture_cache")}

    def live(self):
        return [buffer for buffer in self.renderer.device.buffers if not buffer.destroyed]

    def draw(self, message):
        """Render ``message``; returns the frame's events."""
        self.renderer.device.events.clear()
        self.renderer.render(*message)
        return list(self.renderer.device.events)

    def work(self, events):
        """The events that make or move something on the GPU before the scene pass."""
        return [event[0] for event in events
                if event[0] in ("begin_compute_pass", "dispatch_workgroups", "copy_buffer_to_buffer", "write_buffer")]

    def test_every_engine_batch_is_drawn_in_order_kept_and_retired(self):
        self.check_engine_frames("rows")

    def test_every_engine_batch_is_drawn_in_order_kept_and_retired_from_records(self):
        self.check_engine_frames("records")

    def check_engine_frames(self, source):
        from manimcanvas.constants import RIGHT
        from wgpu import BufferUsage
        scene, _, message = self.engine_frames(source)
        cache = GeometryCache()
        events = self.draw(message(.3, cache))
        # Everything is computed first, then one pass draws the batches in
        # order and one resolves it.
        scene_pass, resolve_pass = [i for i, event in enumerate(events) if event[0] == "begin_render_pass"]
        self.assertTrue(self.work(events))
        self.assertFalse(self.work(events[scene_pass:]))

        def batch_pipeline(name):
            """The batch a pipeline of the scene pass draws, a patch's strips its own."""
            if isinstance(name, tuple):
                return "patch_depth" if name[2] else "patch"
            if "_strip_" in name:
                return "patch_depth" if "_depth_" in name else "patch"
            return name.removeprefix("generated_")
        self.assertEqual([name for name, _ in groupby(
            batch_pipeline(event[1].name) for event in events[scene_pass:resolve_pass] if event[0] == "set_pipeline")],
            ENGINE_BATCHES)
        draws = [event for event in events if event[0] in ("draw", "draw_indexed")]
        held, live = self.held(), self.live()
        empty = {"rows": {"_border_sources"}, "records": {"_row_sources", "_row_outputs", "_row_scratch"}}[source]
        self.assertEqual({name for name, table in held.items() if not table}, empty)

        # The same frame again sends nothing, makes nothing and draws the same.
        made = len(self.renderer.device.buffers)
        header, raw = message(.3, cache)
        self.assertEqual(raw, b"")
        events = self.draw((header, raw))
        self.assertEqual(self.work(events), [])
        self.assertEqual(len(self.renderer.device.buffers), made)
        self.assertEqual(self.held(), held)
        self.assertEqual([event for event in events if event[0] in ("draw", "draw_indexed")], draws)

        # A pan makes the uniforms of the new camera and computes nothing.
        scene.camera.frame.shift(.05 * RIGHT)
        header, raw = message(.3, cache)
        self.assertEqual(raw, b"")
        events = self.draw((header, raw))
        self.assertEqual(self.work(events), [])
        uniforms = ("_generated_uniforms", "_patch_uniforms")
        old = [binding[0] for name in uniforms for binding in held[name].values()]
        new = self.renderer.device.buffers[made:]
        self.assertEqual(len(new), len(old))
        self.assertTrue(all(buffer.usage == BufferUsage.UNIFORM for buffer in new))
        submitted = next(i for i, event in enumerate(events) if event[0] == "submit")
        self.assertEqual({event[1] for event in events[submitted:] if event[0] == "destroy"}, set(old))
        self.assertEqual({name: table for name, table in self.held().items() if name not in uniforms},
                         {name: table for name, table in held.items() if name not in uniforms})

        # The Transforms move on: their programs, the path's border strips and
        # the surface's net are computed again where they were, a pass each (the
        # path's program and the surface's evaluated, the path's finalized).
        live = self.live()
        header, raw = message(.6, cache)
        self.assertEqual(raw, b"")
        work = self.work(self.draw((header, raw)))
        self.assertEqual((work.count("begin_compute_pass"), work.count("dispatch_workgroups")), (3, 3 + 1 + 1))
        self.assertEqual(self.live(), live)

        # An empty frame retires everything once it is submitted, and the
        # scene drawn again is sent whole and made again.
        textures = list(self.renderer.texture_cache.values())
        mobjects, groups = scene.mobjects[:], scene.render_groups[:]
        scene.mobjects.clear()
        scene.render_groups.clear()
        events = self.draw(message(.6, cache))
        submitted = next(i for i, event in enumerate(events) if event[0] == "submit")
        self.assertTrue(all(i > submitted for i, event in enumerate(events) if event[0] == "destroy"))
        self.assertEqual(self.live(), [])
        for texture in textures:
            texture.destroy.assert_called_once()
        self.assertFalse(any(self.held().values()))
        scene.mobjects.extend(mobjects)
        scene.render_groups.extend(groups)
        header, raw = message(.3, cache)
        self.assertFalse(any(batch.get("cached") for batch in header["batches"]))
        self.draw((header, raw))
        self.assertEqual({name: len(table) for name, table in self.held().items()},
                         {name: len(table) for name, table in held.items()})

    def test_a_failed_engine_frame_is_rolled_back(self):
        self.check_failed_engine_frame("rows")

    def test_a_failed_engine_frame_is_rolled_back_from_records(self):
        self.check_failed_engine_frame("records")

    def check_failed_engine_frame(self, source):
        from manimcanvas.animation.transform import Transform
        from manimcanvas.constants import GREEN, RIGHT, UP, YELLOW
        from manimcanvas.mobject.geometry import Square
        scene, shapes, message = self.engine_frames(source)
        first = message(.3, None)
        self.draw(first)
        held, live = self.held(), self.live()
        shapes.painted.set_fill([GREEN, YELLOW], opacity=.6)
        shapes.left.set_fill(YELLOW, opacity=.5)
        for shape in (shapes.line, shapes.ball, shapes.textured, shapes.dots, shapes.image):
            shape.shift(.1 * UP)
        scene.camera.frame.shift(.05 * RIGHT)
        header, raw = message(.6, None)
        failing = deepcopy(header)
        failing["batches"].append({"kind": "generated", "pipeline": "invalid"})
        with self.assertRaisesRegex(ValueError, "unsupported generated pipeline"):
            self.draw((failing, raw))
        events = self.renderer.device.events
        work = self.work(events)
        self.assertTrue(work, "the frame was being made")
        self.assertFalse(any(event[0] == "submit" for event in events))
        self.assertEqual(self.live(), live)
        self.assertEqual(self.held(), held)
        # One that fails at its first batch, once all it would draw from is
        # made: here an object table, a program and its endpoints, and nets in
        # more steps than are held, for which the scratch grows and stays.
        def standing():
            scratch = [*self.renderer._net_scratch.values(), *self.renderer._row_scratch.values()]
            return ([buffer for buffer in self.live() if buffer not in scratch],
                    {name: table for name, table in self.held().items() if not name.endswith("_scratch")})
        encode, new, stood = self.renderer._encode_generated, set(), standing()

        def encoding(*args, **kwargs):
            new.update(name for name, table in self.held().items() if table.keys() - held[name].keys())
            return encode(*args, **kwargs)
        shapes.left.set_fill(opacity=.5)
        move = Transform(shapes.deep, Square(side_length=.7, fill_color=GREEN, fill_opacity=1, stroke_width=0,
                                             fill_border_width=3).shift(RIGHT))
        move.begin()
        move.interpolate(.3)
        scene.camera.frame.scale(.2)
        more, more_raw = message(.3, None)
        more["batches"].insert(0, {"kind": "generated", "pipeline": "invalid"})
        with patch.object(self.renderer, "_encode_generated", encoding), \
                self.assertRaisesRegex(ValueError, "unsupported generated pipeline"):
            self.draw((more, more_raw))
        sources = {"rows": {"_row_sources", "_row_outputs"}, "records": {"_border_sources"}}[source]
        self.assertLessEqual({"_object_tables", "_border_outputs", "_net_outputs", "_net_patterns", "_net_sources",
                              "_program_sources", "_program_outputs", "_generated_paints"} | sources, new)
        self.assertEqual(standing(), stood)
        held = self.held()
        # The frame on screen is drawn again from what is held.
        made = len(self.renderer.device.buffers)
        self.assertEqual(self.work(self.draw(first)), [])
        self.assertEqual(len(self.renderer.device.buffers), made)
        self.assertEqual(self.held(), held)
        # And the one that failed, whole.
        self.assertEqual(self.work(self.draw((header, raw))), work)
        self.assertEqual({name: len(table) for name, table in self.held().items()},
                         {name: len(table) for name, table in held.items()})
        self.assertNotEqual(self.held(), held)

    def check_refusals(self, source, cases):
        """Each of ``cases``, a name, the error and a change of the header
        and payload, is refused whole: nothing submitted, kept or forgotten."""
        _, _, message = self.engine_frames(source)
        good = message(.3, None)
        self.draw(good)
        held, live = self.held(), self.live()
        for name, error, change in cases:
            with self.subTest(name, error=error):
                header, raw = deepcopy(good[0]), bytearray(good[1])
                change(header, raw)
                with self.assertRaisesRegex((KeyError, ValueError), error):
                    self.draw((header, bytes(raw)))
                self.assertNotIn("submit", {event[0] for event in self.renderer.device.events})
                self.assertEqual(self.live(), live)
                self.assertEqual(self.held(), held)
        self.assertEqual(self.work(self.draw(good)), [])

    def test_a_malformed_table_of_an_engine_frame_is_refused(self):
        def case(name, error, change):
            # change(table, the hash and span of its first definition, raw)
            return name, error, lambda header, raw: change(header[name], *next(iter(header[name].items())), raw)

        def write(value):
            return lambda table, key, span, raw: struct.pack_into("<f", raw, span["offset"], value)
        cases = []
        for name, no_table, no_hash, no_span, nonfinite, redefined in (
                ("program_data", "program sources must be an object", "invalid program source hash",
                 "invalid program source span", "program source rows must be finite", "program source hash redefined"),
                ("net_data", "net definitions must be an object", "invalid net hash", "invalid net definition span",
                 "net control points must be finite", "net hash redefined"),
                ("border_data", "border definitions must be an object", "invalid border hash",
                 "invalid border definition span", "invalid border coefficients", "border hash redefined"),
                ("object_data", "object table definitions must be an object", "invalid object table hash",
                 "invalid object table span", None, "object table hash redefined")):
            cases += [
                (name, no_table, lambda header, raw, name=name: header.update({name: []})),
                case(name, no_hash, lambda table, key, span, raw: table.update(x=table.pop(key))),
                case(name, no_span, lambda table, key, span, raw: table.update({key: None})),
                case(name, no_span, lambda table, key, span, raw: span.update(offset=len(raw))),
                case(name, no_span, lambda table, key, span, raw: span.update(nbytes=span["nbytes"] + 1)),
                case(name, redefined, write(1.25))]
            if nonfinite:
                cases.append(case(name, nonfinite, write(np.nan)))
        self.check_refusals("records", cases)

    def test_a_malformed_batch_of_an_engine_frame_is_refused(self):
        painted, run, line, nets, path, surface = 0, 2, 5, 6, 10, 12
        unknown = "f" * 32
        uniforms = {"uniforms": {"frame_scale": -1}}
        self.check_refusals("records", [
            (ENGINE_BATCHES[index], error, lambda header, raw, index=index, change=change: change(
                header["batches"][index], header["batches"])) for index, error, change in (
                (path, "program source cache miss",
                 lambda batch, _: batch["program"].update(sources=[unknown, unknown])),
                (path, "program source does not match", lambda batch, _: batch["program"].update(rows=1)),
                (path, "curve records do not match its patch",
                 lambda batch, batches: batch.update(program=batches[surface]["program"])),
                (surface, "rows do not match its net",
                 lambda batch, batches: batch.update(program=batches[path]["program"])),
                (nets, "requires a format 7 net descriptor", lambda batch, _: batch.update(net=[])),
                (nets, "requires a format 7 net descriptor", lambda batch, _: batch["net"].pop()),
                (nets, "invalid surface net descriptor", lambda batch, _: batch.update(indexed=True)),
                (nets, "invalid surface net descriptor", lambda batch, _: batch["net"][1].update(nu=4)),
                (nets, "invalid surface net descriptor", lambda batch, _: batch["net"][1].update(density=-1)),
                (nets, "invalid surface net vertex or draw count", lambda batch, _: batch.update(count=6)),
                (nets, "net cache miss", lambda batch, _: batch["net"][1].update(hash=unknown)),
                (nets, "net definition does not match",
                 lambda batch, batches: batch["net"][1].update(hash=batches[nets + 1]["net"]["hash"])),
                (nets, "invalid surface net uniforms", lambda batch, _: batch.update(uniforms)),
                (painted, "requires a format 5 border descriptor", lambda batch, _: batch.update(border=None)),
                (painted, "geometry layout or draw count", lambda batch, _: batch["border"].update(num_curves=5)),
                (painted, "geometry layout or draw count", lambda batch, _: batch.update(count=3)),
                (painted, "invalid patch object table reference", lambda batch, _: batch.update(objects=None)),
                (painted, "object table cache miss", lambda batch, _: batch["objects"].update(hash=unknown)),
                (painted, "border cache miss", lambda batch, _: batch["border"].update(hash=unknown)),
                (painted, "border definition curve count",
                 lambda batch, batches: batch["border"].update(hash=batches[run]["border"]["hash"])),
                (painted, "invalid GPU border generation uniforms", lambda batch, _: batch.update(uniforms)),
                (painted, "owns its samples without a coverage", lambda batch, _: batch.update(coverage=True)),
                (line, "coverage ownership requires surface", lambda batch, _: batch.update(coverage=True)),
                (line, "cached generated geometry layout changed", lambda batch, _: batch.update(num_verts=6)),
                (line, "extends beyond payload", lambda batch, _: batch.update(hash=unknown, offset=1 << 30)),
                (line, "a non-generated operation", lambda batch, _: batch.update(kind="vmobject")))] + [
            ("the frame", error, lambda header, raw, change=change: header.update(change)) for error, change in (
                ("a program requires a format 7", {"format_version": 6}),
                ("sample count must be 1 or 4", {"samples": 2}),
                ("supersample factor must be 1 or 2", {"supersample": 3}))])

    def test_malformed_row_sources_of_an_engine_frame_are_refused(self):
        unknown = "f" * 32

        def rows(change):
            return lambda header, raw: change(header["batches"][0]["rows"], header["batches"][0]["row_paints"])

        def narrow(header, raw):
            # The same path under another name, its last row's border width less than none.
            batch = header["batches"][0]
            header["program_data"][unknown] = span = header["program_data"][batch["rows"][0]]
            struct.pack_into("<f", raw, span["offset"] + span["nbytes"] - 4, -1)
            header["program_data"].pop(batch["rows"][0])
            batch["rows"][0] = unknown
        self.check_refusals("rows", [("patch", *case) for case in (
            ("invalid row sources", lambda header, raw: header["batches"][0].update(row_paints=None)),
            ("invalid row sources", rows(lambda keys, paints: paints.pop())),
            ("invalid row sources", rows(lambda keys, paints: keys.clear() or paints.clear())),
            ("invalid row sources", rows(lambda keys, paints: keys.__setitem__(0, "x"))),
            ("invalid row sources", rows(lambda keys, paints: keys.__setitem__(0, ["x"]))),
            ("row source cache miss", rows(lambda keys, paints: keys.__setitem__(0, unknown))),
            ("invalid row source", rows(lambda keys, paints: keys.__setitem__(0, paints[0]))),
            ("paint does not match its rows", rows(lambda keys, paints: paints.__setitem__(0, keys[0]))),
            ("do not match their patch run", lambda header, raw: header["batches"][0]["border"].update(num_curves=5)),
            ("border widths must be nonnegative", narrow))] + [
            ("stroke", "do not match their stroke", lambda header, raw: header["batches"][1].update(instances=1))])

    def test_a_shape_drawn_twice_has_an_output_a_draw(self):
        """What is made of a shape depends on its draw's uniforms, so two
        draws of one shape share its source and have an output each. Outputs
        are numbered among the draws of their shape: another shape put under
        them makes its own and moves none."""
        from manimcanvas.constants import BLUE, RED
        from manimcanvas.mobject.geometry import Circle, Square
        from manimcanvas.mobject.three_dimensions import Sphere
        square = Square(side_length=1, fill_color=RED, fill_opacity=1, stroke_width=0, fill_border_width=4)
        sphere = Sphere(radius=.5, resolution=(5, 5))
        shapes = [square, square.copy().fix_in_frame(), sphere, sphere.copy().fix_in_frame()]
        # Its stroke keeps its fill out of the first square's batch.
        under = Circle(fill_color=BLUE, fill_opacity=.5, stroke_width=4, fill_border_width=4)
        for source, shared, passes in (("rows", "_row_outputs", 2), ("records", "_border_sources", 1)):
            with self.subTest(source), patch.dict(os.environ, MANIMS_PATCH_SOURCE=source, MANIMS_SURFACE="nets"):
                cache = GeometryCache()

                def frame(*mobjects):
                    message = parse_geometry_message(serialize_scene(
                        build_scene(*mobjects, resolution=(480, 270), samples=4), cache, renderer="triangles"))
                    return [batch["hash"] for batch in message[0]["batches"]], self.draw(message)
                (flat, fixed_flat, solid, fixed_solid), events = frame(*shapes)
                self.assertEqual((flat, solid), (fixed_flat, fixed_solid))
                self.assertEqual([len(getattr(self.renderer, shared)), len(self.renderer._net_sources)], [1, 1])
                self.assertEqual([len(self.renderer._border_outputs), len(self.renderer._net_outputs)], [2, 2])
                kept = {name: dict(getattr(self.renderer, name)) for name in ("_border_outputs", "_net_outputs")}
                made = [output["buffer"] for outputs in kept.values() for output in outputs.values()]
                self.assertEqual(len(set(made)), 4)
                drawn = [event[2] for event in events if event[0] == "set_vertex_buffer" and event[2] in made]
                self.assertEqual(list(dict.fromkeys(drawn)), made, "each draw reads its own")
                _, events = frame(under, *shapes)
                self.assertEqual(self.work(events).count("begin_compute_pass"), passes, "the new shape's alone")
                for name, outputs in kept.items():
                    for key, output in outputs.items():
                        self.assertIs(getattr(self.renderer, name)[key], output)
                self.assertEqual(len(self.renderer._border_outputs), 3)
                frame()

    def test_a_patchs_larger_reservation_replaces_its_strip_pattern(self):
        """A zoom past what is reserved sends nothing and draws the patch's
        strips by a longer pattern; the one it replaces goes once the frame
        is submitted, or every zoom would leave one behind."""
        from manimcanvas.mobject.geometry import Circle
        from manimcanvas.web.gpu_border_geometry import border_indices
        circle = Circle(radius=.2, fill_opacity=1, stroke_width=0, fill_border_width=4)
        scene, cache = build_scene(circle, resolution=(480, 270)), GeometryCache()

        def frame():
            message = parse_geometry_message(serialize_scene(scene, cache, renderer="triangles"))
            batch, = message[0]["batches"]
            return batch, self.draw(message)
        first, _ = frame()
        resources = self.renderer._generated_geometry[first["hash"]]
        for _ in range(2):
            (capacity, pattern), = resources["index_buffers"].items()
            scene.camera.frame.scale(1 / 4)
            batch, events = frame()
            (reserved, longer), = resources["index_buffers"].items()
            self.assertTrue(batch["cached"])
            self.assertEqual(reserved, batch["border"]["capacity"])
            self.assertGreater(reserved, capacity)
            self.assertEqual(longer.data, border_indices(batch["border"]["num_curves"], 0, reserved).tobytes())
            self.assertIn(("set_index_buffer", longer, "uint32"), events)
            self.assertTrue(pattern.destroyed)
            submitted = next(i for i, event in enumerate(events) if event[0] == "submit")
            self.assertGreater(events.index(("destroy", pattern)), submitted)

    def test_a_patchs_paint_is_one_buffer_its_cover_and_strips_read(self):
        from manimcanvas.constants import BLUE, GREEN, RED, YELLOW
        from manimcanvas.mobject.geometry import Square
        square = Square(side_length=3, stroke_width=0, fill_border_width=4).set_fill([RED, BLUE], opacity=.5)
        scene, cache = build_scene(square, resolution=(64, 36)), GeometryCache()

        def message(samples):
            header, raw = parse_geometry_message(serialize_scene(scene, cache, renderer="triangles"))
            self.assertIn("paint_hash", header["batches"][0])
            return {**header, "samples": samples}, raw
        paints, bindings = self.renderer._generated_paints, self.renderer._generated_paint_bindings
        self.draw(message(4))
        (key, (material, data)), = paints.items()
        self.assertEqual(material.data, data)
        self.assertEqual(set(bindings), {("patch", 0, key), ("generated_paint_strip_cover", 4, key)})
        for group in bindings.values():
            self.assertIs(group["entries"][0]["resource"]["buffer"], material)
        # At another sample count the cover keeps its binding, and the strips'
        # pipeline, whose layout is its own, binds the same material.
        cover = bindings["patch", 0, key]
        self.draw(message(1))
        self.assertIs(paints[key][0], material)
        self.assertEqual(set(bindings), {("patch", 0, key), ("generated_paint_strip_cover", 1, key)})
        self.assertIs(bindings["patch", 0, key], cover)
        # Another paint over the same points: the geometry stays, and the
        # material it replaces goes once the frame is submitted.
        geometry = dict(self.renderer._generated_geometry)
        square.set_fill([GREEN, YELLOW], opacity=.5)
        header, raw = message(1)
        self.assertTrue(header["batches"][0]["cached"])
        missing = deepcopy(header)
        missing["batches"][0]["paint_hash"] = "f" * 32
        with self.assertRaisesRegex(KeyError, "paint cache miss"):
            self.draw((missing, raw))
        self.assertEqual(list(paints), [key])
        self.assertFalse(material.destroyed)
        events = self.draw((header, raw))
        submitted = next(i for i, event in enumerate(events) if event[0] == "submit")
        self.assertGreater(events.index(("destroy", material)), submitted)
        self.assertEqual(self.renderer._generated_geometry, geometry)
        self.assertEqual(list(paints), [("hash", header["batches"][0]["paint_hash"])])
        self.assertEqual({binding[2] for binding in bindings}, set(paints))

    def test_independent_triangle_area_reference_covers_boundary_pixels(self):
        from tests.coverage_reference import exact_triangle_coverage
        coverage = exact_triangle_coverage([[0, 0], [2, 0], [0, 2]], (2, 2))
        np.testing.assert_array_equal(coverage, [[1, .5], [.5, 0]])
        self.assertEqual(coverage.sum(), 2)


@unittest.skipUnless(os.environ.get("MANIMS_TEST_GPU") == "1", "real WebGPU check not requested")
class GeneratedWgpuPixels(unittest.TestCase):
    def test_filled_camera_facing_strokes_do_not_sink_into_their_fill(self):
        from manimcanvas.web.triangle_scene import prepare_triangle_frame
        self.check_filled_camera_facing_strokes({
            "records": partial(prepare_triangle_frame, coalesce=False),
            "rows": partial(prepare_triangle_frame, patch_rows=True, coalesce=False)}, serialize_generated_frame)

    def test_filled_camera_facing_strokes_do_not_sink_into_a_mesh(self):
        from tests.phase_a.triangle_geometry import LyonFillTessellator
        from tests.phase_a.triangle_scene import prepare_triangle_frame
        self.check_filled_camera_facing_strokes({
            "mesh": partial(prepare_triangle_frame, tessellator=LyonFillTessellator(), fill_borders=True,
                            coalesce=False)}, serialize_mesh_frame)

    def check_filled_camera_facing_strokes(self, prepares, serialize):
        from dataclasses import replace
        from manimcanvas.mobject.geometry import Square
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        renderer = WgpuRenderer()
        self.addCleanup(renderer.close)
        for angle in (0, 35):
            for source, prepare in prepares.items():
                with self.subTest(angle=angle, source=source):
                    squares = [Square(side_length=.4, stroke_width=6,
                        stroke_color="#ff0000", fill_color="#0088ff", fill_opacity=1)
                        .shift([x, y, 0]).apply_depth_test().set_flat_stroke(False)
                        for x in (-5, 0, 5) for y in (-1, 0, 1)]
                    scene = build_scene(*squares, resolution=(768, 432), samples=4)
                    scene.camera.frame.reorient(0, angle, 0)
                    def render(value):
                        return np.asarray(renderer.render(*parse_geometry_message(
                            serialize(value, scene.camera.uniforms))))
                    actual = prepare(scene)
                    # Separate squares cannot occlude one another. Painter rendering
                    # is an independent reference for their complete outlines.
                    reference = replace(actual, draws=[replace(d,
                        pipeline=d.pipeline.removesuffix("_depth"),
                        uniforms=dict(d.uniforms, stroke_on_fill=0)) for d in actual.draws])
                    np.testing.assert_array_equal(render(actual), render(reference))
                    # The repair must not turn depth off: a foreground surface still
                    # hides both fill and stroke, irrespective of submission order.
                    cover = Square(side_length=14, fill_opacity=1, fill_color="#00ff00",
                                   stroke_width=0).shift([0, 0, 1]).apply_depth_test()
                    for objects in ([cover, *squares], [*squares, cover]):
                        scene.mobjects[:] = objects
                        scene.render_groups[0].set_submobjects(objects)
                        pixels = render(prepare(scene))
                        np.testing.assert_array_equal(pixels[216, 384], [0, 255, 0, 255])
                        # Every formerly red stroke pixel is covered too.
                        old = render(actual)
                        red = (old[:, :, 0] > 200) & (old[:, :, 1] < 30)
                        self.assertGreater(np.count_nonzero(red), 0)
                        self.assertTrue(np.all(pixels[red, 1] == 255))

    def test_real_tex_101_glyph_fast_path_is_identical_to_stencil_at_both_zooms(self):
        from dataclasses import replace
        from tests.phase_a.triangle_geometry import LyonFillTessellator
        from tests.phase_a.triangle_scene import TriangleMeshCache, coalesce_draws, prepare_triangle_frame
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        from tests.renderer_quality_fixtures import _configure_camera, build_quality_frame
        renderer, tessellator, cache = WgpuRenderer(), LyonFillTessellator(), TriangleMeshCache()
        quality = build_quality_frame("tex", border_policy="production_default")
        for zoom in (1, 2):
            _configure_camera(quality.scene, zoom, (.37, .19))
            frame = prepare_triangle_frame(quality.scene, tessellator, mesh_cache=cache,
                                            fill_borders=True, coalesce=False)
            self.assertEqual(len(frame.draws), 101)
            self.assertTrue(all(not draw.coverage for draw in frame.draws))
            reference = replace(frame, samples=4, supersample=2,
                                 draws=[replace(draw, coverage=True) for draw in frame.draws])
            actual = replace(frame, samples=4, supersample=2, draws=coalesce_draws(frame.draws))
            self.assertEqual(len(actual.draws), 1)
            expected = renderer.render(*parse_geometry_message(
                serialize_mesh_frame(reference, quality.scene.camera.uniforms)))
            observed = renderer.render(*parse_geometry_message(
                serialize_mesh_frame(actual, quality.scene.camera.uniforms)))
            np.testing.assert_array_equal(observed, expected)
        renderer.close()

    def test_real_tex_101_glyphs_draw_in_one_run_what_they_draw_apart(self):
        from dataclasses import replace
        from manimcanvas.web.triangle_scene import LeafCache, coalesce_draws, prepare_triangle_frame
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        from tests.renderer_quality_fixtures import _configure_camera, build_quality_frame
        renderer = WgpuRenderer()
        self.addCleanup(renderer.close)
        quality = build_quality_frame("tex", border_policy="production_default")
        for rows in (False, True):
            cache = LeafCache()
            for zoom in (1, 2):
                with self.subTest(rows=rows, zoom=zoom):
                    _configure_camera(quality.scene, zoom, (.37, .19))
                    apart = replace(prepare_triangle_frame(quality.scene, leaf_cache=cache, patch_rows=rows,
                                                           coalesce=False), samples=4, supersample=2)
                    self.assertEqual(len(apart.draws), 101)
                    run = replace(apart, draws=coalesce_draws(apart.draws, border_cache=cache.gpu_border_cache))
                    self.assertEqual(len(run.draws), 1)
                    expected, observed = (renderer.render(*parse_geometry_message(
                        serialize_generated_frame(frame, quality.scene.camera.uniforms))) for frame in (apart, run))
                    np.testing.assert_array_equal(observed, expected)

    def test_opaque_painter_fast_path_is_pixel_identical_to_per_object_stencil(self):
        from dataclasses import replace
        from manimcanvas.mobject.geometry import Circle, Square
        from tests.phase_a.triangle_geometry import LyonFillTessellator
        from tests.phase_a.triangle_scene import TriangleMeshCache, coalesce_draws, prepare_triangle_frame
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        renderer, tessellator, cache = WgpuRenderer(), LyonFillTessellator(), TriangleMeshCache()
        red = Square(fill_color="#ff0000", fill_opacity=1, stroke_width=0, fill_border_width=20)
        blue = Circle(fill_color="#0000ff", fill_opacity=1, stroke_width=0, fill_border_width=20).shift([.2, .1, 0])
        red.uniforms["clip_plane"] = blue.uniforms["clip_plane"] = [1, 0, 0, .7]
        scene = build_scene(red, blue, resolution=(128, 72))
        for offset in (0, .037, .081):
            scene.camera.frame.shift([offset, offset / 2, 0]).scale(.93)
            for shapes in ((red, blue), (blue, red)):
                scene.render_groups[0].set_submobjects(list(shapes))
                scene.mobjects[:] = shapes
                frame = prepare_triangle_frame(scene, tessellator, mesh_cache=cache,
                                                fill_borders=True, coalesce=False)
                self.assertEqual(len(frame.draws), 2)
                self.assertTrue(all(not draw.coverage for draw in frame.draws))
                for samples in (1, 4):
                    for supersample in (1, 2):
                        reference = replace(frame, samples=samples, supersample=supersample,
                            draws=[replace(draw, coverage=True) for draw in frame.draws])
                        actual = replace(frame, samples=samples, supersample=supersample,
                                         draws=coalesce_draws(frame.draws))
                        self.assertEqual(len(actual.draws), 1)
                        expected = renderer.render(*parse_geometry_message(
                            serialize_mesh_frame(reference, scene.camera.uniforms)))
                        observed = renderer.render(*parse_geometry_message(
                            serialize_mesh_frame(actual, scene.camera.uniforms)))
                        np.testing.assert_array_equal(observed, expected)
                        np.testing.assert_array_equal(np.asarray(observed)[36, 64, :3],
                            [0, 0, 255] if shapes[-1] is blue else [255, 0, 0])
        renderer.close()

    def test_overlapping_opaque_fills_draw_in_one_run_what_they_draw_apart(self):
        from dataclasses import replace
        from manimcanvas.mobject.geometry import Circle, Square
        from manimcanvas.web.triangle_scene import LeafCache, coalesce_draws, prepare_triangle_frame
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        renderer = WgpuRenderer()
        self.addCleanup(renderer.close)
        red = Square(fill_color="#ff0000", fill_opacity=1, stroke_width=0, fill_border_width=20)
        blue = Circle(fill_color="#0000ff", fill_opacity=1, stroke_width=0, fill_border_width=20).shift([.2, .1, 0])
        red.uniforms["clip_plane"] = blue.uniforms["clip_plane"] = [1, 0, 0, .7]
        for rows in (False, True):
            scene, cache = build_scene(red, blue, resolution=(128, 72)), LeafCache()
            for offset in (0, .037, .081):
                scene.camera.frame.shift([offset, offset / 2, 0]).scale(.93)
                for shapes in ((red, blue), (blue, red)):
                    scene.render_groups[0].set_submobjects(list(shapes))
                    scene.mobjects[:] = shapes
                    frame = prepare_triangle_frame(scene, leaf_cache=cache, patch_rows=rows, coalesce=False)
                    self.assertEqual(len(frame.draws), 2)
                    run = coalesce_draws(frame.draws, border_cache=cache.gpu_border_cache)
                    self.assertEqual(len(run), 1)
                    for samples in (1, 4):
                        for supersample in (1, 2):
                            with self.subTest(rows=rows, offset=offset, over=shapes[-1], samples=samples,
                                              supersample=supersample):
                                expected, observed = (np.asarray(renderer.render(*parse_geometry_message(
                                    serialize_generated_frame(replace(frame, samples=samples, supersample=supersample,
                                                                      draws=draws), scene.camera.uniforms))))
                                    for draws in (frame.draws, run))
                                np.testing.assert_array_equal(observed, expected)
                                np.testing.assert_array_equal(observed[36, 64, :3],
                                    [0, 0, 255] if shapes[-1] is blue else [255, 0, 0])

    def test_coverage_union_is_once_per_sample_and_nearest_depth_is_retained(self):
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        renderer = WgpuRenderer()
        draw = _mesh(pipeline="surface_depth")
        # Fill comes first. The overlapping border lies closer to the camera;
        # it contributes no second alpha but must still update scene depth.
        border = draw.vertices.copy()
        border["point"][:, 2] = .5
        border["d_normal_point"][:, 2] = .501
        draw.vertices = np.concatenate([draw.vertices, border])
        draw.indices = np.concatenate([draw.indices, draw.indices + 4])
        draw.count = 12
        draw.coverage = True
        middle = _draw((0, 1, 0, 1), pipeline="surface_depth")
        middle.vertices["point"][:, 2] = .25
        middle.vertices["d_normal_point"][:, 2] = .251
        for samples in (1, 4):
            for supersample in (1, 2):
                image = renderer.render(*_mesh_message(draw, middle, samples=samples, supersample=supersample))
                np.testing.assert_allclose(np.asarray(image)[18, 32], [128, 0, 0, 128], atol=1)
                # An earlier occluder hides the fill, so its failed depth test
                # must not claim stencil coverage against the closer border.
                image = renderer.render(*_mesh_message(middle, draw, samples=samples, supersample=supersample))
                np.testing.assert_allclose(np.asarray(image)[18, 32], [128, 127, 0, 255], atol=1)
        renderer.close()

    def test_coverage_reference_rollover_matches_independent_object_compositing(self):
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        renderer = WgpuRenderer()
        ordinary = _mesh((.7, .2, .9, .05))
        covered = deepcopy(ordinary)
        covered.indices = np.tile(ordinary.indices, 2)
        covered.count = 12
        covered.coverage = True
        expected = renderer.render(*_mesh_message(*([ordinary] * 256), samples=4, supersample=2))
        actual = renderer.render(*_mesh_message(*([covered] * 256), samples=4, supersample=2))
        np.testing.assert_array_equal(actual, expected)
        renderer.close()

    def test_paint_storage_updates_change_pixels_without_geometry_upload(self):
        from manimcanvas.web.geometry import GeometryCache
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        renderer, cache = WgpuRenderer(), GeometryCache()
        draw = _mesh(pipeline="paint")
        draw.paint = _constant_paint([1, 0, 0, .5])
        before = np.asarray(renderer.render(*_mesh_message(draw, cache=cache, samples=4, supersample=2)))
        geometry = next(iter(renderer._generated_geometry.values()))["buffer"]
        draw.paint = _constant_paint([0, 0, 1, .75])
        header, raw = _mesh_message(draw, cache=cache, samples=4, supersample=2)
        self.assertTrue(header["batches"][0]["cached"])
        self.assertEqual(len(raw), 96, "a new affine paint sends only its binary coefficients")
        after = np.asarray(renderer.render(header, raw))
        self.assertIs(next(iter(renderer._generated_geometry.values()))["buffer"], geometry)
        np.testing.assert_allclose(before[18, 32], [128, 0, 0, 128], atol=1)
        np.testing.assert_allclose(after[18, 32], [0, 0, 191, 191], atol=1)
        renderer.close()

    def test_a_patchs_paint_changes_its_pixels_and_no_geometry(self):
        from manimcanvas.mobject.geometry import Square
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        # Beside the affine paint's coefficients: the colours, one row of
        # stroke and fill for each of the nine points, or the four curve
        # records, which hold their fill's.
        for source, colours in (("rows", 9 * 8 * 4), ("records", 4 * 44 * 4)):
            with self.subTest(source=source), patch.dict(os.environ, MANIMS_PATCH_SOURCE=source):
                renderer, cache = WgpuRenderer(), GeometryCache()
                self.addCleanup(renderer.close)
                square = Square(side_length=4, stroke_width=0)
                scene = build_scene(square, resolution=(64, 36), background=(0, 0, 0, 0))

                def frame(first, last):
                    _ramp(square, first, last)
                    return parse_geometry_message(serialize_scene(scene, cache, renderer="triangles"))
                before = np.asarray(renderer.render(*frame((1, 0, 0, .5), (0, 0, 1, .5))))
                geometry = next(iter(renderer._generated_geometry.values()))["buffer"]
                header, raw = frame((0, 1, 0, .75), (0, 0, 1, .75))
                self.assertTrue(header["batches"][0]["cached"])
                self.assertEqual([paint["nbytes"] for paint in header["paint_data"].values()], [96])
                self.assertEqual(len(raw), 96 + colours)
                after = np.asarray(renderer.render(header, raw))
                self.assertIs(next(iter(renderer._generated_geometry.values()))["buffer"], geometry)
                np.testing.assert_allclose(before[18, 32], _ramp_pixel(32, (1, 0, 0, .5), (0, 0, 1, .5)), atol=1)
                np.testing.assert_allclose(after[18, 32], _ramp_pixel(32, (0, 1, 0, .75), (0, 0, 1, .75)), atol=1)

    def test_binary_paint_shared_geometry_uses_distinct_materials_and_resets_cleanly(self):
        left = _mesh(pipeline="paint", uniforms={"clip_plane": [-1, 0, 0, 0]})
        right = _mesh(pipeline="paint", uniforms={"clip_plane": [1, 0, 0, 0]})
        left.paint = _constant_paint([1, 0, 0, .5])
        right.paint = _constant_paint([0, 0, 1, .75])
        source = left.vertices.tobytes(), right.vertices.tobytes()

        def message(cache, drawn=True):
            return _mesh_message(*((left, right) if drawn else ()), cache=cache, samples=4, supersample=2)
        self.check_shared_geometry(message, [128, 0, 0, 128], [0, 0, 191, 191])
        self.assertEqual((left.vertices.tobytes(), right.vertices.tobytes()), source)

    def test_two_paints_of_one_patch_geometry_are_distinct_materials_and_reset_cleanly(self):
        from manimcanvas.mobject.geometry import Square
        first, second = ((1, 0, 0, .5), (0, 0, 1, .5)), ((0, 1, 0, .75), (0, 0, 1, .75))
        left = _ramp(Square(side_length=4, stroke_width=0), *first).set_clip_plane([-1, 0, 0], 0)
        right = _ramp(Square(side_length=4, stroke_width=0), *second).set_clip_plane([1, 0, 0], 0)
        shown = build_scene(left, right, resolution=(64, 36), background=(0, 0, 0, 0))
        empty = build_scene(resolution=(64, 36), background=(0, 0, 0, 0))

        def message(cache, drawn=True):
            return parse_geometry_message(serialize_scene(shown if drawn else empty, cache, renderer="triangles"))
        for source in ("rows", "records"):
            with self.subTest(source=source), patch.dict(os.environ, MANIMS_PATCH_SOURCE=source):
                self.check_shared_geometry(message, _ramp_pixel(28, *first), _ramp_pixel(36, *second))

    def check_shared_geometry(self, message, left, right):
        """Two draws of one geometry in two paints, clipped to its halves:
        ``left`` and ``right`` are what the pixels either side of the middle
        read."""
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        renderer, cache = WgpuRenderer(), GeometryCache()
        try:
            header, raw = message(cache)
            self.assertEqual(header["batches"][0]["hash"], header["batches"][1]["hash"])
            self.assertNotEqual(header["batches"][0]["paint_hash"], header["batches"][1]["paint_hash"])
            first = np.asarray(renderer.render(header, raw))
            np.testing.assert_allclose(first[18, 28], left, atol=1)
            np.testing.assert_allclose(first[18, 36], right, atol=1)
            geometry = next(iter(renderer._generated_geometry.values()))["buffer"]
            materials = dict(renderer._generated_paints)
            header, raw = message(cache)
            self.assertEqual(raw, b"")
            np.testing.assert_array_equal(np.asarray(renderer.render(header, raw)), first)
            self.assertEqual(renderer._generated_paints, materials)
            self.assertIs(next(iter(renderer._generated_geometry.values()))["buffer"], geometry)
            missing = deepcopy(header)
            missing["batches"][0]["paint_hash"] = "f" * 32
            with self.assertRaisesRegex(KeyError, "paint cache miss"):
                renderer.render(missing, raw)
            np.testing.assert_array_equal(np.asarray(renderer.render(header, raw)), first)
            renderer.render(*message(cache, drawn=False))
            self.assertFalse(renderer._generated_paints)
            self.assertFalse(renderer._generated_paint_bindings)
            np.testing.assert_array_equal(np.asarray(renderer.render(*message(cache))), first)
            renderer.close()
            self.assertFalse(renderer._generated_paints)
            self.assertFalse(renderer._generated_paint_bindings)
            cache.reset()
            renderer = WgpuRenderer()
            np.testing.assert_array_equal(np.asarray(renderer.render(*message(cache))), first)
        finally:
            renderer.close()

    def test_gpu_border_output_matches_cpu_emitter_and_keeps_source_immutable(self):
        from tests.phase_a.border_geometry import emit_border_triangles
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        header, raw, source, fill = _border_wire(copies=2)
        header["batches"][1]["uniforms"].update(camera_position=[0, -10, 10], clip_plane=[1, 0, 0, 0])
        header["batches"][0]["uniforms"]["clip_plane"] = [-1, 0, 0, 0]
        source_bytes = source.tobytes(), fill.tobytes(), raw
        renderer = WgpuRenderer()
        try:
            for scale in (1, .95):
                header["camera"]["frame_scale"] = scale
                actual = np.asarray(renderer.render(header, raw))
                self.assertEqual(len(renderer._border_outputs), 2)
                cpu_draws = []
                for batch in header["batches"]:
                    uniforms = {**header["camera"], **batch["uniforms"]}
                    triangles, normals = emit_border_triangles(source, uniforms, return_normals=True)
                    vertices = np.zeros(len(fill) + triangles.size // 3, dtype=SURFACE_DTYPE)
                    vertices[:len(fill)] = fill
                    vertices["point"][len(fill):] = triangles.reshape(-1, 3)
                    vertices["d_normal_point"][len(fill):] = (triangles + .001 * normals).reshape(-1, 3)
                    vertices["rgba"][len(fill):] = [1, 0, 0, .5]
                    indices = np.r_[np.array([0, 1, 2, 0, 2, 3], dtype="u4"), np.arange(len(fill), len(vertices), dtype="u4")]
                    cpu_draws.append(SimpleNamespace(pipeline="surface", vertices=vertices, indices=indices,
                        count=len(indices), instances=1, uniforms=uniforms, coverage=True))
                expected = np.asarray(renderer.render(*_mesh_message(*cpu_draws, samples=4, supersample=2)))
                np.testing.assert_allclose(actual, expected, atol=1)
            self.assertEqual((source.tobytes(), fill.tobytes(), raw), source_bytes)
        finally:
            renderer.close()

    def test_gpu_border_only_geometry_with_empty_fill_renders(self):
        from tests.phase_a.border_geometry import emit_border_triangles
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        header, raw, source, _ = _border_wire(fill_count=0)
        renderer = WgpuRenderer()
        try:
            actual = np.asarray(renderer.render(header, raw))
            self.assertTrue(np.any(actual[..., 3] > 0))
            uniforms = {**header["camera"], **header["batches"][0]["uniforms"]}
            triangles, normals = emit_border_triangles(source, uniforms, return_normals=True)
            vertices = np.zeros(triangles.size // 3, dtype=SURFACE_DTYPE)
            vertices["point"] = triangles.reshape(-1, 3)
            vertices["d_normal_point"] = (triangles + .001 * normals).reshape(-1, 3)
            vertices["rgba"] = [1, 0, 0, .5]
            draw = SimpleNamespace(pipeline="surface", vertices=vertices, indices=None,
                count=len(vertices), instances=1, uniforms=uniforms, coverage=True)
            expected = np.asarray(renderer.render(*_mesh_message(draw, samples=4, supersample=2)))
            np.testing.assert_allclose(actual, expected, atol=1)
        finally:
            renderer.close()

    def bordered_frames(self, forms):
        """A gradient, a lit, clipped and depth-tested circle and a square
        fixed in the frame, each bordered and stroked, at two zooms: for each,
        the frames ``forms`` (name -> prepare, serialize) make of it and their
        pictures, each form's caches and driver kept. Drawing writes nothing
        to the scene."""
        from manimcanvas import Circle, Square, VGroup
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        from tests.renderer_quality_fixtures import _source_digest
        gradient = Square(fill_opacity=.45, fill_border_width=35, stroke_width=4).shift([-2, 0, 0])
        x = gradient.data["point"][:, 0]
        gradient.data["fill_rgba"][:, 0] = (x - x.min()) / (x.max() - x.min())
        gradient.data["fill_rgba"][:, 1] = .3
        gradient.data["fill_rgba"][:, 2] = .7
        depth = Circle(fill_opacity=.6, fill_border_width=25, stroke_width=3).shift([2, 0, .2])
        depth.apply_depth_test().set_clip_plane([1, 0, 0], -1.7).set_shading(.2, .1, .1)
        fixed = VGroup(Square(side_length=.6, fill_opacity=.35, fill_border_width=20,
                              stroke_width=2).shift([0, 1.5, 0])).fix_in_frame()
        scene = build_scene(gradient, depth, fixed, resolution=(160, 90))
        before = _source_digest(scene.mobjects)
        drivers = {name: (WgpuRenderer(), GeometryCache()) for name in forms}
        for driver, _ in drivers.values():
            self.addCleanup(driver.close)
        for scale in (1, .95):
            scene.camera.frame.scale(scale)
            scene.camera.refresh_uniforms()
            frames, images = {}, {}
            for name, (prepare, serialize) in forms.items():
                driver, wire = drivers[name]
                frame = frames[name] = prepare(scene)
                frame.samples, frame.supersample = 4, 2
                images[name] = np.asarray(driver.render(*parse_geometry_message(
                    serialize(frame, scene.camera.uniforms, wire))))
                self.assertEqual(_source_digest(scene.mobjects), before)
            yield frames, images

    def test_production_gpu_border_preserves_paint_depth_clip_fixed_family_and_stroke(self):
        from manimcanvas.web.triangle_scene import LeafCache, prepare_triangle_frame
        for frames, images in self.bordered_frames({
                name: (partial(prepare_triangle_frame, leaf_cache=LeafCache(), patch_rows=name == "rows"),
                       serialize_generated_frame) for name in ("records", "rows")}):
            np.testing.assert_allclose(images["rows"], images["records"], atol=1)
            for name, frame in frames.items():
                with self.subTest(source=name):
                    self.assertEqual([(draw.pipeline, draw.paint is not None) for draw in frame.draws],
                                     [("patch", True), ("stroke", False), ("patch_depth", True),
                                      ("stroke_depth", False), ("patch", False), ("stroke", False)])

    def test_production_border_matches_the_cpu_emitters(self):
        # Phase A's borders from its CPU emitter are the reference: its own
        # from the border stage to a level, and the engine's patches, whose
        # fill's curved edges are not a mesh's, at the patch fill's gate.
        from manimcanvas.web.triangle_scene import LeafCache, prepare_triangle_frame
        from tests.phase_a import triangle_scene as phase_a
        from tests.phase_a.triangle_geometry import LyonFillTessellator
        forms = {name: (partial(phase_a.prepare_triangle_frame, tessellator=LyonFillTessellator(), fill_borders=True,
                                mesh_cache=phase_a.TriangleMeshCache(), gpu_borders=name == "gpu"),
                        serialize_mesh_frame) for name in ("cpu", "gpu")}
        forms["patches"] = (partial(prepare_triangle_frame, leaf_cache=LeafCache()), serialize_generated_frame)
        for frames, images in self.bordered_frames(forms):
            np.testing.assert_allclose(images["cpu"], images["gpu"], atol=1)
            difference = np.abs(images["cpu"].astype(int) - images["patches"].astype(int)).max(axis=2)
            self.assertLessEqual((difference > 24).mean(), .005)
            strokes = {name: [draw.vertices.tobytes() for draw in frame.draws if draw.pipeline.startswith("stroke")]
                       for name, frame in frames.items()}
            self.assertTrue(strokes["cpu"])
            self.assertEqual(strokes["cpu"], strokes["gpu"])
            self.assertEqual(strokes["cpu"], strokes["patches"])

    def test_more_spatial_samples_converge_toward_exact_pixel_coverage(self):
        from tests.coverage_reference import area_control
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        renderer = WgpuRenderer()
        values = area_control(renderer)
        means = {name: np.mean([sample["rms_coverage_error"] for sample in samples])
                 for name, samples in values.items()}
        self.assertLess(means["ss2_msaa4"], means["msaa4"])
        self.assertLess(means["ss2_msaa4"], means["ss2"])
        renderer.close()

    def test_spatial_resolve_matches_high_resolution_rgba_during_subpixel_motion_and_resize(self):
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        renderer = WgpuRenderer()
        draw = _draw((.8, .3, .5, .4))
        draw.vertices["point"][[2, 4], :2] = [.17, 1.51]  # the corner the two triangles share
        pictures = []
        for samples in (1, 4):
            for shift in (0., .037, .081):
                moved = deepcopy(draw)
                moved.vertices["point"][:, 0] += shift
                header, raw = _message(moved, samples=samples, supersample=2,
                                        background=(.2, .3, .4, .25))
                before = deepcopy(header)
                low = np.asarray(renderer.render(header, raw))
                high_header = deepcopy(header)
                high_header["resolution"] = [128, 72]
                high_header["supersample"] = 1
                high_header["camera"]["pixel_size"] /= 2
                for batch in high_header["batches"]:
                    batch["uniforms"]["anti_alias_width"] = 2 * batch["uniforms"].get("anti_alias_width", 1.5)
                high = np.asarray(renderer.render(high_header, raw))
                expected = high.reshape(36, 2, 64, 2, 4).mean(axis=(1, 3))
                self.assertLessEqual(float(np.abs(low - expected).max()), .501)
                self.assertEqual(header, before)
                pictures.append(low)
        self.assertFalse(np.array_equal(pictures[0], pictures[2]))
        renderer.close()
        renderer.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            renderer.render(header, raw)

    def test_all_primitive_layouts_textures_and_delta_lifetime(self):
        from PIL import Image
        from manimcanvas.mobject.geometry import Square
        from manimcanvas.mobject.types.dot_cloud import DotCloud
        from manimcanvas.mobject.types.image_mobject import ImageMobject
        from manimcanvas.mobject.types.surface import Surface, TexturedSurface
        from manimcanvas.web.geometry import GeometryCache
        from tests.winding_reference_geometry import serialize_scene
        from tests.winding_reference_renderer import WgpuRenderer as WindingRenderer
        from manimcanvas.web.triangle_scene import prepare_triangle_frame
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        generated, legacy = WgpuRenderer(), WindingRenderer()
        def render(message):
            # This comparison isolates primitive semantics; spatial AA has its
            # own exact-resolve and quality tests against native goldens.
            header, raw = message
            header["supersample"] = 1
            return generated.render(header, raw)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "texture.png")
            Image.new("RGBA", (8, 8), (40, 160, 230, 255)).save(path)
            surface = Surface(u_range=(-1, 1), v_range=(-1, 1),
                              resolution=(2, 2), color="#55CC99")
            cases = {"stroke": Square(fill_opacity=0, stroke_width=8),
                     "dot": DotCloud(points=np.array([[0., 0., 0.]]), radius=.7),
                     "image": ImageMobject(path, height=2),
                     "surface": surface,
                     "texsurface": TexturedSurface(surface.copy(), path)}
            # As themselves (a stroke's instances, a surface's grid), and as
            # the engine sends them: a stroke as its rows, a surface as its net.
            forms = {"plain": {}, "sent": {"patch_rows": True, "net_surfaces": True}}
            for (kind, mobject), form in product(cases.items(), forms):
                with self.subTest(primitive=kind, form=form):
                    scene = build_scene(mobject, resolution=(96, 54))
                    frame = prepare_triangle_frame(scene, **forms[form])
                    frame.samples = 1
                    self.assertEqual({draw.pipeline.removesuffix("_depth") for draw in frame.draws}, {kind})
                    cache = GeometryCache()
                    first = parse_geometry_message(serialize_generated_frame(frame, scene.camera.uniforms, cache))
                    pixels = np.asarray(render(first))
                    reference = np.asarray(legacy.render(*parse_geometry_message(serialize_scene(scene))))
                    np.testing.assert_allclose(pixels[..., :3], reference[..., :3], atol=1)
                    self.assertGreater(np.count_nonzero(pixels[..., :3]), 0)
                    same = parse_geometry_message(serialize_generated_frame(frame, scene.camera.uniforms, cache))
                    self.assertEqual(same[1], b"")
                    np.testing.assert_array_equal(render(same), pixels)
                    absent = deepcopy(frame)
                    absent.draws = []
                    render(parse_geometry_message(serialize_generated_frame(absent, scene.camera.uniforms, cache)))
                    self.assertFalse(generated._generated_geometry)
                    self.assertFalse(generated._generated_uniforms)
                    self.assertFalse(generated._generated_textures)
                    self.assertFalse(generated.texture_cache)
                    returning = parse_geometry_message(serialize_generated_frame(frame, scene.camera.uniforms, cache))
                    self.assertTrue(all(not batch.get("cached") for batch in returning[0]["batches"]))
                    if kind in ("image", "texsurface"):
                        self.assertTrue(returning[0]["texture_data"])
                    np.testing.assert_array_equal(render(returning), pixels)

    def test_a_kept_driver_draws_every_engine_frame_as_a_fresh_one_does(self):
        """What the driver keeps (geometry, border, net, row and program
        outputs, paints, uniforms, textures) never shows: after each step of
        a history of moves, programs' alphas, camera moves, a seek and a dim
        it draws the frame a driver that has drawn nothing draws."""
        from manimcanvas.constants import DOWN, GREEN, RIGHT, UP, YELLOW
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        for source in ("rows", "records"):
            with patch.dict(os.environ, MANIMS_PATCH_SOURCE=source, MANIMS_SURFACE="nets", MANIMS_NET_RUNS="1",
                            MANIMS_PROGRAMS="gpu"):
                scene, shapes, moves = _engine_scene()
                everything = list(scene.mobjects)

                def show(*mobjects):
                    scene.mobjects[:] = mobjects
                    scene.render_groups[0].set_submobjects(list(mobjects))

                def play(alpha):
                    for move in moves:
                        move.interpolate(alpha)
                steps = {
                    "the first frame": lambda: play(.3),
                    "the programs move on": lambda: play(.6),
                    "a fill, a line and a surface move": lambda: [
                        shape.shift(.2 * UP) for shape in (shapes.left, shapes.line, shapes.ball)],
                    "paints and colours change": lambda: (shapes.painted.set_fill([GREEN, YELLOW], opacity=.5),
                                                          shapes.right.set_fill(YELLOW)),
                    "dots and an image move": lambda: [
                        shape.shift(.1 * DOWN) for shape in (shapes.dots, shapes.image, shapes.textured)],
                    "a pan": lambda: scene.camera.frame.shift(.3 * RIGHT),
                    "a zoom in": lambda: scene.camera.frame.scale(.4),
                    "an orbit": lambda: scene.camera.frame.reorient(20, 40, 0),
                    "the programs move back": lambda: play(.45),
                    "a zoom out": lambda: scene.camera.frame.reorient(0, 0, 0).scale(2.5),
                    "a dim": lambda: [shape.set_opacity(.3) for shape in (shapes.left, shapes.deep)],
                    "half of it is taken off": lambda: show(*everything[::2]),
                    "all of it is": lambda: show(),
                    "it is put back": lambda: show(*everything)}
                kept, cache = WgpuRenderer(), GeometryCache()
                self.addCleanup(kept.close)
                pictures = []
                for step, change in steps.items():
                    with self.subTest(source=source, step=step):
                        change()
                        observed = np.asarray(kept.render(*parse_geometry_message(
                            serialize_scene(scene, cache, renderer="triangles"))))
                        fresh = WgpuRenderer()
                        try:
                            expected = np.asarray(fresh.render(*parse_geometry_message(
                                serialize_scene(scene, renderer="triangles"))))
                        finally:
                            fresh.close()
                        np.testing.assert_array_equal(observed, expected)
                        self.assertFalse(any(np.array_equal(observed, before) for before in pictures[-1:]),
                                         "the step shows")
                        pictures.append(observed)

    def test_depth_draws_occlude_independently_of_order_and_painter_overlay_wins(self):
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        renderer = WgpuRenderer()
        red = _draw((1, 0, 0, 1), pipeline="surface_depth")
        blue = _draw((0, 0, 1, 1), pipeline="surface_depth")
        blue.vertices["point"][:, 2] = .5
        blue.vertices["d_normal_point"][:, 2] = .501
        first = renderer.render(*_message(red, blue, samples=4, supersample=2))
        second = renderer.render(*_message(blue, red, samples=4, supersample=2))
        np.testing.assert_array_equal(first, second)
        overlay = _draw((1, 1, 1, 1))
        overlay.vertices["point"][:, 2] = -10
        overlay.vertices["d_normal_point"][:, 2] = -9.999
        overlaid = renderer.render(*_message(red, blue, overlay, samples=4, supersample=2))
        np.testing.assert_array_equal(np.asarray(overlaid)[18, 32], [255, 255, 255, 255])

    def test_painter_order_and_premultiplied_alpha_at_both_sample_counts(self):
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        renderer = WgpuRenderer()
        blue = _draw((0, 0, 1, .5))
        for samples in (1, 4):
            for red, message in ((_draw(), _message), (_mesh(), _mesh_message)):
                with self.subTest(samples=samples, indexed=red.indices is not None):
                    image = renderer.render(*message(red, blue, samples=samples))
                    np.testing.assert_allclose(np.asarray(image)[18, 32], [64, 0, 128, 192], atol=1)
                    image = renderer.render(*message(blue, red, samples=samples))
                    np.testing.assert_allclose(np.asarray(image)[18, 32], [128, 0, 64, 192], atol=1)

    def test_clip_plane_and_cached_camera_update_reach_shader(self):
        from manimcanvas.web.geometry import GeometryCache
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        renderer, cache = WgpuRenderer(), GeometryCache()
        square = _draw((1, 0, 0, 1), uniforms={"clip_plane": [1, 0, 0, 0]})
        first = renderer.render(*_message(square, cache=cache))
        pixels = np.asarray(first)
        self.assertEqual(pixels[18, 29, 3], 0)
        self.assertEqual(pixels[18, 35, 3], 255)
        square.uniforms["clip_plane"] = [-1, 0, 0, 0]
        header, data = _message(square, cache=cache)
        self.assertEqual(data, b"")
        second = renderer.render(header, data)
        pixels = np.asarray(second)
        self.assertEqual(pixels[18, 29, 3], 255)
        self.assertEqual(pixels[18, 35, 3], 0)


if __name__ == "__main__":
    unittest.main()
