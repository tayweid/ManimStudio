"""Derived geometry wire identity, validation and seekable recording contracts.

The package's encoder is held to its contract over a draw of every kind the
package prepares (engine_draws). Meshes joined by indices, and the border runs
over them, are the reference's (tests/phase_a), which the drivers and the
player read as well."""

import base64
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from manimcanvas.animation.transform import Transform
from manimcanvas.constants import BLUE, GREEN, RED
from manimcanvas.mobject.geometry import Circle, Square
from manimcanvas.mobject.three_dimensions import Sphere
from manimcanvas.mobject.types.dot_cloud import DotCloud
from manimcanvas.mobject.types.image_mobject import ImageMobject
from manimcanvas.mobject.types.surface import Surface, TexturedSurface
from manimcanvas.web.generated_geometry import (
    BatchRecord, MessageParts, SentBatch, assemble_message, diff_runs, encode_draw, held_batch,
    serialize_generated_frame,
)
from manimcanvas.web.fill_paint import MAX_PAINT_SAMPLES, PAINT_HASH_PREFIX
from manimcanvas.web.geometry import (
    FULL_FRAME_FORMAT_VERSION, GEOMETRY_FORMAT_VERSION, GeometryCache, SURFACE_DTYPE, expand_delta,
    parse_geometry_message, serialize_scene,
)
from manimcanvas.web.gpu_border_geometry import MAX_BORDER_CURVES, indices_per_curve, patch_draw_count, readonly
from manimcanvas.web.gpu_net_geometry import indices_per_patch, vertices_per_patch
from manimcanvas.web.triangle_scene import LeafCache, TriangleDraw, TriangleFrame, prepare_triangle_frame
from tests import phase_a
from tests.phase_a import triangle_scene as phase_a_scene
from tests.phase_a import requires_lyon
from tests.renderer_fixtures import build_scene

# Writes into public arrays directly to prove the byte comparison sees it:
# the MANIMS_RENDER_CACHE=bytes policy (see tests/test_render_cache_revision.py).
bytes_policy = patch.dict(os.environ, {"MANIMS_RENDER_CACHE": "bytes"})

PLAIN = {"frame_scale": 1, "shading": [0, 0, 0]}
DIGEST = "manimcanvas.web.generated_geometry.hashlib.blake2b"
# The payload's definitions in the order it lays them out, by the name the
# sender records each under.
TABLES = {"paint_data": "paint", "border_data": "border", "program_data": "rows", "net_data": "net",
          "object_data": "objects", "texture_data": "tex"}
MEMOS = ("payloads", "paints", "borders", "objects", "nets", "rows")


def png():
    data = io.BytesIO()
    Image.new("RGBA", (3, 2), (31, 95, 181, 173)).save(data, "PNG")
    return data.getvalue()


PICTURE = png()


def surface():
    """The triangles of a grid surface, whose batch carries them itself."""
    vertices = np.zeros(6, dtype=SURFACE_DTYPE)
    vertices["point"] = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])[[0, 1, 2, 0, 2, 3]]
    vertices["d_normal_point"] = vertices["point"] + [0, 0, .001]
    vertices["rgba"] = [1, .2, .3, .4]
    return TriangleDraw("surface", vertices, dict(PLAIN), 6)


def paint_field(color=(1, 0, 0, .5)):
    """The affine paint that is ``color`` everywhere."""
    paint = np.zeros(24, dtype="<f4")
    paint[3] = paint[4] = paint[9] = 1
    paint[12:16] = color
    return readonly(paint)


def sampled_field(nodes):
    """A paint interpolated between ``nodes`` samples, all black."""
    paint = np.zeros(24 + 8 * nodes, dtype="<f4")
    paint[[3, 7, 11]] = 1, nodes, nodes > 0
    return paint


def engine_draws():
    """A draw of every kind the package sends, by name, each prepared from a
    scene of its own and given uniforms short enough to read."""
    def square(x=0, *, colors=None, **style):
        style = {"fill_opacity": .5, "stroke_width": 0, "fill_border_width": 2, **style}
        shape = Square(side_length=1, **style).shift([x, 0, 0])
        return shape if colors is None else shape.set_fill(colors, opacity=[.2, .6, .9])

    def flat(x=0):
        return Surface(u_range=(-1, 1), v_range=(-1, 1), resolution=(3, 3)).shift([x, 0, 0])

    def halfway(start, target):
        """``start`` halfway through a play, which leaves its program on it."""
        animation = Transform(start, target)
        animation.begin()
        animation.interpolate(.5)
        return start

    with TemporaryDirectory() as directory, patch.dict(os.environ, MANIMS_PROGRAMS="gpu"):
        picture = Path(directory) / "picture.png"
        picture.write_bytes(PICTURE)
        nets, programs = dict(net_surfaces=True), dict(programs=True, net_surfaces=True, patch_rows=True)
        scenes = [
            (("grid",), [flat()], {}),
            (("textured grid",), [TexturedSurface(flat(), str(picture))], {}),
            (("image",), [ImageMobject(str(picture), height=1)], {}),
            (("dots",), [DotCloud([[0, 0, 0], [1, 0, 0]])], {}),
            (("net",), [flat()], nets),
            (("net run",), [flat(), flat(1)], nets),
            (("textured net",), [TexturedSurface(flat(), str(picture))], nets),
            (("program patch", "program stroke"),
             [halfway(square(stroke_width=3), square(2, stroke_width=5, fill_opacity=1))], programs),
            (("program net",), [halfway(flat(), flat(1).set_color(RED))], programs),
        ]
        for source in ("records", "rows"):
            sent = dict(patch_rows=source == "rows")
            scenes += [
                ((f"patch {source}",), [square()], sent),
                ((f"patch run {source}",), [square(), square(.5)], sent),
                ((f"painted patch {source}",), [square(colors=[RED, GREEN, BLUE])], sent),
                ((f"stroke {source}",), [square(fill_opacity=0, stroke_width=3)], sent),
            ]
        draws = {}
        for names, mobjects, options in scenes:
            prepared = prepare_triangle_frame(build_scene(*mobjects), **options).draws
            assert len(prepared) == len(names), (names, [draw.pipeline for draw in prepared])
            draws.update(zip(names, (replace(draw, uniforms=dict(PLAIN)) for draw in prepared)))
    return draws


def encode(draws, cache=None):
    return serialize_generated_frame(TriangleFrame((32, 16), (0, 0, 0, 0), 4, draws),
                                     {"frame_scale": 1}, cache)


def arrays(draw):
    """Each array ``draw`` is made of: the header's table that defines it
    (None for vertices, which a batch carries itself), the array, and what
    makes the draw with another in its place."""
    def row_part(index, side):
        def put(value):
            parts = [list(part) for part in draw.row_parts]
            parts[index][side] = value
            return replace(draw, row_parts=tuple(tuple(part) for part in parts))
        return put

    def program_source(index):
        def put(value):
            sources = list(draw.program["sources"])
            sources[index] = value
            return replace(draw, program={**draw.program, "sources": sources})
        return put

    def member_net(index):
        def put(value):
            members = list(draw.net_members)
            members[index] = replace(members[index], net=value)
            return replace(draw, net_members=tuple(members))
        return put

    found = [(None, draw.vertices if len(draw.vertices) else None, lambda value: replace(draw, vertices=value)),
             ("paint_data", draw.paint, lambda value: replace(draw, paint=value)),
             ("border_data", draw.border_sources, lambda value: replace(draw, border_sources=value)),
             ("object_data", draw.fill_objects, lambda value: replace(draw, fill_objects=value)),
             ("net_data", draw.net, lambda value: replace(draw, net=value))]
    for index, member in enumerate(draw.net_members or ()):
        found.append(("net_data", member.net, member_net(index)))
    for index, parts in enumerate(draw.row_parts or ()):
        found += [("program_data", parts[side], row_part(index, side)) for side in (0, 1)]
    for index, source in enumerate(draw.program["sources"] if draw.program else ()):
        found.append(("program_data", source, program_source(index)))
    return [(table, array, put) for table, array, put in found if array is not None]


def edit(array, by=.125):
    """Move one number of ``array``'s content, in place, which stays valid."""
    if array.dtype.names:
        array["point"][0, 0] += by
    else:
        array[12 if array.ndim == 1 else (0, 0)] += by
    return array


def told(draw):
    """What a driver must know to draw ``draw``: its counts and descriptors,
    then the bytes of each of its arrays (arrays) and of its textures."""
    layout = None if draw.patch_layout is None else [list(part) for part in draw.patch_layout]
    members = draw.net_members or ([draw] if draw.net_shape else [])
    nets = [[*member.net_shape, member.net_capacity, float(member.net_density)] for member in members]
    program = None
    if draw.program is not None:
        program = [draw.program["kind"], list(draw.program["scalars"]), *draw.program["sources"][0].shape]
    if layout is not None:
        room = draw.border_capacity * sum(curves for curves, _, _ in layout)
    elif nets:
        room = sum((nu - 1) // 2 * ((nv - 1) // 2) * (steps + 1) ** 2 for nu, nv, _, steps, _ in nets)
    else:
        room = len(draw.vertices) or 3 * draw.instances
    return {"pipeline": draw.pipeline, "count": draw.count, "instances": draw.instances, "num_verts": room,
            "stride": draw.vertices.dtype.itemsize, "layout": layout,
            "capacity": None if layout is None else draw.border_capacity, "nets": nets, "program": program,
            "arrays": [(table, array.tobytes()) for table, array, _ in arrays(draw)],
            "textures": {sampler: PICTURE for sampler in draw.textures or {}}}


class Receiver:
    """What a driver holds of the frames it was sent: the batches and the
    definitions the last one named, and nothing from before it."""

    def __init__(self):
        self.batches, self.tables = {}, {table: {} for table in TABLES}

    def read(self, header, raw):
        """What each batch of a full frame is, as ``told`` says it. The frame
        may name nothing the receiver lacks (a KeyError), nor send what it
        holds, nor what no batch names."""
        held, retained = self.tables, self.batches
        self.batches, self.tables = {}, {table: {} for table in TABLES}

        def define(table, key):
            where = header[table].get(key)
            assert where is None or key not in held[table], f"sent {table} the receiver holds"
            self.tables[table][key] = (held[table][key] if where is None
                                       else raw[where["offset"]:where["offset"] + where["nbytes"]])
            return table, self.tables[table][key]

        frame = []
        for batch in header["batches"]:
            border, program, nets = batch.get("border"), batch.get("program"), batch.get("net", [])
            nets = nets if isinstance(nets, list) else [nets]
            if batch.get("cached"):
                own, layout = retained[batch["hash"]]
            else:
                assert batch["hash"] not in retained, "sent a batch the receiver holds"
                size = batch.get("fill_num_verts", batch["num_verts"]) * batch["stride"]
                own, layout = raw[batch["offset"]:batch["offset"] + size], border and border["layout"]
            self.batches[batch["hash"]] = own, layout
            found = [(None, own)] if own else []
            if "paint_hash" in batch:
                found.append(define("paint_data", batch["paint_hash"]))
            if border is not None and program is None and "rows" not in batch:
                found.append(define("border_data", border["hash"]))
            if "objects" in batch:
                found.append(define("object_data", batch["objects"]["hash"]))
            if program is None:
                found += [define("net_data", net["hash"]) for net in nets]
            for part in zip(batch.get("rows", ()), batch.get("row_paints", ())):
                found += [define("program_data", key) for key in part]
            found += [define("program_data", key) for key in (program or {"sources": ()})["sources"]]
            frame.append({
                **{name: batch[name] for name in ("pipeline", "count", "instances", "num_verts", "stride")},
                "layout": layout, "capacity": border and border["capacity"],
                "nets": [[net[name] for name in ("nu", "nv", "channels", "capacity", "density")] for net in nets],
                "program": program and [program[name] for name in ("kind", "scalars", "rows", "channels")],
                "arrays": found,
                "textures": {sampler: define("texture_data", key)[1]
                             for sampler, key in batch.get("textures", {}).items()}})
        for table in TABLES:
            assert header[table].keys() <= self.tables[table].keys(), f"sent {table} no batch names"
        return frame


def quad():
    """The reference's draw of a square's mesh: its corners, and the indices
    that join them into two triangles."""
    vertices = np.zeros(4, dtype=SURFACE_DTYPE)
    vertices["point"] = [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]
    vertices["d_normal_point"] = vertices["point"] + [0, 0, .001]
    vertices["rgba"] = [1, .2, .3, .4]
    return phase_a_scene.TriangleDraw("surface", vertices, dict(PLAIN),
                                      np.array([0, 1, 2, 0, 2, 3], dtype="u4"), 6)


def painted_quad(color=(1, 0, 0, .5)):
    draw = quad()
    return replace(draw, pipeline="paint", vertices=readonly(draw.vertices),
                   indices=readonly(draw.indices), paint=paint_field(color))


def encode_mesh(draws, cache=None):
    return phase_a.serialize_generated_frame(phase_a_scene.TriangleFrame((32, 16), (0, 0, 0, 0), 4, draws),
                                             {"frame_scale": 1}, cache)


class GeneratedGeometryWire(unittest.TestCase):
    """What the package's encoder sends of a draw, what it names it by and
    what it remembers of it, for a draw of every kind."""

    def setUp(self):
        self.draws = engine_draws()
        self.painted = {name: draw for name, draw in self.draws.items() if name.startswith("painted")}

    @staticmethod
    def state(cache):
        """What the sender remembers: each table itself, and its names."""
        tables = [cache.sent, *(getattr(cache, f"generated_{name}") for name in MEMOS)]
        return [(table, set(table)) for table in tables]

    def assertUnmoved(self, cache, state):
        """A refused message left the sender where it was."""
        for (table, names), (held, before) in zip(self.state(cache), state, strict=True):
            self.assertIs(table, held)
            self.assertEqual(names, before)

    def test_a_message_says_everything_a_driver_draws_from(self):
        draws = list(self.draws.values())
        header, raw = parse_geometry_message(encode(draws))
        self.assertEqual(Receiver().read(header, raw), [told(draw) for draw in draws])
        for batch in header["batches"]:
            self.assertEqual((batch["kind"], batch["indexed"], batch["index_count"]), ("generated", False, 0))
            self.assertRegex(batch["hash"], r"\A[0-9a-f]{32}\Z")
            self.assertEqual(batch["uniforms"], {"shading": [0, 0, 0]})
            if "objects" in batch:
                self.assertEqual(batch["objects"]["count"], len(batch["border"]["layout"]))
                self.assertEqual(batch["border"]["num_curves"], sum(part[0] for part in batch["border"]["layout"]))

    def test_the_payload_is_the_batches_bytes_then_each_definition_once(self):
        draws = 2 * list(self.draws.values())
        header, raw = parse_geometry_message(encode(draws))
        at = 0
        for batch, draw in zip(header["batches"], draws):
            self.assertEqual(batch["offset"], at)
            self.assertEqual(raw[at:at + draw.vertices.nbytes], draw.vertices.tobytes())
            at += draw.vertices.nbytes
        for table in TABLES:
            sent = []
            for where in header[table].values():
                self.assertEqual(where["offset"], at)
                sent.append(raw[at:at + where["nbytes"]])
                at += where["nbytes"]
            content = ({PICTURE} if table == "texture_data" else
                       {array.tobytes() for draw in draws for name, array, _ in arrays(draw) if name == table})
            self.assertEqual((len(sent), set(sent)), (len(content), content), table)
        self.assertEqual(at, len(raw))

    def test_content_and_pipeline_are_part_of_cache_identity(self):
        for name, draw in self.draws.items():
            with self.subTest(kind=name):
                cache = GeometryCache()
                first, _ = parse_geometry_message(encode([draw], cache))
                same, empty = parse_geometry_message(encode([draw], cache))
                self.assertNotIn("cached", first["batches"][0])
                self.assertTrue(same["batches"][0]["cached"])
                self.assertEqual(empty, b"")
                base = draw.pipeline.removesuffix("_depth")
                other = replace(draw, pipeline=base if draw.pipeline != base else base + "_depth")
                depth, raw = parse_geometry_message(encode([other], cache))
                self.assertNotEqual(depth["batches"][0]["hash"], first["batches"][0]["hash"])
                self.assertEqual(raw, draw.vertices.tobytes(), "its definitions are held")

    def test_a_changed_array_travels_alone_and_names_the_batch_only_where_it_is_its_geometry(self):
        # A path's paint, its curve records and the colours of its rows are
        # named beside the batch, so a change of them keeps it: a driver fills
        # it again from the new ones. Every other array is what the batch is.
        for name, draw in self.draws.items():
            for index, (table, array, put) in enumerate(arrays(draw)):
                with self.subTest(kind=name, table=table, array=index):
                    colors = draw.row_parts is not None and any(array is paint for _, paint in draw.row_parts)
                    cache, receiver = GeometryCache(), Receiver()
                    first, raw = parse_geometry_message(encode([draw], cache))
                    receiver.read(first, raw)
                    changed = put(edit(array.copy()))
                    header, raw = parse_geometry_message(encode([changed], cache))
                    batch, = header["batches"]
                    kept = table in ("paint_data", "border_data") or colors
                    self.assertEqual("cached" in batch, kept)
                    self.assertEqual(batch["hash"] == first["batches"][0]["hash"], kept)
                    self.assertEqual(receiver.read(header, raw), [told(changed)])
                    sent = b"".join(array.tobytes() for *_, array, _ in arrays(changed)
                                    if not any(array is held for *_, held, _ in arrays(draw)))
                    self.assertEqual(raw, sent)

    def test_a_run_s_layout_is_part_of_its_identity(self):
        # Which objects share a stencil count is only in the layout, which
        # travels with the batch: a receiver that holds the one run may not
        # take another over the same curves for it.
        for source in ("records", "rows"):
            with self.subTest(source=source):
                draw, cache = self.draws[f"patch run {source}"], GeometryCache()
                self.assertEqual(draw.patch_layout, ((4, 1, 0), (4, 1, 1)))
                first, _ = parse_geometry_message(encode([draw], cache))
                shared = replace(draw, patch_layout=((4, 1, 0), (4, 1, 0)))
                second, raw = parse_geometry_message(encode([shared], cache))
                self.assertNotEqual(first["batches"][0]["hash"], second["batches"][0]["hash"])
                self.assertEqual(second["batches"][0]["border"]["layout"], [[4, 1, 0], [4, 1, 0]])
                self.assertEqual(raw, b"", "its curves and its object table are held")
        # The order of a run's members is its draw order.
        for name in ("patch run rows", "net run"):
            draw, cache = self.draws[name], GeometryCache()
            first, _ = parse_geometry_message(encode([draw], cache))
            swapped = (replace(draw, net_members=draw.net_members[::-1]) if draw.net_members else
                       replace(draw, rows=draw.rows[::-1], row_parts=draw.row_parts[::-1]))
            second, raw = parse_geometry_message(encode([swapped], cache))
            self.assertNotEqual(first["batches"][0]["hash"], second["batches"][0]["hash"], name)
            self.assertEqual(raw, b"", name)

    def test_a_program_s_kind_is_part_of_its_name(self):
        # Two plays of one path at once can start from the same rows, and
        # each makes curves of its own of them.
        for name, curves in (("program patch", 3), ("program stroke", 0)):
            with self.subTest(kind=name):
                draw, cache, batches = self.draws[name], GeometryCache(), []
                for kind, scalars in (("affine", [0] * 16), ("paint", [0, 0]), ("partial", [0, 0, 0, 1, 0])):
                    program = {"kind": kind, "sources": draw.program["sources"][:1], "scalars": scalars}
                    header, raw = parse_geometry_message(encode([replace(draw, program=program)], cache))
                    batches += header["batches"]
                self.assertEqual(raw, b"", "the rows are held")
                self.assertEqual(len({batch["hash"] for batch in batches}), 3)
                self.assertEqual(len({batch["border"]["hash"] for batch in batches if "border" in batch}), curves)

    def test_a_net_s_shape_is_part_of_its_name(self):
        # The same control points laid out otherwise are another surface.
        net = self.draws["net"]
        points = np.arange(350, dtype="<f4").reshape(35, 10)
        surfaces = [replace(net, net=readonly(points), net_shape=(nu, nv, 10),
                            count=6 * indices_per_patch(net.net_capacity)) for nu, nv in ((5, 7), (7, 5))]
        cache, receiver = GeometryCache(), Receiver()
        for draws in (surfaces, surfaces[:1], surfaces[1:]):
            header, raw = parse_geometry_message(encode(draws, cache))
            self.assertEqual(receiver.read(header, raw), [told(draw) for draw in draws])
            self.assertEqual(len({batch["net"]["hash"] for batch in header["batches"]}), len(draws))
            for batch in header["batches"]:
                self.assertEqual(batch["num_verts"], 6 * vertices_per_patch(net.net_capacity))

    def test_what_moves_from_frame_to_frame_names_no_new_batch(self):
        # A zoom that raises a reservation, a play's scalars and a camera's
        # uniforms are the frame's own: the batch is held and nothing is sent.
        def moved(name, draw):
            yield replace(draw, uniforms={"frame_scale": 2, "shading": [0, 0, 0], "clip_plane": [1, 0, 0, 2]})
            if draw.patch_layout is not None:
                capacity = draw.border_capacity + 6
                yield replace(draw, border_capacity=capacity, count=patch_draw_count(draw.patch_layout, capacity))
            if draw.program is not None:
                yield replace(draw, program={**draw.program, "scalars": [.75]})
            if draw.pipeline.startswith("stroke"):
                yield replace(draw, count=draw.count + 2)
            if draw.net_shape is not None:
                yield replace(draw, net_capacity=3, net_density=.5, count=6 * 9)
            if draw.net_members is not None:
                members = tuple(replace(member, net_capacity=3, net_density=.5, count=6 * 9)
                                for member in draw.net_members)
                yield replace(draw, net_members=members, count=2 * 6 * 9)

        for name, draw in self.draws.items():
            for change, other in enumerate(moved(name, draw)):
                with self.subTest(kind=name, change=change):
                    cache, receiver = GeometryCache(), Receiver()
                    receiver.read(*parse_geometry_message(encode([draw], cache)))
                    header, raw = parse_geometry_message(encode([other], cache))
                    self.assertTrue(header["batches"][0]["cached"])
                    self.assertEqual(raw, b"")
                    self.assertEqual(receiver.read(header, raw), [told(other)])

    def test_absent_geometry_is_retired_and_returning_geometry_is_resent(self):
        for name, draw in self.draws.items():
            with self.subTest(kind=name):
                cache = GeometryCache()
                first = encode([draw], cache)
                self.assertTrue(cache.sent)
                encode([], cache)
                self.assertFalse(cache.sent)
                returning = encode([draw], cache)
                self.assertNotIn("cached", parse_geometry_message(returning)[0]["batches"][0])
                self.assertEqual(returning, first)

    def test_a_receiver_that_holds_only_the_last_frame_can_draw_every_frame(self):
        choose, draws = random.Random(7), list(self.draws.values())
        cache, receiver = GeometryCache(), Receiver()
        for step in range(60):
            frame = [draw for draw in draws if choose.random() < .6]
            choose.shuffle(frame)
            for index, draw in enumerate(frame):
                _, array, put = choose.choice(arrays(draw))
                if choose.random() < .2:
                    frame[index] = put(edit(array.copy(), choose.choice((.125, .25))))
            if step % 20 == 19:   # a client that joins holds nothing
                cache.reset()
                receiver = Receiver()
            header, raw = parse_geometry_message(encode(frame, cache))
            self.assertEqual(receiver.read(header, raw), [told(draw) for draw in frame], step)

    def test_camera_updates_send_fresh_uniforms_without_resending_geometry(self):
        for name, draw in self.draws.items():
            with self.subTest(kind=name):
                cache = GeometryCache()
                encode([draw], cache)
                changed = replace(draw, uniforms={**draw.uniforms, "clip_plane": [1, 0, 0, 2]})
                header, raw = parse_geometry_message(encode([changed], cache))
                self.assertEqual(header["batches"][0]["uniforms"],
                                 {"shading": [0, 0, 0], "clip_plane": [1, 0, 0, 2]})
                self.assertEqual(raw, b"")

    def refused(self):
        """What the encoder refuses, by what it says: a draw of each kind
        with one thing about it wrong."""
        draws = self.draws
        grid, image, dots, stroke = (draws[name] for name in ("grid", "image", "dots", "stroke records"))
        net, nets, textured = (draws[name] for name in ("net", "net run", "textured net"))
        records, rows, row_stroke = (draws[name] for name in ("patch run records", "patch rows", "stroke rows"))
        program, program_stroke, program_net = (draws[f"program {name}"] for name in ("patch", "stroke", "net"))

        def changed(array, index, value):
            array = array.copy()
            array[index] = value
            return array

        def part(geometry=rows.row_parts[0][0], paint=rows.row_parts[0][1]):
            return replace(rows, row_parts=((geometry, paint),))

        geometry, paint = rows.row_parts[0]
        yield from (("unsupported generated pipeline", replace(grid, pipeline=name))
                    for name in ("paint", "surface_depth_depth", ""))
        yield "unexpected vertex layout", replace(grid, vertices=grid.vertices.reshape(2, -1))
        yield "unexpected vertex layout", replace(grid, vertices=image.vertices)
        for value in (-1, 6., True, None):
            yield "count must be a nonnegative integer", replace(grid, count=value)
            yield "instances must be a nonnegative integer", replace(grid, instances=value)
        for draw in (grid, image, draws["textured grid"]):
            yield "triangle draw count", replace(draw, count=len(draw.vertices) + 3)
            yield "triangle draw count", replace(draw, count=4)
        yield "dot draw count", replace(dots, count=6)
        yield "dot draw count", replace(dots, instances=3)
        for draw in (stroke, row_stroke, program_stroke):
            for count in (2, 7, 66):
                yield "stroke draw count", replace(draw, count=count)
        yield "stroke draw count", replace(stroke, instances=stroke.instances + 1)

        # Patch fills: their curve records, their object table, their layout.
        yield "requires curve records", replace(records, border_sources=None)
        yield "requires curve records", replace(records, fill_objects=None)
        yield "requires curve records", replace(records, instances=2)
        yield "requires curve records", replace(records, vertices=surface().vertices)
        for bad in (records.border_sources[:, :43], records.border_sources[0], records.border_sources[:0]):
            yield "border source layout", replace(records, border_sources=bad)
        for word, value in ((0, np.nan), (7, -1), (19, -1), (31, -1), (36, -1), (37, .5), (38, 2), (39, 1)):
            yield "border source values", replace(records, border_sources=changed(
                records.border_sources, (1, word), value))
        for layout in (None, (), ((4, 1), (4, 1)), ((4, 2, 0), (4, 1, 1)), ((8, 1, 0), (0, 1, 1)),
                       ((4, 1, 0), (4, 1, -1)), ((4, 1, 0), (4., 1, 1))):
            yield "invalid patch run layout", replace(records, patch_layout=layout)
        yield "layout does not match its source array", replace(records, patch_layout=((4, 1, 0), (5, 1, 1)))
        for word, value in ((3, 1), (4, 3), (5, 0), (6, 2), (7, 1)):
            yield "object table does not match", replace(records, fill_objects=changed(
                records.fill_objects, (1, word), value))
        for bad in (records.fill_objects[:1], records.fill_objects.astype("f8"),
                    changed(records.fill_objects, (0, 0), np.inf)):
            yield "invalid patch object table", replace(records, fill_objects=bad)
        for draw in (records, rows, program):
            yield "border capacity", replace(draw, border_capacity=66)
            yield "patch fill draw count", replace(draw, count=draw.count + 6)
        yield "curve records belong to a patch fill draw", replace(stroke, border_sources=records.border_sources)
        for draw in (grid, stroke, row_stroke, program_stroke):
            yield "object table belongs to a patch fill draw", replace(draw, fill_objects=records.fill_objects)

        # Row sources, which stand for the records or the instances.
        for draw in (replace(rows, vertices=surface().vertices), replace(rows, border_sources=records.border_sources),
                     replace(rows, net=net.net), replace(rows, net_members=nets.net_members),
                     replace(rows, program=program.program), replace(grid, rows=rows.rows)):
            yield "row sources feed a patch or stroke draw that carries nothing else", draw
        yield "geometry and paint go with its rows", replace(rows, row_parts=())
        for draw in (replace(rows, rows=(rows.rows[0][:-1],)), replace(rows, rows=(rows.rows[0][:1],)),
                     *(replace(rows, rows=(rows.rows[0][:count],), row_parts=None) for count in (1, 4)),
                     replace(rows, rows=(rows.rows[0][:, :16],)), part(geometry=geometry[:-2]),
                     part(geometry=geometry[:, :8]), part(paint=paint[:, :7]), part(paint=np.repeat(paint, 2, axis=0))):
            yield "row sources must be VMobject rows", draw
        yield "row sources must be contiguous float32 rows", part(geometry=np.asfortranarray(geometry))
        yield "row paints must be contiguous float32 rows", part(paint=paint.astype("f8"))
        yield "row sources must be float32 VMobject rows", replace(
            rows, rows=(rows.rows[0].astype("f8"),), row_parts=None)
        run = draws["patch run rows"]
        yield "does not match its row sources", replace(run, patch_layout=((3, 1, 0), (5, 1, 1)))
        yield "does not match its source array", replace(run, patch_layout=((4, 1, 0), (5, 1, 1)))
        yield "one instance per curve", replace(row_stroke, instances=row_stroke.instances + 1)

        # Programs, each drawn alone from its sources' evaluation.
        sources = program.program["sources"]
        yield "a program is drawn alone", replace(program_net, net_members=nets.net_members)
        yield "program sources must be row-aligned", replace(
            program, program={**program.program, "sources": [sources[0], sources[1][:-2]]})
        yield "program sources must be contiguous float32 rows", replace(
            program, program={**program.program, "sources": [sources[0], sources[1][:, ::-1]]})
        for descriptor in ({"kind": "warp"}, {"sources": sources[:1]}, {"scalars": [.5, .5]}, {"scalars": [np.nan]}):
            yield "invalid program descriptor", replace(program, program={**program.program, **descriptor})
        yield "invalid program descriptor", replace(program_net, program=program.program)
        yield "program stroke draw carries no vertices", replace(program_stroke, vertices=stroke.vertices)
        yield "program stroke draw carries no vertices", replace(
            program_stroke, border_sources=records.border_sources)
        yield "one instance per curve", replace(program_stroke, instances=program_stroke.instances - 1)
        yield "program patch draw carries no curve records", replace(program, border_sources=records.border_sources)
        yield "program patch draw carries no curve records", replace(program, vertices=surface().vertices)
        yield "carries its net in its program", replace(program_net, net=net.net)
        yield "carries its net in its program", replace(program_net, vertices=grid.vertices)
        yield "programs apply to patch, stroke and surface draws", replace(dots, program=program.program)

        # Nets, one or a run of them.
        for draw in (replace(net, instances=2), replace(net, vertices=grid.vertices),
                     replace(net, border_sources=records.border_sources),
                     replace(net, fill_objects=records.fill_objects), replace(stroke, net=net.net),
                     replace(program_net, instances=2)):
            yield "a surface net draw carries only its net", draw
        for shape in ((3, 2, 10), (2, 3, 10), (1, 9, 10), (9, 1, 10), (3, 3, 9)):
            yield "invalid generated net layout", replace(net, net_shape=shape)
        for sides in ((4, 3), (3, 4)):
            yield "invalid generated net layout", replace(net, net=np.zeros((12, 10), "<f4"), net_shape=(*sides, 10))
        yield "invalid generated net layout", replace(net, net=net.net.astype("f8"))
        yield "net control points must be finite", replace(net, net=changed(net.net, (1, 1), np.nan))
        yield "net channels do not match", replace(textured, net=net.net, net_shape=net.net_shape)
        for capacity in (1, 33, 2.):
            yield "net capacity must be a step count between 2 and 32", replace(net, net_capacity=capacity)
        for density in (-1, np.nan, np.inf):
            yield "net density must be finite and nonnegative", replace(net, net_density=density)
        yield "surface net draw count", replace(net, count=net.count + 6)
        one, other = nets.net_members
        for draw in (replace(nets, net_members=(one,)), replace(nets, net=net.net), replace(nets, instances=2),
                     replace(nets, vertices=grid.vertices), replace(nets, fill_objects=records.fill_objects),
                     replace(nets, border_sources=records.border_sources),
                     replace(nets, pipeline="texsurface", vertices=textured.vertices),
                     replace(nets, net_members=(one, grid)), replace(nets, net_members=(one, program_net))):
            yield "a run of surface nets carries only its members' nets", draw
        yield "surface net run draw count", replace(nets, count=nets.count + 6)
        yield "surface net draw count", replace(nets, net_members=(one, replace(other, count=18)))

    def test_invalid_draw_never_advances_sender_cache(self):
        for deltas in (False, True):
            cache = GeometryCache()
            cache.negotiate(deltas)
            encode(list(self.draws.values())[::2], cache)
            state, last, frame = self.state(cache), cache.last, cache.frame
            for message, invalid in self.refused():
                with self.subTest(message=message, pipeline=invalid.pipeline, deltas=deltas):
                    with self.assertRaisesRegex(ValueError, message):
                        encode([*self.draws.values(), invalid], cache)
                    self.assertUnmoved(cache, state)
                    self.assertEqual((cache.last, cache.frame), (last, frame))
            # And what a frame says of itself.
            for supersample in (0, 3, True, 2.):
                frame_of = TriangleFrame((32, 16), (0, 0, 0, 0), 4, [surface()], supersample=supersample)
                with self.assertRaisesRegex(ValueError, "supersample must be 1 or 2"):
                    serialize_generated_frame(frame_of, {}, cache)
                self.assertUnmoved(cache, state)

    def test_shared_camera_values_accept_numpy_and_nested_sequences(self):
        camera = {"view": np.eye(4), "light_position": np.array([1., 2., 3.])}
        for view in (np.eye(4), np.eye(4).tolist(), list(np.eye(4))):
            draw = replace(surface(), uniforms={"view": view,
                "light_position": (1., 2., 3.), "shading": np.array([.2, .3, .4])})
            header, _ = parse_geometry_message(serialize_generated_frame(
                TriangleFrame((32, 16), (0, 0, 0, 0), 4, [draw]), camera))
            self.assertEqual(header["batches"][0]["uniforms"], {"shading": [.2, .3, .4]})
        draw.uniforms["view"] = np.eye(4) * 2
        header, _ = parse_geometry_message(serialize_generated_frame(
            TriangleFrame((32, 16), (0, 0, 0, 0), 4, [draw]), camera))
        self.assertEqual(header["batches"][0]["uniforms"]["view"], (np.eye(4) * 2).tolist())

    def test_empty_operations_do_not_create_zero_byte_gpu_buffers(self):
        for name, draw in self.draws.items():
            for nothing in (dict(count=0), dict(instances=0)):
                with self.subTest(kind=name, **nothing):
                    header, raw = parse_geometry_message(encode([replace(draw, **nothing)]))
                    self.assertEqual(header["batches"], [])
                    self.assertFalse(any(header[table] for table in TABLES))
                    self.assertEqual(raw, b"")

    def test_message_is_its_encoded_batches_then_their_definitions(self):
        # The retained frame (docs/phase_b4_plan.md) reuses batches encoded
        # on earlier frames, so a message must be exactly its batches'
        # descriptors and bytes, then the definitions they name, and the
        # receiver's state may move only when the message is committed.
        draws = [*self.draws.values(), replace(surface(), count=0)]
        camera = {"frame_scale": 1}
        whole, cache = GeometryCache(), GeometryCache()
        for _ in range(2):  # every batch sent, then every batch held
            frame = TriangleFrame((32, 16), (0, 0, 0, 0), 4, draws)
            expected = serialize_generated_frame(frame, camera, whole)
            parts = MessageParts(cache)
            batches = [encode_draw(draw, camera, parts) for draw in draws[:-1]]
            blobs, hashes = list(parts.blobs), set(parts.current_hashes)
            self.assertIsNone(encode_draw(draws[-1], camera, parts))
            self.assertEqual((parts.blobs, parts.current_hashes), (blobs, hashes))
            held = set(cache.sent)
            message = assemble_message(frame, camera, batches, parts)
            self.assertEqual(cache.sent, held)
            parts.commit()
            self.assertEqual(message, expected)
            self.assertEqual(cache.sent, whole.sent)
            for name in MEMOS:
                self.assertEqual(getattr(cache, f"generated_{name}").keys(),
                                 getattr(whole, f"generated_{name}").keys(), name)

    def test_a_reused_batch_is_carried_as_if_encoded_again(self):
        # The retained frame (docs/phase_b4_plan.md, B4.2) reuses a batch the
        # receiver holds without encoding it: the descriptor is held_batch of
        # the one encode_draw wrote, joined into the message as text, and
        # MessageParts.carry names the batch and keeps its digest memos. The
        # message and what the receiver is recorded as holding are a full
        # encode's, whether the batch is sent, held, held again, or encoded
        # afresh after a reset.
        painted = self.painted["painted patch records"]
        written = {name: getattr(painted, name).copy() for name in ("border_sources", "fill_objects", "paint")}
        draws = [*self.draws.values(), replace(surface(), count=0), replace(painted, paint=paint_field()),
                 replace(painted, **written)]   # arrays that can be written leave no memo to carry
        camera = {"frame_scale": 1}
        whole, cache = GeometryCache(), GeometryCache()
        records, batches = [None] * len(draws), [None] * len(draws)
        for step in ("sent", "held", "held again", "reset", "held after the reset"):
            if step == "reset":
                whole.reset()
                cache.reset()
            frame = TriangleFrame((32, 16), (0, 0, 0, 0), 4, draws)
            expected = serialize_generated_frame(frame, camera, whole)
            parts, texts, carried = MessageParts(cache), [], 0
            for index, draw in enumerate(draws):
                # A draw that draws nothing names nothing: once validated, it
                # is skipped without encoding.
                if records[index] is not None and records[index].names <= cache.sent:
                    if batches[index] is not None:
                        texts.append(json.dumps(held_batch(batches[index])))
                        parts.carry(records[index])
                        carried += 1
                    continue
                records[index] = BatchRecord()
                batches[index] = encode_draw(draw, camera, parts, record=records[index])
                if batches[index] is not None:
                    texts.append(json.dumps(batches[index]))
            message = assemble_message(frame, camera, ", ".join(texts), parts)
            parts.commit()
            self.assertEqual(message, expected, step)
            self.assertEqual(cache.sent, whole.sent, step)
            self.assertEqual(carried, 0 if step in ("sent", "reset") else len(draws) - 1, step)
            for name in MEMOS:
                # What was immutable left memos, which the carried messages kept.
                self.assertTrue(getattr(cache, f"generated_{name}"), f"{step}: {name}")
                self.assertEqual(getattr(cache, f"generated_{name}").keys(),
                                 getattr(whole, f"generated_{name}").keys(), f"{step}: {name}")

    def test_a_message_names_the_renderer_and_the_frame_it_draws(self):
        frame = TriangleFrame((32, 16), (.1, .2, .3, 1), 4, [surface()], ["a note"], supersample=2)
        for options, name in (({}, "triangles"), (dict(renderer="phase_b"), "phase_b")):
            header, _ = parse_geometry_message(serialize_generated_frame(frame, {"view": np.eye(2)}, **options))
            self.assertEqual({key: value for key, value in header.items() if key != "batches"}, {
                "format_version": FULL_FRAME_FORMAT_VERSION, "renderer": name, "camera": {"view": [[1, 0], [0, 1]]},
                "background": [.1, .2, .3, 1], "resolution": [32, 16], "samples": 4, "supersample": 2,
                **{table: {} for table in TABLES}, "unsupported": [], "limitations": ["a note"]})

    def test_texture_bytes_come_from_the_frame_before_the_files_last_read(self):
        image = self.draws["image"]
        key = image.textures["Texture"]
        for payloads, expected in (({}, PICTURE), ({key: b"the frame's own"}, b"the frame's own")):
            frame = TriangleFrame((32, 16), (0, 0, 0, 0), 4, [image], texture_data=payloads)
            header, raw = parse_geometry_message(serialize_generated_frame(frame, {}))
            where = header["texture_data"][key]
            self.assertEqual(raw[where["offset"]:where["offset"] + where["nbytes"]], expected)

    # A patch run is told by its rows' names, and what a program makes by its
    # sources': one digest a batch, of a few names, whatever the size of the
    # arrays they stand for.
    NAMED = {"patch rows": 1, "patch run rows": 1, "painted patch rows": 1, "program patch": 1, "program net": 1}

    def test_immutable_digests_are_reused_and_absent_entries_retire(self):
        little = np.dtype("f4").newbyteorder("<")
        for explicit in (False, True):
            for name, draw in self.draws.items():
                with self.subTest(kind=name, explicit_byteorder=explicit):
                    for index in range(len(arrays(draw))):
                        _, array, put = arrays(draw)[index]
                        draw = put(readonly(array if array.dtype.names or not explicit else array.astype(little)))
                    # No array of its own: an empty one that is not immutable
                    # would be hashed.
                    draw = replace(draw, vertices=readonly(draw.vertices))
                    cache = GeometryCache()
                    first = encode([draw], cache)
                    with patch(DIGEST, wraps=hashlib.blake2b) as digest, \
                            patch("manimcanvas.web.gpu_program_geometry.rows_hash",
                                  side_effect=AssertionError("rehashed immutable rows")):
                        header, raw = parse_geometry_message(encode([draw], cache))
                    self.assertEqual(digest.call_count, self.NAMED.get(name, 0), "rehashed an immutable array")
                    self.assertTrue(header["batches"][0]["cached"])
                    self.assertEqual(raw, b"")
                    self.assertEqual(len(cache.generated_payloads), 1)
                    self.assertEqual(sum(len(getattr(cache, f"generated_{memo}")) for memo in MEMOS[1:]),
                                     len({id(array) for table, array, _ in arrays(draw) if table}))
                    encode([], cache)
                    for memo in MEMOS:
                        self.assertEqual(getattr(cache, f"generated_{memo}"), {})
                    self.assertEqual(encode([draw], cache), first)

    def test_a_digest_is_remembered_of_an_array_not_of_where_it_lay(self):
        # An array's address is given to another once it is gone. Staged:
        # what is remembered of each is filed under the one drawn after it.
        for name, draw in self.draws.items():
            for index, (table, array, put) in enumerate(arrays(draw)):
                with self.subTest(kind=name, table=table, array=index):
                    cache, receiver = GeometryCache(), Receiver()
                    held, other = readonly(array), readonly(edit(array.copy()))
                    receiver.read(*parse_geometry_message(encode([put(held)], cache)))
                    moved = 0
                    for memo in (getattr(cache, f"generated_{memo}") for memo in MEMOS):
                        for key in [key for key, entry in memo.items() if entry[0] is held]:
                            parts = key if isinstance(key, tuple) else (key,)
                            there = tuple(id(other) if part == id(held) else part for part in parts)
                            memo[there if isinstance(key, tuple) else there[0]] = memo.pop(key)
                            moved += 1
                    self.assertEqual(moved, 1)
                    changed = put(other)
                    self.assertEqual(receiver.read(*parse_geometry_message(encode([changed], cache))),
                                     [told(changed)])

    @bytes_policy
    def test_nine_production_fills_reuse_digests_only_for_immutable_draws(self):
        # A patch run is assembled once and kept, so its arrays are hashed
        # once; the vertices a stroke's records are copied to are a frame's
        # own, and are read again in each.
        for filled in (True, False):
            for rows in (False, True):
                for coalesce in (False, True):
                    with self.subTest(filled=filled, rows=rows, coalesce=coalesce):
                        self.check_nine_production_shapes(filled, rows, coalesce)

    def check_nine_production_shapes(self, filled, rows, coalesce):
        shapes = [Square(side_length=.4, fill_opacity=int(filled), stroke_width=0 if filled else 2,
                         fill_border_width=0).shift([i % 3 - 1, i // 3 - 1, 0])
                  for i in range(9)]
        scene, leaves, cache = build_scene(*shapes), LeafCache(), GeometryCache()
        source_bytes = [shape.get_points().tobytes() for shape in shapes]
        batches = 1 if coalesce else 9

        def prepare():
            return prepare_triangle_frame(scene, leaf_cache=leaves, patch_rows=rows, coalesce=coalesce)

        first = prepare()
        self.assertEqual(len(first.draws), batches)
        serialize_generated_frame(first, scene.camera.uniforms, cache)
        second = prepare()
        copied = not filled and not rows
        for before, after in zip(first.draws, second.draws):
            for (_, held, _), (_, array, _) in zip(arrays(before), arrays(after), strict=True):
                (self.assertIsNot if copied else self.assertIs)(held, array)
        with patch(DIGEST, wraps=hashlib.blake2b) as digest, \
                patch("manimcanvas.web.gpu_program_geometry.rows_hash",
                      side_effect=AssertionError("rehashed immutable rows")):
            header, raw = parse_geometry_message(serialize_generated_frame(
                second, scene.camera.uniforms, cache))
        # One a batch where it is copied, and where a fill names its rows.
        self.assertEqual(digest.call_count, batches if copied or filled and rows else 0)
        self.assertTrue(all(batch.get("cached") for batch in header["batches"]))
        self.assertEqual(raw, b"")
        self.assertEqual(len(cache.generated_payloads), 0 if copied else batches)
        self.assertEqual([shape.get_points().tobytes() for shape in shapes], source_bytes)

        # A direct public-array edit must still replace the affected
        # batch, even when no mobject revision was explicitly bumped.
        shapes[0].get_points()[:, 0] += .125
        changed = prepare()
        header, raw = parse_geometry_message(serialize_generated_frame(
            changed, scene.camera.uniforms, cache))
        self.assertEqual(sum(not batch.get("cached") for batch in header["batches"]), 1)
        self.assertTrue(raw)

    def test_mutable_and_converted_arrays_hash_actual_content(self):
        # The wire is little-endian float32 whatever the draw holds, where the
        # encoder takes another form of it, and an array that can still be
        # written is read on every message.
        def layouts(table, array):
            yield "native", array.copy()
            if table == "program_data":
                return   # rows are taken as the contiguous float32 they are
            yield "noncontiguous", np.repeat(array, 2, axis=0)[::2]
            if table in ("border_data", "paint_data"):
                yield "big_endian", array.astype(">f4")
                yield "wide", array.astype("f8")

        for name, draw in self.draws.items():
            for index, (table, array, put) in enumerate(arrays(draw)):
                for layout, value in layouts(table, array):
                    with self.subTest(kind=name, table=table, array=index, layout=layout):
                        cache, receiver, made = GeometryCache(), Receiver(), put(value)
                        expected = put(array)
                        self.assertEqual(receiver.read(*parse_geometry_message(encode([made], cache))),
                                         [told(expected)])
                        same, raw = parse_geometry_message(encode([made], cache))
                        self.assertTrue(same["batches"][0]["cached"])
                        self.assertEqual(raw, b"")
                        self.assertEqual(receiver.read(same, raw), [told(expected)])
                        kept = [entry for memo in MEMOS for entry in getattr(cache, f"generated_{memo}").values()]
                        self.assertFalse(any(entry[0] is value for entry in kept), "trusted a writable array")
                        edit(value)
                        changed, raw = parse_geometry_message(encode([made], cache))
                        self.assertTrue(raw)
                        self.assertEqual(receiver.read(changed, raw), [told(put(edit(array.copy())))])

    def test_readonly_owned_arrays_cannot_be_trusted_as_immutable(self):
        for name, draw in self.draws.items():
            for index, (table, array, put) in enumerate(arrays(draw)):
                with self.subTest(kind=name, table=table, array=index):
                    cache, receiver, owned = GeometryCache(), Receiver(), array.copy()
                    owned.setflags(write=False)
                    made = put(owned)
                    receiver.read(*parse_geometry_message(encode([made], cache)))
                    owned.setflags(write=True)
                    edit(owned)
                    after, raw = parse_geometry_message(encode([made], cache))
                    self.assertTrue(raw)
                    self.assertEqual(receiver.read(after, raw), [told(put(edit(array.copy())))])

    def test_paint_definitions_are_binary_independent_and_deduplicated(self):
        for name, first in self.painted.items():
            with self.subTest(kind=name):
                cache = GeometryCache()
                second = replace(first, paint=paint_field((0, 0, 1, .75)))
                self.assertGreater(len(first.paint), 24, "a spline over the path's points")
                header, raw = parse_geometry_message(encode([first, second, first], cache))
                self.assertEqual(header["format_version"], FULL_FRAME_FORMAT_VERSION)
                self.assertEqual(len({batch["hash"] for batch in header["batches"]}), 1)
                self.assertEqual(len(header["paint_data"]), 2)
                for batch, draw in zip(header["batches"], (first, second, first)):
                    self.assertNotIn("paint", batch)
                    digest = hashlib.blake2b(PAINT_HASH_PREFIX + draw.paint.tobytes(), digest_size=16).hexdigest()
                    self.assertEqual(batch["paint_hash"], digest)
                    ref = header["paint_data"][digest]
                    self.assertEqual(ref["nbytes"], draw.paint.nbytes)
                    self.assertEqual(raw[ref["offset"]:ref["offset"] + ref["nbytes"]], draw.paint.tobytes())
                with patch(DIGEST, wraps=hashlib.blake2b) as digest:
                    unchanged, raw = parse_geometry_message(encode([first, second], cache))
                self.assertEqual(digest.call_count, 2 * self.NAMED.get(name, 0), "rehashed immutable paint")
                self.assertEqual(raw, b"")
                self.assertEqual(unchanged["paint_data"], {})
                self.assertTrue(all(batch["cached"] for batch in unchanged["batches"]))
                self.assertEqual(len(cache.generated_paints), 2)

    def test_paint_absence_return_and_reset_resend_definitions(self):
        for name, red in self.painted.items():
            with self.subTest(kind=name):
                cache = GeometryCache()
                blue = replace(red, paint=paint_field((0, 0, 1, .75)))
                first, _ = parse_geometry_message(encode([red, blue], cache))
                red_hash, blue_hash = [batch["paint_hash"] for batch in first["batches"]]
                encode([blue], cache)
                self.assertNotIn(f"paint:{red_hash}", cache.sent)
                self.assertIn(f"paint:{blue_hash}", cache.sent)
                self.assertEqual(len(cache.generated_paints), 1)
                returned, raw = parse_geometry_message(encode([red], cache))
                self.assertTrue(returned["batches"][0]["cached"])
                self.assertEqual(set(returned["paint_data"]), {red_hash})
                self.assertEqual(raw, red.paint.tobytes())
                cache.reset()
                reset, raw = parse_geometry_message(encode([red], cache))
                self.assertNotIn("cached", reset["batches"][0])
                self.assertEqual(set(reset["paint_data"]), {red_hash})
                self.assertGreater(len(raw), red.paint.nbytes)
                encode([], cache)
                self.assertEqual(cache.sent, set())
                self.assertEqual(cache.generated_paints, {})
                returning, _ = parse_geometry_message(encode([red], cache))
                self.assertEqual(set(returning["paint_data"]), {red_hash})

    def test_mutable_paint_is_validated_and_hashed_after_every_direct_edit(self):
        original = paint_field()
        for name, painted in self.painted.items():
            for layout, coefficients in (
                ("list", original.tolist()),
                ("float64", original.astype("f8")),
                ("big_endian", original.astype(">f4")),
                ("noncontiguous", np.repeat(original, 2)[::2]),
                ("owned_readonly", original.copy()),
            ):
                with self.subTest(kind=name, layout=layout):
                    if layout == "owned_readonly":
                        coefficients.setflags(write=False)
                    draw, cache = replace(painted, paint=coefficients), GeometryCache()
                    first, raw = parse_geometry_message(encode([draw], cache))
                    where = first["paint_data"][first["batches"][0]["paint_hash"]]
                    self.assertEqual(raw[where["offset"]:where["offset"] + where["nbytes"]], original.tobytes())
                    self.assertEqual(cache.generated_paints, {})
                    with patch(DIGEST, wraps=hashlib.blake2b) as digest:
                        same, raw = parse_geometry_message(encode([draw], cache))
                    self.assertEqual(digest.call_count, 1 + self.NAMED.get(name, 0))
                    self.assertEqual(same["paint_data"], {})
                    self.assertEqual(raw, b"")
                    if layout == "owned_readonly":
                        coefficients.setflags(write=True)
                    coefficients[12] = .25
                    changed, raw = parse_geometry_message(encode([draw], cache))
                    self.assertTrue(changed["batches"][0]["cached"])
                    self.assertNotEqual(changed["batches"][0]["paint_hash"], first["batches"][0]["paint_hash"])
                    self.assertEqual(len(raw), 96)
                    coefficients[12] = float("nan")
                    with self.assertRaisesRegex(ValueError, "paint coefficients"):
                        encode([draw], cache)

    def test_invalid_paint_never_advances_any_sender_state(self):
        field = paint_field()
        # Those of a size no field has are as they say they are otherwise.
        invalid = [field[:-1], np.append(field, field[:1]), field.reshape(2, 12), sampled_field(-1),
                   sampled_field(MAX_PAINT_SAMPLES + 1)]
        for index, value in ((3, 0), (3, -1), (7, .5), (7, 1), (11, 2), (11, 1), (12, np.inf)):
            coefficients = field.copy()
            coefficients[index] = value
            invalid.append(coefficients)
        for name, painted in self.painted.items():
            draw, cache = replace(painted, paint=field), GeometryCache()
            encode([draw], cache)
            state = self.state(cache)
            for coefficients in invalid:
                with self.subTest(kind=name, shape=coefficients.shape), \
                        self.assertRaisesRegex(ValueError, "paint coefficients"):
                    encode([replace(draw, paint=paint_field((0, 1, 0, 1))), replace(draw, paint=coefficients)], cache)
                self.assertUnmoved(cache, state)
            # The largest field the wire takes, and the smallest of its kind.
            for nodes in (1, MAX_PAINT_SAMPLES):
                header, _ = parse_geometry_message(encode([replace(draw, paint=sampled_field(nodes))]))
                self.assertEqual([where["nbytes"] for where in header["paint_data"].values()], [96 + 32 * nodes])

    def test_shared_renderer_is_default_and_switches_reset_transport_state(self):
        cache = GeometryCache()
        cache.sent.add("stale")
        with patch.dict(os.environ, {}, clear=True), \
                patch("manimcanvas.web.geometry._serialize_triangle_scene", return_value=b"frame") as generate:
            self.assertEqual(serialize_scene(object(), cache), b"frame")
            generate.assert_called_once()
        self.assertEqual(cache.sent, set())
        self.assertEqual(cache.renderer, "triangles")
        with self.assertRaisesRegex(ValueError, "MANIMS_RENDERER"):
            serialize_scene(object(), renderer="typo")

    def test_an_option_that_is_none_of_its_values_is_refused(self):
        for name in ("MANIMS_RENDERER", "MANIMS_PATCH_SOURCE", "MANIMS_SURFACE", "MANIMS_NET_RUNS", "MANIMS_PROGRAMS"):
            with self.subTest(option=name), patch.dict(os.environ, {name: "typo"}), \
                    self.assertRaisesRegex(ValueError, name):
                serialize_scene(build_scene(), GeometryCache())


class GeometryStream(unittest.TestCase):
    """Format 8: a history of frames sent as what each one changed, held to
    the full frames the same history writes in format 7 (expand_delta)."""

    def setUp(self):
        self.draws = engine_draws()
        self.full, self.stream = GeometryCache(), GeometryCache()
        self.stream.negotiate(True)
        self.shown, self.receiver = None, Receiver()

    def send(self, draws, *, camera=None, **fields):
        """Send one frame both ways and hold the stream's to the full one.
        Returns the stream's header, or None where it sent nothing."""
        frame = TriangleFrame(draws=draws, **{
            "resolution": (32, 16), "background": (0, 0, 0, 0), "samples": 4, **fields})
        camera = {"frame_scale": 1, **(camera or {})}
        header, raw = parse_geometry_message(serialize_generated_frame(frame, camera, self.full))
        message = serialize_generated_frame(frame, camera, self.stream)
        self.shown, payload = expand_delta(self.shown, message)
        self.assertEqual(json.dumps(self.shown), json.dumps(header))
        self.assertEqual(payload, raw)
        self.assertEqual(self.stream.sent, self.full.sent)
        self.assertEqual(self.receiver.read(self.shown, payload), [told(draw) for draw in draws])
        return None if message is None else parse_geometry_message(message)[0]

    def changes(self, delta):
        """A delta's header without its splices, whose batches ``send`` read;
        the splices as (at, removed, inserted)."""
        splices = [(at, removed, len(batches)) for at, removed, batches in delta["splices"]]
        return {key: value for key, value in delta.items() if key != "splices"}, splices

    def test_an_epoch_opens_with_a_full_frame_and_goes_on_by_deltas(self):
        draws = list(self.draws.values())
        opening = self.send(draws)
        self.assertEqual([opening[key] for key in ("format_version", "epoch", "frame")],
                         [GEOMETRY_FORMAT_VERSION, 1, 0])
        self.assertNotIn("base", opening)
        for _ in range(3):
            self.assertIsNone(self.send(draws), "a frame that changes nothing is not sent")
        self.assertEqual(self.stream.frame, 0)
        dimmed = [*draws[:5], replace(draws[5], uniforms={**PLAIN, "shading": [.1, 0, 0]}), *draws[6:]]
        for number, frame in enumerate((dimmed, draws), 1):
            header, splices = self.changes(self.send(frame))
            self.assertEqual(header, {"format_version": GEOMETRY_FORMAT_VERSION, "epoch": 1, "frame": number,
                                      "base": number - 1, "renderer": "triangles", "scalars": []})
            self.assertEqual(splices, [(5, 1, 1)])
            self.assertIsNone(self.send(frame))

    def test_a_delta_has_only_the_fields_that_changed(self):
        draws = list(self.draws.values())
        self.send(draws)
        said = {}
        for name, value in (("camera", {"view": [1, 2]}), ("background", (0, 0, 0, 1)), ("resolution", (64, 32)),
                            ("samples", 1), ("supersample", 2), ("limitations", ["a note"])):
            with self.subTest(field=name):
                said[name] = value
                header, splices = self.changes(self.send(draws, **said))
                self.assertEqual(header.keys() - {"format_version", "epoch", "frame", "base", "renderer", "scalars"},
                                 {name})
                self.assertEqual((splices, header["scalars"]), ([], []))
                self.assertIsNone(self.send(draws, **said))
        # A camera value the draws shared is theirs to say once it moves.
        header, splices = self.changes(self.send(draws, **{**said, "camera": {"view": [1, 2], "frame_scale": 2}}))
        self.assertIn("camera", header)
        self.assertEqual(splices, [(0, len(draws), len(draws))])

    def test_a_changed_array_sends_its_batch_and_its_table(self):
        self.send(list(self.draws.values()))
        for at, (name, draw) in enumerate(self.draws.items()):
            for index, (table, array, put) in enumerate(arrays(draw)):
                with self.subTest(kind=name, table=table, array=index):
                    frame = dict(self.draws)
                    frame[name] = put(edit(array.copy()))
                    header, splices = self.changes(self.send(list(frame.values())))
                    self.assertEqual(splices, [(at, 1, 1)])
                    self.assertEqual(header["scalars"], [])
                    self.assertEqual([key for key in header if key.endswith("_data")], [table] if table else [])
                    self.send(list(self.draws.values()))

    def test_scalars_travel_alone_and_name_the_run_s_place_in_the_new_frame(self):
        names = ("program patch", "program stroke", "program net")
        grid, *programs = (self.draws[name] for name in ("grid", *names))

        def at(scalar):
            return [replace(draw, program={**draw.program, "scalars": [scalar]}) for draw in programs]

        self.send([grid, *at(.25)])
        header, splices = self.changes(self.send([grid, *at(.5)]))
        self.assertEqual((splices, header["scalars"]), ([], [[1, [.5]], [2, [.5]], [3, [.5]]]))
        header, splices = self.changes(self.send([*at(.75)]))
        self.assertEqual((splices, header["scalars"]), ([(0, 1, 0)], [[0, [.75]], [1, [.75]], [2, [.75]]]))
        # A run that changed otherwise is sent with its scalars, not beside.
        moved = at(1.)
        moved[1] = replace(moved[1], count=moved[1].count + 2)
        header, splices = self.changes(self.send(moved))
        self.assertEqual((splices, header["scalars"]), ([(1, 1, 1)], [[0, [1.]], [2, [1.]]]))
        self.assertIsNone(self.send(moved))

    def test_a_history_of_deltas_is_the_history_of_full_frames(self):
        choose, draws = random.Random(3), list(self.draws.values())
        frame, numbers = draws, []
        for step in range(80):
            frame = list(frame)
            for _ in range(choose.randrange(3)):
                index = choose.randrange(len(frame) + 1)
                if choose.random() < .5 or index == len(frame):
                    frame[index:index] = choose.sample(draws, choose.randrange(1, 4))
                elif choose.random() < .5:
                    del frame[index:index + choose.randrange(1, 5)]
                else:
                    _, array, put = choose.choice(arrays(frame[index]))
                    frame[index] = put(edit(array.copy(), choose.choice((.125, .25))))
            if step % 30 == 29:
                for cache in (self.full, self.stream):
                    cache.reset()
                self.receiver = Receiver()
            header = self.send(frame, camera={"view": step // 7})
            if header is not None:
                numbers.append((header["epoch"], header["frame"], header.get("base")))
        self.assertLess(len(numbers), 80, "some frames changed nothing")
        epochs = [[number for number in numbers if number[0] == epoch] for epoch in (1, 2, 3)]
        self.assertEqual(sum(map(len, epochs)), len(numbers))
        for epoch, sent in enumerate(epochs, 1):
            self.assertGreater(len(sent), 10)
            self.assertEqual(sent, [(epoch, 0, None), *((epoch, frame, frame - 1) for frame in range(1, len(sent)))])

    def test_what_starts_an_epoch(self):
        draws = list(self.draws.values())
        self.send(draws)
        self.send(draws[1:])
        # The receivers forgot everything: they are sent all of it.
        for cache in (self.full, self.stream):
            cache.reset()
        self.receiver = Receiver()
        opening = self.send(draws)
        self.assertEqual((opening["epoch"], opening["frame"]), (2, 0))
        self.assertFalse(any("cached" in batch for batch in opening["batches"]))
        # They hold it still: the full frame names what they hold.
        self.stream.restart()
        opening = self.send(draws)
        self.assertEqual((opening["epoch"], opening["frame"]), (3, 0))
        self.assertTrue(all(batch["cached"] for batch in opening["batches"]))
        self.assertFalse(any(opening[table] for table in TABLES))
        self.stream.negotiate(True)
        self.assertIsNone(self.send(draws), "what was agreed already changes nothing")
        # A receiver of format 7 joins and leaves.
        self.stream.negotiate(False)
        message = encode(draws, self.stream)
        self.assertEqual(message, encode(draws, self.full))
        self.assertEqual(parse_geometry_message(message)[0]["format_version"], FULL_FRAME_FORMAT_VERSION)
        self.stream.negotiate(True)
        self.assertEqual((self.stream.epoch, self.stream.last), (5, None))
        self.assertEqual(self.send(draws)["epoch"], 5)

    def test_a_refused_frame_leaves_the_stream_where_it_was(self):
        draws = list(self.draws.values())
        self.send(draws)
        with self.assertRaisesRegex(ValueError, "count must be"):
            encode([*draws[1:], replace(draws[0], count=-1)], self.stream)
        header, splices = self.changes(self.send(draws[1:]))
        self.assertEqual((header["frame"], header["base"], splices), (1, 0, [(0, 1, 0)]))

    def test_a_run_is_compared_by_its_content_its_descriptor_and_not_its_scalars(self):
        for name, draw in self.draws.items():
            with self.subTest(kind=name):
                def batch(draw):
                    return encode_draw(draw, {"frame_scale": 1}, MessageParts())
                sent = SentBatch(batch(draw))
                self.assertTrue(sent.same(SentBatch(held_batch(batch(draw)))), "sent or held is one batch")
                self.assertFalse(sent.same(SentBatch(batch(replace(draw, uniforms={"frame_scale": 1})))))
                if draw.program is None:
                    self.assertIsNone(sent.scalars)
                    self.assertEqual(sent.key(), json.dumps(held_batch(batch(draw))))
                    self.assertEqual(SentBatch(batch(draw), "as written").key(), "as written")
                    continue
                later = batch(replace(draw, program={**draw.program, "scalars": [.75]}))
                self.assertTrue(sent.same(SentBatch(later)))
                self.assertEqual((sent.scalars, SentBatch(later).scalars), ("[0.5]", "[0.75]"))
                self.assertEqual(SentBatch(later, "with its scalars").key(), sent.key())

    @staticmethod
    def runs(names):
        """A run per letter: a capital is a program's, with the digit after it
        for its scalars."""
        found = []
        for at, name in enumerate(names):
            if name.isalpha():
                digit = names[at + 1:at + 2]
                program = {"program": {"kind": "blend", "scalars": [int(digit)]}} if name.isupper() else {}
                found.append(SentBatch({"hash": name, **program}))
        return found

    def test_what_turns_one_frame_into_the_next(self):
        for last, now, splices, scalars in (
            ("", "", [], []),
            ("abc", "abc", [], []),
            ("", "ab", [(0, 0, 0, 2)], []),
            ("ab", "", [(0, 2, 0, 0)], []),
            ("abcde", "axcye", [(1, 1, 1, 2), (3, 1, 3, 4)], []),   # as many runs: each place on its own
            ("abcde", "axyde", [(1, 2, 1, 3)], []),
            ("abcde", "xbcdy", [(0, 1, 0, 1), (4, 1, 4, 5)], []),
            ("abcde", "abxcde", [(2, 0, 2, 3)], []),
            ("abcde", "abe", [(2, 2, 2, 2)], []),
            ("abcde", "axe", [(1, 3, 1, 2)], []),
            ("aa", "aaa", [(2, 0, 2, 3)], []),
            ("P1Q1", "P1Q1", [], []),
            ("P1aQ1", "P2aQ1", [], [0]),
            ("P1aQ1", "P2bQ2", [(1, 1, 1, 2)], [0, 2]),
            ("aP1bQ1", "P2bQ2", [(0, 1, 0, 0)], [0, 2]),
            ("P1aQ1", "P2xyQ2", [(1, 1, 1, 3)], [0, 3]),
            ("P1P1", "P2P3", [], [0, 1]),
        ):
            with self.subTest(last=last, now=now):
                found, moved = diff_runs(self.runs(last), runs := self.runs(now))
                self.assertEqual(found, splices)
                self.assertEqual(moved, [(index, runs[index]) for index in scalars])

    def test_a_diff_applied_to_the_last_frame_is_the_next(self):
        choose, kinds = random.Random(5), ("a", "b", "c", "P1", "P2", "Q1", "Q2")

        def frame(like=None):
            """Any runs, or ``like`` with some of its runs changed."""
            if like is None:
                return [choose.choice(kinds) for _ in range(choose.randrange(7))]
            return [run if choose.random() < .6 else choose.choice(kinds) for run in like]

        def said(runs):
            return [(run.key(), run.scalars) for run in runs]

        for case in range(800):
            names = frame()
            last, now = (self.runs("".join(each)) for each in (names, frame(names if case % 2 else None)))
            splices, scalars = diff_runs(last, now)
            made, read = [], 0
            for at, removed, first, end in splices:
                self.assertGreaterEqual(at, read, "splices are in order and apart")
                made += last[read:at] + now[first:end]
                read = at + removed
            made += last[read:]
            for index, run in scalars:
                self.assertEqual(made[index].key(), run.key(), "only a kept run's scalars are sent alone")
                self.assertNotEqual(made[index].scalars, run.scalars)
                made[index] = run
            self.assertEqual(said(made), said(now), (said(last), said(now)))
            for at, removed, first, end in splices:
                if len(last) == len(now):
                    self.assertFalse(any(last[at + i].same(now[first + i]) for i in range(removed)),
                                     "spliced a run that was kept")

    def test_a_delta_needs_the_frame_it_was_taken_against(self):
        draws = [self.draws["grid"]]
        serialize_generated_frame(TriangleFrame((32, 16), (0, 0, 0, 0), 4, draws), {}, self.stream)
        delta = serialize_generated_frame(TriangleFrame((32, 16), (0, 0, 0, 0), 4, []), {}, self.stream)
        for message in (delta, None):
            with self.assertRaisesRegex(ValueError, "a delta needs the frame"):
                expand_delta(None, message)
        with self.assertRaisesRegex(ValueError, "reads format 8 messages"):
            expand_delta(None, encode(draws))

    def test_a_scene_is_the_same_history_as_full_frames_and_as_a_stream(self):
        # From the scene down, as the viewer sends it: with the retained frame
        # or without (MANIMS_RETAINED_FRAME=0), and under verification.
        square = Square(side_length=1, fill_opacity=1, stroke_width=3)
        other = square.copy().set_color(RED).shift([1.5, 0, 0])
        plane = Surface(u_range=(-1, 1), v_range=(-1, 1), resolution=(3, 3)).shift([-2, 0, 0])
        dots = DotCloud([[0, 2, 0], [1, 2, 0]])
        scene = build_scene(square, other, plane, dots)

        def show():
            header, raw = parse_geometry_message(serialize_scene(scene, self.full))
            message = serialize_scene(scene, self.stream)
            self.shown, payload = expand_delta(self.shown, message)
            self.assertEqual(json.dumps(self.shown), json.dumps(header))
            self.assertEqual(payload, raw)
            self.receiver.read(self.shown, payload)
            return None if message is None else parse_geometry_message(message)[0]

        opening = show()
        self.assertEqual([batch["pipeline"] for batch in opening["batches"]],
                         ["patch", "stroke", "patch", "stroke", "surface_depth", "dot"])
        self.assertIsNone(show(), "a still frame")
        square.shift([0, .25, 0])
        header, splices = self.changes(show())
        self.assertNotIn("camera", header)
        self.assertEqual(splices, [(0, 2, 2)], "its fill and its stroke")
        scene.camera.frame.shift([.5, 0, 0])
        header, splices = self.changes(show())
        self.assertEqual((header.keys() - {"camera"}, splices),
                         ({"format_version", "epoch", "frame", "base", "renderer", "scalars"}, []))
        scene.render_groups[0].remove(plane)
        header, splices = self.changes(show())
        self.assertEqual(splices, [(4, 1, 0)])
        self.assertIsNone(show())

    def test_a_changed_option_starts_everything_again(self):
        # What a path, a surface and a play are sent as is settled for a whole
        # history. After a change of it the receivers are sent all of a frame,
        # as a cache that never drew the last stack would write it: nothing of
        # that stack is named, kept or still reserved.
        path, moving = Circle(fill_opacity=1, fill_border_width=2), Square(fill_opacity=.5)
        self.assertTrue(moving.blend_program(moving.copy(), moving.copy().shift([1, 0, 0]), .5, defer=True))
        planes = [Surface(u_range=(-1, 1), v_range=(-1, 1), resolution=(3, 3)).shift([x, 2, 0]) for x in (-2, 2)]
        scene = build_scene(path, moving, *planes, Sphere(radius=.5).shift([0, 2, 0]))
        for name, values, first in (
            ("MANIMS_PATCH_SOURCE", ("rows", "records"), lambda batch: "rows" in batch),
            ("MANIMS_SURFACE", ("nets", "grids"), lambda batch: "net" in batch),
            ("MANIMS_NET_RUNS", ("1", "0"), lambda batch: isinstance(batch.get("net"), list)),
            ("MANIMS_PROGRAMS", ("gpu", "off"), lambda batch: "program" in batch),
        ):
            stream, epoch = GeometryCache(), 0
            stream.negotiate(True)
            for value in values * 2:
                with self.subTest(option=name, value=value), patch.dict(os.environ, {name: value}):
                    fresh = GeometryCache()
                    fresh.negotiate(True)
                    (header, raw), (alone, whole) = (
                        parse_geometry_message(serialize_scene(scene, cache)) for cache in (stream, fresh))
                    self.assertGreater(header["epoch"], epoch)
                    epoch = header["epoch"]
                    header["epoch"] = alone["epoch"]
                    self.assertEqual(json.dumps(header), json.dumps(alone))
                    self.assertTrue(raw == whole, "another payload")
                    self.assertEqual(any(map(first, header["batches"])), value == values[0])
                    # A closer view reserves more of the circle's border and
                    # of the ball's net, which stay reserved for as long as
                    # the history goes on.
                    for scale in (.1, 10):
                        scene.camera.frame.scale(scale)
                        self.assertIn("base", parse_geometry_message(serialize_scene(scene, stream))[0])


class PhaseAGeometryWire(unittest.TestCase):
    """The reference's encoder, whose fills are vertices and the indices that
    join them."""

    def test_vertex_index_boundary_is_part_of_identity(self):
        draw, cache = quad(), GeometryCache()
        draw.vertices[3] = np.zeros((), dtype=SURFACE_DTYPE)
        draw.indices = np.array([0, 1, 2], dtype="u4")
        draw.count = 3
        # Identical concatenated bytes, but the next draw starts with three
        # zero indices and should therefore draw no covered triangle.
        other = replace(draw, vertices=draw.vertices[:3],
                        indices=np.array([0] * 10 + [0, 1, 2], dtype="u4"))
        self.assertEqual(draw.vertices.tobytes() + draw.indices.tobytes(),
                         other.vertices.tobytes() + other.indices.tobytes())
        first, _ = parse_geometry_message(encode_mesh([draw], cache))
        second, raw = parse_geometry_message(encode_mesh([other], cache))
        self.assertNotEqual(first["batches"][0]["hash"], second["batches"][0]["hash"])
        self.assertNotIn("cached", second["batches"][0])
        self.assertTrue(raw)

    def test_connectivity_and_pipeline_are_part_of_cache_identity(self):
        draw, cache = quad(), GeometryCache()
        first, payload = parse_geometry_message(encode_mesh([draw], cache))
        same, empty = parse_geometry_message(encode_mesh([draw], cache))
        self.assertTrue(same["batches"][0]["cached"])
        self.assertEqual(empty, b"")
        self.assertEqual(same["batches"][0]["index_count"], 6)
        alternate = replace(draw, indices=np.array([0, 1, 3, 1, 2, 3], dtype="u4"))
        changed, raw = parse_geometry_message(encode_mesh([alternate], cache))
        self.assertNotEqual(changed["batches"][0]["hash"], first["batches"][0]["hash"])
        self.assertEqual(raw[:draw.vertices.nbytes], payload[:draw.vertices.nbytes])
        np.testing.assert_array_equal(np.frombuffer(raw, "<u4", offset=draw.vertices.nbytes), alternate.indices)
        depth, _ = parse_geometry_message(encode_mesh([replace(alternate, pipeline="surface_depth")], cache))
        self.assertNotEqual(depth["batches"][0]["hash"], changed["batches"][0]["hash"])

    def test_absent_geometry_is_retired_and_returning_geometry_is_resent(self):
        draw, cache = quad(), GeometryCache()
        encode_mesh([draw], cache)
        encode_mesh([], cache)
        self.assertFalse(cache.sent)
        returning, raw = parse_geometry_message(encode_mesh([draw], cache))
        self.assertNotIn("cached", returning["batches"][0])
        self.assertEqual(len(raw), draw.vertices.nbytes + draw.indices.nbytes)

    def test_invalid_draw_never_advances_sender_cache(self):
        draw, cache = quad(), GeometryCache()
        cache.sent.add("previous")
        for invalid in (
            replace(draw, indices=np.array([-1, 0, 1])),
            replace(draw, indices=np.array([0, 1, 4])),
            replace(draw, indices=np.array([0., 1., 2.])),
            replace(draw, count=7), replace(draw, count=-1),
            replace(draw, instances=True), replace(draw, vertices=draw.vertices.reshape(2, 2)),
        ):
            with self.subTest(invalid=invalid.count):
                with self.assertRaises(ValueError):
                    encode_mesh([draw, invalid], cache)
                self.assertEqual(cache.sent, {"previous"})

    def test_immutable_mesh_digest_is_reused_and_absent_entries_retire(self):
        for dtype in (np.dtype("u4"), np.dtype("u4").newbyteorder("<")):
            with self.subTest(byteorder=dtype.byteorder):
                draw, cache = quad(), GeometryCache()
                draw = replace(draw, vertices=readonly(draw.vertices),
                               indices=readonly(draw.indices.astype(dtype)))
                first = encode_mesh([draw], cache)
                with patch(DIGEST, side_effect=AssertionError("rehashed frozen mesh")):
                    header, raw = parse_geometry_message(encode_mesh([draw], cache))
                self.assertTrue(header["batches"][0]["cached"])
                self.assertEqual(raw, b"")
                self.assertEqual(len(cache.generated_payloads), 1)
                encode_mesh([], cache)
                self.assertEqual(cache.generated_payloads, {})
                self.assertEqual(encode_mesh([draw], cache), first)

    @requires_lyon
    @bytes_policy
    def test_nine_production_fills_reuse_digests_only_for_immutable_draws(self):
        tessellator = phase_a.LyonFillTessellator()
        for coalesce in (False, True):
            with self.subTest(coalesce=coalesce):
                shapes = [Square(side_length=.4, fill_opacity=1, stroke_width=0,
                                 fill_border_width=0).shift([i % 3 - 1, i // 3 - 1, 0])
                          for i in range(9)]
                scene, meshes, cache = build_scene(*shapes), phase_a.TriangleMeshCache(), GeometryCache()
                source_bytes = [shape.get_points().tobytes() for shape in shapes]

                def prepare():
                    return phase_a.prepare_triangle_frame(scene, tessellator, mesh_cache=meshes,
                                                          fill_borders=True, coalesce=coalesce)

                first = prepare()
                self.assertEqual(len(first.draws), 1 if coalesce else 9)
                phase_a.serialize_generated_frame(first, scene.camera.uniforms, cache)
                second = prepare()
                if not coalesce:
                    for before, after in zip(first.draws, second.draws):
                        self.assertIs(before.vertices, after.vertices)
                        self.assertIs(before.indices, after.indices)
                with patch(DIGEST, wraps=hashlib.blake2b) as digest:
                    header, raw = parse_geometry_message(phase_a.serialize_generated_frame(
                        second, scene.camera.uniforms, cache))
                self.assertEqual(digest.call_count, 1 if coalesce else 0)
                self.assertTrue(all(batch.get("cached") for batch in header["batches"]))
                self.assertEqual(raw, b"")
                self.assertEqual(len(cache.generated_payloads), 0 if coalesce else 9)
                self.assertEqual([shape.get_points().tobytes() for shape in shapes], source_bytes)

                # A direct public-array edit must still replace the affected
                # mesh, even when no mobject revision was explicitly bumped.
                shapes[0].get_points()[:, 0] += .125
                changed = prepare()
                header, raw = parse_geometry_message(phase_a.serialize_generated_frame(
                    changed, scene.camera.uniforms, cache))
                self.assertEqual(sum(not batch.get("cached") for batch in header["batches"]), 1)
                self.assertTrue(raw)

    def test_mutable_and_converted_indices_hash_actual_content(self):
        values = [0, 1, 2, 0, 2, 3]
        for layout, indices in (
            ("native", np.array(values, dtype="u4")),
            ("explicit_little", np.array(values, dtype=np.dtype("u4").newbyteorder("<"))),
            ("big_endian", np.array(values, dtype=">u4")),
            ("noncontiguous", np.repeat(np.array(values, dtype="u4"), 2)[::2]),
            ("wide_integer", np.array(values, dtype="i8")),
        ):
            with self.subTest(layout=layout):
                draw, cache = quad(), GeometryCache()
                draw = replace(draw, vertices=readonly(draw.vertices), indices=indices)
                first, payload = parse_geometry_message(encode_mesh([draw], cache))
                batch = first["batches"][0]
                self.assertEqual(payload[batch["index_offset"]:], np.array(values, dtype="<u4").tobytes())
                with patch(DIGEST, wraps=hashlib.blake2b) as digest:
                    same, raw = parse_geometry_message(encode_mesh([draw], cache))
                self.assertEqual(digest.call_count, 1)
                self.assertTrue(same["batches"][0]["cached"])
                self.assertEqual(raw, b"")
                self.assertEqual(cache.generated_payloads, {})
                indices[:] = [0, 1, 3, 1, 2, 3]
                changed, raw = parse_geometry_message(encode_mesh([draw], cache))
                self.assertNotEqual(changed["batches"][0]["hash"], batch["hash"])
                self.assertTrue(raw)

    def test_readonly_owned_arrays_cannot_be_trusted_as_immutable(self):
        draw, cache = quad(), GeometryCache()
        draw.vertices.setflags(write=False)
        before, _ = parse_geometry_message(encode_mesh([draw], cache))
        self.assertEqual(cache.generated_payloads, {})
        draw.vertices.setflags(write=True)
        draw.vertices["point"][0, 0] += .125
        after, raw = parse_geometry_message(encode_mesh([draw], cache))
        self.assertNotEqual(before["batches"][0]["hash"], after["batches"][0]["hash"])
        self.assertTrue(raw)


@unittest.skipUnless(shutil.which("node"), "Node is required for recording replay")
class RecordedGeometryReplay(unittest.TestCase):
    """The player's reader, which gives back any frame of a recording whole,
    of the package's batches and of the reference's."""

    @staticmethod
    def border_draw(color=(1, 0, 0, .5), *, fill=True, capacity=64):
        """A run of a mesh and its border, which the drivers expand."""
        draw = painted_quad()
        curves = np.zeros((1, 44), dtype="<f4")
        curves[0, 37] = 1
        curves[0, 40:44] = color
        vertices = draw.vertices if fill else draw.vertices[:0]
        indices = draw.indices if fill else draw.indices[:0]
        return replace(draw, vertices=vertices, indices=readonly(indices),
                       count=len(indices) + indices_per_curve(capacity),
                       border_sources=readonly(curves), border_capacity=capacity,
                       border_layout=((len(indices), len(vertices), 1),))

    def run_player(self, mode):
        harness = Path(__file__).with_name("player_commands.cjs")
        result = subprocess.run([shutil.which("node"), str(harness), mode],
                                input=base64.b64encode(encode_mesh([quad()])).decode(),
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_player_seek_and_playback_recover_without_unhandled_rejections(self):
        self.run_player("recovery")

    def test_segment_selection_displays_first_frame_and_single_frame_segments(self):
        self.run_player("segments")

    def test_player_chooses_renderer_from_headers_across_recording_formats(self):
        self.run_player("formats")

    def test_corrupt_recording_reports_error_before_initializing_a_renderer(self):
        self.run_player("corrupt")

    def test_player_rehydrates_paint_across_reverse_seek_and_render_failure(self):
        self.run_player("paint")

    def test_player_rehydrates_gpu_borders_across_seeks_and_render_failure(self):
        self.run_player("border")

    def test_player_rehydrates_phase_b_tables_across_seeks_and_render_failure(self):
        self.run_player("phaseB")

    def test_batches_of_every_kind_survive_random_seek_and_sender_reset(self):
        choose, draws, cache = random.Random(11), list(engine_draws().values()), GeometryCache()
        frames = [draws, []]
        while len(frames) < 24:
            frame = [draw for draw in draws if choose.random() < .6]
            for index, draw in enumerate(frame):
                _, array, put = choose.choice(arrays(draw))
                if choose.random() < .3:
                    frame[index] = put(edit(array.copy()))
            frames.append(frame)
        messages = []
        for step, frame in enumerate(frames):
            if step == 12:
                cache.reset()
            messages.append(encode(frame, cache))
        self.assertTrue(any(batch.get("cached") for message in messages
                            for batch in parse_geometry_message(message)[0]["batches"]))
        order = [choose.randrange(len(frames)) for _ in range(40)] + [1, 0, 1, 23]
        for index, message in zip(order, self.run_recording(messages, order)):
            header, raw = parse_geometry_message(message)
            self.assertFalse(any("cached" in batch for batch in header["batches"]))
            self.assertEqual(Receiver().read(header, raw), [told(draw) for draw in frames[index]], index)

    def test_shared_definitions_are_rehydrated_once_from_unaligned_offsets(self):
        for name, draw in engine_draws().items():
            with self.subTest(kind=name):
                message, = self.run_recording([self.unaligned(encode([draw, draw]))], [0])
                header, raw = parse_geometry_message(message)
                self.assertEqual(Receiver().read(header, raw), [told(draw), told(draw)])
                for table in TABLES:
                    held = {array.tobytes() for name, array, _ in arrays(draw) if name == table}
                    self.assertEqual(len(header[table]), 1 if table == "texture_data" and draw.textures else len(held))

    def test_recording_rejects_corrupt_batches_and_definitions(self):
        draws = engine_draws()

        def poke(table, word, value):
            """Another number in the table's first definition."""
            return lambda header, batch, raw: struct.pack_into(
                "<f", raw, next(iter(header[table].values()))["offset"] + 4 * word, value)

        def resize(table, by, which=0):
            def change(header, batch, raw):
                list(header[table].values())[which]["nbytes"] += by
            return change

        def said(**fields):
            return lambda header, batch, raw: batch.update(fields)

        def within(name, **fields):
            return lambda header, batch, raw: batch[name].update(fields)

        def without(table):
            return lambda header, batch, raw: header.update({table: {}})

        def version(value):
            return lambda header, batch, raw: header.update(format_version=value)

        truncated = "Truncated recorded geometry payload"
        run, stroke = "Invalid recorded patch geometry layout", "Invalid recorded row-sourced stroke layout"
        records, table = "Invalid recorded border coefficients", "object table does not match its run layout"
        net, program = "Invalid recorded net geometry layout", "Invalid recorded program descriptor"
        sources = "Invalid recorded row sources"
        corrupt = {
            "patch run records": [
                ("Missing recorded border", without("border_data")),
                ("Missing recorded object table", without("object_data")),
                ("Invalid recorded border length", resize("border_data", -4)),
                ("Recorded border geometry or source count mismatch", resize("border_data", -176)),
                (truncated, resize("border_data", 176)), (truncated, resize("object_data", 32)),
                ("Invalid recorded object table length", resize("object_data", -4)),
                (table, resize("object_data", -32)),
                *((records, poke("border_data", word, value)) for word, value in (
                    (0, np.inf), (7, -1), (19, -1), (31, -1), (36, -1), (37, .5), (38, 2), (39, 1))),
                ("Nonfinite recorded object table", poke("object_data", 0, np.nan)),
                *((table, poke("object_data", word, value)) for word, value in (
                    (3, 1), (4, 3), (5, 0), (6, 2), (7, 1))),
                ("Invalid recorded border definitions", lambda header, batch, raw: header.update(border_data=[])),
                (net, said(net={})),
                *((run, change) for change in (
                    version(6), said(border=[]), said(objects=[]), said(instances=2), said(stride=68),
                    said(indexed=True), said(index_count=3), said(fill_num_verts=4), said(count=6), said(num_verts=8),
                    within("border", hash="invalid"), within("objects", hash="invalid"), within("objects", count=1),
                    within("border", num_curves=.5), within("border", num_curves=7),
                    within("border", num_curves=MAX_BORDER_CURVES + 1),
                    *(within("border", capacity=value) for value in (66, 2, 7, "64")),
                    *(within("border", layout=value) for value in (
                        [], [[8, 1, 0]], [[4, 1], [4, 1]], [[4, 2, 0], [4, 1, 1]], [[4, 1, 0], [5, 1, 1]],
                        [[8, 1, 0], [0, 1, 1]], [[4, 1, 0], [4, 1, -1]])))),
            ],
            "patch run rows": [
                ("Missing recorded row source", without("program_data")),
                ("Missing recorded row paint", lambda header, batch, raw: header["program_data"].popitem()),
                ("Missing recorded object table", without("object_data")),
                ("Nonfinite recorded program source", poke("program_data", 0, np.nan)),
                ("Invalid recorded row source", resize("program_data", -36)),
                ("Recorded row sources do not match their batch", resize("program_data", -72)),
                ("Invalid recorded row paint", resize("program_data", -4, -1)),
                (table, poke("object_data", 4, 3)),
                *((sources, change) for change in (
                    version(6), said(rows=[]), said(rows=["invalid"] * 2), said(row_paints=[]), said(net={}))),
                (run, within("border", capacity=66)), (run, said(count=6)),
            ],
            "stroke rows": [
                *((stroke, change) for change in (
                    said(count=7), said(count=2), said(count=66), said(instances=5), said(num_verts=15),
                    said(stride=40), said(fill_num_verts=1), said(border={}), said(objects={}))),
                ("Recorded row sources do not match their batch", said(instances=5, num_verts=15)),
            ],
            "net run": [
                ("Missing recorded net", without("net_data")),
                ("Recorded net does not match its descriptor", resize("net_data", -4)),
                ("Nonfinite recorded net", poke("net_data", 0, np.nan)),
                *((net, change) for change in (
                    version(6), said(net=[]), said(count=6), said(num_verts=8), said(instances=2), said(objects={}),
                    lambda header, batch, raw: batch["net"].pop(), lambda header, batch, raw: batch["net"].append(1),
                    *(lambda header, batch, raw, fields=fields: batch["net"][1].update(fields) for fields in (
                        {"hash": "invalid"}, {"nu": 5}, {"nv": 2}, {"channels": 9}, {"capacity": 33},
                        {"density": -1}, {"density": "0"})))),
            ],
            "program patch": [
                ("Missing recorded program source", without("program_data")),
                ("Recorded program source does not match its descriptor", resize("program_data", -68)),
                *((program, change) for change in (
                    version(6), within("program", kind="warp"), within("program", sources=[]),
                    within("program", scalars=[]), within("program", scalars=["1"]), within("program", rows=0))),
                (run, within("program", rows=7)), (run, said(count=6)),
            ],
            "program stroke": [("Invalid recorded program stroke layout", change) for change in (
                said(instances=5), said(num_verts=9), said(count=7), said(stride=40), said(net={}))],
            "program net": [
                ("Recorded program rows do not match its net", within("program", rows=8)), (net, said(count=6))],
            "image": [("Missing recorded texture", without("texture_data")), (truncated, resize("texture_data", 1))],
            "grid": [(truncated, said(offset=.5)), (truncated, said(offset=-1)), (truncated, said(num_verts=25))],
        }
        cases = []
        for kind, draw in draws.items():
            good = encode([draw])
            changes = [*corrupt.get(kind, ()),
                       ("Missing recorded geometry", said(cached=True)),
                       (truncated, lambda header, batch, raw: raw[:-1])]
            for error, change in changes:
                header, raw = parse_geometry_message(good)
                raw = bytearray(raw)
                cut = change(header, header["batches"][0], raw)
                cases.append((kind, error, [self.pack_recording(header, bytes(
                    cut if isinstance(cut, bytearray) else raw))]))
            # A name means one content for the whole of a recording.
            header, raw = parse_geometry_message(good)
            for name in ("border_data", "object_data", "net_data", "program_data"):
                if header[name]:
                    other = bytearray(raw)
                    poke(name, 0, .25)(header, None, other)
                    cases.append((kind, "Conflicting recorded", [good, self.pack_recording(header, bytes(other))]))
        stream = GeometryCache()
        stream.negotiate(True)
        opening, delta = encode([draws["grid"]], stream), encode([], stream)
        cases.append(("a delta", "A recording holds full frames", [opening, delta]))
        good = [[encode([draw])] for draw in draws.values()] + [[opening]]
        errors = self.recording_errors([messages for *_, messages in cases] + good)
        for (kind, expected, _), error in zip(cases, errors):
            with self.subTest(kind=kind, expected=expected):
                self.assertIsNotNone(error, "it was taken")
                self.assertIn(expected, error)
        self.assertEqual(errors[len(cases):], [None] * len(good))

    def test_gpu_border_sources_and_fill_bytes_survive_random_seek_and_sender_reset(self):
        red, blue, cache = self.border_draw(), self.border_draw((0, 0, 1, .75)), GeometryCache()
        messages = [encode_mesh([red], cache), encode_mesh([red], cache), encode_mesh([blue], cache),
                    encode_mesh([blue], cache), encode_mesh([], cache), encode_mesh([red], cache)]
        cache.reset()
        messages.append(encode_mesh([blue], cache))
        first, _ = parse_geometry_message(messages[0])
        changed, _ = parse_geometry_message(messages[2])
        self.assertEqual(first["batches"][0]["hash"], changed["batches"][0]["hash"])
        self.assertEqual(first["batches"][0]["paint_hash"], changed["batches"][0]["paint_hash"])
        self.assertNotEqual(first["batches"][0]["border"], changed["batches"][0]["border"])
        for index in (1, 3):
            header, raw = parse_geometry_message(messages[index])
            self.assertTrue(header["batches"][0]["cached"])
            self.assertEqual(header["border_data"], {})
            self.assertEqual(raw, b"")
        order = [3, 1, 6, 4, 2, 5, 0, 3]
        for index, message in zip(order, self.run_recording(messages, order)):
            header, raw = parse_geometry_message(message)
            if index == 4:
                self.assertEqual(header["batches"], [])
                self.assertEqual(header["border_data"], {})
                continue
            batch = header["batches"][0]
            expected = blue if index in (2, 3, 6) else red
            self.assertEqual(batch["num_verts"], 68)
            self.assertEqual(batch["fill_num_verts"], 4)
            self.assertNotIn("cached", batch)
            self.assertEqual(raw[batch["offset"]:batch["index_offset"]], expected.vertices.tobytes())
            self.assertEqual(raw[batch["index_offset"]:batch["index_offset"] + batch["index_count"] * 4],
                             expected.indices.tobytes())
            # Only fill indices travel; the strip pattern is the drivers' to build.
            self.assertEqual(batch["index_count"], 6)
            self.assertEqual(batch["count"], 6 + 186)
            self.assertEqual(batch["border"]["capacity"], 64)
            self.assertEqual(batch["border"]["layout"], [[6, 4, 1]])
            self.assertLess(int(expected.indices.max()), batch["fill_num_verts"])
            self.assertEqual(set(header["border_data"]), {batch["border"]["hash"]})
            info = header["border_data"][batch["border"]["hash"]]
            self.assertEqual(raw[info["offset"]:info["offset"] + info["nbytes"]],
                             expected.border_sources.tobytes())

    def test_border_only_draws_shared_sources_and_unaligned_definitions(self):
        draw = self.border_draw(fill=False)
        message, = self.run_recording([self.unaligned(encode_mesh([draw, draw]))], [0])
        full, payload = parse_geometry_message(message)
        self.assertEqual(len(full["border_data"]), 1)
        self.assertEqual(len(full["paint_data"]), 1)
        for batch in full["batches"]:
            self.assertEqual(batch["fill_num_verts"], 0)
            self.assertEqual(batch["num_verts"], 64)
            self.assertEqual(batch["offset"], batch["index_offset"])
        info = next(iter(full["border_data"].values()))
        self.assertEqual(payload[info["offset"]:info["offset"] + info["nbytes"]], draw.border_sources.tobytes())

    def test_recording_rejects_corrupt_gpu_border_layouts_sources_and_cached_counts(self):
        good = encode_mesh([self.border_draw()])
        failures = ("missing", "truncated", "short", "zero", "fractional_offset", "hash", "conflict",
                    "nonfinite", "width", "density", "active", "capped", "reserved", "source_count",
                    "old_version", "descriptor", "curves", "curve_limit", "fill", "output", "stride",
                    "pipeline", "indexed", "instances", "index_count", "count", "index", "fill_nan",
                    "cached_fill", "cached_indices", "orphan_fill", "definitions",
                    "capacity", "capacity_type", "layout", "layout_sum", "layout_curves")
        for failure in failures:
            with self.subTest(failure=failure):
                header, raw = parse_geometry_message(good)
                raw = bytearray(raw)
                batch = header["batches"][0]
                info = next(iter(header["border_data"].values()))
                error = "[Bb]order"
                preceding = []
                if failure == "missing":
                    header["border_data"] = {}
                elif failure in ("truncated", "short", "zero", "fractional_offset"):
                    if failure == "fractional_offset": info["offset"] += .5
                    else: info["nbytes"] = {"truncated": 180, "short": 172, "zero": 0}[failure]
                    if failure in ("truncated", "fractional_offset"): error = "Truncated recorded geometry payload"
                elif failure == "hash":
                    batch["border"]["hash"] = "invalid"
                elif failure in ("conflict", "nonfinite", "width", "density", "active", "capped", "reserved"):
                    slot, value = {"conflict": (40, .25), "nonfinite": (0, np.inf), "width": (19, -1),
                                   "density": (36, -1), "active": (37, .5), "capped": (38, 2),
                                   "reserved": (39, 1)}[failure]
                    struct.pack_into("<f", raw, info["offset"] + slot * 4, value)
                    if failure == "conflict": preceding = [good]
                elif failure == "source_count":
                    raw.extend(raw[info["offset"]:info["offset"] + 176])
                    info["nbytes"] = 352
                elif failure == "old_version": header["format_version"] = 4
                elif failure == "descriptor": batch["border"] = []
                elif failure in ("curves", "curve_limit"):
                    batch["border"]["num_curves"] = .5 if failure == "curves" else MAX_BORDER_CURVES + 1
                elif failure in ("fill", "output", "stride", "pipeline", "indexed", "instances", "index_count", "count"):
                    key, value = {"fill": ("fill_num_verts", -1), "output": ("num_verts", 67),
                                  "stride": ("stride", 68), "pipeline": ("pipeline", "stroke"),
                                  "indexed": ("indexed", False), "instances": ("instances", 2),
                                  "index_count": ("index_count", 9), "count": ("count", 189)}[failure]
                    batch[key] = value
                elif failure == "capacity": batch["border"]["capacity"] = 66
                elif failure == "capacity_type": batch["border"]["capacity"] = "64"
                elif failure == "layout": batch["border"]["layout"] = [[6, 4]]
                elif failure == "layout_sum": batch["border"]["layout"] = [[3, 4, 1]]
                elif failure == "layout_curves": batch["border"]["layout"] = [[6, 4, 0]]
                elif failure == "index": struct.pack_into("<I", raw, batch["index_offset"], 68)
                elif failure == "fill_nan": struct.pack_into("<f", raw, batch["offset"], np.nan)
                elif failure in ("cached_fill", "cached_indices"):
                    preceding = [good]
                    batch["cached"] = True
                    if failure == "cached_fill":
                        batch["fill_num_verts"] += 1
                        batch["num_verts"] += 1
                    else:
                        batch["index_count"] += 3
                        batch["count"] += 3
                elif failure == "orphan_fill": del batch["border"]
                elif failure == "definitions": header["border_data"] = []
                self.run_recording(preceding + [self.pack_recording(header, raw)], [0], error=error)

    def in_red_and_blue(self):
        """Each kind of batch filled from a paint field: its encoder, and the
        one geometry in two paints."""
        colors = (1, 0, 0, .5), (0, 0, 1, .75)
        yield "mesh", encode_mesh, *(painted_quad(color) for color in colors)
        for name, draw in engine_draws().items():
            if draw.paint is not None:
                yield name, encode, *(replace(draw, paint=paint_field(color)) for color in colors)

    def test_reverse_seek_rehydrates_paint_independently_of_geometry(self):
        for name, encode, red, blue in self.in_red_and_blue():
            with self.subTest(kind=name):
                self.check_reverse_seek_rehydrates_paint(encode, red, blue)

    def check_reverse_seek_rehydrates_paint(self, encode, red, blue):
        cache = GeometryCache()
        messages = [encode([red], cache), encode([red], cache), encode([], cache),
                    encode([blue], cache), encode([blue], cache), encode([red], cache)]
        first, _ = parse_geometry_message(messages[0])
        changed, _ = parse_geometry_message(messages[3])
        self.assertEqual(first["batches"][0]["hash"], changed["batches"][0]["hash"])
        self.assertNotEqual(first["batches"][0]["paint_hash"], changed["batches"][0]["paint_hash"])
        for index in (1, 4):
            header, _ = parse_geometry_message(messages[index])
            self.assertTrue(header["batches"][0]["cached"])
            self.assertEqual(header["paint_data"], {})
        order = [4, 1, 3, 0, 2, 5, 4, 1]
        for index, message in zip(order, self.run_recording(messages, order)):
            header, raw = parse_geometry_message(message)
            if index == 2:
                self.assertEqual(header["batches"], [])
                self.assertEqual(header["paint_data"], {})
                continue
            batch = header["batches"][0]
            self.assertNotIn("cached", batch)
            self.assertEqual(set(header["paint_data"]), {batch["paint_hash"]})
            info = header["paint_data"][batch["paint_hash"]]
            expected = blue if index in (3, 4) else red
            self.assertEqual(raw[info["offset"]:info["offset"] + info["nbytes"]], expected.paint.tobytes())
            if batch["indexed"]:
                self.assertEqual(raw[:batch["index_offset"]], expected.vertices.tobytes())
            else:
                self.assertEqual(Receiver().read(header, raw), [told(expected)])

    def test_shared_paint_is_rehydrated_once_and_unaligned_input_is_little_endian(self):
        for name, encode, draw, _ in self.in_red_and_blue():
            with self.subTest(kind=name):
                message, = self.run_recording([self.unaligned(encode([draw, draw]))], [0])
                full, payload = parse_geometry_message(message)
                self.assertEqual(len(full["paint_data"]), 1)
                info = next(iter(full["paint_data"].values()))
                np.testing.assert_array_equal(np.frombuffer(payload, "<f4", count=info["nbytes"] // 4,
                                                           offset=info["offset"]), draw.paint)

    def test_binary_paint_reference_takes_precedence_over_legacy_inline_field(self):
        draw = painted_quad()
        header, raw = parse_geometry_message(encode_mesh([draw]))
        header["batches"][0]["paint"] = "unused legacy field"
        message, = self.run_recording([self.pack_recording(header, raw)], [0])
        full, payload = parse_geometry_message(message)
        info = full["paint_data"][full["batches"][0]["paint_hash"]]
        self.assertEqual(payload[info["offset"]:info["offset"] + info["nbytes"]], draw.paint.tobytes())

    def test_format_three_inline_paint_survives_cached_geometry_and_reverse_seek(self):
        red, blue = painted_quad(), painted_quad((0, 0, 1, .75))
        header, raw = parse_geometry_message(encode_mesh([red]))
        info = next(iter(header.pop("paint_data").values()))
        header["format_version"] = 3
        batch = header["batches"][0]
        batch.pop("paint_hash")
        batch["paint"] = red.paint.tolist()
        first = self.pack_recording(header, raw[:info["offset"]])
        batch["paint"] = blue.paint.tolist()
        batch["cached"] = True
        batch.pop("offset")
        batch.pop("index_offset")
        second = self.pack_recording(header)
        for expected, message in zip((blue, red, blue), self.run_recording([first, second], [1, 0, 1])):
            result, _ = parse_geometry_message(message)
            self.assertEqual(result["format_version"], 3)
            self.assertEqual(result["batches"][0]["paint"], expected.paint.tolist())
            self.assertNotIn("paint_hash", result["batches"][0])
            self.assertEqual(result["paint_data"], {})

    def test_recording_rejects_missing_truncated_and_invalid_paint_definitions(self):
        for name, encode, draw, _ in self.in_red_and_blue():
            with self.subTest(kind=name):
                self.check_recording_rejects_corrupt_paint(encode([draw]))

    def check_recording_rejects_corrupt_paint(self, good):
        for failure in ("missing", "truncated", "short", "fractional_offset", "scale", "count",
                        "mode", "empty_idw", "nonfinite", "hash", "conflict"):
            with self.subTest(failure=failure):
                header, raw = parse_geometry_message(good)
                raw = bytearray(raw)
                info = next(iter(header["paint_data"].values()))
                error = "recorded paint"
                if failure == "missing":
                    header["paint_data"] = {}
                    error = "Missing recorded paint"
                elif failure == "truncated":
                    info["nbytes"] += len(raw)
                    error = "Truncated recorded geometry payload"
                elif failure == "short":
                    info["nbytes"] = 92
                elif failure == "fractional_offset":
                    info["offset"] += .5
                    error = "Truncated recorded geometry payload"
                elif failure == "hash":
                    header["batches"][0]["paint_hash"] = "invalid"
                else:
                    index, value = {"scale": (3, 0), "count": (7, .5), "mode": (11, 2),
                                    "empty_idw": (11, 1), "nonfinite": (12, np.inf),
                                    "conflict": (12, .25)}[failure]
                    struct.pack_into("<f", raw, info["offset"] + 4 * index, value)
                messages = [self.pack_recording(header, raw)]
                if failure == "conflict":
                    messages.insert(0, good)
                    error = "Conflicting recorded paint"
                self.run_recording(messages, [0], error=error)

    def test_a_recording_takes_the_largest_field_the_wire_does(self):
        largest = sampled_field(MAX_PAINT_SAMPLES)
        for name, encode, draw, _ in self.in_red_and_blue():
            with self.subTest(kind=name):
                good = encode([replace(draw, paint=largest)])
                message, = self.run_recording([good], [0])
                header, raw = parse_geometry_message(message)
                info = header["paint_data"][header["batches"][0]["paint_hash"]]
                self.assertEqual(raw[info["offset"]:info["offset"] + info["nbytes"]], largest.tobytes())
                header, raw = parse_geometry_message(good)
                header["paint_data"][header["batches"][0]["paint_hash"]] = {
                    "offset": len(raw), "nbytes": largest.nbytes + 32}
                larger = self.pack_recording(header, raw + sampled_field(MAX_PAINT_SAMPLES + 1).tobytes())
                self.run_recording([larger], [0], error="Invalid recorded paint length")

    @staticmethod
    def pack_recording(header, payload=b""):
        encoded = json.dumps(header).encode()
        return b"\x03" + struct.pack("<I", len(encoded)) + encoded + payload

    def unaligned(self, message):
        """``message`` with its payload a byte later, so its definitions lie
        off their alignment, whatever the JSON envelope gives this frame."""
        header, raw = parse_geometry_message(message)
        for where in (*header["batches"], *(info for table in TABLES for info in header[table].values())):
            for name in {"offset", "index_offset"} & where.keys():
                where[name] += 1
        return self.pack_recording(header, b"x" + raw)

    def test_reverse_seek_reconstructs_indices_after_geometry_was_retired(self):
        draw, cache = quad(), GeometryCache()
        alternate = replace(draw, indices=np.array([0, 1, 3, 1, 2, 3], dtype="u4"))
        messages = [encode_mesh([draw], cache), encode_mesh([draw], cache), encode_mesh([], cache),
                    encode_mesh([alternate], cache), encode_mesh([alternate], cache)]
        order = [4, 1, 3, 0, 2, 1]
        result = self.run_recording(messages, order)
        for index, message in zip(order, result):
            header, raw = parse_geometry_message(message)
            original, _ = parse_geometry_message(messages[index])
            self.assertEqual(len(header["batches"]), len(original["batches"]))
            for batch in header["batches"]:
                self.assertNotIn("cached", batch)
                expected = alternate if index >= 3 else draw
                np.testing.assert_array_equal(np.frombuffer(raw, "<u4", offset=batch["index_offset"],
                                                           count=batch["index_count"]), expected.indices)
                self.assertEqual(raw[:batch["index_offset"]], expected.vertices.tobytes())

    def test_legacy_indexed_fills_and_textures_are_restored_on_cached_frames(self):
        # The comparison format omits its `tri` metadata on cached frames.
        raw = bytes(3 * 68) + bytes(range(120)) + np.array([0, 1, 2], dtype="u4").tobytes() + b"png"
        batch = {"kind": "vmobject", "hash": "legacy", "num_verts": 3, "stride": 68,
                 "offset": 0, "tri": {"voffset": 204, "vcount": 3, "ioffset": 324, "icount": 3},
                 "textures": {"Texture": "texture"}}
        first = {"batches": [batch], "texture_data": {"texture": {"offset": 336, "nbytes": 3}}}
        cached = {"batches": [{key: value for key, value in batch.items() if key not in ("offset", "tri")}],
                  "texture_data": {}}
        cached["batches"][0]["cached"] = True
        message, = self.run_recording([self.pack_recording(first, raw), self.pack_recording(cached)], [1])
        header, payload = parse_geometry_message(message)
        self.assertEqual(header["batches"][0]["tri"], batch["tri"])
        self.assertEqual(payload, raw)

    READER = Path(__file__).parents[1] / "manimcanvas/web/static/geometry_recording.js"

    def recording_errors(self, recordings):
        """What the reader says is wrong with each of ``recordings``, None
        where it takes one."""
        script = """
          require(process.argv[1]);
          const recordings = JSON.parse(require('fs').readFileSync(0, 'utf8'));
          process.stdout.write(JSON.stringify(recordings.map(messages => {
            try { ManimsRecording.index(messages.map(s => new Uint8Array(Buffer.from(s, 'base64')))); return null; }
            catch (error) { return error.message; }
          })));
        """
        result = subprocess.run([shutil.which("node"), "-e", script, str(self.READER)],
                                input=json.dumps([[base64.b64encode(m).decode() for m in messages]
                                                  for messages in recordings]),
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return json.loads(result.stdout)

    def run_recording(self, messages, order, *, error=None):
        script = """
          require(process.argv[1]);
          const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
          const recording = ManimsRecording.index(input.messages.map(s => new Uint8Array(Buffer.from(s, 'base64'))));
          process.stdout.write(JSON.stringify(input.order.map(i => Buffer.from(recording.frame(i)).toString('base64'))));
        """
        result = subprocess.run([shutil.which("node"), "-e", script, str(self.READER)],
                                input=json.dumps({"messages": [base64.b64encode(m).decode() for m in messages],
                                                  "order": order}),
                                capture_output=True, text=True, timeout=20)
        if error is not None:
            self.assertNotEqual(result.returncode, 0)
            self.assertRegex(result.stderr, error)
            return []
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return [base64.b64decode(value) for value in json.loads(result.stdout)]


if __name__ == "__main__":
    unittest.main()
