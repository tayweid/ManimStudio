"""Phase A's batches: its meshes, border runs, strokes and grids on the wire.

The message round them (the definition tables, what the receiver holds, the
header, a format 8 stream's deltas) is the package's, so the frames keep up
with whatever its drivers read. The batches are what Phase A always wrote:
the golden pin (tests/test_retained_frame.py) holds them to the digests
recorded when it was in the package.
"""

import hashlib
import json
import struct

import numpy as np

from manimcanvas.web.generated_geometry import (
    MessageParts, SentBatch, _border_payload, _immutable, _paint_payload, _supersample, assemble_message,
    stream_message,
)
from manimcanvas.web.geometry import _jsonable
from manimcanvas.web.gpu_border_geometry import MAX_VERTICES_PER_CURVE, indices_per_curve, validate_capacity
from .gpu_border_geometry import validate_layout


PIPELINE_STRIDES = {"surface": 40, "paint": 40, "stroke": 68, "dot": 32, "image": 24, "texsurface": 36}


def serialize_generated_frame(frame, camera_uniforms, cache=None):
    """Pack a prepared frame; both drivers consume exactly these operations.

    The header says "triangles", as Phase A's frames always did. A cache
    whose receivers negotiated format 8 is sent the stream's next message
    (stream_message), None when the frame changes nothing."""
    _supersample(frame)
    camera = {key: _jsonable(value) for key, value in camera_uniforms.items()}
    parts = MessageParts(cache)
    batches = [batch for batch in (encode_draw(draw, camera, parts) for draw in frame.draws)
               if batch is not None]
    if getattr(cache, "deltas", False):
        texts = [json.dumps(batch) for batch in batches]
        sent = [SentBatch(batch, text if batch.get("cached") else None) for batch, text in zip(batches, texts)]
        message = stream_message(frame, camera, sent, texts, parts)
    else:
        message = assemble_message(frame, camera, batches, parts)
    parts.commit()
    return message


def encode_draw(draw, camera, parts):
    """One draw's batch descriptor, or None when it draws nothing.

    ``camera`` is the message's normalized camera uniforms, which the batch
    omits where the draw's own agree; ``parts`` is the message's
    MessageParts, which receives the draw's bytes (unless the receiver
    holds them) and every definition the batch names.
    """
    base = draw.pipeline.removesuffix("_depth")
    if base not in PIPELINE_STRIDES:
        raise ValueError(f"unsupported generated pipeline: {draw.pipeline}")
    vertices = np.ascontiguousarray(draw.vertices)
    if vertices.ndim != 1 or vertices.dtype.itemsize != PIPELINE_STRIDES[base]:
        raise ValueError(f"unexpected vertex layout for {draw.pipeline}")
    for name in ("count", "instances"):
        value = getattr(draw, name)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if draw.count == 0 or draw.instances == 0:
        return None
    border = getattr(draw, "border_sources", None)
    border_hash, capacity, layout = None, None, None
    indices = None if draw.indices is None else np.asarray(draw.indices)
    if border is not None:
        if base not in ("surface", "paint") or indices is None or draw.instances != 1:
            raise ValueError("GPU border recipe requires one indexed surface operation")
        border_hash, border = _border_payload(border, parts.previous_borders, parts.retained_borders)
        parts.borders[border_hash] = border
        capacity = validate_capacity(getattr(draw, "border_capacity", MAX_VERTICES_PER_CURVE))
        layout = getattr(draw, "border_layout", None)
        if layout is None:
            raise ValueError("GPU border recipes require their run layout")
        layout = validate_layout(layout, len(indices), len(vertices), len(border))
    output_vertices = len(vertices) + (0 if border is None else capacity * len(border))
    if indices is not None:
        # A border run's wire indices cover only its fills; the drivers
        # append each object's strip pattern from the layout, so the
        # draw count exceeds the index count by exactly that pattern.
        addressable = len(vertices) if border is not None else output_vertices
        expected_count = (None if border is None
                          else len(indices) + indices_per_curve(capacity) * len(border))
        if (base not in ("surface", "paint") or indices.ndim != 1
                or not np.issubdtype(indices.dtype, np.integer)
                or np.any(indices < 0) or np.any(indices >= addressable)
                or (draw.count > len(indices) if border is None else draw.count != expected_count)
                or draw.count % 3):
            raise ValueError("invalid generated triangle indices or draw count")
        # An equivalent explicit-endian dtype can produce a fresh view
        # when NumPy normalizes it to native byte order. Preserve the
        # original immutable array so its retained digest remains usable.
        if indices.dtype != np.dtype("<u4") or not indices.flags.c_contiguous:
            indices = np.ascontiguousarray(indices, dtype="<u4")
    elif base in ("surface", "paint", "image", "texsurface"):
        if draw.count > len(vertices) or draw.count % 3:
            raise ValueError("invalid generated triangle draw count")
    elif base == "dot":
        if draw.count != 4 or draw.instances > len(vertices):
            raise ValueError("invalid generated dot draw count")
    elif base == "stroke":
        if draw.count < 4 or draw.count > 64 or draw.count % 2 or draw.instances * 3 > len(vertices):
            raise ValueError("invalid generated stroke draw count")
    payload_key = (draw.pipeline, id(vertices), id(indices),
                   None if border is None else (len(border), tuple(map(tuple, layout))))
    retained = parts.previous_payloads.get(payload_key)
    if retained is not None and retained[0] is vertices and retained[1] is indices:
        content_hash = retained[2]
    else:
        identity = hashlib.blake2b(digest_size=16)
        identity.update(draw.pipeline.encode())
        identity.update(b"\0indexed\0" if indices is not None else b"\0plain\0")
        if border is not None:
            # The run layout decides where each object's strips interleave;
            # the reserved capacity does not change what is drawn, so it
            # stays out of the identity and a zoom that raises it resends
            # nothing.
            identity.update(b"\0border\0" + struct.pack("<Q", len(border)))
            identity.update(struct.pack(f"<{len(layout[0]) * len(layout)}Q", *(v for part in layout for v in part)))
        # Frame both byte streams, and hash their views without allocating
        # another frame-sized copy. Mutable diagnostic data is always read.
        identity.update(struct.pack("<QQ", vertices.nbytes, 0 if indices is None else indices.nbytes))
        identity.update(memoryview(vertices).cast("B"))
        if indices is not None:
            identity.update(memoryview(indices).cast("B"))
        content_hash = identity.hexdigest()
    if _immutable(vertices) and (indices is None or _immutable(indices)):
        parts.retained_payloads[payload_key] = (vertices, indices, content_hash)
    # Shared camera values appear once on the wire, while fixed-frame and
    # per-object overrides remain local to their operation. Production
    # preparation already normalized these values: avoid recursively
    # copying the same camera lists once per object. Diagnostic callers
    # may still provide NumPy arrays or tuples, which need normalization.
    uniforms = {}
    for key, value in draw.uniforms.items():
        if key in camera:
            try:
                shared = value == camera[key]
                if type(shared) is bool and shared:
                    continue
            except ValueError:  # Nested NumPy arrays have no scalar truth.
                pass
        normalized = _jsonable(value)
        if key not in camera or normalized != camera[key]:
            uniforms[key] = normalized
    batch = {"kind": "generated", "pipeline": draw.pipeline,
             "hash": content_hash, "num_verts": output_vertices,
             "stride": vertices.dtype.itemsize, "uniforms": uniforms,
             "count": int(draw.count), "instances": int(draw.instances),
             "indexed": indices is not None,
             "index_count": 0 if indices is None else len(indices)}
    if border is not None:
        batch["fill_num_verts"] = len(vertices)
        batch["border"] = {"hash": border_hash, "num_curves": len(border), "capacity": capacity}
    if getattr(draw, "coverage", False):
        if base not in ("surface", "paint"):
            raise ValueError("coverage ownership requires triangle surface geometry")
        batch["coverage"] = True
    if base == "paint":
        paint_hash, paint = _paint_payload(getattr(draw, "paint", None),
                                           parts.previous_paints, parts.retained_paints)
        batch["paint_hash"] = paint_hash
        parts.paints[paint_hash] = paint
    textures = getattr(draw, "textures", None)
    if textures:
        batch["textures"] = textures
        parts.texture_hashes.update(textures.values())
    if parts.held(content_hash):
        batch["cached"] = True
    else:
        # The run layout belongs to the geometry: a receiver that holds
        # the fill bytes holds the layout too, so it travels once.
        if border is not None:
            batch["border"]["layout"] = layout
        batch["offset"] = parts.append(vertices.tobytes())
        if indices is not None:
            batch["index_offset"] = parts.append(indices.tobytes())
    parts.current_hashes.add(content_hash)
    return batch
