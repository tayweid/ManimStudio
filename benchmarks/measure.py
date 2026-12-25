"""What the harnesses share: the observers of the serializer's stages and of
the native queue, the contract that a run leaves the authored source alone,
and the reductions of a message, of samples and of a pair of pictures."""

from collections import defaultdict
from contextlib import contextmanager
import json
import struct
from time import perf_counter

import numpy as np

from manimcanvas.web import geometry
from tests.renderer_quality_fixtures import _source_digest


class StageObserver:
    """Observe existing production stages without retaining recorder history."""
    # Performance.enabled as a recorder without a path has it: the code it
    # stands in for skips work done only for a gauge (the retained frame's
    # bytes), which this observer drops.
    enabled = False

    def __init__(self):
        self.reset()

    def reset(self):
        self.milliseconds = defaultdict(float)

    @contextmanager
    def stage(self, name):
        start = perf_counter()
        try:
            yield
        finally:
            self.milliseconds[name] += 1000 * (perf_counter() - start)

    def increment(self, *args, **kwargs):
        pass

    def gauge(self, *args, **kwargs):
        pass


class QueueObserver:
    """Time the public render call around its real submission/full readback.

    The interval includes host wait, polling/mapping and (for generated draws)
    post-submit resource retirement. It is deliberately not named GPU time.
    """
    def __init__(self, renderer):
        self.queue = renderer.device.queue
        self.original_submit = self.queue.submit
        self.original_read = self.queue.read_texture
        self.queue.submit = self.submit
        self.queue.read_texture = self.read_texture
        self.reset()

    def reset(self):
        self.submitted_at = self.read_completed_at = None
        self.submissions = self.reads = 0
        self.read_size = None
        self.inside_read = False
        self.readback_submissions = self.timing_submissions = 0

    def submit(self, *args, **kwargs):
        if self.inside_read:
            self.readback_submissions += 1
        elif self.read_completed_at is not None:
            # The GPU timestamp resolve follows the frame's readback, on the
            # first read of renderer.gpu_timings (wgpu_renderer
            # _PassTimestamps); it is outside the interval.
            self.timing_submissions += 1
        else:
            self.submissions += 1
            self.submitted_at = perf_counter()
        return self.original_submit(*args, **kwargs)

    def read_texture(self, source, layout, size):
        self.reads += 1
        self.read_size = tuple(size)
        self.inside_read = True
        try:
            result = self.original_read(source, layout, size)
        finally:
            self.inside_read = False
        self.read_completed_at = perf_counter()
        return result

    def close(self):
        self.queue.submit = self.original_submit
        self.queue.read_texture = self.original_read


def source_contract(scene):
    """Authored bytes, identity/order and draw style; excludes derived normals."""
    style = []
    identities = []
    for group in scene.render_groups:
        identities.append(tuple(id(mob) for mob in group.get_family()))
        style.append([(type(mob).__name__, mob.z_index, bool(mob.depth_test),
                       bool(getattr(mob, "stroke_behind", False)), mob.uniforms)
                      for mob in group.get_family()])
    return (_source_digest(scene.mobjects), tuple(identities),
            json.dumps(style, sort_keys=True, default=geometry._jsonable))


def wire_metadata(message, header, payload):
    return {"message_bytes": len(message), "header_bytes": struct.unpack_from("<I", message, 1)[0],
            "payload_bytes": len(payload), "batches": len(header["batches"]),
            "cached_batches": sum(bool(batch.get("cached")) for batch in header["batches"]),
            "inline_paint_json_bytes": sum(len(json.dumps(batch["paint"]).encode())
                                           for batch in header["batches"] if "paint" in batch),
            "paint_definition_bytes": sum(ref["nbytes"] for ref in header.get("paint_data", {}).values())}


def stats(values):
    data = np.asarray(values, dtype=float)
    return {"min": float(data.min()), "p50": float(np.median(data)),
            "p95": float(np.percentile(data, 95)), "max": float(data.max())}


def difference(reference, image):
    delta = np.abs(np.asarray(reference, dtype=float) - np.asarray(image, dtype=float))
    return {"mean_rgb": float(delta[..., :3].mean()),
            "fraction_pixels_rgb_over24": float((delta[..., :3].max(axis=-1) > 24).mean()),
            "max_rgba": float(delta.max()), "mean_alpha": float(delta[..., 3].mean())}
