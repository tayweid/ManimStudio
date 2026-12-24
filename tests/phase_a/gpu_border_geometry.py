"""Phase A's border runs: curve records drawn over the fill meshes.

The package's border stage (border_compute.wgsl) expands curve records on the
GPU, for the patch fill's borders. Phase A had it expand the same records over
Lyon's meshes, so a run of its objects carries their meshes, the records of
the curves whose border is active, and the layout by which a driver puts each
object's strips after its fill. The record itself, the reservation policy and
the drivers' index pattern are the package's: recordings Phase A made still
draw through them.
"""

from collections import OrderedDict
from dataclasses import dataclass
import weakref

import numpy as np

from manimcanvas.web.border_geometry import render_cache_policy, standard_source_methods, verify_render_cache
from manimcanvas.web.gpu_border_geometry import (
    MIN_VERTICES_PER_CURVE, immutable, readonly, required_from_density, reserve_capacity,
    validate_capacity, validate_uniforms,
)
from manimcanvas.web import gpu_border_geometry as package
from .border_geometry import BorderSource


def pack_source(source, rgba):
    """The records of ``source``'s border-active curves, the only ones a
    border over a mesh needs (the package packs every curve: a patch fill's
    interior is bounded by all of them)."""
    curves = package.pack_source(source, rgba)
    return readonly(curves[curves[:, 37] != 0])


def required_capacity(source):
    """Vertices per curve this source needs at its current zoom: two per step."""
    counts = source.counts[source.active]
    if not len(counts):
        return MIN_VERTICES_PER_CURVE
    return max(MIN_VERTICES_PER_CURVE, int(2 * counts.max()))


def density_summary(source):
    """What a later zoom needs to know about a source: its largest finite
    density and whether any active curve's density overflowed to +inf."""
    density = source.density[source.active]
    if not len(density):
        return 0.0, False
    capped = bool(np.isposinf(density).any())
    finite = density[np.isfinite(density)]
    return (float(finite.max()) if len(finite) else 0.0), capped


def validate_layout(layout, fill_indices, fill_vertices, curve_count):
    """The run layout the drivers expand: (fill index count, fill vertex count,
    curve count) per object, in draw order. Returns it as a list of lists."""
    if not isinstance(layout, (list, tuple)) or not layout:
        raise ValueError("invalid GPU border run layout")
    parts = []
    for item in layout:
        if (not isinstance(item, (list, tuple)) or len(item) != 3
                or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0 for v in item)):
            raise ValueError("invalid GPU border run layout")
        parts.append([int(v) for v in item])
    if (any(curves < 1 for _, _, curves in parts)
            or sum(indices for indices, _, _ in parts) != fill_indices
            or sum(vertices for _, vertices, _ in parts) != fill_vertices
            or sum(curves for _, _, curves in parts) != curve_count):
        raise ValueError("GPU border run layout does not match its fill and source arrays")
    return parts


@dataclass
class _SourceEntry:
    owner: object
    source: BorderSource
    rgba: np.ndarray
    curves: np.ndarray
    frame: int
    revision: int | None = None

    @property
    def nbytes(self):
        return sum(a.nbytes for a in self.source.arrays()) + self.rgba.nbytes + self.curves.nbytes


class BorderRecipeCache:
    """Current-frame source snapshots and immutable ordered assemblies, bounded."""

    def __init__(self, max_bytes=64 << 20):
        self.max_bytes = max_bytes
        self.sources = OrderedDict()
        self.runs = OrderedDict()
        # Reservations outlive the budgeted source entries: a few words per
        # object, kept while the object is drawn, so a zoom step that fits
        # the headroom regenerates nothing even with retention disabled.
        self.capacities = {}
        self.frame = 0
        self._bytes = 0
        self.source_updates = 0
        self.assemblies = 0
        self.policy = render_cache_policy()
        self.verify = verify_render_cache()
        self._validated = set()

    @property
    def nbytes(self):
        return self._bytes

    def begin_frame(self):
        self.frame += 1
        # Read once per frame: ``source`` is asked per leaf.
        self.policy = render_cache_policy()
        self.verify = verify_render_cache()
        self._validated = set()

    def _validate(self, uniforms):
        # Objects share the camera's values; validate each distinct state once per frame.
        key = (uniforms["frame_scale"], uniforms.get("scale_stroke_with_zoom", 1),
               uniforms.get("is_fixed_in_frame", 0), uniforms.get("joint_type", 1),
               tuple(uniforms["camera_position"]))
        if key not in self._validated:
            validate_uniforms(uniforms)
            self._validated.add(key)

    def clear(self):
        self.sources.clear()
        self.runs.clear()
        self.capacities.clear()
        self._bytes = 0

    def _remove_source(self, key):
        self._bytes -= self.sources.pop(key).nbytes

    def _remove_run(self, key):
        value = self.runs.pop(key)
        self._bytes -= sum(a.nbytes for a in (*value[0], *value[1][:3]))

    def _bound(self):
        while self.nbytes > self.max_bytes:
            if self.runs:
                self._remove_run(next(iter(self.runs)))
            elif self.sources:
                self._remove_source(next(iter(self.sources)))
            else:
                break

    def finish_frame(self):
        for key, entry in list(self.sources.items()):
            if entry.frame != self.frame or entry.owner() is None:
                self._remove_source(key)
        for key, (owner, _, frame, _, _) in list(self.capacities.items()):
            if frame != self.frame or owner() is None:
                del self.capacities[key]
        for key, value in list(self.runs.items()):
            if value[2] != self.frame:
                self._remove_run(key)
        self._bound()

    def source(self, mobject, uniforms, *, revision=None):
        """Packed curve records for ``mobject``. With ``revision`` (the
        mobject's current ``Mobject.revision``) and the revision policy, an
        entry read at the same revision is reused without comparing bytes."""
        self._validate(uniforms)
        previous = self.sources.get(id(mobject))
        if previous is not None and previous.owner() is not mobject:
            previous = None
        trusted = (self.policy == "revision" and revision is not None
                   and previous is not None and previous.revision == revision)
        if trusted and not self.verify and id(mobject) in self.capacities and standard_source_methods(mobject):
            # Nothing in the packed curves depends on the camera; a zoom only
            # changes how many steps each curve gets, which the compute stage
            # decides for itself. All the CPU must know is whether the
            # reservation still fits, and the stored density summary answers
            # that without re-reading a single array.
            self._reserve(mobject, None, frame_scale=uniforms["frame_scale"])
            previous.frame = self.frame
            self.sources.move_to_end(id(mobject))
            return previous.curves
        # The CPU triangle budget bounds the CPU emitter's output arrays. GPU
        # output is fixed capacity, already sized and checked against the
        # device's buffer limits by the drivers, so the budget would only
        # turn a deep zoom into a render error.
        source = BorderSource.read(mobject, uniforms, budget=False, trusted=trusted, verify=self.verify,
                                   previous=None if previous is None else previous.source)
        rgba = np.asarray(mobject.data["fill_rgba"][0], dtype="<f4")
        self._reserve(mobject, source, frame_scale=uniforms["frame_scale"])
        # A fill color change bumps the revision, so a trusted read keeps its paint.
        same_rgba = trusted or (previous is not None and np.array_equal(rgba, previous.rgba))
        if previous is not None and source is previous.source and same_rgba:
            previous.frame = self.frame
            self.sources.move_to_end(id(mobject))
            return previous.curves
        if previous is not None and source.data is previous.source.data and same_rgba:
            curves = previous.curves
        else:
            curves = pack_source(source, rgba)
            self.source_updates += 1
        entry = _SourceEntry(weakref.ref(mobject), source.frozen(), readonly(rgba), curves,
                             self.frame, revision)
        if id(mobject) in self.sources:
            self._remove_source(id(mobject))
        self.sources[id(mobject)] = entry
        self._bytes += entry.nbytes
        self.sources.move_to_end(id(mobject))
        self._bound()
        return curves

    def _reserve(self, mobject, source, *, frame_scale):
        """Reserve for ``source`` at this zoom, or for the retained density
        summary when ``source`` is None (a trusted frame)."""
        previous = self.capacities.get(id(mobject))
        if previous is not None and previous[0]() is not mobject:
            previous = None
        held = None if previous is None else previous[1]
        if source is None:
            max_density, capped = previous[3], previous[4]
        else:
            max_density, capped = density_summary(source)
        capacity = reserve_capacity(required_from_density(max_density, capped, frame_scale), held)
        self.capacities[id(mobject)] = (weakref.ref(mobject), capacity, self.frame, max_density, capped)
        return capacity

    def capacity(self, mobject):
        """Vertices per curve reserved for this mobject's current source."""
        entry = self.capacities.get(id(mobject))
        if entry is None or entry[0]() is not mobject:
            raise KeyError("no border reservation for this mobject")
        return entry[1]

    @staticmethod
    def _run_inputs(parts):
        arrays = tuple(a for vertices, indices, curves, _ in parts for a in (vertices, indices, curves))
        capacities = tuple(validate_capacity(capacity) for _, _, _, capacity in parts)
        return (*(id(a) for a in arrays), *capacities), arrays, capacities

    def assemble(self, parts):
        """Fill storage first, then border storage, for one run of objects.

        Each part is (fill vertices, fill indices, curves, capacity). Returns
        (vertices, fill indices, curves, run capacity, layout): the fill
        indices are offset into the run's fill storage and cover only fills;
        the layout lists (fill index count, fill vertex count, curve count)
        per part, from which either driver interleaves each object's border
        strip pattern after its fill at the run's capacity.
        """
        key, arrays, capacities = self._run_inputs(parts)
        cacheable = all(immutable(a) for a in arrays)
        previous = self.runs.get(key)
        if previous is not None and all(a is b for a, b in zip(arrays, previous[0])):
            self.runs[key] = (arrays, previous[1], self.frame)
            self.runs.move_to_end(key)
            return previous[1]
        vertices = readonly(np.concatenate([v for v, _, _, _ in parts]))
        curves = readonly(np.concatenate([c for _, _, c, _ in parts]))
        ordered, layout, fill_offset = [], [], 0
        for verts, indices, source, _ in parts:
            ordered.append(indices + np.uint32(fill_offset))
            layout.append((len(indices), len(verts), len(source)))
            fill_offset += len(verts)
        indices = readonly(np.concatenate(ordered))
        result = (vertices, indices, curves, max(capacities), tuple(layout))
        self.assemblies += 1
        if cacheable:
            self.runs[key] = (arrays, result, self.frame)
            # The identity proof pins its input arrays too. Count them even
            # when another cache shares them, so eviction cannot hide memory.
            self._bytes += sum(a.nbytes for a in (*arrays, *result[:3]))
            self._bound()
        return result
