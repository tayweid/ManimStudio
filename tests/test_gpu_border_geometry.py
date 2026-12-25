"""What the GPU is given of a path and how long it is kept: the curves as
records or as rows, the vertices reserved for their border, the runs they
join and the budget they share. And the border runs of the tests' reference
(tests/phase_a), which lay the same records over fill meshes."""

import gc
import itertools
import os
import unittest
import weakref
from typing import Callable, NamedTuple
from unittest.mock import Mock, patch

import numpy as np

from manimcanvas.constants import BLUE, RED, RIGHT, TAU, UP
from manimcanvas.mobject.geometry import Annulus, Arc, Circle, Square
from manimcanvas.mobject.types.vectorized_mobject import VMobject
from manimcanvas.web import gpu_program_geometry
from manimcanvas.web.border_geometry import BorderSource, RenderCacheStale, _density_counts
from manimcanvas.web.fill_paint import TessellationLimitError
from manimcanvas.web.generated_geometry import serialize_generated_frame
from manimcanvas.web.geometry import (
    GeometryCache, SURFACE_DTYPE, _stroke_sqrt_area, parse_geometry_message, serialize_scene,
)
from manimcanvas.web.gpu_border_geometry import (
    BorderRecipeCache, CURVE_BYTES, CURVE_WORDS, INDICES_PER_CURVE, MAX_BORDER_CURVES, MAX_RUN_OUTPUT_BYTES,
    MAX_SHARED_COUNT, MAX_VERTICES_PER_CURVE, MIN_VERTICES_PER_CURVE, OBJECT_BYTES, OBJECT_WORDS,
    PATCH_VERTICES_PER_CURVE, ROW_FLOATS, RowsSource, STROKE_INSTANCE_BYTES,
    border_indices, canonical_normal, density_summary, expand_run_indices, fill_record, immutable, indices_per_curve,
    pack_source, patch_draw_count, patch_groups, readonly, required_from_density, reserve_capacity, row_source_ready,
    rows_sqrt_area, rows_winding_reach, validate_capacity, validate_layout, validate_objects, validate_patch_layout,
    validate_uniforms, winding_reach, _OUTER_PATTERNS, _outer_pattern,
)
from manimcanvas.web.triangle_scene import LeafCache, draw_curves, prepare_triangle_frame
from tests import phase_a
from tests.phase_a import gpu_border_geometry as phase_a_runs
from tests.phase_a import requires_lyon
from tests.phase_a.border_geometry import BorderSource as PhaseABorderSource
from tests.renderer_fixtures import build_scene, closed_contours
from tests.test_border_geometry import UNIFORMS

# These tests write into public arrays directly, on purpose, to prove the
# byte comparison sees the edit. That comparison is the MANIMS_RENDER_CACHE=bytes
# policy, and the verify mode of the default revision policy; the revision
# contract itself is covered by tests/test_render_cache_revision.py.
bytes_policy = patch.dict(os.environ, {"MANIMS_RENDER_CACHE": "bytes"})
revision_policy = patch.dict(os.environ, {"MANIMS_RENDER_CACHE": "revision", "MANIMS_VERIFY_LEDGER": "0"})
verify_policy = patch.dict(os.environ, {"MANIMS_RENDER_CACHE": "revision", "MANIMS_VERIFY_LEDGER": "1"})


def fill_part(color=(1, 0, 0, 1), x=0):
    """One object of a border run over meshes, as the reference assembles it:
    a square's two triangles and a curve of its border."""
    vertices = np.zeros(4, dtype=SURFACE_DTYPE)
    vertices["point"] = [[x - 1, -1, 0], [x + 1, -1, 0], [x + 1, 1, 0], [x - 1, 1, 0]]
    vertices["d_normal_point"] = vertices["point"] + [0, 0, .001]
    vertices["rgba"] = color
    indices = np.array([0, 1, 2, 0, 2, 3], dtype="u4")
    curves = np.zeros((1, CURVE_WORDS), dtype="f4")
    curves[:, 37] = 1
    curves[:, 40:44] = color
    return tuple(readonly(array) for array in (vertices, indices, curves))


def part(color=(1, 0, 0, 1), x=0, capacity=MAX_VERTICES_PER_CURVE):
    return (*fill_part(color, x), capacity)


def patch_part(color=(1, 0, 0, 1), *, rows=False, curves=1, capacity=MAX_VERTICES_PER_CURVE, reach=1, bordered=1,
               shareable=1, normal=(0, 0, 1), width=1):
    """One object of a patch run, as assemble_patches takes it: its curves,
    as records or as the rows of a path, its reservation, its object words,
    whether it has a border and whether it may share a stencil count."""
    if rows:
        source = np.zeros((2 * curves + 1, ROW_FLOATS), dtype="<f4")
        source[:, 9:13], source[:, 13:16], source[:, 16] = color, normal, width
    else:
        source = np.zeros((curves, CURVE_WORDS), dtype="<f4")
        source[:, 21:24], source[:, 37], source[:, 40:44] = normal, bordered, color
        source[:, [7, 19, 31]] = width
    record = np.zeros((1, OBJECT_WORDS), dtype="<f4")
    record[0, 6] = reach
    return readonly(source), capacity, readonly(record), bordered, shareable


class Read(NamedTuple):
    """One way a cache holds a path."""
    name: str
    cache: Callable     # (max_bytes=...) -> a cache
    source: Callable    # (cache, path, uniforms, revision=...) -> what it holds of the path's curves
    curves: Callable    # how many curves that is
    run: Callable       # (cache) -> a run of one object, assembled


RECORDS = Read("records", BorderRecipeCache, BorderRecipeCache.source, len,
               lambda cache: cache.assemble_patches([patch_part()]))
ROWS = Read("rows", BorderRecipeCache, lambda cache, *args, **kwargs: cache.rows(*args, **kwargs).rows,
            lambda rows: (len(rows) - 1) // 2, lambda cache: cache.assemble_patches([patch_part(rows=True)], rows=True))
# The reference packs the curves with a border alone, over its fill meshes.
PHASE_A = Read("phase_a", phase_a_runs.BorderRecipeCache, phase_a_runs.BorderRecipeCache.source, len,
               lambda cache: cache.assemble([part()]))
ENGINE = (RECORDS, ROWS)
READS = (*ENGINE, PHASE_A)


def needed(path, uniforms):
    """The vertices per curve ``path``'s border needs, counted curve by curve:
    two for each step of the most subdivided."""
    source = BorderSource.read(path)
    return 2 * int(_density_counts(source.density, uniforms["frame_scale"])[source.active].max())


def held_bytes(cache):
    """What an engine cache's arrays weigh, those of its sources and its runs
    (a rows source's curves are a view of the rows it holds)."""
    sources = sum(sum(array.nbytes for array in entry.source.arrays()) + entry.rgba.nbytes
                  + (0 if entry.from_rows else entry.curves.nbytes) for entry in cache.sources.values())
    return sources + sum(sum(array.nbytes for array in arrays) + objects.nbytes
                         + (0 if isinstance(curves, tuple) else curves.nbytes)
                         for arrays, (curves, _, objects), _ in cache.runs.values())


def pentagram():
    """A star of five crossing sides, wound twice about its middle."""
    return closed_contours([(np.cos(angle), np.sin(angle)) for angle in np.arange(5) * 2 * TAU / 5])


def arch(*curves):
    """A path of quadratics, each (anchor, handle, anchor), not closed."""
    path = VMobject(fill_opacity=1, stroke_width=2, fill_border_width=2)
    path.start_new_path(np.array(curves[0][0], dtype=float))
    for _, handle, end in curves:
        path.add_quadratic_bezier_curve_to(np.array(handle, dtype=float), np.array(end, dtype=float))
    return path


class GpuBorderRecipe(unittest.TestCase):
    def test_capacity_follows_step_counts_with_sticky_headroom(self):
        # Two vertices per step, at least four; a reservation doubles the
        # need and survives until the need outgrows it.
        self.assertEqual(indices_per_curve(MAX_VERTICES_PER_CURVE), INDICES_PER_CURVE)
        self.assertEqual(indices_per_curve(4), 6)
        for bad in (3, 2, 66, 0, 8.0, True):
            with self.subTest(capacity=bad), self.assertRaises(ValueError):
                validate_capacity(bad)
        self.assertEqual(reserve_capacity(4), 8)
        self.assertEqual(reserve_capacity(6), 12)
        self.assertEqual(reserve_capacity(40), 64)
        self.assertEqual(reserve_capacity(6, 12), 12)
        self.assertEqual(reserve_capacity(12, 12), 12)
        self.assertEqual(reserve_capacity(14, 12), 28)
        shape = Circle(fill_opacity=.5, stroke_width=0, fill_border_width=4)
        for scale in (4., 1., .3, .01):
            uniforms = dict(UNIFORMS, frame_scale=scale)
            reference = PhaseABorderSource.read(shape, uniforms)
            for name, need in (
                    ("records", required_from_density(*density_summary(BorderSource.read(shape)), scale)),
                    ("rows", required_from_density(*density_summary(RowsSource.read(shape)), scale)),
                    ("phase_a", phase_a_runs.required_capacity(reference)),
                    ("phase_a summary", required_from_density(*phase_a_runs.density_summary(reference), scale))):
                with self.subTest(source=name, scale=scale):
                    self.assertEqual(need, needed(shape, uniforms))
                    self.assertGreaterEqual(need, MIN_VERTICES_PER_CURVE)
        self.assertEqual(required_from_density(0., True, 1.), MAX_VERTICES_PER_CURVE, "a density past float32")
        for bad in (0, -1, np.nan, np.inf, 1e-50):  # the last is 0 as a float32
            with self.subTest(frame_scale=bad), self.assertRaises(ValueError):
                required_from_density(1., False, bad)
        pattern = border_indices(2, 10, 8)
        self.assertEqual(len(pattern), 2 * indices_per_curve(8))
        np.testing.assert_array_equal(pattern[:6], [10, 11, 12, 11, 12, 13])
        np.testing.assert_array_equal(pattern[18:24], [18, 19, 20, 19, 20, 21])
        self.assertEqual(int(pattern.max()), 10 + 2 * 8 - 1)
        np.testing.assert_array_equal(border_indices(3, 5), border_indices(3, 5, 64))
        np.testing.assert_array_equal(border_indices(3), border_indices(3, 0, 64))

    def test_deep_zoom_past_the_cpu_triangle_budget_still_prepares_a_gpu_recipe(self):
        # The CPU emitter's triangle budget bounds its own output arrays. GPU
        # output is fixed capacity and checked against device limits by the
        # drivers, so the budget only turned a deep zoom into a render error.
        shape = Arc(angle=TAU, n_components=1500, fill_opacity=.5, stroke_width=0, fill_border_width=4)
        deep = dict(UNIFORMS, frame_scale=UNIFORMS["frame_scale"] / 1e4)
        with self.assertRaises(TessellationLimitError):
            PhaseABorderSource.read(shape, deep)
        source = PhaseABorderSource.read(shape, deep, budget=False)
        self.assertGreater(source.triangle_count, 87_381)
        for read in READS:
            with self.subTest(read=read.name):
                cache = read.cache()
                cache.begin_frame()
                curves = read.source(cache, shape, deep)
                self.assertEqual(read.curves(curves), 1500)
                self.assertEqual(cache.capacity(shape), MAX_VERTICES_PER_CURVE)

    def test_reservation_is_per_object_and_grows_only_when_zoom_outgrows_it(self):
        for read in READS:
            with self.subTest(read=read.name):
                shape = Circle(fill_opacity=.5, stroke_width=0, fill_border_width=4)
                cache = read.cache()
                cache.begin_frame()
                read.source(cache, shape, UNIFORMS)
                first = cache.capacity(shape)
                need = needed(shape, UNIFORMS)
                self.assertEqual(first, min(64, 2 * need))
                cache.finish_frame()
                # A zoom that still fits keeps the reservation; the run resends nothing.
                cache.begin_frame()
                read.source(cache, shape, dict(UNIFORMS, frame_scale=UNIFORMS["frame_scale"] / 1.5))
                self.assertEqual(cache.capacity(shape), first)
                cache.finish_frame()
                # A zoom that outgrows it doubles the new need, capped at the maximum.
                cache.begin_frame()
                closer = dict(UNIFORMS, frame_scale=UNIFORMS["frame_scale"] / 8)
                read.source(cache, shape, closer)
                grown = cache.capacity(shape)
                self.assertGreater(grown, first)
                self.assertEqual(grown, min(64, 2 * needed(shape, closer)))
                cache.finish_frame()
                # Zooming back out keeps the larger reservation rather than churning.
                cache.begin_frame()
                read.source(cache, shape, UNIFORMS)
                self.assertEqual(cache.capacity(shape), grown)
                # Nor does a path inherit what another left at its address.
                other = Circle(fill_opacity=.5, stroke_width=0, fill_border_width=4)
                cache.capacities[id(other)] = cache.capacities[id(shape)]
                read.source(cache, other, UNIFORMS)
                self.assertEqual(cache.capacity(other), first)
                cache.finish_frame()
                # Reservations outlive the byte budget but not the object's presence.
                tiny = read.cache(max_bytes=0)
                tiny.begin_frame()
                read.source(tiny, shape, UNIFORMS)
                self.assertFalse(tiny.sources)
                self.assertEqual(tiny.capacity(shape), first)
                tiny.finish_frame()
                tiny.begin_frame()
                tiny.finish_frame()
                with self.assertRaises(KeyError):
                    tiny.capacity(shape)

    def test_packed_records_preserve_source_fields_density_and_real_color(self):
        # A ring has a curve with no border, the one that joins its circles:
        # the engine sends it, marked, since it bounds the interior with the
        # rest; the reference's mesh does that, so it sends the others alone.
        for shape, borderless in ((Circle(fill_opacity=.5, stroke_width=0, fill_border_width=4), []),
                                  (Annulus(fill_opacity=.5, stroke_width=0, fill_border_width=4), [8])):
            for name, pack, source in (
                    ("engine", pack_source, BorderSource.read(shape)),
                    ("phase_a", phase_a_runs.pack_source, PhaseABorderSource.read(shape, UNIFORMS))):
                with self.subTest(shape=type(shape).__name__, pack=name):
                    self.assertEqual(np.flatnonzero(~source.active).tolist(), borderless)
                    authored = {field: shape.data[field].tobytes()
                                for field in ("point", "fill_rgba", "fill_border_width")}
                    color = np.array([.2, .4, .6, .8], dtype="f4")
                    packed = pack(source, color)
                    sent = np.ones(len(source.active), dtype=bool) if name == "engine" else source.active
                    self.assertEqual(packed.nbytes, int(sent.sum()) * CURVE_BYTES)
                    np.testing.assert_array_equal(packed[:, :36], source.data.view("f4").reshape(-1, 36)[sent])
                    np.testing.assert_array_equal(packed[:, 36], source.density[sent])
                    np.testing.assert_array_equal(packed[:, 37], source.active[sent])
                    np.testing.assert_array_equal(packed[:, 38:40], 0)
                    np.testing.assert_array_equal(packed[:, 40:44], np.tile(color, (len(packed), 1)))
                    with self.assertRaises(ValueError):
                        packed.setflags(write=True)
                    for field, value in authored.items():
                        self.assertEqual(shape.data[field].tobytes(), value)

    def test_a_density_past_float32_is_marked_and_takes_every_step(self):
        # Finite points whose triangle's area is not: the record carries the
        # mark (word 38) for the driver, never the infinity.
        path = arch(((0, 0, 0), (1e20, 0, 0), (1e20, 1e20, 0)), ((1e20, 1e20, 0), (1e20, 0, 0), (0, 0, 0)))
        with np.errstate(over="ignore", invalid="ignore"):
            source, rows = BorderSource.read(path), RowsSource.read(path)
            packed = pack_source(source, (1, 1, 1, 1))
        self.assertEqual([bool(value) for value in np.isposinf(source.density)], [True, True])
        np.testing.assert_array_equal(packed[:, 36:39], [[0, 1, 1], [0, 1, 1]])
        self.assertEqual(density_summary(source), (0., True))
        self.assertEqual(density_summary(rows), (0., True))
        # Beside one that did overflow, the largest that did not is kept.
        mixed = arch(((0, 0, 0), (1, 0, 0), (1, 1, 0)), ((1, 1, 0), (1e20, 0, 0), (1e20, 1e20, 0)))
        with np.errstate(over="ignore", invalid="ignore"):
            source, rows = BorderSource.read(mixed), RowsSource.read(mixed)
        self.assertEqual(density_summary(source), (float(source.density[0]), True))
        self.assertEqual(density_summary(rows), density_summary(source))
        # An area lost to inf - inf says nothing, and is refused.
        lost = arch(((0, 0, 0), (1e20, 1e20, 0), (1e20, 2e20, 0)))
        with np.errstate(over="ignore", invalid="ignore"):
            with self.assertRaisesRegex(ValueError, "nonnegative and not NaN"):
                pack_source(BorderSource.read(lost), (1, 1, 1, 1))
            with self.assertRaisesRegex(ValueError, "nonnegative and not NaN"):
                RowsSource.read(lost)

    def test_a_malformed_source_is_not_packed(self):
        def source(**changes):
            read = BorderSource.read(Square(fill_opacity=.5, fill_border_width=4))
            for name, value in changes.items():
                setattr(read, name, value(getattr(read, name)))
            return read

        def with_field(name, value):
            def change(data):
                data = data.copy()
                data[name][0] = value
                return data
            return change

        paint = (1, 0, 0, 1)
        self.assertEqual(len(pack_source(source(), paint)), 4)
        for message, name, changes in (
                ("source layout", "points alone", {"data": lambda data: data["point"]}),
                ("source layout", "another byte order", {"data": lambda data: data.astype(data.dtype.newbyteorder())}),
                ("source layout", "a column of rows", {"data": lambda data: data.reshape(-1, 1)}),
                ("source layout", "part of a curve", {"data": lambda data: data[:-1]}),
                ("source layout", "a row too many", {"data": lambda data: np.append(data, data[:1])}),
                ("source layout", "a density short", {"density": lambda density: density[:-1]}),
                ("source layout", "an active short", {"active": lambda active: active[:-1]}),
                ("source layout", "active not boolean", {"active": lambda active: active.astype("f4")}),
                ("data must be finite", "a point past any", {"data": with_field("point", np.inf)}),
                ("data must be finite", "a normal that is none", {"data": with_field("base_normal", np.nan)}),
                ("widths must be nonnegative", "a negative width", {"data": with_field("fill_border_width", -1)}),
                ("density must be nonnegative", "a negative density", {"density": lambda density: density - 1}),
                ("density must be nonnegative", "a density of nan", {"density": lambda density: density * np.nan})):
            with self.subTest(source=name), self.assertRaisesRegex(ValueError, message):
                pack_source(source(**changes), paint)
        for bad in ((1, 0, 0), (1, 0, 0, np.inf), ((1, 0, 0, 1),)):
            with self.subTest(paint=bad), self.assertRaisesRegex(ValueError, "border paint must be four finite"):
                pack_source(source(), bad)

    def test_camera_zoom_pan_and_style_uniforms_reuse_source_arrays(self):
        for read in READS:
            with self.subTest(read=read.name):
                shape = Circle(fill_opacity=.5, stroke_width=0, fill_border_width=4)
                cache = read.cache()
                cache.begin_frame()
                first = read.source(cache, shape, UNIFORMS)
                reserved = cache.capacity(shape)
                counts = cache.sources[id(shape)].source.counts.copy() if read is PHASE_A else None
                cache.finish_frame()
                before = shape.data.tobytes()
                for changes in ({"frame_scale": .1}, {"camera_position": (1, 2, 3), "flat_stroke": 0},
                                {"scale_stroke_with_zoom": 0, "joint_type": 3}):
                    cache.begin_frame()
                    current = read.source(cache, shape, dict(UNIFORMS, **changes))
                    self.assertIs(current, first)
                    if "frame_scale" in changes:
                        # The zoom is seen, in the vertices reserved per curve
                        # and in the reference's own step counts.
                        self.assertGreater(cache.capacity(shape), reserved)
                        if read is PHASE_A:
                            self.assertFalse(np.array_equal(cache.sources[id(shape)].source.counts, counts))
                    cache.finish_frame()
                self.assertEqual(cache.source_updates, 1)
                self.assertEqual(shape.data.tobytes(), before)

    def test_a_frame_s_uniforms_are_checked_once_for_the_paths_that_share_them(self):
        shapes = [Square(fill_opacity=.5, fill_border_width=4), Circle(fill_opacity=.5, fill_border_width=4)]
        for read in ENGINE:
            with self.subTest(read=read.name), patch("manimcanvas.web.gpu_border_geometry.validate_uniforms",
                                                     wraps=validate_uniforms) as check:
                cache = BorderRecipeCache()
                for frame in range(3):
                    cache.begin_frame()
                    for shape in shapes:
                        read.source(cache, shape, UNIFORMS)
                    self.assertEqual(check.call_count, 2 * frame + 1)
                    read.source(cache, shapes[0], dict(UNIFORMS, joint_type=3))
                    self.assertEqual(check.call_count, 2 * frame + 2, "a path with its own")
                    cache.finish_frame()

    def test_direct_geometry_width_and_color_edits_refresh_without_revision_shortcuts(self):
        for read in READS:
            with self.subTest(read=read.name):
                shape = Square(fill_opacity=.5, stroke_width=0, fill_border_width=4)
                cache = read.cache()
                cache.begin_frame()
                previous = read.source(cache, shape, UNIFORMS)
                revision = shape.revision
                for field, component, amount in (("point", 0, .2), ("fill_border_width", 0, 2), ("fill_rgba", 0, -.25)):
                    shape.data[field][:, component] += amount
                    current = read.source(cache, shape, UNIFORMS)
                    self.assertFalse(np.array_equal(previous, current))
                    self.assertEqual(shape.revision, revision)
                    previous = current
                shape.data["fill_rgba"][:, 3] = 0
                hidden = read.source(cache, shape, UNIFORMS)
                if read is PHASE_A:
                    self.assertEqual(hidden.shape, (0, CURVE_WORDS))
                elif read is ROWS:
                    self.assertFalse(cache.sources[id(shape)].source.bordered)
                else:
                    self.assertEqual(hidden.shape, (4, CURVE_WORDS))
                    self.assertFalse(hidden[:, 37].any(), "no curve of it has a border")

    def test_records_take_a_new_color_though_their_source_is_the_one_held(self):
        """A source is a path's geometry, which a change of paint may keep, so
        the color is compared beside it. Staged: today's read compares the
        color with the rest of the path's data, and returns another source."""
        shape = Square(fill_color=RED, fill_opacity=.5, stroke_width=0, fill_border_width=4)
        cache = BorderRecipeCache()
        cache.begin_frame()
        packed = cache.source(shape, UNIFORMS, revision=shape.revision)
        changes = ({"color": BLUE}, 2), ({"opacity": .25}, 3), ({"color": BLUE}, 3), ({"color": RED}, 4)
        with patch.object(BorderSource, "read", side_effect=lambda path, *, previous, **_: previous) as read:
            for change, updates in changes:
                with self.subTest(change=change):
                    shape.set_fill(**change)
                    curves = cache.source(shape, UNIFORMS, revision=shape.revision)
                    np.testing.assert_array_equal(curves[:, 40:44], np.tile(shape.data["fill_rgba"][0], (4, 1)))
                    np.testing.assert_array_equal(curves[:, :40], packed[:, :40])
                    self.assertEqual(cache.source_updates, updates)
        self.assertEqual(read.call_count, len(changes), "every change moves the revision, so none is trusted")

    def test_invalid_source_or_uniforms_cannot_reuse_a_valid_recipe(self):
        for read in READS:
            shape = Square(fill_opacity=.5, stroke_width=0, fill_border_width=4)
            cache = read.cache()
            cache.begin_frame()
            original = read.source(cache, shape, UNIFORMS)
            for message, changes in (
                    ("uniforms must be finite", {"camera_position": (np.nan, 0, 10)}),
                    ("uniforms must be finite", {"camera_position": (0, 10)}),
                    ("uniforms must be finite", {"scale_stroke_with_zoom": np.nan}),
                    ("uniforms must be finite", {"is_fixed_in_frame": np.inf}),
                    ("uniforms must be finite", {"joint_type": np.nan}),
                    ("joint type", {"joint_type": 8}), ("joint type", {"joint_type": -1}),
                    ("width scale", {"scale_stroke_with_zoom": 3, "frame_scale": 2}),
                    ("width scale", {"scale_stroke_with_zoom": 0, "frame_scale": np.inf})):
                with self.subTest(read=read.name, uniforms=changes), self.assertRaisesRegex(ValueError, message):
                    read.source(cache, shape, dict(UNIFORMS, **changes))
            # All four of Manim's joints are taken, and a zoom that leaves no width.
            for changes in ({"scale_stroke_with_zoom": 2, "frame_scale": 2}, *({"joint_type": n} for n in range(4))):
                read.source(cache, shape, dict(UNIFORMS, **changes))
            for field, value in (("point", np.nan), ("fill_border_width", -1), ("fill_rgba", np.inf)):
                saved = shape.data[field].copy()
                shape.data[field][0, 0] = value
                with self.subTest(read=read.name, field=field):
                    if read is ROWS and field == "fill_border_width":
                        # The rows are the stroke's too, which has no border to
                        # refuse: they say so, and the fill is what is refused.
                        np.testing.assert_array_equal(read.source(cache, shape, UNIFORMS),
                                                      shape.data.view("<f4").reshape(-1, ROW_FLOATS))
                        self.assertFalse(cache.sources[id(shape)].source.widths_valid)
                        with self.assertRaisesRegex(ValueError, "fill border widths must be nonnegative"):
                            prepare_triangle_frame(build_scene(shape), patch_rows=True)
                    else:
                        with self.assertRaises(ValueError):
                            read.source(cache, shape, UNIFORMS)
                shape.data[field] = saved
            np.testing.assert_array_equal(read.source(cache, shape, UNIFORMS), original)
        # The rest may be left out: their defaults are valid at every zoom.
        validate_uniforms({"frame_scale": 3, "camera_position": (0, 0, 10)})

    def test_a_trusted_source_is_not_read_again_and_verification_holds_it_to_the_path(self):
        # tests/test_render_cache_revision.py holds the records to this; rows
        # are read by another path through the cache, with the same contract.
        for read in READS:
            shape = Circle(fill_opacity=.5, stroke_width=0, fill_border_width=4)
            with self.subTest(read=read.name), revision_policy:
                cache = read.cache()
                cache.begin_frame()
                first = read.source(cache, shape, UNIFORMS, revision=shape.revision)
                shape.data["point"][:, 0] += 1
                self.assertIs(read.source(cache, shape, UNIFORMS, revision=shape.revision), first)
                closer = dict(UNIFORMS, frame_scale=UNIFORMS["frame_scale"] / 8)
                self.assertIs(read.source(cache, shape, closer, revision=shape.revision), first)
                self.assertEqual(cache.capacity(shape), min(64, 2 * needed(shape, closer)), "the zoom is followed")
                self.assertEqual(cache.source_updates, 1)
                moved = read.source(cache, shape, UNIFORMS, revision=shape.revision + 1)
                self.assertFalse(np.array_equal(moved, first), "another revision is read")
                self.assertEqual(cache.source_updates, 2)
                with verify_policy:
                    cache.begin_frame()
                    self.assertIs(read.source(cache, shape, UNIFORMS, revision=shape.revision + 1), moved)
                    shape.data["point"][:, 0] += 1
                    with self.assertRaisesRegex(RenderCacheStale, "Circle changed in 'data'"):
                        read.source(cache, shape, UNIFORMS, revision=shape.revision + 1)
                with bytes_policy:
                    cache.begin_frame()
                    current = read.source(cache, shape, UNIFORMS, revision=shape.revision + 1)
                    self.assertFalse(np.array_equal(current, moved), "the bytes policy compares every frame")

    def test_rows_that_stand_are_kept_and_an_edited_order_sends_them_back_to_records(self):
        path = Circle(fill_opacity=.5, stroke_width=2, fill_border_width=4)
        first = RowsSource.read(path)
        self.assertEqual(first.raw_data.tobytes(), path.data.tobytes())
        self.assertEqual(first.rows.tobytes(), path.data.tobytes())
        self.assertIs(first.frozen(), first)
        self.assertEqual([array.flags.writeable for array in (first.rows, *first.arrays())], [False] * 4)
        self.assertIs(RowsSource.read(path, previous=first), first, "the same bytes")
        with patch("manimcanvas.web.gpu_border_geometry._same_bytes", side_effect=AssertionError("compared")):
            self.assertIs(RowsSource.read(path, previous=first, trusted=True, verify=False), first)
        # A move keeps the paint's array, a change of paint the geometry's:
        # each names what it holds, so only the other is sent.
        path.shift(RIGHT)
        moved = RowsSource.read(path, previous=first)
        self.assertIsNot(moved.geometry, first.geometry)
        self.assertIs(moved.paint, first.paint)
        path.set_fill(RED, opacity=.2)
        dimmed = RowsSource.read(path, previous=moved)
        self.assertIs(dimmed.geometry, moved.geometry)
        self.assertIsNot(dimmed.paint, moved.paint)
        # Joint angles and the normal are refreshed as the shader data's are.
        last = dimmed
        for flag, field in (("needs_new_joint_angles", "joint_angle"), ("needs_new_unit_normal", "base_normal")):
            path.data[field][1::2] = 7
            setattr(path, flag, True)
            last = RowsSource.read(path, previous=last)
            self.assertFalse(getattr(path, flag))
            np.testing.assert_allclose(last.rows, dimmed.rows, atol=1e-5)
        # Rows are gathered by the outer-vertex pattern. A path whose own
        # differs can only be packed.
        path.outer_vert_indices[[1, 2]] = path.outer_vert_indices[[2, 1]]
        with self.assertRaisesRegex(RenderCacheStale, "outer_vert_indices"):
            RowsSource.read(path, previous=last, trusted=True, verify=True)
        self.assertIsNone(RowsSource.read(path, previous=last))
        cache = BorderRecipeCache()
        cache.begin_frame()
        self.assertIsNone(cache.rows(path, UNIFORMS))
        self.assertFalse(cache.sources)
        packed = cache.source(path, UNIFORMS)
        np.testing.assert_array_equal(packed[0, 12:15], path.data["point"][2], "in the edited order")

    def test_the_patterns_kept_to_compare_with_are_bounded(self):
        with patch.dict(_OUTER_PATTERNS, {count: None for count in range(100, 5100)}, clear=True):
            circle = Circle()   # sixteen curves
            np.testing.assert_array_equal(_outer_pattern(16), circle.get_outer_vert_indices())
            self.assertEqual(set(_OUTER_PATTERNS), {16})
            self.assertIs(_outer_pattern(16), _OUTER_PATTERNS[16])

    def test_a_path_whose_rows_are_not_its_curves_is_packed(self):
        class OwnNormal(Square):
            def get_unit_normal(self):
                return super().get_unit_normal()

        def with_data(change):
            path = Square(fill_opacity=1)
            path._data = change(path._data)
            return path

        self.assertTrue(row_source_ready(Square()))
        for name, path in (("no rows", VMobject()), ("one row", with_data(lambda data: data[:1])),
                           ("an even count", with_data(lambda data: data[:-1])),
                           ("strided rows", with_data(lambda data: np.repeat(data, 2)[::2])),
                           ("other columns", with_data(lambda data: data[["point"]].copy())),
                           ("a getter of its own", OwnNormal())):
            with self.subTest(path=name):
                self.assertFalse(row_source_ready(path))

    def test_what_is_read_from_rows_is_what_the_packed_curves_say(self):
        # A driver makes the records of the rows; what the CPU decides from
        # either must be the same: the border, the reservation, the stroke's
        # step count, the winding.
        partly_hidden = Circle(fill_opacity=1, fill_border_width=2)
        partly_hidden.data["fill_rgba"][:3, 3] = 0
        paths = {
            "circle": Circle(fill_opacity=1, fill_border_width=2),
            "wound the other way": Circle(fill_opacity=1, fill_border_width=2).flip(UP),
            "ring": Annulus(fill_opacity=1, fill_border_width=2),
            "ring wound the other way": Annulus(fill_opacity=1, fill_border_width=2).flip(UP),
            "no border": Square(fill_opacity=1, fill_border_width=0),
            "partly hidden": partly_hidden,
            "tilted": Circle(fill_opacity=1, fill_border_width=1).rotate(1, axis=np.array([1., 2, .5])),
            "open": arch(((0, 0, 0), (1, 2, 0), (2, 0, 0)), ((2, 0, 0), (3, 1, 0), (4, 3, 0))),
            "crossing": closed_contours([(-2, -2), (2, -2), (2, 2), (-2, 2)], [(1, -1), (1, 1), (3, 1), (3, -1)]),
            "a corner twice": closed_contours([(-1, -1), (1, -1), (1, 1), (1, 1), (-1, 1)]),
            "star": pentagram(),
        }
        # Exactly along an axis, which a rotation comes only near.
        for name, columns in (("facing along x", [2, 0, 1]), ("facing along y", [1, 2, 0])):
            path = paths[name] = pentagram()
            path.set_points(path.get_points()[:, columns])
        # A tab whose sides cross over winds the other way there, unless it is
        # narrower than a millionth of the path, which is the points' own noise.
        for name, gap, size in (("a folded tab", .01, 1), ("a folded hair", 1e-6, 1), ("a tiny folded tab", .01, 1e-5)):
            paths[name] = closed_contours(size * np.array(
                [(-1, -1), (1, -1), (1, gap), (2, gap), (2, 0), (1, 0), (1, 1), (-1, 1)]))
        # A contour whose ends are farther apart than that is not closed.
        for name, gap in (("closed but for noise", 5e-7), ("open by a hair", 1.5e-6)):
            paths[name] = arch(((0, 0, 0), (.5, 0, 0), (1, 0, 0)), ((1, 0, 0), (1, .5, 0), (1, 1, 0)),
                               ((1, 1, 0), (.5, .5, 0), (gap, 0, 0)))
        # A curve has a border where any one of its three rows is seen.
        for name, row in (("seen at its start", 0), ("seen at a handle", 1), ("seen at its end", -1)):
            paths[name] = Square(fill_opacity=0, fill_border_width=2)
            paths[name].data["fill_rgba"][row, 3] = 1
        # A contour that ends as it starts, between two others.
        twice = paths["moved twice"] = closed_contours([(-1, -1), (1, -1), (1, 1), (-1, 1)])
        twice.start_new_path(np.array([5., 5, 0]))
        twice.start_new_path(np.array([3., 3, 0]))
        twice.add_points_as_corners([[4., 3, 0], [4, 4, 0]]).close_path()
        reaches = {}
        for name, path in paths.items():
            with self.subTest(path=name):
                rows = RowsSource.read(path)
                source = BorderSource.read(path)   # which leaves the path's data as its shader data does
                self.assertEqual(rows.rows.tobytes(), path.data.tobytes())
                sent = gpu_program_geometry.join_rows(rows.geometry, rows.paint)
                self.assertEqual(sent.tobytes(), rows.rows.tobytes(), "the halves it travels in")
                packed = pack_source(source, path.data["fill_rgba"][0])
                self.assertEqual(rows.curves, len(packed))
                self.assertEqual(rows.bordered, bool(packed[:, 37].any()))
                self.assertEqual(rows.bordered, bool(path.data["fill_border_width"].any()))
                self.assertEqual(density_summary(rows), density_summary(source))
                self.assertEqual(rows.sqrt_area, _stroke_sqrt_area(path.get_shader_data()))
                self.assertEqual(rows_sqrt_area(rows.rows), rows.sqrt_area)
                reaches[name] = winding_reach(packed)
                self.assertEqual(rows_winding_reach(rows.rows), reaches[name])
        self.assertEqual(reaches, {"circle": 1, "wound the other way": -1, "ring": 1,
                                   "ring wound the other way": -1, "no border": 1,
                                   "partly hidden": 1, "tilted": 1, "open": 0, "crossing": 0,
                                   "a corner twice": 1, "star": 2,
                                   "facing along x": 2, "facing along y": 2, "a folded tab": 0, "a folded hair": 1,
                                   "a tiny folded tab": 0, "closed but for noise": 1, "open by a hair": 0,
                                   "seen at its start": 1, "seen at a handle": 1, "seen at its end": 1,
                                   "moved twice": 1})

    def test_a_winding_too_long_to_follow_is_not_told(self):
        for limit, enough, path, reach in (
            ("CURVES", 16, Circle(fill_opacity=1), 1),
            ("STEPS", 4, Square(fill_opacity=1), 1),   # both upright sides in both strips their middles part
            ("PASSES", 2, pentagram(), 2),             # the crossings the first pass finds part the second's strips
        ):
            packed, rows = pack_source(BorderSource.read(path), (1, 1, 1, 1)), RowsSource.read(path).rows
            for value, expected in ((enough, reach), (enough - 1, 0)):
                with self.subTest(limit=limit, value=value), \
                        patch(f"manimcanvas.web.gpu_border_geometry.MAX_SIGN_TEST_{limit}", value):
                    self.assertEqual((winding_reach(packed), rows_winding_reach(rows)), (expected, expected))

    def test_objects_of_one_plane_share_a_normal_whichever_way_they_wind(self):
        for normal, expected in (((0, 0, 2), (0, 0, 1)), ((0, 0, -2), (0, 0, 1)), ((0, -3, 0), (0, 1, 0)),
                                 ((-4, 0, 0), (1, 0, 0)), ((3, 0, -4), (-.6, 0, .8)),
                                 ((0, 0, 0), (0, 0, 1)), ((np.nan, 0, 1), (0, 0, 1))):
            with self.subTest(normal=normal):
                np.testing.assert_allclose(canonical_normal(normal), expected, atol=1e-15)

    def test_object_words_are_the_fan_s_base_and_the_reach(self):
        shape = Square(side_length=2, fill_opacity=1).shift((3, 1, 0))
        curves = pack_source(BorderSource.read(shape), (1, 1, 1, 1))
        record = fill_record(curves)
        np.testing.assert_allclose(record, [[3, 1, 0, 0, 0, 0, 1, 0]], atol=1e-6)
        self.assertTrue(immutable(record))
        for bad in (curves[:0], curves[0], curves[:, :-1]):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                fill_record(bad)

    def test_a_source_s_object_words_are_checked_once_and_signed_when_asked(self):
        for read in ENGINE:
            with self.subTest(read=read.name):
                shape = Square(fill_opacity=1, stroke_width=0, fill_border_width=4)
                cache, check = BorderRecipeCache(), Mock()
                cache.begin_frame()
                read.source(cache, shape, UNIFORMS)
                # A refusal is not an answer: the next asks again.
                check.side_effect = ValueError("not planar")
                for _ in range(2):
                    with self.assertRaisesRegex(ValueError, "not planar"):
                        cache.fill_record(shape, check)
                check.side_effect = None
                record = cache.fill_record(shape, check)
                self.assertEqual(check.call_count, 3)
                self.assertEqual(int(record[0, 6]), 1)
                read.source(cache, shape, UNIFORMS)
                self.assertIs(cache.fill_record(shape, check), record)
                self.assertEqual(check.call_count, 3, "the same curves, checked already")
                shape.data["point"][:, 0] += 1
                read.source(cache, shape, UNIFORMS)
                cache.fill_record(shape, check)
                self.assertEqual(check.call_count, 4, "other curves")
                shape.data["fill_rgba"][:, 0] = .3
                read.source(cache, shape, UNIFORMS)
                painted = cache.fill_record(shape, check)
                # The record is of the geometry. Rows know that only their
                # paint moved; records are packed again, and checked again.
                self.assertEqual(check.call_count, 4 if read is ROWS else 5)
                self.assertEqual(int(painted[0, 6]), 1)
                with self.assertRaisesRegex(KeyError, "no patch fill source"):
                    cache.fill_record(Square(), check)
        # An object that shares no stencil count needs no sign, and rows, whose
        # winding is not looked for until asked, say nothing of it.
        unsigned = Square(fill_opacity=.5, fill_border_width=4)
        cache.rows(unsigned, UNIFORMS)
        with patch("manimcanvas.web.gpu_border_geometry.rows_winding_reach", side_effect=AssertionError("signed")):
            np.testing.assert_array_equal(cache.fill_record(unsigned, sign=False), np.zeros((1, OBJECT_WORDS)))
            self.assertIs(cache.fill_record(unsigned, sign=False), cache.fill_record(unsigned, sign=False))
        signed = cache.fill_record(unsigned)
        np.testing.assert_array_equal(signed, [[0, 0, 0, 0, 0, 0, 1, 0]])
        self.assertIs(cache.fill_record(unsigned, sign=False), signed, "and is not unsigned again")

    def test_a_source_s_paint_field_is_built_once(self):
        for read in ENGINE:
            with self.subTest(read=read.name):
                shape = Square(fill_opacity=.5, fill_border_width=4)
                cache, build = BorderRecipeCache(), Mock(side_effect=lambda: np.zeros(24))
                cache.begin_frame()
                read.source(cache, shape, UNIFORMS)
                field = cache.paint(shape, build)
                read.source(cache, shape, dict(UNIFORMS, frame_scale=.1))
                self.assertIs(cache.paint(shape, build), field)
                shape.data["fill_rgba"][0, 0] = .3
                read.source(cache, shape, UNIFORMS)
                self.assertIsNot(cache.paint(shape, build), field)
                self.assertEqual(build.call_count, 2)
                with self.assertRaisesRegex(KeyError, "no patch fill source"):
                    cache.paint(Square(), build)

    def test_a_kept_source_is_marked_used_as_a_read_of_it_would_be(self):
        # What a frame that keeps a leaf's draws calls in place of reading it.
        closer = dict(UNIFORMS, frame_scale=UNIFORMS["frame_scale"] / 8)
        for read in ENGINE:
            with self.subTest(read=read.name), revision_policy:
                shape, stranger = Circle(fill_opacity=.5, fill_border_width=4), Circle()
                cache, reading = BorderRecipeCache(), BorderRecipeCache()
                for each in (cache, reading):
                    each.begin_frame()
                    read.source(each, shape, UNIFORMS, revision=shape.revision)
                entry, reserved = cache.held(shape)
                self.assertIs(entry, cache.sources[id(shape)])
                self.assertEqual(reserved, cache.capacity(shape))
                density = cache.density(shape)
                self.assertEqual(density, density_summary(BorderSource.read(shape)))
                self.assertEqual(cache.first_reservation(density, UNIFORMS["frame_scale"]), reserved)
                self.assertTrue(cache.read_at(shape))
                self.assertFalse(cache.read_at(stranger))
                for uniforms in (None, closer, UNIFORMS):
                    for each in (cache, reading):
                        each.finish_frame()
                        each.begin_frame()
                    self.assertEqual(cache.held(shape), (None, None), "not used in this frame yet")
                    self.assertIsNone(cache.density(shape))
                    held, reserved = cache.keep(shape, uniforms=uniforms)
                    read.source(reading, shape, uniforms or UNIFORMS, revision=shape.revision)
                    self.assertIs(held, entry)
                    self.assertEqual(reserved, reading.capacity(shape))
                    self.assertEqual(cache.held(shape), (entry, reserved))
                    self.assertEqual(cache.capacities[id(shape)][1:], reading.capacities[id(shape)][1:])
                with self.assertRaises(ValueError):
                    cache.keep(shape, uniforms=dict(UNIFORMS, joint_type=8))
                # A revision that moved over the same bytes is the source's now.
                shape.note_changed_data()
                self.assertFalse(cache.read_at(shape))
                cache.keep(shape, revision=shape.revision)
                self.assertTrue(cache.read_at(shape))
                self.assertIs(read.source(cache, shape, UNIFORMS, revision=shape.revision), entry.curves)
                self.assertEqual(cache.source_updates, 1)
                self.assertEqual(cache.keep(stranger), (None, None))
                with bytes_policy:
                    cache.begin_frame()
                    self.assertFalse(cache.read_at(shape), "the bytes policy trusts no revision")
                # A source nothing keeps goes, with its reservation.
                cache.finish_frame()
                self.assertEqual((cache.nbytes, len(cache.sources), len(cache.capacities)), (0, 0, 0))
                self.assertEqual(cache.keep(shape), (None, None))

    def test_a_path_not_read_yet_has_nothing_even_at_an_address_used_before(self):
        # The cache finds a path by its id, which a collected one leaves to
        # the next.
        for read in ENGINE:
            with self.subTest(read=read.name), revision_policy:
                shape, other = (kind(fill_opacity=.5, fill_border_width=4) for kind in (Circle, Square))
                cache, check = BorderRecipeCache(), Mock()
                cache.begin_frame()
                read.source(cache, shape, UNIFORMS, revision=other.revision)
                for reused in (False, True):
                    if reused:
                        for table in (cache.sources, cache.capacities):
                            table[id(other)] = table.pop(id(shape))
                    self.assertFalse(cache.read_at(other))
                    self.assertEqual(cache.held(other), (None, None))
                    self.assertEqual(cache.keep(other), (None, None))
                    self.assertIsNone(cache.density(other))
                    with self.assertRaisesRegex(KeyError, "no border reservation"):
                        cache.capacity(other)
                    with self.assertRaisesRegex(KeyError, "no patch fill source"):
                        cache.fill_record(other, check)
                    with self.assertRaisesRegex(KeyError, "no patch fill source"):
                        cache.paint(other, check)
                self.assertFalse(check.called)
                self.assertEqual(read.curves(read.source(cache, other, UNIFORMS, revision=other.revision)), 4)
                self.assertEqual(cache.source_updates, 2)
                self.assertEqual(cache.density(other), density_summary(BorderSource.read(other)))
                self.assertIs(cache.held(other)[0].owner(), other)
                self.assertEqual(cache.capacity(other), min(64, 2 * needed(other, UNIFORMS)))
                self.assertEqual((len(cache.sources), cache.nbytes), (1, held_bytes(cache)))

    def test_an_equal_path_adopts_a_source_without_packing_it(self):
        for read in ENGINE:
            with self.subTest(read=read.name), revision_policy:
                shape = Circle(fill_opacity=1, fill_border_width=4)
                copy, check = shape.copy(), Mock()
                cache = BorderRecipeCache()
                cache.begin_frame()
                curves = read.source(cache, shape, UNIFORMS, revision=shape.revision)
                record = cache.fill_record(shape, check)
                field = cache.paint(shape, lambda: np.zeros(24))
                entry, reserved = cache.held(shape)
                density = cache.density(shape)
                adopted = cache.adopt(copy, entry, density, cache.first_reservation(density, 1.), uniforms=UNIFORMS)
                self.assertIs(adopted, cache.sources[id(copy)])
                self.assertIs(cache.sources[id(shape)], entry, "the other keeps its own")
                self.assertEqual(cache.held(copy), (adopted, reserved))
                self.assertIs(read.source(cache, copy, UNIFORMS, revision=copy.revision), curves)
                self.assertIs(cache.fill_record(copy, check), record)
                self.assertEqual(check.call_count, 1, "its curves passed when they were packed")
                self.assertIsNone(adopted.paint)
                self.assertEqual(cache.source_updates, 1)
                self.assertEqual(cache.nbytes, held_bytes(cache))
                again = cache.adopt(copy, entry, density, reserved, uniforms=UNIFORMS, paint=True)
                self.assertIs(again.paint, field)
                self.assertEqual(cache.nbytes, held_bytes(cache))
                cache.max_bytes = cache.nbytes
                third = shape.copy()
                cache.adopt(third, entry, density, reserved, uniforms=UNIFORMS)
                self.assertEqual(set(cache.sources), {id(copy), id(third)}, "the budget is of what is adopted too")
                with self.assertRaises(ValueError):
                    cache.adopt(copy, entry, density, reserved, uniforms=dict(UNIFORMS, joint_type=8))

    def test_assembly_joins_each_object_s_curves_and_fills_in_its_run_slots(self):
        for rows in (False, True):
            with self.subTest(rows=rows):
                parts = (patch_part(rows=rows, curves=2, capacity=8),
                         patch_part((0, 0, 1, .5), rows=rows, curves=3, capacity=16, reach=-2, bordered=0, shareable=0))
                cache = BorderRecipeCache()
                cache.begin_frame()
                curves, capacity, layout, objects = cache.assemble_patches(parts, rows=rows)
                if rows:
                    # Each object's rows, which the driver makes the run's records of.
                    self.assertEqual([id(source) for source in curves], [id(source) for source, *_ in parts])
                else:
                    np.testing.assert_array_equal(curves, np.concatenate([source for source, *_ in parts]))
                self.assertEqual(capacity, 16)
                self.assertEqual(layout, ((2, 1, 0), (3, 0, 1)))
                # The offset, count and border of each, and the sign of its reach.
                np.testing.assert_array_equal(objects, [[0, 0, 0, 0, 2, 1, 1, 0], [0, 0, 0, 2, 3, 0, -1, 0]])
                validate_objects(objects, validate_patch_layout(layout, 5))
                for array in (objects, *(() if rows else (curves,))):
                    with self.assertRaises(ValueError):
                        array.setflags(write=True)
                self.assertEqual(cache.nbytes, held_bytes(cache))
                repeated = cache.assemble_patches(parts, rows=rows)
                self.assertIs(repeated[0], curves)
                self.assertIs(repeated[3], objects)
                self.assertEqual(repeated[1:3], (capacity, layout))
                self.assertEqual(cache.assemblies, 1)
                # A reservation is the draw's and not the run's: at another,
                # the same objects are the same run.
                grown = cache.assemble_patches((parts[0], (parts[1][0], 32, *parts[1][2:])), rows=rows)
                self.assertEqual(grown[1:3], (32, layout))
                self.assertIs(grown[0], curves)
                self.assertIs(grown[3], objects)
                self.assertEqual(cache.assemblies, 1)
                # In another order, or bordered otherwise, they are another.
                swapped = cache.assemble_patches(parts[::-1], rows=rows)
                self.assertEqual(swapped[2], ((3, 0, 0), (2, 1, 1)))
                np.testing.assert_array_equal(swapped[3][:, 3:7], [[0, 3, 0, -1], [3, 2, 1, 1]])
                bare = cache.assemble_patches(((*parts[0][:3], 0, 1), parts[1]), rows=rows)
                self.assertEqual(bare[2], ((2, 0, 0), (3, 0, 1)))
                self.assertEqual(cache.assemblies, 3)
                self.assertEqual(cache.nbytes, held_bytes(cache))
                with self.assertRaises(ValueError):
                    cache.assemble_patches(((parts[0][0], 7, *parts[0][2:]),), rows=rows)

    def test_consecutive_objects_share_a_count_only_where_none_can_cancel(self):
        near = (1e-6, -0.0, 1)     # one plane's normals differ in their last bits
        cases = (
            ("alike", ({}, {}, {"normal": near}, {"normal": (0, 0, -1)}), (0, 0, 0, 0)),
            ("another sign", ({}, {"reach": -1}, {"reach": -1}, {}), (0, 1, 1, 2)),
            ("another colour", ({}, {"color": (1, 0, 0, .5)}, {}), (0, 1, 2)),
            ("another plane", ({}, {"normal": (0, 1, 0)}, {"normal": (0, -1, 0)}), (0, 1, 1)),
            ("one turned about y", ({}, {"normal": (.6, 0, .8)}, {}), (0, 1, 2)),
            ("another width", ({}, {"width": 3}), (0, 0)),
            ("not shareable", ({}, {"shareable": 0}, {"shareable": 0}, {}, {}), (0, 1, 2, 3, 3)),
            ("a sign that is not one", ({}, {"reach": 0}, {"reach": 0}, {}), (0, 1, 2, 3)),
            ("a border beside none", ({}, {"bordered": 0}, {}), (0, 0, 0)),
            ("up to the stencil's count", ({"reach": MAX_SHARED_COUNT - 2}, {"reach": 2}, {}, {}), (0, 0, 1, 1)),
            ("and downward", ({"reach": 2 - MAX_SHARED_COUNT}, {"reach": -2}, {"reach": -1}), (0, 0, 1)),
        )
        for rows in (False, True):
            for name, options, expected in cases:
                with self.subTest(rows=rows, objects=name):
                    cache = BorderRecipeCache()
                    cache.begin_frame()
                    _, _, layout, objects = cache.assemble_patches(
                        [patch_part(rows=rows, **each) for each in options], rows=rows)
                    self.assertEqual(tuple(group for _, _, group in layout), expected)
                    np.testing.assert_array_equal(objects[:, 6], np.sign([each.get("reach", 1) for each in options]))

    def test_mutable_and_owned_readonly_parts_cannot_reuse_stale_assembly(self):
        for rows in (False, True):
            for owned_readonly in (False, True):
                with self.subTest(rows=rows, owned_readonly=owned_readonly):
                    source, capacity, record, *flags = patch_part(rows=rows)
                    source, record = source.copy(), record.copy()
                    if owned_readonly:
                        for array in (source, record):
                            array.setflags(write=False)
                    cache = BorderRecipeCache()
                    cache.begin_frame()
                    parts = [(source, capacity, record, *flags), patch_part(rows=rows)]
                    curves, _, layout, objects = cache.assemble_patches(parts, rows=rows)
                    self.assertFalse(cache.runs)
                    self.assertIsNone(cache.keep_run(cache.patch_run_key(parts, rows=rows)))
                    self.assertEqual([group for _, _, group in layout], [0, 0])
                    for array in (source, record):
                        array.setflags(write=True)
                    source[:, 9 if rows else 40] = .3    # the colour the objects shared
                    record[0, :3] = (4, 5, 6)
                    current = cache.assemble_patches(parts, rows=rows)
                    self.assertEqual([group for _, _, group in current[2]], [0, 1])
                    np.testing.assert_array_equal(current[3][0, :3], [4, 5, 6])
                    np.testing.assert_array_equal(objects[0, :3], [0, 0, 0])
                    if rows:
                        self.assertIs(current[0][0], source)
                    else:
                        np.testing.assert_array_equal(current[0][0], source[0])
                        self.assertFalse(np.array_equal(curves, current[0]))

    def test_a_run_is_kept_by_its_key_while_every_frame_uses_it(self):
        for rows in (False, True):
            with self.subTest(rows=rows):
                parts = [patch_part(rows=rows), patch_part(rows=rows, reach=-1)]
                cache = BorderRecipeCache()
                key = cache.patch_run_key(parts, rows=rows)
                self.assertNotEqual(key, cache.patch_run_key(parts, rows=not rows))
                cache.begin_frame()
                self.assertIsNone(cache.keep_run(key))
                curves, _, layout, objects = cache.assemble_patches(parts, rows=rows)
                for _ in range(3):
                    cache.finish_frame()
                    cache.begin_frame()
                    kept = cache.keep_run(key)
                    self.assertIs(kept[0], curves)
                    self.assertEqual(kept[1], layout)
                    self.assertIs(kept[2], objects)
                self.assertEqual(cache.assemblies, 1)
                cache.finish_frame()
                cache.begin_frame()
                cache.finish_frame()
                self.assertIsNone(cache.keep_run(key))
                self.assertEqual(cache.nbytes, 0)
                # Kept or assembled again, it is the last a budget lets go.
                others = [patch_part(rows=rows), patch_part(rows=rows)]
                for again in (lambda: cache.keep_run(key), lambda: cache.assemble_patches(parts, rows=rows)):
                    cache = BorderRecipeCache()
                    cache.begin_frame()
                    for each in (parts, others):
                        cache.assemble_patches(each, rows=rows)
                    again()
                    cache.max_bytes = cache.nbytes - 1
                    cache.finish_frame()
                    self.assertEqual(list(cache.runs), [key])

    def test_a_run_is_of_its_objects_and_not_of_where_their_arrays_lay(self):
        # A run is filed under its arrays' addresses, which are given to
        # others once they are gone. Staged: a run is filed under the key of
        # one that has another array in one place.
        for rows, index, array in itertools.product((False, True), (0, 1), (0, 2)):
            with self.subTest(rows=rows, object=index, array=("curves", "record")[array // 2]):
                parts = [patch_part(rows=rows), patch_part(rows=rows)]
                others = [list(each) for each in parts]
                others[index][array] = patch_part((0, 0, 1, 1), rows=rows, reach=-1)[array]
                cache, fresh = BorderRecipeCache(), BorderRecipeCache()
                for each in (cache, fresh):
                    each.begin_frame()
                old = cache.assemble_patches(parts, rows=rows)
                cache.runs[cache.patch_run_key(others, rows=rows)] = cache.runs.pop(cache.patch_run_key(parts, rows=rows))
                for _ in range(2):
                    curves, _, layout, objects = cache.assemble_patches(others, rows=rows)
                    expected, _, groups, table = fresh.assemble_patches(others, rows=rows)
                    self.assertNotEqual((layout, objects.tobytes()), (old[2], old[3].tobytes()))
                    self.assertEqual((layout, objects.tobytes()), (groups, table.tobytes()))
                    for made, right in zip(curves, expected, strict=True):
                        np.testing.assert_array_equal(made, right)
                self.assertEqual(cache.assemblies, 2, "and it is kept then as any run is")

    def test_current_frame_retention_budget_empty_frame_and_collected_owner(self):
        for read in READS:
            with self.subTest(read=read.name):
                shape = Circle(fill_opacity=.5, stroke_width=0, fill_border_width=4)
                cache = read.cache()
                cache.begin_frame()
                read.source(cache, shape, UNIFORMS)
                result = read.run(cache)
                self.assertGreater(cache.nbytes, 0)
                cache.finish_frame()
                cache.begin_frame()
                cache.finish_frame()
                self.assertEqual(cache.nbytes, 0)
                self.assertFalse(cache.sources)
                self.assertFalse(cache.runs)
                if read is PHASE_A:
                    self.assertEqual(len(result[1]), 6)
                    self.assertEqual(result[4], ((6, 4, 1),))
                else:
                    self.assertEqual(result[2], ((1, 1, 0),))
                    np.testing.assert_array_equal(result[3], [[0, 0, 0, 0, 1, 1, 1, 0]])
                cache.begin_frame()
                read.source(cache, shape, UNIFORMS)
                ref = weakref.ref(shape)
                del shape
                gc.collect()
                self.assertIsNone(ref())
                cache.finish_frame()
                self.assertEqual(cache.nbytes, 0)
                bounded = read.cache(max_bytes=0)
                bounded.begin_frame()
                read.source(bounded, Circle(fill_opacity=.5, fill_border_width=4), UNIFORMS)
                read.run(bounded)
                self.assertEqual(bounded.nbytes, 0)
                self.assertFalse(bounded.sources)
                self.assertFalse(bounded.runs)
                # A cache answers before its first frame has begun.
                early = read.cache()
                read.source(early, Circle(fill_opacity=.5, fill_border_width=4), UNIFORMS, revision=1)
                self.assertEqual(len(early.sources), 1)

    def test_a_budget_lets_runs_go_first_and_then_the_sources_longest_unused(self):
        for read, used in itertools.product(ENGINE, ("read", "trusted", "kept")):
            with self.subTest(read=read.name, used_again=used), revision_policy:
                shapes = [Circle(radius=1 + i, fill_opacity=.5, fill_border_width=4) for i in range(4)]
                cache = BorderRecipeCache()
                cache.begin_frame()
                for shape in shapes:
                    read.source(cache, shape, UNIFORMS, revision=shape.revision)
                sizes = {entry.nbytes for entry in cache.sources.values()}
                size, = sizes
                self.assertEqual(cache.nbytes, held_bytes(cache))
                self.assertEqual(cache.nbytes, 4 * size)
                read.run(cache)
                self.assertEqual(cache.nbytes, held_bytes(cache))
                self.assertGreater(cache.nbytes, 4 * size)
                cache.finish_frame()
                self.assertTrue(cache.runs, "within the budget everything of the frame stays")
                cache.max_bytes = 4 * size
                cache.begin_frame()
                # The first is used again, so the second is the oldest.
                if used == "kept":
                    cache.keep(shapes[0])
                else:
                    read.source(cache, shapes[0], UNIFORMS, revision=shapes[0].revision if used == "trusted" else None)
                larger = Annulus(fill_opacity=.5, fill_border_width=4)
                read.source(cache, larger, UNIFORMS)
                self.assertFalse(cache.runs)
                self.assertNotIn(id(shapes[1]), cache.sources)
                self.assertIn(id(shapes[0]), cache.sources)
                self.assertIn(id(larger), cache.sources)
                self.assertLessEqual(cache.nbytes, 4 * size)
                self.assertEqual(cache.nbytes, held_bytes(cache))
                # One path's own update replaces what it held.
                shapes[0].data["point"][:, 0] += 1
                read.source(cache, shapes[0], UNIFORMS)
                self.assertEqual(cache.nbytes, held_bytes(cache))
                # A path read the other way gives up what it held as well.
                other = ROWS if read is RECORDS else RECORDS
                other.source(cache, shapes[0], UNIFORMS)
                self.assertEqual(cache.sources[id(shapes[0])].from_rows, other is ROWS)
                self.assertEqual(cache.nbytes, held_bytes(cache))
                # A budget lowered since is met by the end of the frame.
                self.assertGreater(cache.nbytes, size)
                cache.max_bytes = size
                cache.finish_frame()
                self.assertLessEqual(cache.nbytes, size)
                self.assertEqual(cache.nbytes, held_bytes(cache))
                cache.clear()
                self.assertEqual((cache.nbytes, held_bytes(cache), len(cache.capacities)), (0, 0, 0))


class PatchRunLayouts(unittest.TestCase):
    """The layout and the object table a driver draws a run by."""

    def test_a_layout_names_each_object_s_curves_border_and_group(self):
        layout = ((2, 1, 0), (3, 0, 0), (1, 0, 1), (4, 1, 2))
        self.assertEqual(validate_patch_layout(layout, 10), [list(item) for item in layout])
        self.assertEqual(patch_groups(layout), [(0, 2, 0, 5, True), (2, 1, 5, 1, False), (3, 1, 6, 4, True)])
        self.assertEqual(patch_groups(((2, 0, 0), (3, 1, 0))), [(0, 2, 0, 5, True)], "any one's border is the group's")
        # Two triangles a curve, and a bordered one's strip of three quads.
        self.assertEqual(patch_draw_count(layout, 8), 10 * 6 + 6 * 18)
        self.assertEqual((PATCH_VERTICES_PER_CURVE, indices_per_curve(8)), (6, 18))
        for bad in ((), None, "abc", ((2, 1),), (2, 1, 0), ((0, 1, 0),), ((2, 2, 0),), ((2, 1, -1),), ((2., 1, 0),),
                    ((True, 1, 0),), ((2, 1, 0, 0),)):
            with self.subTest(layout=bad), self.assertRaisesRegex(ValueError, "invalid patch run layout"):
                validate_patch_layout(bad, 2)
        with self.assertRaisesRegex(ValueError, "does not match its source array"):
            validate_patch_layout(layout, 9)

    def test_the_sizes_the_drivers_have_written_in(self):
        self.assertEqual((CURVE_WORDS, CURVE_BYTES), (44, 176))
        self.assertEqual((OBJECT_WORDS, OBJECT_BYTES), (8, 32))
        self.assertEqual((ROW_FLOATS, STROKE_INSTANCE_BYTES), (17, 3 * 68))
        # A stencil's eighth bit marks the borders, so seven are left to count.
        self.assertEqual(MAX_SHARED_COUNT, 2 ** 7 - 1)

    def test_an_object_table_says_what_its_layout_does(self):
        layout = [[2, 1, 0], [3, 0, 1]]
        table = np.array([[9, 8, 7, 0, 2, 1, 1, 0], [0, 0, 0, 2, 3, 0, -1, 0]], dtype="<f4")
        self.assertIs(validate_objects(table, layout), table)
        for bad in (table[:1], table[:, :7], table[0], table.astype("f8")):
            with self.subTest(table=bad.shape), self.assertRaisesRegex(ValueError, "invalid patch object table"):
                validate_objects(bad, layout)
        for word, value in ((0, np.nan), (3, 1), (4, 1), (5, 0), (6, 2), (6, .5), (7, 1)):
            changed = table.copy()
            changed[0, word] = value
            with self.subTest(word=word, value=value), self.assertRaises(ValueError):
                validate_objects(changed, layout)

    def test_a_border_run_over_meshes_expands_as_its_recording_was_drawn(self):
        # A driver still draws the runs a recording made by the reference
        # holds: each object's fill, then its strips, past all the fills.
        layout = ((6, 4, 1), (3, 3, 2))
        fills = np.array([0, 1, 2, 0, 2, 3, 4, 5, 6])
        expanded = expand_run_indices(fills, layout, 7, 4)
        strip = np.array([0, 1, 2, 1, 2, 3])
        np.testing.assert_array_equal(expanded, np.concatenate(
            [fills[:6], 7 + strip, fills[6:], 11 + strip, 15 + strip]))
        self.assertEqual(expanded.dtype, np.dtype("<u4"))
        for name, validate in (("engine", validate_layout), ("phase_a", phase_a_runs.validate_layout)):
            with self.subTest(validate=name):
                self.assertEqual(validate(layout, 9, 7, 3), [list(item) for item in layout])
                for bad in ((), None, ((6, 4),), ((6, 4, True),), ((6., 4, 1),), ((6, -4, 1),)):
                    with self.assertRaisesRegex(ValueError, "invalid GPU border run layout"):
                        validate(bad, 6, 4, 1)
                for sizes in ((8, 7, 3), (9, 6, 3), (9, 7, 4)):
                    with self.assertRaisesRegex(ValueError, "does not match its fill and source arrays"):
                        validate(layout, *sizes)
                with self.assertRaisesRegex(ValueError, "does not match its fill and source arrays"):
                    validate(((6, 4, 0),), 6, 4, 0)


class PhaseABorderRecipe(unittest.TestCase):
    """The reference's assembly of the same records over its fill meshes."""

    def test_assembly_interleaves_each_fill_and_border_while_storage_is_contiguous(self):
        parts = (part(capacity=8), part((0, 0, 1, .5), 3, capacity=16))
        cache = phase_a_runs.BorderRecipeCache()
        cache.begin_frame()
        vertices, indices, curves, capacity, layout = cache.assemble(parts)
        self.assertEqual(len(vertices), 8)
        self.assertEqual(len(curves), 2)
        # Only the fills travel: the strip pattern is rebuilt by the drivers
        # from the layout, at the run's largest reservation.
        self.assertEqual(len(indices), 12)
        self.assertEqual(capacity, 16)
        self.assertEqual(layout, ((6, 4, 1), (6, 4, 1)))
        np.testing.assert_array_equal(indices, np.concatenate((parts[0][1], parts[1][1] + 4)))
        np.testing.assert_array_equal(vertices, np.concatenate([p[0] for p in parts]))
        np.testing.assert_array_equal(curves, np.concatenate([p[2] for p in parts]))
        for first, repeated in zip((vertices, indices, curves), cache.assemble(parts)):
            self.assertIs(first, repeated)
            with self.assertRaises(ValueError):
                first.setflags(write=True)
        self.assertEqual(cache.assemblies, 1)
        # The same arrays at another reservation are another run.
        grown = cache.assemble((parts[0], (*parts[1][:3], 32)))
        self.assertEqual(grown[3], 32)
        np.testing.assert_array_equal(grown[1], indices)
        self.assertEqual(cache.assemblies, 2)

    def test_mutable_and_owned_readonly_parts_cannot_reuse_stale_assembly(self):
        for owned_readonly in (False, True):
            with self.subTest(owned_readonly=owned_readonly):
                arrays = [array.copy() for array in fill_part()]
                if owned_readonly:
                    for array in arrays:
                        array.setflags(write=False)
                cache = phase_a_runs.BorderRecipeCache()
                cache.begin_frame()
                previous = cache.assemble([(*arrays, 64)])
                for array in arrays:
                    array.setflags(write=True)
                arrays[0]["point"][:, 0] += .25
                arrays[1][:] = [0, 1, 3, 1, 2, 3]
                arrays[2][:, 40] = .3
                current = cache.assemble([(*arrays, 64)])
                np.testing.assert_array_equal(current[0], arrays[0])
                np.testing.assert_array_equal(current[1][:6], arrays[1])
                np.testing.assert_array_equal(current[2], arrays[2])
                self.assertFalse(np.array_equal(previous[0], current[0]))


class Preparation:
    """Two overlapping squares, and what both preparations are asked of them."""

    def scene(self, opacity=1):
        shapes = [Square(side_length=1, fill_color=color, fill_opacity=opacity,
                         stroke_width=0, fill_border_width=4).shift([x, 0, 0])
                  for color, x in ((RED, -.25), (BLUE, .25))]
        return build_scene(*shapes, resolution=(960, 540))

    def authored_bytes(self, scene):
        # Lazy normal/joint attributes are drawing scratch, not authored data.
        return [[shape.data[name].tobytes() for name in (
            "point", "fill_rgba", "fill_border_width", "stroke_rgba", "stroke_width")]
            for shape in scene.mobjects]


class GpuBorderPreparation(Preparation, unittest.TestCase):
    def prepare(self, scene, cache, rows, **kwargs):
        return prepare_triangle_frame(scene, leaf_cache=cache, patch_rows=rows, **kwargs)

    def encode(self, frame, scene, cache):
        return parse_geometry_message(serialize_generated_frame(frame, scene.camera.uniforms, cache))

    def test_opaque_coalescing_keeps_object_order_colors_and_curves(self):
        for rows in (False, True):
            with self.subTest(rows=rows):
                scene, cache = self.scene(), LeafCache()
                before = self.authored_bytes(scene)
                separate = self.prepare(scene, cache, rows, coalesce=False)
                together = self.prepare(scene, cache, rows)
                self.assertEqual(len(separate.draws), 2)
                combined, = together.draws
                for shape, draw in zip(scene.mobjects, separate.draws):
                    curves = shape.get_num_curves()
                    self.assertEqual(draw_curves(draw), curves)
                    self.assertEqual(draw.patch_layout, ((curves, 1, 0),))
                    self.assertEqual(draw.count, curves * (PATCH_VERTICES_PER_CURVE
                                                           + indices_per_curve(draw.border_capacity)))
                    colors = draw.rows[0][:, 9:13] if rows else draw.border_sources[:, 40:44]
                    np.testing.assert_array_equal(colors, np.tile(shape.data["fill_rgba"][0], (len(colors), 1)))
                # In draw order, each object a group of its own: their colours differ.
                self.assertEqual(combined.patch_layout, ((4, 1, 0), (4, 1, 1)))
                np.testing.assert_array_equal(combined.fill_objects[:, 3:6], [[0, 4, 1], [4, 4, 1]])
                np.testing.assert_array_equal(combined.fill_objects[:, :3],
                                              np.concatenate([draw.fill_objects[:, :3] for draw in separate.draws]))
                self.assertEqual(combined.border_capacity, max(d.border_capacity for d in separate.draws))
                self.assertLess(combined.border_capacity, MAX_VERTICES_PER_CURVE,
                                "a square's few steps per curve must not reserve the maximum")
                self.assertEqual(combined.count, 8 * (PATCH_VERTICES_PER_CURVE
                                                      + indices_per_curve(combined.border_capacity)))
                if rows:
                    self.assertIsNone(combined.border_sources)
                    self.assertEqual([id(source) for source in combined.rows], [id(d.rows[0]) for d in separate.draws])
                    self.assertEqual(combined.row_parts, tuple(d.row_parts[0] for d in separate.draws))
                else:
                    np.testing.assert_array_equal(combined.border_sources,
                                                  np.concatenate([d.border_sources for d in separate.draws]))
                self.assertEqual(self.authored_bytes(scene), before)
                self.assertEqual(together.cache_stats["gpu_border_source_updates"], 2, "read once for both frames")

    def test_camera_only_changes_retain_all_recipe_arrays_and_wire_digests(self):
        for rows in (False, True):
            scene, leaves, wire = self.scene(), LeafCache(), GeometryCache()
            first = self.prepare(scene, leaves, rows)
            header, raw = self.encode(first, scene, wire)
            self.assertTrue(raw)
            source_bytes = self.authored_bytes(scene)
            draw, = first.draws
            # A run of rows is named by its rows' names, digested every frame;
            # nothing else is, and no array.
            named = 1 if rows else 0
            for scale, shift in ((.75, [0, 0, 0]), (1, [.01, -.02, 0]), (1.5, [0, 0, 0])):
                with self.subTest(rows=rows, scale=scale):
                    scene.camera.frame.scale(scale).shift(shift)
                    current = self.prepare(scene, leaves, rows)
                    changed, = current.draws
                    for field in ("vertices", "rows" if rows else "border_sources", "fill_objects"):
                        self.assertIs(getattr(draw, field), getattr(changed, field))
                    with patch.object(gpu_program_geometry, "rows_hash",
                                      side_effect=AssertionError("rehashed immutable rows")), \
                         patch("manimcanvas.web.generated_geometry.hashlib.blake2b",
                               wraps=gpu_program_geometry.hashlib.blake2b) as digest:
                        updated, payload = self.encode(current, scene, wire)
                    self.assertEqual(digest.call_count, named)
                    self.assertEqual(payload, b"")
                    self.assertEqual(updated["border_data"], {})
                    self.assertEqual(updated["object_data"], {})
                    self.assertEqual(updated["program_data"], {})
                    self.assertEqual(updated["batches"][0]["hash"], header["batches"][0]["hash"])
                    # A cached batch resends neither its bytes nor its run layout.
                    self.assertTrue(updated["batches"][0]["cached"])
                    self.assertEqual(updated["batches"][0]["border"],
                                     {k: v for k, v in header["batches"][0]["border"].items() if k != "layout"})
                    self.assertIn("layout", header["batches"][0]["border"])
                    self.assertNotEqual(updated["camera"], header["camera"])
                    self.assertEqual(current.cache_stats["gpu_border_source_updates"], 2)
                    self.assertEqual(current.cache_stats["gpu_border_assemblies"], 1)
            self.assertEqual(self.authored_bytes(scene), source_bytes)

    @bytes_policy
    def test_in_place_source_edits_and_material_changes_refresh_recipe(self):
        for rows in (False, True):
            with self.subTest(rows=rows):
                scene, leaves, wire = self.scene(opacity=.5), LeafCache(), GeometryCache()
                previous, _ = self.encode(self.prepare(scene, leaves, rows), scene, wire)
                shape = scene.mobjects[0]
                revision = shape.revision
                for field, component, amount in (("fill_border_width", 0, 1), ("point", 0, .125),
                                                  ("fill_rgba", 0, -.1)):
                    shape.data[field][:, component] += amount
                    current = self.prepare(scene, leaves, rows)
                    header, raw = self.encode(current, scene, wire)
                    self.assertEqual(shape.revision, revision)
                    self.assertNotEqual(header["batches"][0]["border"]["hash"],
                                        previous["batches"][0]["border"]["hash"])
                    self.assertTrue(raw)
                    run, = current.draws
                    self.assertEqual([group for _, _, group in run.patch_layout], [0, 1],
                                     "translucent objects never share a count")
                    previous = header
                # Nonconstant paint retains a draw of its own and its own field.
                shape.data["fill_rgba"][1, 1] += .2
                current = self.prepare(scene, leaves, rows)
                self.assertEqual([draw.pipeline for draw in current.draws], ["patch", "patch"])
                self.assertIsNotNone(current.draws[0].paint)
                self.assertIsNone(current.draws[1].paint)

    def test_translucency_paint_shading_and_depth_keep_separate_coverage(self):
        # An object owns the samples it covers where nothing else is counted
        # with it: a stencil group of its own.
        for rows in (False, True):
            for feature in ("translucent", "paint", "shading", "depth"):
                scene = self.scene()
                for shape in scene.mobjects:
                    shape.set_fill(RED)
                    if feature == "translucent":
                        shape.data["fill_rgba"][:, 3] = .5
                    elif feature == "paint":
                        shape.data["fill_rgba"][1, 1] += .2
                    elif feature == "shading":
                        shape.uniforms["shading"] = [.2, .3, .4]
                    else:
                        shape.depth_test = True
                with self.subTest(rows=rows, feature=feature):
                    draws = self.prepare(scene, LeafCache(), rows).draws
                    groups = [group for draw in draws for group in patch_groups(draw.patch_layout)]
                    self.assertEqual([(count, curves, bordered) for _, count, _, curves, bordered in groups],
                                     [(1, 4, True)] * 2)
                    # A field binds to its draw, so a painted object is one.
                    painted = feature in ("paint", "shading")
                    self.assertEqual([draw.paint is not None for draw in draws], [True, True] if painted else [False])
                    if feature == "depth":
                        self.assertTrue(all(draw.pipeline.endswith("_depth") for draw in draws))
            # Two of one colour and none of these are one group.
            plain = self.scene()
            for shape in plain.mobjects:
                shape.set_fill(RED)
            run, = self.prepare(plain, LeafCache(), rows).draws
            self.assertEqual(patch_groups(run.patch_layout), [(0, 2, 0, 8, True)])

    def test_empty_frame_and_patch_source_switch_retire_and_resend_recipes(self):
        scene, wire = self.scene(), GeometryCache()

        def serialize(source):
            with patch.dict(os.environ, MANIMS_PATCH_SOURCE=source):
                return parse_geometry_message(serialize_scene(scene, wire, renderer="triangles"))

        for source, sent, other in (("records", "border_data", "program_data"), ("rows", "program_data", "border_data"),
                                    ("records", "border_data", "program_data")):
            with self.subTest(source=source):
                initial, raw = serialize(source)
                self.assertTrue(raw, "what the receiver holds is of the other source, or nothing")
                self.assertTrue(initial[sent])
                self.assertFalse(initial[other])
                self.assertTrue(initial["object_data"])
                self.assertFalse(any(batch.get("cached") for batch in initial["batches"]))
                cache = wire.leaf_cache.gpu_border_cache
                self.assertEqual({entry.from_rows for entry in cache.sources.values()}, {source == "rows"})
                self.assertEqual(cache.nbytes, held_bytes(cache))
                groups = scene.render_groups
                scene.render_groups = []
                empty, raw = serialize(source)
                self.assertEqual(empty["batches"], [])
                self.assertEqual(raw, b"")
                self.assertFalse(wire.sent)
                self.assertEqual(cache.nbytes, 0)
                scene.render_groups = groups
                returned, raw = serialize(source)
                self.assertTrue(returned[sent])
                self.assertTrue(raw)

    def test_compatible_runs_split_by_padded_output_budget_without_rejecting_sources(self):
        for rows in (False, True):
            scene, cache = self.scene(), LeafCache()
            separate = self.prepare(scene, cache, rows, coalesce=False)
            one_object_bytes = max(draw.border_capacity * draw_curves(draw) * SURFACE_DTYPE.itemsize
                                   for draw in separate.draws)
            for budget, runs in ((one_object_bytes, 2), (2 * one_object_bytes - 1, 2), (2 * one_object_bytes, 1)):
                with self.subTest(rows=rows, budget=budget), \
                        patch("manimcanvas.web.triangle_scene.MAX_RUN_OUTPUT_BYTES", budget):
                    split = self.prepare(scene, cache, rows)
                    self.assertEqual(len(split.draws), runs)
                    if rows:
                        self.assertEqual([id(source) for draw in split.draws for source in draw.rows],
                                         [id(draw.rows[0]) for draw in separate.draws])
                    else:
                        np.testing.assert_array_equal(
                            np.concatenate([draw.border_sources for draw in split.draws]),
                            np.concatenate([draw.border_sources for draw in separate.draws]))

    def test_the_run_budget_is_of_the_largest_reservation_and_of_a_stroke_s_instances(self):
        # The records of the most curves a draw may have fill one binding too.
        self.assertEqual(MAX_RUN_OUTPUT_BYTES, 128 << 20)
        self.assertTrue(0 <= MAX_RUN_OUTPUT_BYTES - MAX_BORDER_CURVES * CURVE_BYTES < CURVE_BYTES)
        # A run reserves its largest member's vertices for every curve, so a
        # circle's steps cost the squares beside it what they cost it.
        square, circle = (shape(fill_color=RED, fill_opacity=1, stroke_width=0, fill_border_width=4)
                          for shape in (Square, Circle))
        strokes = [Square(stroke_width=2).shift(x * RIGHT) for x in range(3)]
        for rows in (False, True):
            fills = build_scene(square, circle, resolution=(960, 540))
            small, large = self.prepare(fills, LeafCache(), rows, coalesce=False).draws
            self.assertLess(small.border_capacity, large.border_capacity)
            budget = large.border_capacity * (draw_curves(small) + draw_curves(large)) * SURFACE_DTYPE.itemsize
            for limit, runs in ((budget, 1), (budget - 1, 2)):
                with self.subTest(rows=rows, limit=limit), \
                        patch("manimcanvas.web.triangle_scene.MAX_RUN_OUTPUT_BYTES", limit):
                    self.assertEqual(len(self.prepare(fills, LeafCache(), rows).draws), runs)
        lines = build_scene(*strokes)
        for limit, runs in ((12 * STROKE_INSTANCE_BYTES, [12]), (12 * STROKE_INSTANCE_BYTES - 1, [8, 4])):
            with self.subTest(limit=limit), patch("manimcanvas.web.triangle_scene.MAX_RUN_OUTPUT_BYTES", limit):
                draws = self.prepare(lines, LeafCache(), True).draws
                self.assertEqual([draw.instances for draw in draws], runs)


@requires_lyon
class PhaseABorderPreparation(Preparation, unittest.TestCase):
    """The reference's frames of the same scenes, over Lyon's meshes."""

    @classmethod
    def setUpClass(cls):
        cls.tessellator = phase_a.LyonFillTessellator()

    def prepare(self, scene, cache, **kwargs):
        return phase_a.prepare_triangle_frame(scene, self.tessellator, mesh_cache=cache,
                                              fill_borders=True, gpu_borders=True, **kwargs)

    def encode(self, frame, scene, cache):
        return parse_geometry_message(phase_a.serialize_generated_frame(frame, scene.camera.uniforms, cache))

    def test_opaque_coalescing_keeps_fill_border_order_and_object_colors_without_cpu_emission(self):
        scene, cache = self.scene(), phase_a.TriangleMeshCache()
        before = self.authored_bytes(scene)
        with patch("tests.phase_a.triangle_scene._prepare_border_geometry",
                   side_effect=AssertionError("expanded borders on CPU")), \
             patch("tests.phase_a.border_geometry.emit_border_triangles",
                   side_effect=AssertionError("expanded borders on CPU")):
            separate = self.prepare(scene, cache, coalesce=False)
            together = self.prepare(scene, cache)
        self.assertEqual(len(separate.draws), 2)
        combined, = together.draws
        self.assertFalse(combined.coverage)
        expected, layout, fill_offset = [], [], 0
        for shape, draw in zip(scene.mobjects, separate.draws):
            self.assertEqual(draw.count, len(draw.indices)
                             + indices_per_curve(draw.border_capacity) * len(draw.border_sources))
            self.assertEqual(draw.border_layout,
                             ((len(draw.indices), len(draw.vertices), len(draw.border_sources)),))
            expected.append(draw.indices + fill_offset)
            layout.append((len(draw.indices), len(draw.vertices), len(draw.border_sources)))
            np.testing.assert_array_equal(draw.border_sources[:, 40:44],
                np.tile(shape.data["fill_rgba"][0], (len(draw.border_sources), 1)))
            fill_offset += len(draw.vertices)
        np.testing.assert_array_equal(combined.indices, np.concatenate(expected))
        self.assertEqual(combined.border_layout, tuple(layout))
        self.assertEqual(combined.border_capacity, max(d.border_capacity for d in separate.draws))
        self.assertLess(combined.border_capacity, MAX_VERTICES_PER_CURVE,
                        "a square's few steps per curve must not reserve the maximum")
        self.assertEqual(combined.count, len(combined.indices)
                         + indices_per_curve(combined.border_capacity) * len(combined.border_sources))
        np.testing.assert_array_equal(combined.border_sources,
                                      np.concatenate([d.border_sources for d in separate.draws]))
        self.assertEqual(self.authored_bytes(scene), before)
        self.assertEqual(together.mesh_cache_stats["border_regenerations"], 0)

    def test_camera_only_changes_retain_all_recipe_arrays_and_wire_digests(self):
        scene, meshes, wire = self.scene(), phase_a.TriangleMeshCache(), GeometryCache()
        first = self.prepare(scene, meshes)
        header, raw = self.encode(first, scene, wire)
        self.assertTrue(raw)
        source_bytes = self.authored_bytes(scene)
        draw, = first.draws
        for scale, shift in ((.75, [0, 0, 0]), (1, [.01, -.02, 0]), (1.5, [0, 0, 0])):
            scene.camera.frame.scale(scale).shift(shift)
            current = self.prepare(scene, meshes)
            changed, = current.draws
            for field in ("vertices", "indices", "border_sources"):
                self.assertIs(getattr(draw, field), getattr(changed, field))
            with patch("tests.phase_a.generated_geometry.hashlib.blake2b",
                       side_effect=AssertionError("rehashed immutable camera-only recipe")):
                updated, payload = self.encode(current, scene, wire)
            self.assertEqual(payload, b"")
            self.assertEqual(updated["border_data"], {})
            self.assertEqual(updated["batches"][0]["hash"], header["batches"][0]["hash"])
            # A cached batch resends neither its fill bytes nor its run layout.
            self.assertTrue(updated["batches"][0]["cached"])
            self.assertEqual(updated["batches"][0]["border"],
                             {k: v for k, v in header["batches"][0]["border"].items() if k != "layout"})
            self.assertIn("layout", header["batches"][0]["border"])
            self.assertNotEqual(updated["camera"], header["camera"])
            self.assertEqual(current.mesh_cache_stats["gpu_border_source_updates"], 2)
            self.assertEqual(current.mesh_cache_stats["gpu_border_assemblies"], 1)
        self.assertEqual(self.authored_bytes(scene), source_bytes)

    @bytes_policy
    def test_in_place_source_edits_and_material_changes_refresh_recipe(self):
        scene, meshes, wire = self.scene(opacity=.5), phase_a.TriangleMeshCache(), GeometryCache()
        previous, _ = self.encode(self.prepare(scene, meshes), scene, wire)
        shape = scene.mobjects[0]
        revision = shape.revision
        for field, component, amount in (("fill_border_width", 0, 1), ("point", 0, .125),
                                          ("fill_rgba", 0, -.1)):
            shape.data[field][:, component] += amount
            current = self.prepare(scene, meshes)
            header, raw = self.encode(current, scene, wire)
            self.assertEqual(shape.revision, revision)
            self.assertNotEqual(header["batches"][0]["border"]["hash"],
                                previous["batches"][0]["border"]["hash"])
            self.assertTrue(raw)
            self.assertTrue(all(draw.coverage for draw in current.draws))
            previous = header
        # Nonconstant paint retains object-level coverage and its own field.
        shape.data["fill_rgba"][1, 1] += .2
        current = self.prepare(scene, meshes)
        self.assertEqual(current.draws[0].pipeline, "paint")
        self.assertIsNotNone(current.draws[0].paint)
        self.assertTrue(current.draws[0].coverage)

    def test_translucency_paint_shading_and_depth_keep_separate_coverage(self):
        for feature in ("translucent", "paint", "shading", "depth"):
            scene = self.scene()
            for shape in scene.mobjects:
                if feature == "translucent":
                    shape.data["fill_rgba"][:, 3] = .5
                elif feature == "paint":
                    shape.data["fill_rgba"][1, 1] += .2
                elif feature == "shading":
                    shape.uniforms["shading"] = [.2, .3, .4]
                else:
                    shape.depth_test = True
            with self.subTest(feature=feature):
                draws = self.prepare(scene, phase_a.TriangleMeshCache()).draws
                self.assertEqual(len(draws), 2)
                self.assertTrue(all(draw.coverage and draw.border_sources is not None for draw in draws))
                if feature == "depth":
                    self.assertTrue(all(draw.pipeline.endswith("_depth") for draw in draws))

    def test_empty_frame_and_public_generator_switch_retire_and_resend_recipes(self):
        scene, wire = self.scene(), phase_a.GeometryCache()

        def serialize(generator):
            with patch.dict(os.environ, MANIMS_BORDER_GENERATOR=generator):
                return parse_geometry_message(phase_a.serialize_scene(scene, wire, renderer="phase_a"))

        initial, raw = serialize("gpu")
        self.assertTrue(initial["border_data"])
        self.assertTrue(raw)
        groups = scene.render_groups
        scene.render_groups = []
        empty, raw = serialize("gpu")
        self.assertEqual(empty["batches"], [])
        self.assertEqual(raw, b"")
        self.assertFalse(wire.sent)
        self.assertEqual(wire.phase_a_meshes.gpu_border_cache.nbytes, 0)
        scene.render_groups = groups
        returned, raw = serialize("gpu")
        self.assertTrue(returned["border_data"])
        self.assertTrue(raw)
        cpu, raw = serialize("cpu")
        self.assertTrue(raw)
        self.assertFalse(any("border" in batch for batch in cpu["batches"]))
        self.assertFalse(wire.phase_a_meshes.gpu_border_cache.nbytes)
        returned, raw = serialize("gpu")
        self.assertTrue(returned["border_data"])
        self.assertTrue(raw)

    def test_compatible_runs_split_by_padded_output_budget_without_rejecting_sources(self):
        scene, cache = self.scene(), phase_a.TriangleMeshCache()
        separate = self.prepare(scene, cache, coalesce=False)
        one_object_bytes = max((len(draw.vertices) + draw.border_capacity * len(draw.border_sources)) * 40
                               for draw in separate.draws)
        with patch("tests.phase_a.triangle_scene.MAX_RUN_OUTPUT_BYTES", one_object_bytes):
            split = self.prepare(scene, cache)
        self.assertEqual(len(split.draws), 2)
        for before, after in zip(separate.draws, split.draws):
            np.testing.assert_array_equal(before.indices, after.indices)
            np.testing.assert_array_equal(before.border_sources, after.border_sources)


class SourceOfThisFrame(unittest.TestCase):
    """What a frame draws of a path is its source as it stands, whatever
    the recipe cache may keep of it."""

    def messages(self, scene, count=2):
        cache = GeometryCache()
        return [serialize_scene(scene, cache, renderer="triangles") for _ in range(count)]

    def test_a_path_larger_than_the_whole_budget_is_drawn(self):
        # One of 340,000 curves is past the default 64 MiB.
        scene = build_scene(Square(fill_color=RED, fill_opacity=1, stroke_width=0, fill_border_width=2),
                            Circle(fill_color=[BLUE, RED], fill_opacity=.5, stroke_width=3))
        for source in ("records", "rows"):
            for retained in ("0", "1"):
                with patch.dict(os.environ, MANIMS_PATCH_SOURCE=source, MANIMS_RETAINED_FRAME=retained):
                    whole = self.messages(scene)
                    for budget in (0, 1, 2000):
                        # A frame sets the budget from what its caches leave.
                        limit = property(lambda cache: budget, lambda cache, value: None)
                        with self.subTest(source=source, retained=retained, budget=budget), \
                                patch.object(BorderRecipeCache, "max_bytes", limit, create=True):
                            self.assertEqual(self.messages(scene), whole)

    def test_a_path_with_a_getter_of_its_own_is_read_every_frame(self):
        # No revision covers what a getter of the scene's own hands back:
        # its fill is read again as its outline is.
        class Shifted(Square):
            offset = 0.

            def get_shader_data(self):
                data = super().get_shader_data().copy()
                data["point"][:, 0] += self.offset
                return data
        for source in ("records", "rows"):
            for retained in ("0", "1"):
                with self.subTest(source=source, retained=retained), \
                        patch.dict(os.environ, MANIMS_PATCH_SOURCE=source, MANIMS_RETAINED_FRAME=retained):
                    path, cache = Shifted(fill_opacity=1), GeometryCache()
                    scene = build_scene(path)
                    serialize_scene(scene, cache, renderer="triangles")
                    path.offset = 1.
                    batches = [parse_geometry_message(serialize_scene(scene, held, renderer="triangles"))[0]["batches"]
                               for held in (cache, GeometryCache())]
                    self.assertEqual(*batches)


if __name__ == "__main__":
    unittest.main()
