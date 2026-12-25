"""A scene's leaves as ordered draws for the shared triangle pipelines.

A filled path travels as its rows, or as its curves packed, for the drivers
to fill and border; a stroke as its rows or its instances; a surface as its
control net, or its grid; a supported animation as its program. What cannot
be drawn as asked is refused, never silently dropped.

Fill meshes and CPU borders, the renderer this one replaced, are the tests'
now (tests/phase_a), kept to be compared with.
"""

from dataclasses import dataclass, field, replace
import weakref

import numpy as np

from manimcanvas.camera.camera_frame import CameraFrame
from manimcanvas.mobject.types.dot_cloud import DotCloud
from manimcanvas.mobject.types.image_mobject import ImageMobject
from manimcanvas.mobject.types.surface import Surface, TexturedSurface
from manimcanvas.mobject.types.vectorized_mobject import VMobject
from manimcanvas.web.geometry import SURFACE_DTYPE, _jsonable, _stroke_verts, _stroke_verts_at, _texture_refs
from manimcanvas.web.border_geometry import RenderCacheStale, render_cache_policy, verify_render_cache
from manimcanvas.web.fill_paint import MAX_PAINT_SAMPLES, TessellationError, build_paint
from manimcanvas.web.gpu_border_geometry import (
    BorderRecipeCache, MAX_RUN_OUTPUT_BYTES, MAX_VERTICES_PER_CURVE, ROW_DTYPE, STROKE_INSTANCE_BYTES,
    patch_draw_count, row_source_ready,
)
from manimcanvas.web.gpu_net_geometry import NetRecipeCache, indices_per_patch, pixels_per_unit, vertices_per_patch
from manimcanvas.web import gpu_program_geometry


# The columns classify_source reads.
CLASSIFY_COLUMNS = ("fill_rgba", "fill_border_width", "stroke_width", "stroke_rgba")


def classify_source(mobject):
    """The per-object style facts frame preparation branches on, read from the
    public arrays: (has fill, uniform fill color, has fill border, opaque fill
    alpha, has visible stroke)."""
    data = mobject.data
    fill = data["fill_rgba"]
    return (bool(np.any(fill[:, 3])), bool(np.all(fill == fill[0])),
            bool(np.any(data["fill_border_width"])), bool(fill[0, 3] == 1) if len(fill) else False,
            bool(np.any(data["stroke_width"]) and np.any(data["stroke_rgba"][:, 3])))


class UnsupportedPrototype(TessellationError):
    """The selected triangle path cannot promise the requested appearance.

    The historical exception name remains compatible with benchmark callers.
    """


@dataclass
class TriangleDraw:
    pipeline: str
    vertices: np.ndarray
    uniforms: dict
    count: int = 0
    instances: int = 1
    textures: dict = field(default_factory=dict)
    paint: np.ndarray | list | None = None
    # Patch fill runs (docs/phase_b1_plan.md): the curve records (None under
    # row sources, below), the vertices reserved per curve for the border,
    # the object table, eight words per object, and the (curve count,
    # bordered) layout the drivers draw per object. Such a draw has no
    # vertices of its own.
    border_sources: np.ndarray | None = None
    border_capacity: int = MAX_VERTICES_PER_CURVE
    fill_objects: np.ndarray | None = None
    patch_layout: tuple | None = None
    # Surface nets (docs/phase_b2_plan.md): the control net the driver
    # evaluates at screen density, its (nu, nv, channels), the reserved
    # steps per patch edge and the density the steps follow from.
    net: np.ndarray | None = None
    net_shape: tuple | None = None
    net_capacity: int = 2
    net_density: float = 0.0
    # A run of surface nets (docs/phase_b4_plan.md, B5.7): the member draws,
    # each one net, which the driver evaluates into consecutive spans of
    # one output and draws in one draw, in order. Such a draw has no net
    # of its own.
    net_members: tuple | None = None
    # A program (docs/phase_b3_plan.md): {"kind", "sources": [rows...],
    # "scalars": [...]}; the draw's records, strokes or net come from the
    # driver's evaluation of it.
    program: dict | None = None
    # Row sources (MANIMS_PATCH_SOURCE=rows, docs/phase_b4_plan.md B5.1):
    # the rows of each of the draw's objects, in order, which the driver
    # finalizes into the patch run's curve records or the stroke's
    # instances; such a draw has no vertices and no curve records of its own.
    rows: tuple | None = None
    # What each of those rows travels as (B5.8): its (geometry, paint), as
    # RowsSource.read split them; encode_draw splits rows it lacks them for.
    row_parts: tuple | None = None


def run_kind(draw):
    """The kind of run ``draw`` can join, or None when it is a run of its own.

    A function of the draw alone, so a caller that keeps draws across frames
    may memoize it on them (docs/phase_b4_plan.md).
    """
    if draw.program is not None:
        return None  # one evaluated program per draw
    if draw.net is not None:
        # Nets join a run under the rule grids follow ("triangles" below):
        # the surface pipeline, one instance, no textures (B5.7).
        if draw.pipeline in ("surface", "surface_depth") and draw.instances == 1:
            return "net"
        return None
    if draw.rows is not None:
        # A run of row sources, whose records or instances the driver
        # finalizes into one buffer; a painted patch stays a run of its own.
        if draw.fill_objects is not None:
            return "patch_rows" if draw.paint is None else None
        return "stroke_rows"
    if draw.fill_objects is not None:
        # A material run binds one paint field, so a painted patch
        # draw stays a run of its own.
        return "patch" if draw.paint is None else None
    if (draw.pipeline in ("surface", "surface_depth") and draw.instances == 1
            and draw.count == len(draw.vertices) and draw.count % 3 == 0):
        return "triangles"
    if (draw.pipeline in ("stroke", "stroke_depth") and len(draw.vertices) == 3 * draw.instances
            and draw.count >= 4 and draw.count % 2 == 0):
        return "stroke"
    return None


def patch_parts(run):
    """What BorderRecipeCache.assemble_patches takes for a patch run: under
    row sources, each object's rows in place of its curve records."""
    return [(draw.border_sources if draw.rows is None else draw.rows[0], draw.border_capacity,
             draw.fill_objects, draw.patch_layout[0][1], draw.patch_layout[0][2])
            for draw in run]


def draw_curves(draw):
    """The curves a patch draw's records cover: its own records', or under
    row sources its objects'."""
    if draw.border_sources is not None:
        return len(draw.border_sources)
    return sum(curves for curves, _, _ in draw.patch_layout)


def net_output_bytes(draw):
    """The bytes a net draw's evaluated output takes: (capacity + 1)²
    vertices a patch, in the surface's vertex layout. Memoized on the
    draw, as memoized_run_kind is: coalesce_draws asks it of every net
    every frame, and a draw's net and capacity never change (a zoom that
    outgrows the reservation prepares a new draw)."""
    try:
        return draw._net_output_bytes
    except AttributeError:
        nu, nv, _ = draw.net_shape
        size = draw._net_output_bytes = (((nu - 1) // 2) * ((nv - 1) // 2) * vertices_per_patch(draw.net_capacity)
                                         * draw.vertices.dtype.itemsize)
        return size


def combine_run(run, kind, *, border_cache=None):
    """The one draw a run of ``kind`` (from run_kind) is drawn as.

    Patch runs are assembled by ``border_cache``, which retains the
    assembly: the same member arrays in the same order give back the same
    arrays. Other runs allocate frame-owned arrays, and a run of one is
    that draw itself.
    """
    if run[0].program is not None:
        return run[0]  # evaluated by the driver; nothing to assemble
    if kind == "net":
        # The driver evaluates each member into its span of the run's one
        # output and draws them in one draw (B5.7); nothing is assembled.
        if len(run) == 1:
            return run[0]
        return replace(run[0], net=None, net_shape=None, net_members=tuple(run),
                       count=sum(draw.count for draw in run))
    if run[0].fill_objects is not None:
        rows = run[0].rows is not None
        curves, capacity, layout, objects = border_cache.assemble_patches(patch_parts(run), rows=rows)
        return replace(run[0], border_capacity=capacity, patch_layout=layout, fill_objects=objects,
                       count=patch_draw_count(layout, capacity),
                       **({"rows": curves, "row_parts": _row_parts(run)} if rows else {"border_sources": curves}))
    if run[0].rows is not None:
        # A stroke's instances: the driver finalizes each object's rows into
        # the run's buffer, so nothing is joined here.
        if len(run) == 1:
            return run[0]
        return replace(run[0], rows=tuple(rows for draw in run for rows in draw.rows), row_parts=_row_parts(run),
                       count=max(draw.count for draw in run), instances=sum(draw.instances for draw in run))
    if len(run) == 1:
        return run[0]
    return replace(run[0], vertices=np.concatenate([draw.vertices for draw in run]),
                   count=max(draw.count for draw in run) if kind == "stroke"
                   else sum(draw.count for draw in run),
                   instances=sum(draw.instances for draw in run) if kind == "stroke" else 1)


def _row_parts(run):
    """The (geometry, paint) of a run's rows, member by member, or None
    where a member does not carry them (encode_draw splits its rows)."""
    if any(draw.row_parts is None for draw in run):
        return None
    return tuple(part for draw in run for part in draw.row_parts)


def coalesce_draws(draws, *, border_cache=None, kind=run_kind, combine=combine_run, net_runs=True):
    """Join consecutive compatible draws without changing primitive order.

    Full normalized uniforms, vertex layout and depth pipeline must agree.
    Fills keep their objects in source order and strokes every curve
    instance. The stroke shader clamps extra strip vertices to a degenerate
    tail, so a run can use its largest strip count.
    Unknown pipelines and partial draw ranges remain separate. Runs allocate
    frame-owned arrays; a single draw retains its original array identities.
    ``kind`` and ``combine`` are run_kind and combine_run, or memoized
    stand-ins with their signatures from a caller that keeps draws across
    frames; either way the rule that closes a run is this loop's alone.
    Surface nets join as grids do (docs/phase_b4_plan.md, B5.7), their
    outputs within the run cap, unless ``net_runs`` is false.
    """
    result, run, current = [], [], None
    curve_count, run_capacity, net_bytes = 0, 0, 0

    def patch_run_bytes(draw):
        # A run reserves its largest member's capacity for every curve.
        return max(run_capacity, draw.border_capacity) * (curve_count + draw_curves(draw)) * SURFACE_DTYPE.itemsize

    for draw in draws:
        draw_kind = kind(draw)
        # Identical uniforms are equal ones (a dict compares its values
        # identity first); a caller that shares one dict between draws with
        # equal uniforms skips comparing them key by key.
        compatible = (run and current is not None and draw_kind == current
                      and draw.pipeline == run[0].pipeline
                      and draw.vertices.dtype == run[0].vertices.dtype
                      and (draw.uniforms is run[0].uniforms or draw.uniforms == run[0].uniforms)
                      and draw.textures == run[0].textures
                      and (draw_kind not in ("patch", "patch_rows")
                           or patch_run_bytes(draw) <= MAX_RUN_OUTPUT_BYTES)
                      and (draw_kind != "stroke_rows"
                           or (curve_count + draw.instances) * STROKE_INSTANCE_BYTES <= MAX_RUN_OUTPUT_BYTES)
                      and (draw_kind != "net"
                           or (net_runs and net_bytes + net_output_bytes(draw) <= MAX_RUN_OUTPUT_BYTES)))
        if run and not compatible:
            result.append(combine(run, current, border_cache=border_cache))
            run, curve_count, run_capacity, net_bytes = [], 0, 0, 0
        run.append(draw)
        current = draw_kind
        if draw.border_sources is not None or draw_kind == "patch_rows":
            curve_count += draw_curves(draw)
            run_capacity = max(run_capacity, draw.border_capacity)
        elif draw_kind == "stroke_rows":
            curve_count += draw.instances
        elif draw_kind == "net":
            net_bytes += net_output_bytes(draw)
    if run:
        result.append(combine(run, current, border_cache=border_cache))
    return result


@dataclass
class TriangleFrame:
    resolution: tuple[int, int]
    background: tuple[float, ...]
    samples: int
    draws: list[TriangleDraw] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    source_bytes: int = 0
    cache_stats: dict = field(default_factory=dict)
    supersample: int = 1
    texture_data: dict = field(default_factory=dict)

    def note(self, message):
        """Record a limitation once, where it first occurs in draw order."""
        if message not in self.limitations:
            self.limitations.append(message)

    def texture_refs(self, sm):
        """``sm``'s sampler -> texture hash map, its payloads noted."""
        return _texture_refs(sm, self.texture_data)

    def add_leaf(self, leaf):
        """Append a leaf prepared on its own (a LeafDraws) after the leaves
        before it, as if it had been prepared into this frame."""
        self.draws.extend(leaf.draws)
        self.source_bytes += leaf.source_bytes
        for message in leaf.limitations:
            self.note(message)
        if leaf.textures:
            self.texture_data.update(leaf.textures)


@dataclass(slots=True)
class LeafDraws:
    """One leaf prepared on its own, for a caller that keeps leaves across
    frames (docs/phase_b4_plan.md): its draws in order, the source bytes
    they read, and the frame-level notes they carry, the limitations they
    are drawn under and the payloads of the textures they name (hash ->
    bytes). It takes prepare_leaf's writes as a TriangleFrame does, and
    TriangleFrame.add_leaf merges it into one.

    A frame that reuses the draws repeats the limitations with them, but
    must not trust the texture references: rewriting an image file moves
    its hash and bumps no revision, so a reused textured leaf's references
    are resolved again every frame (texture_refs), and the leaf is rebuilt
    when they moved. The payloads are carried all the same, because the
    module's read cache is bounded and may have let the file go.
    """
    draws: list = field(default_factory=list)
    source_bytes: int = 0
    # Few leaves carry notes; neither is allocated until one does.
    limitations: tuple = ()
    textures: dict | None = None

    def note(self, message):
        if message not in self.limitations:
            self.limitations += (message,)

    def texture_refs(self, sm):
        """``sm``'s sampler -> texture hash map, its payloads noted."""
        if self.textures is None:
            self.textures = {}
        return _texture_refs(sm, self.textures)


def _readonly(array):
    """Own immutable backing bytes: callers cannot re-enable array writes."""
    array = np.ascontiguousarray(array)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


# A patch fill draw owns no vertices; every one shares this empty array.
_NO_VERTICES = _readonly(np.zeros(0, dtype=SURFACE_DTYPE))
_NO_ROWS = _readonly(np.zeros(0, dtype=ROW_DTYPE))


class LeafCache:
    """What the serializer keeps of a scene's leaves from frame to frame: each
    path's classification, and the caches that hold what its draws are made
    from (curves and rows in ``gpu_border_cache``, which bounds them by
    ``max_bytes``, surface nets in ``gpu_net_cache``, the rows a program
    blends in ``program_sources``). Nothing here is a scene's: a checkpoint
    never sees it.

    Under the revision policy (border_geometry.render_cache_policy) a read
    made at a mobject's current revision is trusted without reading its
    arrays; under MANIMS_VERIFY_LEDGER=1 it is held to a fresh one and a
    write that bumped nothing raises."""

    def __init__(self, *, max_bytes=64 << 20):
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, (int, np.integer)) or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer")
        self._frame = 0
        self._classes = {}
        self.gpu_border_cache = BorderRecipeCache(max_bytes=int(max_bytes))
        self.gpu_net_cache = NetRecipeCache()
        self.program_sources = {}
        self.policy = render_cache_policy()
        self.verify = verify_render_cache()

    def clear(self):
        self._classes.clear()
        self.gpu_border_cache.clear()
        self.gpu_net_cache.clear()
        self.program_sources.clear()

    def begin_frame(self):
        self._frame += 1
        # Read once per frame: the preparation loop asks per leaf.
        self.policy = render_cache_policy()
        self.verify = verify_render_cache()

    def finish_frame(self):
        for owner_id, (_, _, _, frame) in list(self._classes.items()):
            if frame != self._frame:
                del self._classes[owner_id]

    def classify(self, mobject):
        """``classify_source`` memoized by revision under the revision policy;
        verification recomputes and raises on a bypassing style write."""
        owner_id = id(mobject)
        held = self._classes.get(owner_id)
        if (held is not None and self.policy == "revision" and held[0]() is mobject
                and held[1] == mobject.revision):
            if self.verify:
                fresh = classify_source(mobject)
                if fresh != held[2]:
                    raise RenderCacheStale(
                        f"{type(mobject).__name__} changed in 'fill_rgba', 'fill_border_width', "
                        f"'stroke_width' or 'stroke_rgba' since its last frame without a revision bump")
            self._classes[owner_id] = (held[0], held[1], held[2], self._frame)
            return held[2]
        classes = classify_source(mobject)
        self._classes[owner_id] = (weakref.ref(mobject), mobject.revision, classes, self._frame)
        return classes

    def _held(self, mobject):
        held = self._classes.get(id(mobject))
        return held if held is not None and held[0]() is mobject else None

    def read_at(self, mobject):
        """Whether the cache holds a classification of ``mobject`` made at
        its current revision, which the revision policy's next read hands
        back without reading the arrays: that read gives what they held
        when it was made. For a caller that keeps the leaf's draws across
        frames (docs/phase_b4_plan.md) and must know what they were made
        from."""
        held = self._held(mobject)
        return self.policy == "revision" and held is not None and held[1] == mobject.revision

    def held(self, mobject):
        """The classification this frame read for ``mobject``, or None when it
        read none: what a caller that keeps the leaf's draws across frames
        (docs/phase_b4_plan.md) records beside them, to compare with what
        ``keep`` answers on a later frame."""
        held = self._held(mobject)
        return held[2] if held is not None and held[3] == self._frame else None

    def keep(self, mobject, *, revision=None):
        """Mark ``mobject``'s classification used in this frame, as
        prepare_leaf's read of it would, for a caller that reuses the leaf's
        draws without preparing it. Returns it as ``held`` does: unless it
        is the one the draws were made from, the caller prepares the leaf.

        ``revision``: the caller found the mobject's rows at this revision
        byte for byte the rows the classification was read from, so it
        stands for that revision, as classify would store its answer."""
        held = self._held(mobject)
        if held is None:
            return None
        self._classes[id(mobject)] = (held[0], held[1] if revision is None else revision, held[2], self._frame)
        return held[2]

    def knows(self, mobject):
        """Whether the cache holds a classification of this very mobject: a
        read of it would find its own, whatever another object's says."""
        return self._held(mobject) is not None

    def adopt(self, mobject, classes):
        """Hold ``classes``, read for another object whose rows were the same
        bytes, for ``mobject``, which the cache knows nothing of: what
        classify would store for it."""
        self._classes[id(mobject)] = (weakref.ref(mobject), mobject.revision, classes, self._frame)


def planar_coordinates(points):
    """Choose an orthonormal plane; refuse to invent a nonplanar interior."""
    points = np.asarray(points, dtype=float)
    if not np.isfinite(points).all():
        raise UnsupportedPrototype("nonfinite source points")
    origin = points[0]
    centered = points - origin
    if len(points) < 3:
        return centered[:, :2], origin, np.eye(3)[:2], np.array([0., 0., 1.])
    _, _, basis = np.linalg.svd(centered, full_matrices=False)
    normal = basis[2]
    extent = max(float(np.linalg.norm(centered, axis=1).max()), 1.0)
    if np.max(np.abs(centered @ normal)) > 1e-6 * extent:
        raise UnsupportedPrototype("nonplanar filled path needs a defined surface/projection")
    return centered @ basis[:2].T, origin, basis[:2], normal


def _program_rows(ctx, mobject):
    """A program endpoint's rows, packed once per (mobject, revision)."""
    cache, key = ctx.leaf_cache.program_sources, id(mobject)
    ctx.program_used.add(key)
    held = cache.get(key)
    if held is not None and held[0]() is mobject and held[1] == mobject.revision:
        return held[2]
    rows = gpu_program_geometry.pack_rows(mobject)
    cache[key] = (weakref.ref(mobject), mobject.revision, rows)
    return rows


def _blend_sources(ctx, sm, sources):
    """A blend's endpoints based on the blend's own subpaths
    (gpu_program_geometry.blend_sources), made once per pair of arrays."""
    cache, key = ctx.leaf_cache.program_sources, ("blend", id(sm))
    ctx.program_used.add(key)
    held = cache.get(key)
    if held is not None and held[0]() is sm and all(a is b for a, b in zip(held[1], sources)):
        return held[2]
    based = list(gpu_program_geometry.blend_sources(*sources))
    cache[key] = (weakref.ref(sm), sources, based)
    return based


def _program_recipe(ctx, sm, sources):
    """The recipe of a program over ``sm``'s rows, summarized once per
    set of source arrays (which are held per endpoint revision)."""
    cache, key = ctx.leaf_cache.program_sources, ("recipe", id(sm))
    ctx.program_used.add(key)
    held = cache.get(key)
    if held is not None and held[0]() is sm and len(held[1].sources) == len(sources) and all(
            a is b for a, b in zip(held[1].sources, sources)):
        return held[1]
    recipe = gpu_program_geometry.ProgramRecipe(sources)
    cache[key] = (weakref.ref(sm), recipe)
    return recipe


def _program_draws(into, sm, pending, uniforms, depth_suffix, ctx):
    """Add the fill and stroke draws of a VMobject under a program to
    ``into`` (prepare_leaf's), or return False when the program does not
    apply (rows not aligned, or the path needs what a program cannot
    supply), so the caller draws its rows."""
    sources = [_program_rows(ctx, endpoint) for endpoint in pending["sources"]]
    if pending["kind"] == "blend":
        sources = _blend_sources(ctx, sm, sources)
    # Counts and dtypes only: reading the rows would materialize the program.
    rows, dtype = sm.get_num_points(), sm._data.dtype
    recipe = _program_recipe(ctx, sm, sources)
    if dtype.itemsize // 4 != gpu_program_geometry.ROW_FLOATS or recipe.rows != rows or not recipe.aligned:
        return False
    if (recipe.has_fill and not recipe.uniform_fill) or bool(np.any(uniforms.get("shading", (0, 0, 0)))):
        # A paint field over blended rows is B3b's work. A stroke's
        # instances never read the fill columns, so a path without fill
        # whose invisible fill colour varies (set_color with a gradient
        # writes both) is still drawn as its program.
        return False
    program = {"kind": pending["kind"], "sources": sources,
               "scalars": gpu_program_geometry.wire_scalars(pending["kind"], pending["scalars"], rows)}
    frame_scale = uniforms["frame_scale"]
    fill = stroke = None
    if recipe.has_fill:
        capacity = recipe.border_capacity(frame_scale)
        layout = ((recipe.curves, recipe.bordered, 0),)
        fill = TriangleDraw("patch" + depth_suffix, _NO_VERTICES, uniforms, patch_draw_count(layout, capacity),
                            border_capacity=capacity, fill_objects=recipe.fill_record, patch_layout=layout,
                            program=program)
    if recipe.has_stroke:
        if recipe.has_fill and sm.depth_test and not sm.stroke_behind:
            uniforms = dict(uniforms, stroke_on_fill=1.0)
        stroke = TriangleDraw("stroke" + depth_suffix, np.zeros(0, dtype=dtype), uniforms,
                              count=recipe.stroke_vertices(frame_scale), instances=recipe.curves,
                              program=program)
    ordered = (stroke, fill) if sm.stroke_behind else (fill, stroke)
    into.draws.extend(draw for draw in ordered if draw is not None)
    into.source_bytes += sum(s.nbytes for s in sources)
    return True


def _note_paint_cost(into, paint):
    """A non-affine paint field is supported with a known interpolation and
    cost limit; it is noted as a limitation of the frame, not rejected."""
    if paint is not None and paint[11] == 1:
        into.note("non-affine fill paint uses inverse-distance interpolation "
                  f"(mode=1, node_count={int(paint[7])}, maximum_nodes={MAX_PAINT_SAMPLES}); "
                  "fragment cost grows with node_count")


@dataclass(slots=True)
class LeafContext:
    """One frame's preparation state, shared by every prepare_leaf call:
    the output resolution and camera, the caches the leaves read and fill
    this frame (no ``net_cache`` where surfaces are drawn as their grids),
    and the options prepare_triangle_frame was given."""
    resolution: tuple[int, int]
    camera_uniforms: dict
    leaf_cache: LeafCache
    net_cache: NetRecipeCache | None = None
    patch_rows: bool = False
    programs: bool = False
    # Whether consecutive nets that can share a draw join a run (B5.7).
    net_runs: bool = True
    program_used: set = field(default_factory=set)  # the program_sources this frame drew from

    @property
    def border_cache(self):
        return self.leaf_cache.gpu_border_cache


def draw_order(scene):
    """The leaves a triangle frame draws, in the order it draws them.

    Our historical native camera paints fixed-frame groups last, and native
    and browser output share that policy here; Original 2D receives the
    scene's historical browser z/add order without this partition.
    Within a render group's family, z_index orders the leaves stably
    (DECISIONS.md, "Family draw order is CE's").
    """
    groups = sorted(scene.render_groups, key=lambda group: group.is_fixed_in_frame())
    families, previous_key = [], None
    for group in groups:
        key = getattr(group, "_triangle_batch_key", None)
        members = group.family_members_with_points()
        if families and key is not None and key == previous_key:
            # The cutover partitioned before Scene batching. Preserve its
            # family z-sort when an intervening overlay moves out of the way.
            families[-1].extend(members)
        else:
            families.append(list(members))
        previous_key = key
    return [sm for family in families
            for sm in sorted(family, key=lambda obj: obj.z_index)
            if not isinstance(sm, CameraFrame)]


def prepare_leaf(sm, uniforms, ctx, into=None):
    """One leaf's draws, as prepare_triangle_frame's per-leaf step makes
    them: ``uniforms`` are the camera's with the leaf's own over them, and
    ``ctx`` is the frame's LeafContext. The draws, the source bytes they
    read and their notes go to ``into``, which is returned: the frame
    itself, as prepare_triangle_frame passes it, or by default a new
    LeafDraws.

    The caches are read and filled exactly as the frame's loop does, and
    every entry the leaf reads is marked used in this frame as it is read.
    The caches' end-of-frame sweeps drop each entry a frame did not use, so
    a caller that skips a leaf it trusts must mark that leaf's entries used
    in every cache (its classification, its border source and reservation,
    its net entry), in draw order, since recency decides what a budget
    evicts: each cache's ``keep``, as the retained frame does.
    Otherwise the leaf's next rebuild regenerates where the frame's loop
    would have refreshed, and its bytes differ.
    """
    if into is None:
        into = LeafDraws()
    border_cache, net_cache = ctx.border_cache, ctx.net_cache
    depth_suffix = "_depth" if sm.depth_test else ""
    pending = getattr(sm, "_program", None) if ctx.programs else None
    if isinstance(sm, (DotCloud, Surface, ImageMobject)):
        # One with no opacity at any point is left out. Drawn, it would write
        # its depth all the same, and hide what is behind it.
        pipeline = ("dot" if isinstance(sm, DotCloud) else
                    "image" if isinstance(sm, ImageMobject) else
                    "texsurface" if isinstance(sm, TexturedSurface) else "surface")
        as_net = (net_cache is not None and pipeline in ("surface", "texsurface")
                  and getattr(sm, "net", False) and sm.has_points())
        if as_net and pending is not None and pending["kind"] == "blend":
            alpha, = pending["scalars"]   # to read its own rows would end the program
            if not any(weight and end.get_opacities().any() for weight, end in zip((1 - alpha, alpha), pending["sources"])):
                return into
            sources = [_program_rows(ctx, endpoint) for endpoint in pending["sources"]]
            entry = net_cache.program_entry(sm, sources,
                                            pixels_per_unit=pixels_per_unit(ctx.camera_uniforms, ctx.resolution),
                                            frame_scale=uniforms["frame_scale"])
            if entry is not None:
                patches = ((entry.nu - 1) // 2) * ((entry.nv - 1) // 2)
                into.draws.append(TriangleDraw(
                    pipeline + depth_suffix, np.zeros(0, dtype=sm._data.dtype), uniforms,
                    count=patches * indices_per_patch(entry.capacity), instances=1,
                    textures=into.texture_refs(sm) if pipeline == "texsurface" else {},
                    net_shape=(entry.nu, entry.nv, entry.channels),
                    net_capacity=entry.capacity, net_density=entry.density,
                    program={"kind": pending["kind"], "sources": sources, "scalars": list(pending["scalars"])}))
                return into
        if as_net:
            entry = net_cache.source(sm, revision=sm.revision,
                                     pixels_per_unit=pixels_per_unit(ctx.camera_uniforms, ctx.resolution),
                                     frame_scale=uniforms["frame_scale"])
            if not entry.net[:, -1].any():   # its opacities
                return into
            patches = ((entry.nu - 1) // 2) * ((entry.nv - 1) // 2)
            into.draws.append(TriangleDraw(
                pipeline + depth_suffix, np.zeros(0, dtype=sm.data.dtype), uniforms,
                count=patches * indices_per_patch(entry.capacity), instances=1,
                textures=into.texture_refs(sm) if pipeline == "texsurface" else {},
                net=entry.net, net_shape=(entry.nu, entry.nv, entry.channels),
                net_capacity=entry.capacity, net_density=entry.density))
            into.source_bytes += entry.net.nbytes
            return into
        data = np.ascontiguousarray(sm.get_shader_data()).copy()
        if not len(data) or not sm.get_opacities().any():
            return into
        into.draws.append(TriangleDraw(
            pipeline + depth_suffix, data, uniforms,
            count=4 if pipeline == "dot" else len(data),
            instances=len(data) if pipeline == "dot" else 1,
            textures=into.texture_refs(sm) if pipeline in ("image", "texsurface") else {}))
        into.source_bytes += data.nbytes
        return into
    if not isinstance(sm, VMobject):
        raise UnsupportedPrototype(f"{type(sm).__name__} awaits primitive integration")
    if pending is not None and _program_draws(into, sm, pending, uniforms, depth_suffix, ctx):
        return into
    # The data read materializes any pending program this leaf is not drawn
    # from (Mobject.data), so the rows drawn below are the CPU path's.
    into.source_bytes += sm.data.nbytes
    fill = None
    has_fill, uniform_fill, has_border, opaque_alpha, has_stroke = ctx.leaf_cache.classify(sm)
    # Under row sources (MANIMS_PATCH_SOURCE=rows) a path's rows stand for
    # its fill's curve records and its stroke's instances, which the driver
    # makes of them (docs/phase_b4_plan.md, B5.1): what changes in a moved
    # path is one copy of its rows. A stroke's rows are compared every
    # frame, as its shader data is read every frame on the records' side;
    # a fill's alone are trusted at an unchanged revision, as its records are.
    rows = (border_cache.rows(sm, uniforms, revision=None if has_stroke else sm.revision)
            if ctx.patch_rows and (has_fill or has_stroke) and row_source_ready(sm) else None)
    if has_fill and rows is not None:
        if not rows.widths_valid:
            raise ValueError("fill border widths must be nonnegative")
        material = not uniform_fill or bool(np.any(uniforms.get("shading", (0, 0, 0))))
        # The winding sign groups only an object that may share a stencil
        # count (below), so only such an object's record carries one.
        shareable = int(not material and opaque_alpha and not sm.depth_test)
        record = border_cache.fill_record(sm, lambda: _refuse_if_still(sm), sign=bool(shareable))
        paint = (border_cache.paint(sm, lambda: build_paint(sm.get_points(), sm.data["fill_rgba"]).wire())
                 if material else None)
        _note_paint_cost(into, paint)
        capacity = border_cache.capacity(sm)
        layout = ((rows.curves, int(has_border and rows.bordered), shareable),)
        fill = TriangleDraw("patch" + depth_suffix, _NO_VERTICES, uniforms, patch_draw_count(layout, capacity),
                            paint=paint, border_capacity=capacity, fill_objects=record, patch_layout=layout,
                            rows=(rows.rows,), row_parts=((rows.geometry, rows.paint),))
    elif has_fill:
        material = not uniform_fill or bool(np.any(uniforms.get("shading", (0, 0, 0))))
        curves = border_cache.source(sm, uniforms, revision=sm.revision)
        if len(curves):
            record = border_cache.fill_record(sm, lambda: _refuse_if_still(sm))
            paint = (border_cache.paint(sm, lambda: build_paint(sm.get_points(), sm.data["fill_rgba"]).wire())
                     if material else None)
            _note_paint_cost(into, paint)
            bordered = bool(has_border and np.any(curves[:, 37]))
            capacity = border_cache.capacity(sm)
            # Before assembly the layout's third field says whether the
            # object may share a stencil count with its neighbours: an
            # opaque, uniformly coloured, unshaded painter object whose
            # count never changes sign (the record's winding sign).
            shareable = int(not material and opaque_alpha and not sm.depth_test)
            layout = ((len(curves), int(bordered), shareable),)
            fill = TriangleDraw("patch" + depth_suffix, _NO_VERTICES, uniforms, patch_draw_count(layout, capacity),
                                paint=paint, border_sources=curves, border_capacity=capacity,
                                fill_objects=record, patch_layout=layout)
    stroke = None
    if has_stroke and has_fill and sm.depth_test and not sm.stroke_behind:
        uniforms = dict(uniforms, stroke_on_fill=1.0)
    if has_stroke and rows is not None:
        # The rows read validated the frame scale (its reservation), so the
        # count follows from the largest curve alone.
        stroke = TriangleDraw("stroke" + depth_suffix, _NO_ROWS, uniforms,
                              count=_stroke_verts_at(rows.sqrt_area, uniforms["frame_scale"]),
                              instances=rows.curves, rows=(rows.rows,), row_parts=((rows.geometry, rows.paint),))
    elif has_stroke:
        data = np.ascontiguousarray(sm.get_shader_data()).copy()
        stroke = TriangleDraw("stroke" + depth_suffix, data, uniforms,
                              count=_stroke_verts(data, uniforms["frame_scale"]),
                              instances=len(data) // 3)
    ordered = (stroke, fill) if sm.stroke_behind else (fill, stroke)
    into.draws.extend(draw for draw in ordered if draw is not None)
    return into


def _refuse_nonplanar(points):
    """planar_coordinates' refusal alone, for a patch fill, which uses
    nothing else of it: a path whose points share one z lies in that plane,
    so the fit's residual is zero to rounding and the refusal never fires,
    and only another path is fitted."""
    points = np.asarray(points)
    if len(points) and np.all(points[:, 2] == points[0, 2]):
        if not np.isfinite(points).all():
            raise UnsupportedPrototype("nonfinite source points")
        return
    planar_coordinates(points)


def _refuse_if_still(sm):
    """_refuse_nonplanar, but for a path that a play moves. On its way from
    one plane to another it is in none, and is drawn as a GPU program draws
    it. True then: it is to be asked again."""
    points = sm.get_points()
    try:
        _refuse_nonplanar(points)
    except UnsupportedPrototype:
        if not sm._is_animating or not np.isfinite(points).all():
            raise
        return True


def prepare_triangle_frame(scene, *, leaf_cache=None, coalesce=True, patch_rows=False,
                           net_surfaces=False, programs=False, net_runs=True):
    """Prepare ordered operations for the shared triangle pipelines.

    Supports planar vector fills with their borders, strokes, surfaces,
    textured surfaces, images and dot clouds. A filled path is a patch draw
    the driver builds from its curves on the GPU (docs/phase_b1_plan.md): it
    is prepared here once, whatever the zoom, and the CPU keeps only the
    planar refusal.
    ``patch_rows=True`` sends a path's rows for its fill's curve records and
    its stroke's instances, which the driver finalizes
    (docs/phase_b4_plan.md, B5.1); a path whose rows cannot stand for them
    keeps its records.
    ``net_surfaces=True`` sends each surface's control net instead of its
    evaluated grid; the driver evaluates it at screen density
    (docs/phase_b2_plan.md); consecutive nets that can share a draw are one
    run (docs/phase_b4_plan.md, B5.7), unless ``net_runs=False`` keeps each
    net a draw of its own, as before. ``programs=True`` sends a mobject that carries
    a pending program (``mobject._program``, set by a supported animation)
    as that program over its endpoints' rows rather than as its own rows
    where it can: a surface's program needs its net, and without one the
    leaf is drawn from its rows.
    A LeafCache keeps what the leaves' draws are made from across calls, and
    the frame's ``cache_stats`` say what the caches did and hold.
    Consecutive compatible draws are coalesced by default;
    ``coalesce=False`` retains per-object draws for diagnostics. Coalesced arrays
    belong to the returned frame and are not included in retained cache bytes.
    """
    frame, context = begin_triangle_frame(
        scene, leaf_cache=leaf_cache, patch_rows=patch_rows, net_surfaces=net_surfaces, programs=programs,
        net_runs=net_runs)
    records = [(sm, {**context.camera_uniforms,
                     **{key: _jsonable(value) for key, value in sm.uniforms.items()}})
               for sm in draw_order(scene)]
    for sm, uniforms in records:
        prepare_leaf(sm, uniforms, context, frame)
    return finish_triangle_frame(frame, context, coalesce=coalesce)


def begin_triangle_frame(scene, *, leaf_cache=None, patch_rows=False, net_surfaces=False, programs=False,
                         net_runs=True):
    """The empty frame prepare_triangle_frame fills and the LeafContext its
    leaves share, every cache begun for the frame; the options are
    prepare_triangle_frame's. Split from prepare_triangle_frame, with
    finish_triangle_frame, for the retained frame (docs/phase_b4_plan.md),
    which prepares only some of the leaves between the same two ends."""
    camera = scene.camera
    leaf_cache = LeafCache() if leaf_cache is None else leaf_cache
    camera.refresh_uniforms()
    frame = TriangleFrame(tuple(camera.draw_fbo.size), tuple(camera.background_rgba), 4 if camera.samples else 1)
    leaf_cache.begin_frame()
    leaf_cache.gpu_border_cache.begin_frame()
    net_cache = leaf_cache.gpu_net_cache if net_surfaces else None
    if net_cache is not None:
        net_cache.begin_frame()
    camera_uniforms = {key: _jsonable(value) for key, value in camera.uniforms.items()}
    return frame, LeafContext(frame.resolution, camera_uniforms, leaf_cache, net_cache=net_cache,
                              patch_rows=patch_rows, programs=programs, net_runs=net_runs)


def finish_triangle_frame(frame, context, *, coalesce=True, kind=run_kind, combine=combine_run,
                          coalescer=None):
    """End the frame begin_triangle_frame began, once its leaves are
    prepared: the caches' end-of-frame sweeps, the draws coalesced (by
    coalesce_draws, with its ``kind`` and ``combine``, or by ``coalescer``,
    a stand-in with coalesce_draws' signature from a caller that keeps
    draws across frames), the caches' statistics on the frame. Returns the
    frame."""
    leaf_cache, border_cache, net_cache = context.leaf_cache, context.border_cache, context.net_cache
    # A play's endpoints are copies of its own, so what no program of this
    # frame drew from belongs to a play that is over.
    for key in leaf_cache.program_sources.keys() - context.program_used:
        del leaf_cache.program_sources[key]
    leaf_cache.finish_frame()
    if net_cache is not None:
        net_cache.finish_frame()
        frame.cache_stats.update(gpu_net_updates=net_cache.updates, retained_gpu_net_bytes=net_cache.nbytes)
    if coalesce:
        frame.draws = (coalescer or coalesce_draws)(frame.draws, border_cache=border_cache, kind=kind,
                                                    combine=combine, net_runs=context.net_runs)
    else:
        frame.draws = [coalesce_draws([draw], border_cache=border_cache)[0] for draw in frame.draws]
    border_cache.finish_frame()
    frame.cache_stats.update(gpu_border_source_updates=border_cache.source_updates,
                             gpu_border_assemblies=border_cache.assemblies,
                             gpu_border_retained_bytes=border_cache.nbytes, retained_bytes=border_cache.nbytes)
    return frame
