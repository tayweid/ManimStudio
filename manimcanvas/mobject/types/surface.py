from __future__ import annotations

import numpy as np

from manimcanvas.constants import BLUE_D
from manimcanvas.constants import GREY
from manimcanvas.constants import OUT
from manimcanvas.mobject.mobject import Mobject
from manimcanvas.utils import bezier_net
from manimcanvas.utils.bezier import integer_interpolate
from manimcanvas.utils.bezier import interpolate
from manimcanvas.utils.bezier import inverse_interpolate
from manimcanvas.utils.images import get_full_raster_image_path
from manimcanvas.utils.iterables import listify
from manimcanvas.utils.iterables import resize_preserving_order
from manimcanvas.utils.iterables import resize_with_interpolation
from manimcanvas.utils.simple_functions import clip
from manimcanvas.utils.space_ops import normalize_along_axis
from manimcanvas.utils.space_ops import cross

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable, Iterable, Sequence, Tuple

    from manimcanvas.camera.camera import Camera
    from manimcanvas.typing import ManimColor, Vect3, Vect3Array, Self


class Surface(Mobject):
    """A surface is a biquadratic Bézier net (docs/phase_b2_plan.md): its
    points are an odd-sized grid of control points, ``resolution`` names
    the net's density, and the surface is the net evaluated in two
    parameters. ``uv_func`` is sampled once at construction into the net
    that passes through every sample. The reference renderers draw the net
    evaluated on the CPU at two steps per patch, which is exactly the
    sample grid; the GPU evaluates it at screen density. A subclass that
    owns an explicit mesh (``VMobject3D``) sets ``net = False``. A surface
    with a hole in it, where the function has no number, is one too."""
    net: bool = True
    triangle_indices: np.ndarray | None = None
    render_primitive: int = 4
    shader_folder: str = "surface"
    data_dtype: np.dtype = np.dtype([
        ('point', np.float32, (3,)),
        ('d_normal_point', np.float32, (3,)),
        ('rgba', np.float32, (4,)),
    ])
    pointlike_data_keys = ['point', 'd_normal_point']

    def __init__(
        self,
        color: ManimColor = GREY,
        shading: Tuple[float, float, float] = (0.3, 0.2, 0.4),
        depth_test: bool = True,
        u_range: Tuple[float, float] = (0.0, 1.0),
        v_range: Tuple[float, float] = (0.0, 1.0),
        # Resolution counts number of points sampled, which for
        # each coordinate is one more than the the number of
        # rows/columns of approximating squares
        resolution: Tuple[int, int] = (101, 101),
        prefered_creation_axis: int = 1,
        # For du and dv steps.
        epsilon: float = 1e-3,
        # Step off the surface to a new point which will
        # be used to determine the normal direction
        normal_nudge: float = 1e-3,
        **kwargs
    ):
        # CE spells this Surface(func, u_range, v_range, resolution=32,
        # fill_color=..., fill_opacity=...): the function comes first
        # (here it is the uv_func method, ParametricSurface takes it as
        # an argument), a resolution is a count of pieces, and the fill
        # keywords are VMobject's. Accept that spelling, so an unmodified
        # CE scene builds the same surface; CE's stroke, checkerboard and
        # piece options describe its patchwork of squares and are dropped.
        self._ce_uv_func = None
        if callable(color):
            self._ce_uv_func = color
            color = kwargs.pop("fill_color", BLUE_D)
        else:
            kwargs.pop("fill_color", None)
        if "fill_opacity" in kwargs:
            kwargs["opacity"] = kwargs.pop("fill_opacity")
        for ce_only in ("checkerboard_colors", "stroke_color", "stroke_width",
                        "surface_piece_config", "should_make_jagged",
                        "pre_function_handle_to_anchor_scale_factor"):
            kwargs.pop(ce_only, None)
        if isinstance(resolution, int):
            resolution = (resolution + 1, resolution + 1)
        self.u_range = u_range
        self.v_range = v_range
        # The net's size: odd along each axis, at least three, so that a
        # requested (2, 2) is one patch (bezier_net.net_shape).
        self.resolution = bezier_net.net_shape(resolution) if self.net else tuple(resolution)
        self._grid_cache = None
        self.prefered_creation_axis = prefered_creation_axis
        self.epsilon = epsilon
        self.normal_nudge = normal_nudge

        super().__init__(
            **kwargs,
            color=color,
            shading=shading,
            depth_test=depth_test,
        )
        if self.net or self.triangle_indices is None:
            self.compute_triangle_indices()

    def uv_func(self, u: float, v: float) -> tuple[float, float, float]:
        # To be implemented in subclasses, or passed CE-style
        if self._ce_uv_func is not None:
            return self._ce_uv_func(u, v)
        return (u, v, 0.0)

    def _points_at(self, uv: np.ndarray, uv_func: Callable | None = None) -> Vect3Array:
        return np.array([(uv_func or self.uv_func)(u, v) for u, v in uv], dtype=float).reshape(-1, self.dim)

    def _sample(self, uv: np.ndarray) -> tuple[Vect3Array, Vect3Array]:
        """The points at the ``(n, 2)`` parameters ``uv``, and at each the
        cross product of a small step along u and one along v. A step from the
        end of a range leaves it, where the function need not go on: the
        product is then no number."""
        def beyond(u, v):
            try:
                return self.uv_func(u, v)
            except Exception:
                return np.full(self.dim, np.nan)

        points = self._points_at(uv)
        with np.errstate(all="ignore"):
            along_u, along_v = (
                self._points_at(uv + step, beyond) - points for step in self.epsilon * np.identity(2))
            return points, cross(along_u, along_v)

    @Mobject.affects_data
    def init_points(self):
        dim = self.dim
        nu, nv = self.resolution
        uv = np.stack(np.meshgrid(
            np.linspace(*self.u_range, nu),
            np.linspace(*self.v_range, nv),
            indexing="ij",
        ), axis=-1).reshape(-1, 2)
        points, crosses = self._sample(uv)
        if not np.isfinite(points).all():
            return self._init_up_to_the_hole(uv, points)

        # Where the surface closes to a point (a cone's tip, a disc's centre)
        # one of the steps goes nowhere, and past the end of a square root it
        # has no number: there is no normal. The row takes its own limit, the
        # normal just inside the surface: two steps in, so that a step back
        # stays inside, and three along v, off the diagonal, where a function
        # symmetric in u and v has none either.
        areas = np.linalg.norm(crosses, axis=1)
        bare = ~(areas > 1e-9 * np.nanmax(areas))
        if bare.any():
            inward = np.where(uv[bare] > (uv[0] + uv[-1]) / 2, -1, 1)
            crosses[bare] = self._sample(uv[bare] + self.epsilon * inward * (2, 3))[1]
        nudged = points + self.normal_nudge * normalize_along_axis(crosses, 1)
        if self.net and nu and nv:
            # The net whose patches pass through every sample, for the
            # points and for the nudged normal points alike.
            points = bezier_net.interpolating_net(points.reshape(nu, nv, dim)).reshape(-1, dim)
            nudged = bezier_net.interpolating_net(nudged.reshape(nu, nv, dim)).reshape(-1, dim)

        self.set_points(points)
        self.data['d_normal_point'] = nudged

    def _init_up_to_the_hole(self, uv: np.ndarray, points: Vect3Array) -> None:
        self.compute_triangle_indices()
        corners = uv
        uv, _, triangles, sources = _up_to_the_hole(self._points_at, uv, points, self.triangle_indices.reshape(-1, 3))
        self.net, self.triangle_indices = False, triangles.reshape(-1)
        points, crosses = self._sample(uv)

        # Steps from the edge lead into the hole. The limit again, from as far
        # inside as they are long, and else the normal of the triangles there.
        def bare():
            areas = np.linalg.norm(crosses, axis=1)
            return ~(areas > 1e-9 * np.nanmax(areas, initial=0))

        inward = normalize_along_axis(corners[sources] - uv, 1)
        edge = bare() & inward.any(axis=1)
        crosses[edge] = self._sample(uv[edge] + 3 * self.epsilon * inward[edge])[1]
        crosses[bare()] = _mesh_normals(points, triangles)[bare()]
        self.set_points(points)
        self.data['d_normal_point'] = points + self.normal_nudge * normalize_along_axis(crosses, 1)

    # The net, evaluated

    def get_net(self) -> np.ndarray:
        """The control net as ``(nu, nv, fields)`` float64, every data field
        flattened: points, normal points, colour or image coordinates."""
        nu, nv = self.resolution
        return self.data.view(np.float32).reshape(nu, nv, -1).astype(float)

    def _set_net(self, net: np.ndarray) -> None:
        """Replace the data with a net of the same fields, resizing."""
        nu, nv, fields = net.shape
        flat = np.ascontiguousarray(net.reshape(-1, fields).astype(np.float32))
        self.resize_points(nu * nv)
        self.data[:] = flat.view(self.data.dtype).reshape(-1)
        self.resolution = (nu, nv)
        self.compute_triangle_indices()
        self._grid_cache = None

    # The size: what the rows are read at. A net's is its resolution; an
    # explicit mesh's is its triangles. The rows alone do not say it.

    def _has_size_of(self, surface: Surface) -> bool:
        if (self.net != surface.net or self.resolution != surface.resolution
                or self.has_points() != surface.has_points()):
            return False
        return self.net or np.array_equal(self.triangle_indices, surface.triangle_indices)

    def _take_size(self, surface: Surface) -> None:
        self.net = surface.net
        self.resolution = surface.resolution
        # In the other's order, and a copy: sorting faces reorders in place.
        self.triangle_indices = surface.triangle_indices.copy()
        self._grid_cache = None

    @Mobject.affects_data
    def match_data(self, mobject: Mobject) -> Self:
        """Take over another surface's rows and the size they are read at:
        what become() and a Transform's landing do."""
        super().match_data(mobject)
        if isinstance(mobject, Surface):
            self._take_size(mobject)
        return self

    @Mobject.affects_data
    def match_points(self, mobject: Mobject) -> Self:
        super().match_points(mobject)
        if isinstance(mobject, Surface) and not self._has_size_of(mobject):
            self._take_size(mobject)
        return self

    def is_aligned_with(self, mobject: Mobject) -> bool:
        """As many rows are not enough: (9, 5) and (5, 9) have the same."""
        return ((not isinstance(mobject, Surface) or self._has_size_of(mobject))
                and super().is_aligned_with(mobject))

    def _interpolate_data(self, mobject1, mobject2, alpha, path_func, keys) -> None:
        # The blend has the endpoints' size. An updater can have rebuilt
        # this surface at another since they were aligned.
        if isinstance(mobject1, Surface) and not self._has_size_of(mobject1):
            self.match_data(mobject1)
        super()._interpolate_data(mobject1, mobject2, alpha, path_func, keys)

    def get_grid_data(self) -> np.ndarray:
        """The net evaluated at two steps per patch: a grid of the data
        dtype with the net's own shape, whose anchors and midpoints are the
        construction's samples. Cached per revision, since the renderers
        ask every frame."""
        if not self.net or not self.has_points():
            return self.data
        cache = self._grid_cache
        if cache is not None and cache[0] == self.revision and cache[1] is self.data:
            return cache[2]
        nu, nv = self.resolution
        grid = bezier_net.evaluate(self.get_net(), 2, 2)
        flat = np.ascontiguousarray(grid.reshape(nu * nv, -1).astype(np.float32))
        result = flat.view(self.data.dtype).reshape(-1)
        result.flags.writeable = False
        self._grid_cache = (self.revision, self.data, result)
        return result

    def get_grid_points(self) -> Vect3Array:
        return self.get_grid_data()['point']

    def get_grid_unit_normals(self) -> Vect3Array:
        grid = self.get_grid_data()
        return normalize_along_axis(grid['d_normal_point'] - grid['point'], 1)

    def get_grid_size(self) -> tuple[int, int]:
        """How many rows there are along u and along v, for what reads them so."""
        nu, nv = self.resolution
        if self.get_num_points() != nu * nv:
            raise ValueError("This surface has a hole in it, or is a flat shape cut into triangles: its points are in no grid. "
                             "uv_to_point, SurfaceMesh and TexturedSurface need one, from a function with a number everywhere.")
        return nu, nv

    def uv_to_point(self, u, v):
        alpha1 = clip(inverse_interpolate(*self.u_range[:2], u), 0, 1)
        alpha2 = clip(inverse_interpolate(*self.v_range[:2], v), 0, 1)
        if not self.net:
            nu, nv = self.get_grid_size()
            uv_grid = np.reshape(self.get_points(), (nu, nv, self.dim))
            scaled_u, scaled_v = alpha1 * (nu - 1), alpha2 * (nv - 1)
            u_int, v_int = int(scaled_u), int(scaled_v)
            a = uv_grid[u_int, v_int]
            b = uv_grid[u_int, min(v_int + 1, nv - 1)]
            c = uv_grid[min(u_int + 1, nu - 1), v_int]
            d = uv_grid[min(u_int + 1, nu - 1), min(v_int + 1, nv - 1)]
            return interpolate(interpolate(a, b, scaled_v % 1), interpolate(c, d, scaled_v % 1), scaled_u % 1)
        nu, nv = self.resolution
        return bezier_net.evaluate_at(self.get_points().reshape(nu, nv, self.dim), alpha1, alpha2)

    def align_family(self, mobject: Mobject, keep_points: bool = True) -> Self:
        """A member that only one of two surfaces has, as a cube has faces
        and a sphere none, grows out of the other's centre."""
        if isinstance(mobject, Surface):
            for mob, other in ((self, mobject), (mobject, self)):
                if other.submobjects and not mob.submobjects:
                    mob.add(*(_shrunk(member, mob) for member in other.submobjects))
        return super().align_family(mobject, keep_points)

    def invisible_copy(self) -> Self:
        return _shrunk(self, self)   # a transparent one would hide what is behind it

    def align_points(self, mobject: Mobject) -> Self:
        """Two nets are aligned by exact subdivision until their patch
        counts agree, as curves are, and two meshes by the finer one's
        triangles where they fit the other; neither surface moves. The rows
        of any other two have nothing to do with each other: one surface
        shrinks to the other's centre while the other grows out of its."""
        if not isinstance(mobject, Surface) or self.data.dtype != mobject.data.dtype:
            return super().align_points(mobject)
        if self._has_size_of(mobject):
            return self
        if not self.has_points():
            self._take_shrunk(mobject)
        elif not mobject.has_points():
            mobject._take_shrunk(self)
        elif self.net and mobject.net:
            mine, theirs = bezier_net.align(self.get_net(), mobject.get_net())
            for mob, net in ((self, mine), (mobject, theirs)):
                mob._set_net(net)
                mob.note_changed_data()
        elif self.net or mobject.net or not self._fit_triangles(mobject):
            grown = mobject._copy_alone()
            self.add(_shrunk(grown, self))
            mobject._take_shrunk(self)
            mobject.add(grown)
        return self

    def _take_shrunk(self, surface: Surface) -> None:
        shrunk = _shrunk(surface, self)
        self.match_data(shrunk)
        self.set_uniforms(shrunk.uniforms)

    def _fit_triangles(self, mesh: Surface) -> bool:
        """Read the coarser of two meshes at the finer one's triangles, its
        rows repeated to as many. Not where they cover another shape than its
        own did, as from one letter to another, nor where less is seen half
        way than of the two at half their size, as between outlines that run
        opposite ways round."""
        def area(points, triangles):
            a, b, c = points[triangles].astype(float).reshape(-1, 3, 3).swapaxes(0, 1)
            return np.linalg.norm(cross(b - a, c - a), axis=1).sum()

        coarse, fine = sorted((self, mesh), key=Mobject.get_num_points)
        rows = resize_preserving_order(coarse.data, len(fine.data))
        ends = rows['point'], fine.data['point']
        first, last, half_way = (area(points, fine.triangle_indices) for points in (*ends, sum(ends) / 2))
        if (not np.isclose(first, area(coarse.data['point'], coarse.triangle_indices), rtol=1e-3)
                or half_way < (first + last) / 4):
            return False
        coarse.set_data(rows)
        coarse._take_size(fine)
        coarse.note_changed_data()
        return True

    def _move_points(self, func: Callable[[np.ndarray], np.ndarray], matrix: np.ndarray | None, bends: bool) -> None:
        if bends and matrix is None and all(np.isfinite(self.data[key]).all() for key in self.pointlike_data_keys):
            return self._bend(func)
        normals = self._get_turned_normals(matrix) if matrix is not None else None
        super()._move_points(func, matrix, bends)
        if normals is not None:
            self.data['d_normal_point'] = self.data['point'] + normals

    def _bend(self, func: Callable[[np.ndarray], np.ndarray]) -> None:
        """Move the surface by a map that need not be linear. It takes the
        points of a net with it, not the control points, and a normal stays
        across the surface, on the side that the map puts its end."""
        nu, nv = self.resolution
        triangles = self.triangle_indices.reshape(-1, 3)

        def across(points):
            if self.net:
                return bezier_net.sample_normals(points.reshape(nu, nv, 3)).reshape(-1, 3)
            return _mesh_normals(points, triangles)

        points, nudged = (self.data[key].astype(float) for key in self.pointlike_data_keys)
        if self.net:
            points, nudged = (bezier_net.evaluate(net.reshape(nu, nv, 3), 2, 2).reshape(-1, 3) for net in (points, nudged))
        old_side = np.sign(np.sign((across(points) * (nudged - points)).sum(axis=1)).sum()) or 1
        room = np.spacing(np.float32(np.abs(points).max()))   # what a row can tell apart

        moved = np.array(func(points), dtype=float)
        if not np.isfinite(moved).all():
            rows, offsets = self.get_grid_data(), nudged - points
            points, moved, triangles, sources = _up_to_the_hole(func, points, moved, triangles)
            self.net, self.triangle_indices, self._grid_cache = False, triangles.reshape(-1), None
            self.set_data(rows[sources])
            nudged = points + offsets[sources]
            if not self.has_points():
                return
        with np.errstate(all="ignore"):
            normals = across(moved)
            sizes = np.linalg.norm(normals, axis=1)
            normals[~(sizes > 1e-6 * sizes.max())] = 0
            normals = normalize_along_axis(normals, 1)
            try:
                ends = ((func(nudged) - moved) * normals).sum(axis=1)
            except Exception:
                ends = np.zeros(len(points))   # the function need not go on off the surface
        told = np.abs(ends) > max(0.01 * self.normal_nudge, 4 * room)
        normals *= np.where(told, np.sign(ends), old_side)[:, np.newaxis]
        has_one, face = normals.any(axis=1), normals[sizes.argmax()]
        if not told.any() and has_one.any() and np.abs(normals[has_one] @ face).min() > 1 - 1e-6:
            normals[:] = _one_way(face)
        # Where the map folds to a point, as z² does at 0, there is none: the
        # limit, from the rows round it. What is all in one point keeps its own.
        while (bare := ~normals.any(axis=1)).any():
            around = np.zeros_like(normals)
            np.add.at(around, triangles, normals[triangles].sum(axis=1, keepdims=True))
            stuck = not around[bare].any()
            normals[bare] = normalize_along_axis((nudged - points if stuck else around)[bare], 1)
            if stuck:
                break

        nudged = moved + self.normal_nudge * normals
        if self.net:
            moved, nudged = (bezier_net.interpolating_net(rows.reshape(nu, nv, 3)).reshape(-1, 3) for rows in (moved, nudged))
        self.data['point'], self.data['d_normal_point'] = moved, nudged

    def _get_turned_normals(self, matrix: np.ndarray) -> np.ndarray | None:
        """The way from each point to its normal point once ``matrix`` has moved
        the surface, or None where it is right to move both as points: for a
        turn, a mirror, an even scale. Any other linear map turns a normal by
        the inverse of its transpose."""
        points = self.data['point'].astype(float)
        normals = self.data['d_normal_point'] - points
        if not (np.isfinite(normals).all() and np.isfinite(matrix).all()):
            return None   # a surface with a hole in it, which no net draws
        directions, factors, _ = np.linalg.svd(matrix)
        if factors[-1] <= 1e-6 * factors[0]:
            return self.normal_nudge * _one_way(directions[:, -1])
        inverse, tolerance = np.linalg.inv(matrix), 1e-6
        moved, turned = normals @ matrix.T, normals @ inverse

        rounding = np.spacing(np.abs(self.data['point']).max()) / factors[-1]
        if self.net and rounding > np.linalg.norm(turned, axis=1).mean() / 100:
            # Beside coordinates in the hundreds little is left of a normal,
            # as of a surface built in the units of the axes it is then
            # stretched into. The net still has them, and most rows still
            # know which side they are on.
            nu, nv = self.resolution
            normals_of_net = bezier_net.normals(points.reshape(nu, nv, 3)).reshape(-1, 3)
            side = np.sign(np.sign((normals_of_net * normals).sum(axis=1)).sum()) or 1
            turned, tolerance = side * normals_of_net @ inverse, 1e-2

        if np.allclose(normalize_along_axis(moved, 1), normalize_along_axis(turned, 1), rtol=0, atol=tolerance):
            return None
        # One factor for all, so that between the rows too the normals are the
        # turned ones; but none so short that rounding would lose it.
        lengths = np.linalg.norm(turned, axis=1, keepdims=True)
        lengths[lengths == 0] = 1
        return self.normal_nudge * turned * np.maximum(1 / lengths.max(), 0.01 / lengths)

    def compute_triangle_indices(self) -> np.ndarray:
        # TODO, if there is an event which changes
        # the resolution of the surface, make sure
        # this is called.
        nu, nv = self.resolution
        if nu == 0 or nv == 0:
            self.triangle_indices = np.zeros(0, dtype=int)
            return self.triangle_indices
        index_grid = np.arange(nu * nv).reshape((nu, nv))
        indices = np.zeros(6 * (nu - 1) * (nv - 1), dtype=int)
        indices[0::6] = index_grid[:-1, :-1].flatten()  # Top left
        indices[1::6] = index_grid[+1:, :-1].flatten()  # Bottom left
        indices[2::6] = index_grid[:-1, +1:].flatten()  # Top right
        indices[3::6] = index_grid[:-1, +1:].flatten()  # Top right
        indices[4::6] = index_grid[+1:, :-1].flatten()  # Bottom left
        indices[5::6] = index_grid[+1:, +1:].flatten()  # Bottom right
        self.triangle_indices = indices
        return self.triangle_indices

    def get_triangle_indices(self) -> np.ndarray:
        return self.triangle_indices

    def get_unit_normals(self) -> Vect3Array:
        # TOOD, I could try a more resiliant way to compute this using the neighboring grid values
        return normalize_along_axis(self.data['d_normal_point'] - self.data['point'], 1)

    @Mobject.affects_data
    def pointwise_become_partial(
        self,
        smobject: "Surface",
        a: float,
        b: float,
        axis: int | None = None
    ) -> Self:
        assert isinstance(smobject, Surface)
        if axis is None:
            axis = self.prefered_creation_axis
        whole = a <= 0 and b >= 1
        if not smobject.net and not (whole and self._has_size_of(smobject)):
            self.match_data(smobject)
            if not whole and self.has_points():
                self._cut_to_band(a, b)
                self.refresh_bounding_box()
            return self
        if whole:
            self.match_points(smobject)
            return self
        if not self._has_size_of(smobject):
            self.match_points(smobject)

        nu, nv = smobject.resolution
        for key in self.pointlike_data_keys:
            self.data[key][:] = self.get_partial_points_array(
                smobject.data[key], a, b,
                (nu, nv, 3),
                axis=axis
            )
        # Written through a view, which no box hears of.
        self.refresh_bounding_box()
        return self

    def _cut_to_band(self, a: float, b: float) -> None:
        """Keep the part of a mesh from ``a`` to ``b`` of the way along its
        longest side: the triangles have no order of their own to come in."""
        corners = self.triangle_indices.reshape(-1, 3)
        points = self.data['point'].astype(float)
        # A hair off that side, so that a face straight across has its turn too.
        ways = points @ np.roll([1, 1e-2, 3e-3], np.ptp(points, axis=0).argmax())
        corners = np.take_along_axis(corners, ways[corners].argsort(axis=1), axis=1)
        start, end = interpolate(ways.min(), ways.max(), np.array([a, b]))
        outside = np.maximum(start - ways[corners[:, 2]], ways[corners[:, 0]] - end)
        corners = corners[outside <= max(0, outside.min())]   # the nearest, between two letters
        low, middle, high = ways[corners].T
        one, two, three = self.data.view(np.float32).reshape(len(points), -1).astype(float)[corners].swapaxes(0, 1)

        def share(way, low, high):
            part = np.divide(way - low, high - low, out=np.zeros(len(way)), where=high > low)
            return np.clip(part, 0, 1)[:, np.newaxis]

        # Three lines across each triangle, at its corners or at the band's
        # ends, each from its long edge to the other two: a strip of four.
        strips = np.empty((len(corners), 6, one.shape[1]))
        for line, way in enumerate(np.clip((low, middle, high), start, end)):
            past = np.where((way < middle)[:, np.newaxis], share(way, low, middle), 1)
            strips[:, 2 * line] = one + (three - one) * share(way, low, high)
            strips[:, 2 * line + 1] = one + (two - one) * past + (three - two) * share(way, middle, high)
        self.resize_points(6 * len(corners))
        self.data.view(np.float32).reshape(len(self.data), -1)[:] = strips.reshape(len(self.data), -1)
        self.triangle_indices = (6 * np.arange(len(corners))[:, np.newaxis, np.newaxis]
                                 + np.arange(4)[:, np.newaxis] + np.arange(3)).reshape(-1)

    def get_partial_points_array(
        self,
        points: Vect3Array,
        a: float,
        b: float,
        resolution: Sequence[int],
        axis: int
    ) -> Vect3Array:
        if len(points) == 0:
            return points
        nu, nv = resolution[:2]
        points = points.reshape(resolution).copy()
        max_index = resolution[axis] - 1
        lower_index, lower_residue = integer_interpolate(0, max_index, a)
        upper_index, upper_residue = integer_interpolate(0, max_index, b)
        if axis == 0:
            points[:lower_index] = interpolate(
                points[lower_index],
                points[lower_index + 1],
                lower_residue
            )
            points[upper_index + 1:] = interpolate(
                points[upper_index],
                points[upper_index + 1],
                upper_residue
            )
        else:
            shape = (nu, 1, resolution[2])
            points[:, :lower_index] = interpolate(
                points[:, lower_index],
                points[:, lower_index + 1],
                lower_residue
            ).reshape(shape)
            points[:, upper_index + 1:] = interpolate(
                points[:, upper_index],
                points[:, upper_index + 1],
                upper_residue
            ).reshape(shape)
        return points.reshape((nu * nv, *resolution[2:]))

    @Mobject.affects_data
    def sort_faces_back_to_front(self, vect: Vect3 = OUT) -> Self:
        tri_is = self.triangle_indices
        points = self.get_grid_points() if self.net else self.get_points()

        dots = (points[tri_is[::3]] * vect).sum(1)
        indices = np.argsort(dots)
        for k in range(3):
            tri_is[k::3] = tri_is[k::3][indices]
        return self

    def always_sort_to_camera(self, camera: Camera) -> Self:
        def updater(surface: Surface):
            vect = camera.get_location() - surface.get_center()
            surface.sort_faces_back_to_front(vect)
        self.add_updater(updater)
        return self

    def get_shader_vert_indices(self) -> np.ndarray:
        return self.get_triangle_indices()

    def get_shader_data(self) -> np.ndarray:
        if not self.net:
            return super().get_shader_data()
        return self.get_grid_data()[self.get_triangle_indices()]


def _mesh_normals(points: Vect3Array, triangles: np.ndarray) -> Vect3Array:
    """At each point the sum of its triangles' normals, the larger counting for more."""
    normals, (a, b, c) = np.zeros_like(points), points[triangles].swapaxes(0, 1)
    np.add.at(normals, triangles, cross(b - a, c - a)[:, np.newaxis])
    return normals


def _up_to_the_hole(func: Callable, places: np.ndarray, points: Vect3Array, triangles: np.ndarray) -> tuple:
    """The part of a mesh where ``func`` has numbers. Its corners are at
    ``places`` and were taken to ``points``, not all of them finite; a
    triangle that only has some is cut where they end. Returns the places, the
    points and the triangles that are left, and for each the row it is from."""
    there = np.isfinite(points).all(axis=1)
    has = there[triangles]
    whole, cut, has = triangles[has.all(axis=1)], triangles[has.any(axis=1) & ~has.all(axis=1)], has[has.any(axis=1) & ~has.all(axis=1)]
    # From the corner that is alone on its side of the edge, inside or out.
    inside = has.sum(axis=1) == 1
    alone = (has == inside[:, np.newaxis]).argmax(axis=1)
    alone, after, before = np.take_along_axis(cut, (alone[:, np.newaxis] + np.arange(3)) % 3, axis=1).T
    sides = np.concatenate([np.stack([alone, after], axis=1), np.stack([alone, before], axis=1)])
    sides = np.where(there[sides[:, :1]], sides, sides[:, ::-1])   # each from in to out, and once
    sides, which = np.unique(sides, axis=0, return_inverse=True)
    first, second = len(points) + which.reshape(2, -1)

    start, way = places[sides[:, 0]], places[sides[:, 1]] - places[sides[:, 0]]
    reached, ends = np.zeros((len(sides), 1)), points[sides[:, 0]].copy()
    for halving in range(1, 17):
        tried = func(start + (reached + .5 ** halving) * way)
        found = np.isfinite(tried).all(axis=1)
        ends[found] = tried[found]
        reached[found] += .5 ** halving
        if halving == 8:
            half_way = ends.copy()
    # Towards a pole there is no end to come to: up to the last corner there.
    endless = np.linalg.norm(ends - half_way, axis=1) > np.linalg.norm(half_way - points[sides[:, 0]], axis=1) / 2
    ends[endless], reached[endless] = points[sides[endless, 0]], 0

    triangles = np.concatenate([
        whole, np.stack([alone, first, second], axis=1)[inside],
        np.stack([first, after, before], axis=1)[~inside], np.stack([first, before, second], axis=1)[~inside]])
    used, triangles = np.unique(triangles, return_inverse=True)
    places, points = np.concatenate([places, start + reached * way]), np.concatenate([points, ends])
    sources = np.concatenate([np.arange(len(there)), sides[:, 0]])
    return places[used], points[used], triangles.reshape(-1, 3), sources[used]


def _one_way(face: Vect3) -> Vect3:
    """Which way a surface that was pressed flat faces. The two sides of a
    sphere are then in one place, and show through each other unless both face
    the same way."""
    return face * np.sign(face[np.abs(face).argmax()])


def _shrunk(mobject: Mobject, place: Mobject) -> Mobject:
    """A copy with every point at ``place``'s centre, in ``place``'s colour."""
    center, drawn = place.get_center(), place.family_members_with_points()
    copy = mobject.copy().clear_updaters()
    copy.apply_points_function(lambda points: np.broadcast_to(center, points.shape), about_edge=None)
    if drawn and "rgba" in drawn[0].data.dtype.names:
        copy.set_color(drawn[0].get_color())
    return copy


class ParametricSurface(Surface):
    def __init__(
        self,
        uv_func: Callable[[float, float], Iterable[float]],
        u_range: tuple[float, float] = (0, 1),
        v_range: tuple[float, float] = (0, 1),
        **kwargs
    ):
        self.passed_uv_func = uv_func
        super().__init__(u_range=u_range, v_range=v_range, **kwargs)

    def uv_func(self, u, v):
        return self.passed_uv_func(u, v)


class SGroup(Surface):
    def __init__(
        self,
        *parametric_surfaces: Surface,
        **kwargs
    ):
        super().__init__(resolution=(0, 0), **kwargs)
        self.add(*parametric_surfaces)

    def init_points(self):
        pass  # Needed?


class TexturedSurface(Surface):
    shader_folder: str = "textured_surface"
    data_dtype: Sequence[Tuple[str, type, Tuple[int]]] = [
        ('point', np.float32, (3,)),
        ('d_normal_point', np.float32, (3,)),
        ('im_coords', np.float32, (2,)),
        ('opacity', np.float32, (1,)),
    ]

    def __init__(
        self,
        uv_surface: Surface,
        image_file: str,
        dark_image_file: str | None = None,
        **kwargs
    ):
        if not isinstance(uv_surface, Surface):
            raise Exception("uv_surface must be of type Surface")
        # Set texture information
        if dark_image_file is None:
            dark_image_file = image_file
            self.num_textures = 1
        else:
            self.num_textures = 2

        texture_paths = {
            "LightTexture": get_full_raster_image_path(image_file),
            "DarkTexture": get_full_raster_image_path(dark_image_file),
        }

        self.uv_surface = uv_surface
        self.uv_func = uv_surface.uv_func
        self.u_range: Tuple[float, float] = uv_surface.u_range
        self.v_range: Tuple[float, float] = uv_surface.v_range
        self.resolution: Tuple[int, int] = uv_surface.resolution
        super().__init__(
            texture_paths=texture_paths,
            shading=tuple(uv_surface.shading),
            **kwargs
        )

    @Mobject.affects_data
    def init_points(self):
        surf = self.uv_surface
        nu, nv = surf.get_grid_size()
        self.resize_points(surf.get_num_points())
        self.resolution = surf.resolution
        self.data['point'][:] = surf.data['point']
        self.data['d_normal_point'][:] = surf.data['d_normal_point']
        self.data['opacity'][:, 0] = surf.data["rgba"][:, 3]
        self.data["im_coords"] = np.array([
            [u, v]
            for u in np.linspace(0, 1, nu)
            for v in np.linspace(1, 0, nv)  # Reverse y-direction
        ])

    def init_uniforms(self):
        super().init_uniforms()
        self.uniforms["num_textures"] = self.num_textures

    @Mobject.affects_data
    def set_opacity(self, opacity: float | Iterable[float], recurse=True) -> Self:
        op_arr = np.array(listify(opacity))
        self.data["opacity"][:, 0] = resize_with_interpolation(op_arr, len(self.data))
        return self

    def set_color(
        self,
        color: ManimColor | Iterable[ManimColor] | None,
        opacity: float | Iterable[float] | None = None,
        recurse: bool = True
    ) -> Self:
        if opacity is not None:
            self.set_opacity(opacity)
        return self

    def pointwise_become_partial(
        self,
        tsmobject: "TexturedSurface",
        a: float,
        b: float,
        axis: int = 1
    ) -> Self:
        super().pointwise_become_partial(tsmobject, a, b, axis)
        im_coords = self.data["im_coords"]
        im_coords[:] = tsmobject.data["im_coords"]
        if a <= 0 and b >= 1:
            return self
        nu, nv = tsmobject.resolution
        im_coords[:] = self.get_partial_points_array(
            im_coords, a, b, (nu, nv, 2), axis
        )
        return self
