"""Surfaces as control nets (docs/phase_b2_plan.md): construction, the CPU
grid the reference renderers draw, a normal on every row, alignment, one
surface made into another of another size, and what stays untouched."""

import itertools
import math
import os
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np
from PIL import Image

from manimcanvas.animation.creation import ShowCreation
from manimcanvas.animation.fading import FadeIn, FadeOut
from manimcanvas.animation.movement import Homotopy
from manimcanvas.animation.transform import ApplyMatrix, Restore, Transform
from manimcanvas.constants import BLUE, DOWN, LEFT, ORANGE, ORIGIN, OUT, PI, RED, RIGHT, TAU, UP
from manimcanvas.mobject.coordinate_systems import ThreeDAxes
from manimcanvas.mobject.geometry import Circle, Square
from manimcanvas.mobject.mobject import Group
from manimcanvas.mobject import three_dimensions
from manimcanvas.mobject.mobject_update_utils import always_redraw
from manimcanvas.mobject.three_dimensions import (
    Cone, Cube, Cylinder, Disk3D, Line3D, Sphere, Square3D, SurfaceMesh, Torus, VCube)
from manimcanvas.mobject.types.dot_cloud import DotCloud
from manimcanvas.mobject.types.image_mobject import ImageMobject
from manimcanvas.mobject.types.surface import ParametricSurface, SGroup, Surface, TexturedSurface
from manimcanvas.mobject.types.vectorized_mobject import VGroup, VMobject
from manimcanvas.mobject.types.vmobject_3d import Circle3D, Text, VMobject3D
from manimcanvas.utils import bezier_net
from manimcanvas.utils.rate_functions import there_and_back
from manimcanvas.utils.space_ops import rotation_matrix
from manimcanvas.web.geometry import GeometryCache, parse_geometry_message, serialize_scene
from tests.renderer_fixtures import build_scene
from tests.surface_fixtures import image_path


def sampled(surface):
    """What today's construction produced: uv_func on the resolution grid."""
    nu, nv = surface.resolution
    return np.array([surface.uv_func(u, v) for u in np.linspace(*surface.u_range, nu)
                     for v in np.linspace(*surface.v_range, nv)], dtype=float)


class NetConstruction(unittest.TestCase):
    def test_resolution_is_the_net_size_and_the_grid_is_the_sample_grid(self):
        sphere = Sphere(radius=1.4)
        self.assertEqual(sphere.resolution, (101, 51))
        self.assertEqual(sphere.get_num_points(), 101 * 51)
        # The reference renderers draw the net evaluated at two steps per
        # patch: exactly the samples the construction took, so their
        # pixels are unchanged.
        np.testing.assert_allclose(sphere.get_grid_points(), sampled(sphere), atol=2e-6)
        np.testing.assert_allclose(sphere.get_shader_data()["point"],
                                   sampled(sphere)[sphere.get_triangle_indices()], atol=2e-6)
        # The handles of the net lie off the sphere; the surface lies on it.
        radii = np.linalg.norm(sphere.get_points(), axis=1)
        self.assertGreater(radii.max(), 1.4 + 1e-3)
        grid = bezier_net.evaluate(sphere.get_points().reshape(101, 51, 3), 6, 6)
        self.assertLess(np.abs(np.linalg.norm(grid, axis=-1) - 1.4).max(), 1e-3)

    def test_even_resolutions_round_up_to_one_patch(self):
        square = Square3D(side_length=2)
        self.assertEqual(square.resolution, (3, 3))
        self.assertEqual(square.get_num_points(), 9)
        np.testing.assert_allclose(square.get_grid_points()[:, 2], 0, atol=1e-12)
        self.assertEqual(len(square.get_triangle_indices()), 6 * 4)
        plane = Surface(u_range=(-1, 1), v_range=(-1, 1), resolution=(2, 2))
        self.assertEqual(plane.resolution, (3, 3))

    def test_uv_to_point_is_exact_on_the_samples_and_smooth_between(self):
        surface = ParametricSurface(lambda u, v: [u, v, u * u + v], u_range=(0, 2), v_range=(0, 1),
                                    resolution=(5, 5))
        np.testing.assert_allclose(surface.uv_to_point(1.0, 0.5), [1, .5, 1.5], atol=1e-12)
        np.testing.assert_allclose(surface.uv_to_point(2.0, 1.0), [2, 1, 5], atol=1e-12)
        # u² is quadratic: the net reproduces it everywhere, not only at samples.
        np.testing.assert_allclose(surface.uv_to_point(1.3, .2), [1.3, .2, 1.3 ** 2 + .2], atol=1e-12)

    def test_grid_cache_follows_the_revision(self):
        sphere = Sphere(resolution=(9, 5))
        before = sphere.get_grid_points().copy()
        self.assertIs(sphere.get_grid_data(), sphere.get_grid_data())
        sphere.shift(RIGHT)
        after = sphere.get_grid_points()
        np.testing.assert_allclose(after - before, np.broadcast_to([1, 0, 0], after.shape), atol=1e-6)
        self.assertFalse(after.flags.writeable)

    def test_surface_mesh_lines_lie_on_the_surface(self):
        mesh = SurfaceMesh(Sphere(radius=2), resolution=(5, 3))
        for line in mesh.submobjects:
            radii = np.linalg.norm(line.get_points(), axis=1)
            self.assertLess(np.abs(radii - 2).max(), 0.03)

    def test_textured_surface_carries_image_coordinates_per_control_point(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "t.png")
            Image.new("RGBA", (4, 4), (255, 0, 0, 255)).save(path)
            textured = TexturedSurface(Sphere(resolution=(9, 5)), path)
            self.assertEqual(textured.resolution, (9, 5))
            grid = textured.get_shader_data()
            self.assertEqual(grid.dtype.names, ("point", "d_normal_point", "im_coords", "opacity"))
            self.assertLessEqual(grid["im_coords"].max(), 1.0)
            self.assertGreaterEqual(grid["im_coords"].min(), 0.0)

    def test_vmobject3d_keeps_its_explicit_mesh(self):
        path = VMobject(fill_opacity=.5).set_points_as_corners(
            [[-1, -1, 0], [1, -1, 0], [1, 1, 1], [-1, 1, 0], [-1, -1, 0]])
        surface = VMobject3D(path, resolution=12)
        self.assertFalse(surface.net)
        np.testing.assert_array_equal(surface.get_shader_data()["point"],
                                      surface.get_points()[surface.get_triangle_indices()])


def around(radius_and_height, start=0, end=1, **kwargs):
    """A curve turned about the z axis, sampled in polar coordinates."""
    def uv_func(s, angle):
        radius, height = radius_and_height(s)
        return [radius * np.cos(angle), radius * np.sin(angle), height]
    return ParametricSurface(uv_func, u_range=(start, end), v_range=(0, TAU), resolution=(21, 41), **kwargs)


def bowl(**kwargs):
    return around(lambda r: (r, r * r), **kwargs)


def sphere_by_height():
    """A step past either pole is the square root of a negative number."""
    return around(lambda z: (np.sqrt(1 - z * z), z), start=-1)


# Surfaces that close up to a point, each with its true normal at (u, v).
CLOSED_UP = {
    "a tip, another normal on every side": (lambda: Cone(height=1), lambda u, v: (np.cos(u), np.sin(u), 1)),
    "the centre of a disc": (Disk3D, lambda u, v: (0, 0, 1)),
    "the pole of a bowl": (bowl, lambda r, t: (-2 * r * np.cos(t), -2 * r * np.sin(t), 1)),
    "a bowl from its rim in": (lambda: bowl(start=1, end=0), lambda r, t: (-2 * r * np.cos(t), -2 * r * np.sin(t), 1)),
    # Pi to eleven digits is a hair past the pole, where the product is tiny
    # and points into the sphere.
    "both poles, one typed by hand": (lambda: Sphere(v_range=(0, 3.14159265359), true_normals=False),
                                      Sphere(resolution=(3, 3)).uv_func),
    "both poles, a step past them no number": (
        sphere_by_height, lambda z, t: (-np.sqrt(1 - z * z) * np.cos(t), -np.sqrt(1 - z * z) * np.sin(t), -z)),
    "the pole of a dome, a step past its rim an error": (
        lambda: around(lambda r: (r, math.sqrt(1 - r * r))),
        lambda r, t: (r * np.cos(t), r * np.sin(t), np.sqrt(1 - r * r))),
}


def degrees_off(normals, true):
    """The angle between unit normals and the true ones, in the worst row."""
    cosines = (normals * true).sum(axis=1) / np.linalg.norm(true, axis=1)
    return np.degrees(np.arccos(np.clip(cosines, -1, 1).min()))


class EveryRowHasANormal(unittest.TestCase):
    """A normal is a small step along u crossed with one along v. Where a
    surface closes up to a point one of them goes nowhere, and a row left
    without a normal is lit white."""

    def assert_has_normals(self, surface):
        for rows in (surface.data, surface.get_grid_data()):
            length = np.linalg.norm(rows["d_normal_point"].astype(float) - rows["point"], axis=1)
            self.assertTrue(np.all(np.isfinite(length) & (length > 0)))

    def test_on_every_stock_surface(self):
        stock = [shape for shape in vars(three_dimensions).values() if isinstance(shape, type)
                 and issubclass(shape, Surface) and shape.__module__ == three_dimensions.__name__]
        self.assertIn(Cone, stock)
        for shape in stock:
            whole = shape(LEFT, RIGHT) if shape is Line3D else shape()
            for surface in whole.family_members_with_points():
                with self.subTest(shape.__name__):
                    self.assert_has_normals(surface)

    def test_on_a_scenes_own_surfaces(self):
        for name, (build, _) in CLOSED_UP.items():
            with self.subTest(name):
                self.assert_has_normals(build())
        with self.subTest("a fold, where the two steps are one"):
            self.assert_has_normals(ParametricSurface(lambda u, v: [u + v, u * v, 0], resolution=(21, 21)))

    def test_it_is_the_limit_at_that_row(self):
        for name, (build, true_normal) in CLOSED_UP.items():
            with self.subTest(name):
                surface = build()
                nu, nv = surface.resolution
                true = np.array([true_normal(u, v) for u in np.linspace(*surface.u_range, nu)
                                 for v in np.linspace(*surface.v_range, nv)], dtype=float)
                self.assertLess(degrees_off(surface.get_grid_unit_normals(), true), 5)

    def test_a_function_need_not_go_on_past_its_range(self):
        def bounded(u, v):
            if u > 1 or v > 1:
                raise IndexError("no such place")
            return [u, v, u * v]

        np.testing.assert_allclose(ParametricSurface(bounded, resolution=(5, 5)).get_grid_unit_normals(),
                                   ParametricSurface(lambda u, v: [u, v, u * v], resolution=(5, 5)).get_grid_unit_normals(),
                                   atol=.01)
        with warnings.catch_warnings(record=True) as shown:
            warnings.simplefilter("always")
            sphere_by_height()   # whose steps are the only roots to have no value
        self.assertEqual(shown, [])
        with self.assertRaises(ZeroDivisionError):   # within the range the error is the scene's own
            ParametricSurface(lambda u, v: [u, v, 1 / float(u - .5)], resolution=(5, 5))


SHEAR = np.array([[1, 1, 0], [0, 1, .5], [0, 0, 1]])
# Linear maps that stretch, and what moves a surface by each.
UNEVEN = {
    "stretched": (np.diag([1, 1, 3]), lambda surface: surface.stretch(3, 2, about_point=ORIGIN)),
    "squashed, in a group": (np.diag([.2, 1, 1]), lambda surface: Group(Group(surface)).stretch(.2, 0, about_point=ORIGIN)),
    "stretched and mirrored": (np.diag([1, -2, 1]), lambda surface: surface.stretch(-2, 1, about_point=ORIGIN)),
    "scaled by three factors": (np.diag([1.5, .3, .5]), lambda surface: surface.scale([1.5, .3, .5], about_point=ORIGIN)),
    "sheared": (SHEAR, lambda surface: surface.apply_matrix(SHEAR)),
    "sheared in a play": (SHEAR, lambda surface: play(ApplyMatrix(SHEAR, surface))),
}


class NormalsGoWithTheSurface(unittest.TestCase):
    """A normal is kept as a point a hair off the surface, which does not
    always go where the surface's own points go."""

    def assert_as_built(self, surface, matrix, uv_func):
        """``surface`` is, and is lit as, the one built where ``matrix`` puts
        ``uv_func``'s."""
        built = ParametricSurface(lambda u, v: matrix @ uv_func(u, v), u_range=surface.u_range,
                                  v_range=surface.v_range, resolution=surface.resolution)
        np.testing.assert_allclose(surface.get_grid_points(), built.get_grid_points(), rtol=1e-6, atol=1e-5)
        # A mirror puts u and v, and so the side the built one faces, the other way round.
        true = built.get_grid_unit_normals() * np.sign(np.linalg.det(matrix))
        self.assertLess(degrees_off(surface.get_grid_unit_normals(), true), 1.5)

    def test_through_a_creation(self):
        """The rows past the growing edge wait on it, and are lit as it is."""
        for whole, outward in ((Sphere(), (1, 1, 1)), (Cylinder(), (1, 1, 0))):
            for axis, share in itertools.product((0, 1), (.1, .55)):
                with self.subTest(type(whole).__name__, axis=axis, share=share):
                    part = whole.copy()
                    part.pointwise_become_partial(whole, 0, share, axis=axis)
                    self.assertLess(degrees_off(part.get_unit_normals(), part.get_points() * outward), 2)

    def test_under_a_map_that_stretches(self):
        shapes = {"sphere": lambda: Sphere(resolution=(21, 11)), "torus": lambda: Torus(resolution=(13, 9)), "bowl": bowl}
        for (name, (matrix, move)), (shape, build) in itertools.product(UNEVEN.items(), shapes.items()):
            with self.subTest(name, shape=shape):
                surface = build()
                move(surface)
                self.assert_as_built(surface, matrix, surface.uv_func)
        with self.subTest("a cone, stretched to its height as it is built"):
            cone = Cone(height=3).shift(OUT)   # from halfway up its first height to its base
            self.assert_as_built(cone, np.diag([1, 1, 3]), cone.uv_func)

    def test_under_a_map_that_bends(self):
        plane = lambda: ParametricSurface(lambda u, v: [u, v, 0], (-1, 1), (-1, 1), resolution=(41, 41))
        square = lambda p: [p[0] ** 2 - p[1] ** 2, 2 * p[0] * p[1], p[2]]   # z², which has no normal at 0 of its own
        for name, build, bend, turned in (
                ("a plane into waves", plane, lambda p: [p[0], p[1], math.sin(2 * p[0]) * math.cos(p[1])], 1),
                ("a plane into steep ones", plane, lambda p: [p[0], p[1], 8 * math.sin(p[0])], 1),
                ("a plane round a ball", plane, lambda p: np.exp(p[2]) * np.array(
                    [math.cos(p[0]) * math.cos(p[1]), math.sin(p[0]) * math.cos(p[1]), math.sin(p[1])]), 1),
                ("a plane, squared", plane, square, 1),
                ("a plane, its mirror image squared", plane, lambda p: square(p * (1, -1, 1)), -1),
                ("a ball, swelling", Sphere, lambda p: p * (1 + .3 * math.sin(3 * p[2])), 1),
                ("a ring, twisted", Torus, lambda p: rotation_matrix(p[2], OUT) @ p, 1)):
            with self.subTest(name):
                surface = build()
                built = ParametricSurface(lambda u, v: bend(np.array(surface.uv_func(u, v), dtype=float)),
                                          surface.u_range, surface.v_range, resolution=surface.resolution)
                surface.apply_function(bend)
                np.testing.assert_allclose(surface.get_grid_points(), built.get_grid_points(), rtol=1e-6, atol=1e-5)
                self.assertLess(degrees_off(surface.get_grid_unit_normals(), turned * built.get_grid_unit_normals()), 1.5)
        with self.subTest("in a play"):
            surface = plane()
            play(Homotopy(lambda x, y, z, t: [x, y, t * x * x], surface))
            points = surface.get_grid_points()
            self.assertLess(degrees_off(surface.get_grid_unit_normals(), points * (-2, 0, 0) + OUT), 1.5)
        with self.subTest("a flat mesh"):
            disc = Circle3D().apply_function(lambda p: [p[0], p[1], p[0] ** 3])
            self.assertTrue(np.all(disc.get_unit_normals()[:, 2] > .2))
            self.assertGreater(degrees_off(disc.get_unit_normals(), np.tile(OUT, (len(disc.data), 1))), 50)
        with self.subTest("by a function that ends at the surface"):
            half = lambda p: [p[0], p[1], math.sqrt(1.0001 - (p * p).sum())]   # no root beside the rim
            disc = around(lambda r: (r, 0)).apply_function(half)
            np.testing.assert_allclose(np.linalg.norm(disc.get_grid_unit_normals(), axis=1), 1, atol=1e-5)

    def test_built_in_the_units_of_its_axes(self):
        """Next to coordinates in the thousands a row has no room for a normal."""
        size = dict(u_range=(0, 100), v_range=(0, 100), resolution=(41, 41))
        for top, side in itertools.product((1, 1000, 1e6), (1, -1)):
            hills = ParametricSurface(lambda u, v: [u, v, top * math.sin(u / 20) * math.cos(v / 25)], **size)
            dome = around(lambda r: (r, top - top * (r / 100) ** 2), end=100)
            for name, surface in (("hills", hills), ("a dome, closed at its top", dome)):
                with self.subTest(name, top=top, side=side):
                    factors = np.array([side * .06, .06, 3 / top])
                    for dim, factor in enumerate(factors):
                        surface.stretch(factor, dim, about_point=ORIGIN)
                    self.assert_as_built(surface, np.diag(factors), surface.uv_func)
        axes = ThreeDAxes((0, 100, 20), (0, 100, 20), (0, 1000, 200), width=6, height=6, depth=3)
        surface = axes.get_parametric_surface(lambda u, v: [u, v, u * v / 10], **size).shift(-axes.get_origin())
        self.assert_as_built(surface, np.diag([axis.get_unit_size() for axis in axes.get_axes()]), surface.uv_func)

    def test_pressed_flat_it_faces_one_way(self):
        """Either half of the sphere shows through the other."""
        onto_a_wall = [[0, 0, 0], [1, 1, 0], [0, 0, 1]]
        for name, press, side in (("stretched", lambda surface: surface.stretch(0, 2), OUT),
                                  ("scaled", lambda surface: surface.scale([1, 1, 0]), OUT),
                                  ("projected", lambda surface: surface.apply_matrix(onto_a_wall), RIGHT),
                                  ("mapped", lambda surface: surface.apply_function(lambda p: p * (1, 1, 0)), OUT)):
            for surface in (Sphere(resolution=(21, 11)), Cube(), Torus(resolution=(9, 9)), Circle3D()):
                with self.subTest(name, surface=type(surface).__name__):
                    for part in press(surface).family_members_with_points():
                        if name == "mapped" and not np.ptp(part.get_points()[:, :2], axis=0).all():
                            continue   # a side of the box, which is a line now
                        np.testing.assert_allclose(part.get_unit_normals(), np.tile(side, (len(part.data), 1)), atol=1e-6)
        with self.subTest("all but flat, where its rim faces out"):
            sphere = Sphere(resolution=(21, 11)).stretch(1e-5, 2)
            self.assertLess(degrees_off(sphere.get_grid_unit_normals(), sphere.get_grid_points() * (1, 1, 1e10)), 1.5)

    def test_many_stretches_wear_nothing_out(self):
        sphere = Sphere(resolution=(21, 11))
        for frame in range(400):
            sphere.stretch((1.05, 1 / 1.05)[frame % 2], 2)
        self.assert_as_built(sphere, np.identity(3), sphere.uv_func)
        for dim in range(3):
            sphere.stretch(30, dim)
        self.assert_as_built(sphere, 30 * np.identity(3), sphere.uv_func)

    def assert_moved_as_points(self, build, matrix):
        moved = build().apply_matrix(matrix)
        both = build().apply_points_function(lambda points: np.dot(points, matrix.T), about_point=ORIGIN)
        for part, other in zip(moved.get_family(), both.get_family()):
            self.assertEqual(part.data.tobytes(), other.data.tobytes())

    def test_where_it_is_right_to_move_both_as_points_nothing_else_is_done(self):
        turn = rotation_matrix(1, [1, 2, 3])
        for name, build, matrix in (
                ("turned", Sphere, turn), ("mirrored", Sphere, np.diag([-1, 1, 1])), ("evenly scaled", Torus, 2 * turn),
                ("a cylinder along its axis", Cylinder, np.diag([1, 1, 3])), ("a box along its edges", Cube, np.diag([1.5, .3, .1])),
                ("a disc in its plane", Disk3D, np.array([[2, 1, 0], [0, 1, 0], [0, 0, 1]]))):
            with self.subTest(name):
                self.assert_moved_as_points(build, matrix)

    def test_a_factor_that_is_no_number_does_not_stop_it(self):
        self.assert_moved_as_points(Sphere, np.diag([1, 1, math.nan]))

    def test_a_flat_mesh_is_lit_as_the_path_it_fills(self):
        stood_up = VMobject3D(Circle().rotate(PI / 2, RIGHT))
        with patch("manimcanvas.mobject.types.vmobject_3d.earclip_triangulation", side_effect=RuntimeError):
            fan = Circle3D()
        for name, mesh, normal in (("off centre", Circle3D(arc_center=[5, 0, 0]), OUT), ("text", Text("Rag"), OUT),
                                   ("stood up", stood_up, (0, -1, 0)), ("clockwise", VMobject3D(Circle().reverse_points()), -OUT),
                                   ("by the fallback", fan, OUT)):
            with self.subTest(name):
                np.testing.assert_allclose(mesh.get_unit_normals(), np.tile(normal, (len(mesh.data), 1)), atol=1e-3)


class SurfaceWithAHole(unittest.TestCase):
    """Where the function has no number there is no surface. No net has a hole,
    so it is a mesh, up to the edge of where there are numbers."""

    def over_a_square(self, height, resolution=(41, 41)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # of numpy's, about the hole
            return ParametricSurface(lambda u, v: [u, v, height(np.float64(u), np.float64(v))],
                                     (-1.2, 1.2), (-1.2, 1.2), resolution=resolution)

    def dome(self):
        return self.over_a_square(lambda x, y: np.sqrt(1 - x * x - y * y))

    def test_it_ends_where_the_numbers_do(self):
        flat = ParametricSurface(lambda u, v: [u, v, 0], (-1.2, 1.2), (-1.2, 1.2), resolution=(41, 41))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bent = flat.apply_function(lambda p: [p[0], p[1], np.sqrt(1 - p[0] ** 2 - p[1] ** 2)])
        for name, dome in (("built so", self.dome()), ("bent so", bent)):
            with self.subTest(name):
                points = dome.get_points().astype(float)
                self.assertAlmostEqual(area(dome), TAU, delta=.02)
                np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1, atol=1e-6)
                self.assertLess(points[:, 2].min(), .01)
                self.assertLess(degrees_off(dome.get_unit_normals(), points), 25)   # at its edge, where it is upright
                self.assertLess(degrees_off(*(rows[points[:, 2] > .5] for rows in (dome.get_unit_normals(), points))), 1.5)
        hole = self.over_a_square(lambda x, y: np.where(x * x + y * y > .25, 0, np.nan))
        self.assertAlmostEqual(area(hole), 2.4 ** 2 - PI / 4, delta=.005)
        np.testing.assert_allclose(hole.get_unit_normals(), np.tile(OUT, (len(hole.data), 1)), atol=1e-3)

    def test_a_single_point_without_a_number(self):
        with self.subTest("that has a limit: the hole closes"):
            hat = self.over_a_square(lambda x, y: np.sin(8 * np.hypot(x, y)) / (8 * np.hypot(x, y)))
            self.assertAlmostEqual(hat.get_points()[:, 2].max(), 1, places=5)
        with self.subTest("a pole: no spike towards it"):
            size = 2.4 / 40
            self.assertAlmostEqual(self.over_a_square(lambda x, y: 1 / (x * x + y * y)).get_points()[:, 2].max() * size ** 2, 1, places=4)

    def test_in_plays(self):
        for name, animate in (("revealed", ShowCreation), ("faded in", FadeIn), ("into a ball", lambda dome: Transform(dome, Sphere())),
                              ("stretched", lambda dome: ApplyMatrix(np.diag([1, 1, 2]), dome))):
            with self.subTest(name):
                self.assertTrue(np.isfinite(play(animate(self.dome())).get_all_points()).all())
        ball = play(Transform(Sphere(), self.dome()))
        self.assertAlmostEqual(area(ball), area(self.dome()), places=4)
        nothing = self.over_a_square(lambda x, y: np.nan)
        self.assertFalse(play(FadeIn(nothing)).has_points())

    def test_what_needs_a_grid_says_so(self):
        for read in (SurfaceMesh, lambda dome: TexturedSurface(dome, image_path()), lambda dome: dome.uv_to_point(0, 0)):
            with self.assertRaisesRegex(ValueError, "has a hole in it"):
                read(self.dome())


class NetAlignment(unittest.TestCase):
    def test_transform_alignment_subdivides_without_moving_either_surface(self):
        coarse, fine = Sphere(radius=1, resolution=(9, 5)), Torus()
        # The coarse sphere's true deviation, from a dense evaluation.
        worst = np.abs(np.linalg.norm(bezier_net.evaluate(coarse.get_net(), 40, 40)[..., :3], axis=-1) - 1).max()
        coarse.align_points(fine)
        self.assertEqual(coarse.resolution, fine.resolution)
        self.assertEqual(coarse.get_num_points(), fine.get_num_points())
        # The subdivided coarse sphere is still the coarse sphere: no
        # evaluated point is further from the unit sphere than it could be.
        radii = np.linalg.norm(bezier_net.evaluate(coarse.get_net(), 4, 4)[..., :3], axis=-1)
        self.assertLessEqual(np.abs(radii - 1).max(), worst + 1e-4)  # two samplings of one surface
        self.assertGreater(worst, 0.01, "a four-by-two patch sphere is visibly approximate")
        self.assertEqual(len(coarse.get_triangle_indices()), len(fine.get_triangle_indices()))
        # And a blend is now a blend of control points of equal count.
        coarse.interpolate(coarse.copy(), fine, 0.5)
        self.assertEqual(coarse.get_num_points(), fine.get_num_points())


def textured(surface):
    return TexturedSurface(surface, image_path())


# Two surfaces of different sizes each, to make either into the other.
UNLIKE_SIZES = {
    # The three reported, at the sizes they are built with: the sphere has
    # rows the cylinder and the cone lack, and the torus rows the sphere lacks.
    "sphere and cylinder": lambda: (Sphere(), Cylinder(color=RED)),
    "sphere and cone": lambda: (Sphere(), Cone(color=RED)),
    "torus and sphere": lambda: (Torus(), Sphere(color=RED)),
    # As many rows, in another shape: nothing stops, and what is drawn is
    # neither surface.
    "as many rows": lambda: (Sphere(resolution=(9, 5)), Torus(resolution=(5, 9), color=RED)),
    "textured": lambda: (textured(Sphere(resolution=(21, 11))), textured(Cylinder(resolution=(21, 5)))),
    "in a group": lambda: (Group(Sphere(resolution=(21, 11)), Group(Torus(resolution=(9, 9)))),
                           Group(Cylinder(resolution=(21, 5)), Group(Cone(resolution=(5, 21), color=RED)))),
    # An explicit mesh has its triangles for a size.
    "a net and a mesh": lambda: (Sphere(resolution=(9, 9)), Circle3D(color=RED)),
    "two meshes": lambda: (Circle3D(resolution=20), Circle3D(resolution=90, radius=2, color=RED)),
}
# Two with no rows to match: on the way from either to the other, one shrinks
# to the other's centre and the other grows out of its.
UNLIKE_SHAPES = {
    # One has members, the other none.
    "sphere and cube": lambda: (Sphere(), Cube(color=RED)),
    "sphere and a group in a group": lambda: (
        Sphere(resolution=(9, 9)), SGroup(Cube(color=RED).shift(RIGHT), Circle3D(color=RED))),
    # A net and an explicit mesh, of more rows and of fewer.
    "sphere and disc": lambda: (Sphere(color=RED), Circle3D(radius=1.5)),
    "coarse sphere and disc": lambda: (Sphere(resolution=(9, 5)), Circle3D(radius=1.5, color=RED)),
    "cube and disc": lambda: (Cube(), Circle3D(color=RED).shift(RIGHT)),
    # Two meshes: other holes, and outlines that run opposite ways round.
    "two letters": lambda: (Text("A", font_size=200), Text("S", font_size=200, color=RED)),
    "disc and its other side": lambda: (Circle3D(), Circle3D(resolution=90, radius=2, color=RED).rotate(PI, RIGHT)),
    "in a group": lambda: (Group(Sphere(resolution=(21, 11), shading=(0, 0, 1)), Group(Circle3D())).set_color(BLUE),
                           Group(Cube(), Group(Sphere(resolution=(9, 9)).shift(RIGHT))).set_color(RED)),
}
SURFACE_SWITCHES = [dict(MANIMS_SURFACE=surface, MANIMS_PROGRAMS=programs)
                    for surface in ("nets", "grids") for programs in ("off", "gpu")]


def play(animation):
    """``animation`` played and landed, every frame and the landing
    serialized through one cache, as a viewer's are; its mobject."""
    scene, wire = build_scene(animation.mobject), GeometryCache()
    animation.begin()
    for alpha in (0, .4, .8):
        animation.interpolate(alpha)
        serialize_scene(scene, wire)
    animation.finish()
    serialize_scene(scene, wire)
    return animation.mobject


def corners(mobject, field):
    """Of every triangle that is drawn of it."""
    return np.concatenate([surface.get_shader_data()[field] for surface in mobject.family_members_with_points()])


def area(mobject):
    a, b, c = corners(mobject, "point").astype(float).reshape(-1, 3, 3).swapaxes(0, 1)
    return np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2


def saved_and_changed(state, other):
    """A copy of ``state`` that saved it and has since become ``other``."""
    mobject = state.copy().save_state()
    return mobject.become(other)


# The ways one mobject takes over another's rows, each given the two and
# returning the one that should now draw as the second.
TAKING_OVER = {
    "Transform": lambda mobject, target: play(Transform(mobject, target)),
    "become": lambda mobject, target: mobject.become(target),
    "Restore": lambda mobject, target: play(Restore(saved_and_changed(target, mobject))),
    "restore": lambda mobject, target: saved_and_changed(target, mobject).restore(),
}


class SizeGoesWithTheRows(unittest.TestCase):
    """A surface that takes over another's rows takes over the size they
    are read at. The landing of a Transform and become(), and so Restore and
    restore(), left it: a sphere that became a cylinder held the cylinder's
    1,111 rows, said its net was (101, 51), and stopped the scene at the
    next frame."""

    def drawn(self, *mobjects):
        """What the message for a scene of ``mobjects`` draws: the control
        points of its nets, or the corners of its grids' triangles, joined
        while the pipeline, uniforms, textures and shape are one. Not what is
        all at one point, as the faces are of a cube that became a sphere."""
        header, payload = parse_geometry_message(serialize_scene(build_scene(*mobjects), GeometryCache()))
        drawn = []
        for batch in header["batches"]:
            nets = batch.get("net", [])
            nets = nets if isinstance(nets, list) else [nets]
            parts = [((net["nu"], net["nv"], net["channels"]), header["net_data"][net["hash"]]) for net in nets]
            parts = parts or [((3, 1, batch["stride"] // 4),
                               dict(offset=batch["offset"], nbytes=batch["num_verts"] * batch["stride"]))]
            for (nu, nv, fields), data in parts:
                rows = np.frombuffer(payload, "<f4", data["nbytes"] // 4, data["offset"]).reshape(-1, nu * nv, fields)
                rows = rows[np.ptp(rows[..., :3], axis=1).any(axis=1)]
                look = batch["pipeline"], batch["uniforms"], batch.get("textures"), (nu, nv, fields)
                if drawn and drawn[-1][0] == look:
                    drawn[-1][1].append(rows)
                elif len(rows):
                    drawn.append((look, [rows]))
        return [(look, np.concatenate(rows)) for look, rows in drawn]

    def assert_draws_as(self, landed, target):
        landed, target = self.drawn(landed), self.drawn(target)
        self.assertEqual([look for look, _ in landed], [look for look, _ in target])
        for (_, mine), (_, wanted) in zip(landed, target):
            # Numbers, not bytes: a blend at its end can turn -0 to 0.
            np.testing.assert_array_equal(mine, wanted)

    def test_a_surface_made_into_another_draws_as_it(self):
        for name, pair in {**UNLIKE_SIZES, **UNLIKE_SHAPES}.items():
            pair = pair()
            for (first, second), (way, take_over), switches in itertools.product(
                    (pair, pair[::-1]), TAKING_OVER.items(), SURFACE_SWITCHES):
                with self.subTest(name, first=str(first), way=way, **switches), patch.dict(os.environ, switches):
                    target = second.copy()
                    landed = take_over(first.copy(), target)
                    self.assert_draws_as(landed, second)
                    self.assert_draws_as(target, second)   # and the target is left as it was

    def test_one_surface_is_made_into_others_in_turn(self):
        shapes = [Cylinder(resolution=(21, 5)), Torus(resolution=(21, 21)), Circle3D(), Sphere(resolution=(21, 11)),
                  Cube(), Cone(resolution=(5, 21))]
        for switches in SURFACE_SWITCHES:
            for way in ("Transform", "become"):
                surface = Sphere(resolution=(9, 5))
                for shape in shapes:
                    with self.subTest(way=way, shape=str(shape), **switches), patch.dict(os.environ, switches):
                        TAKING_OVER[way](surface, shape)
                        self.assert_draws_as(surface, shape)
                        self.assert_draws_as(surface.copy(), shape)

    def test_unlike_shapes_are_themselves_all_the_way(self):
        """The first frame draws as the one and the last as the other. Half
        way there are both, whole, at half their size, in one place and one
        colour: a net read at a mesh's rows left a sliver of either, or
        nothing."""
        for name, pair in UNLIKE_SHAPES.items():
            pair = pair()
            for (first, second), switches in itertools.product((pair, pair[::-1]), SURFACE_SWITCHES):
                with self.subTest(name, first=str(first), **switches), patch.dict(os.environ, switches):
                    animation = Transform(first.copy(), second)
                    animation.begin()
                    for alpha, expected in ((0, first), (1, second)):
                        animation.interpolate(alpha)
                        self.assert_draws_as(animation.mobject.copy(), expected)
                    animation.interpolate(.5)
                    both = animation.mobject
                    self.assertAlmostEqual(area(both) / (area(first) + area(second)), 1 / 4, places=4)
                    for middle, one, other in (
                            (both.get_center(), first.get_center(), second.get_center()),
                            (corners(both, "rgba"), corners(first, "rgba")[0], corners(second, "rgba")[0])):
                        self.assertLess(np.abs(middle - (one + other) / 2).max(), .02)

    def test_a_disc_becomes_a_finer_one_whole(self):
        # At the other's triangles from the first frame on. At its own twenty
        # corners' it was the part of the finer one those reach.
        pair = Circle3D(resolution=20), Circle3D(resolution=90, radius=2)
        for (first, second), switches in itertools.product((pair, pair[::-1]), SURFACE_SWITCHES):
            with self.subTest(first=str(first), **switches), patch.dict(os.environ, switches):
                animation = Transform(first.copy(), second)
                animation.begin()
                for alpha in (0, .25, .5, .75, 1):
                    animation.interpolate(alpha)
                    width = np.interp(animation.rate_func(alpha), (0, 1), (first.get_width(), second.get_width()))
                    self.assertAlmostEqual(area(animation.mobject) / (PI * width**2 / 4), 1, delta=.03)

    def test_a_shape_that_kept_anothers_members_still_plays(self):
        # become() does not take a cube's faces off the sphere it makes.
        for switches in SURFACE_SWITCHES:
            with self.subTest(**switches), patch.dict(os.environ, switches):
                sphere = Cube().become(Sphere(resolution=(9, 5)))
                self.assertEqual(len(sphere.submobjects), 6)
                for animate in (ShowCreation, FadeIn, lambda mob: Transform(mob, Cube(), rate_func=there_and_back)):
                    self.assert_draws_as(play(animate(sphere)), Sphere(resolution=(9, 5)))

    def test_an_updater_of_the_target_moves_it_once(self):
        # The target's rows are a member of their own there, a copy of it.
        def drift(mob, dt):
            mob.shift(dt * RIGHT)

        animation = Transform(Circle3D(), Sphere(resolution=(9, 5)).add_updater(drift))
        animation.begin()
        animation.update_mobjects(1)
        animation.interpolate(1)
        self.assert_draws_as(animation.mobject.copy(), Sphere(resolution=(9, 5)).shift(RIGHT))
        # Nor does a face made for another shape take one: become() leaves them.
        target = Cube()
        target[0].add_updater(drift)
        self.assertFalse(Sphere().become(target).has_updaters())

    def test_the_size_is_a_copy(self):
        # Sorting a surface's faces reorders its triangles in place.
        sphere, cylinder = Sphere(resolution=(9, 5)), Cylinder(resolution=(9, 9))
        cylinder.sort_faces_back_to_front(RIGHT)
        order = cylinder.get_triangle_indices().copy()
        sphere.become(cylinder)
        np.testing.assert_array_equal(sphere.get_triangle_indices(), order)
        sphere.sort_faces_back_to_front(-RIGHT)
        self.assertFalse(np.array_equal(sphere.get_triangle_indices(), order))
        np.testing.assert_array_equal(cylinder.get_triangle_indices(), order)

    def test_matched_points_are_read_at_their_own_size(self):
        for name in ("sphere and cylinder", "as many rows", "a net and a mesh"):
            pair = UNLIKE_SIZES[name]()
            for first, second in (pair, pair[::-1]):
                for way, match in (("match_points", lambda mob: mob.match_points(second)),
                                   ("whole", lambda mob: mob.pointwise_become_partial(second, 0, 1))):
                    with self.subTest(name, first=str(first), way=way):
                        surface = match(first.copy())
                        self.assertEqual(surface.resolution, second.resolution)
                        np.testing.assert_array_equal(surface.get_shader_data()["point"],
                                                      second.get_shader_data()["point"])

    def test_a_surface_rebuilt_in_a_play_is_drawn_at_the_plays_size(self):
        # The endpoint copies carry an always_redraw's updater, which
        # rebuilds the original between two frames. What the frame draws is
        # the endpoints', as it is of a surface nothing rebuilds; after
        # the play the surface is the updater's again.
        def sheet(resolution):
            return ParametricSurface(lambda u, v: [u, v, u * v], resolution=resolution)

        for size, animate, switches in itertools.product(((9, 9), (3, 5), (5, 9)), (FadeIn, ShowCreation), SURFACE_SWITCHES):
            with self.subTest(size=size, animation=animate.__name__, **switches), patch.dict(os.environ, switches):
                sizes = [(9, 5)]
                surface, still = always_redraw(lambda: sheet(sizes[0])), sheet((9, 5))
                scene, wire = build_scene(surface), GeometryCache()
                rebuilt, plain = animate(surface), animate(still)
                rebuilt.begin(), plain.begin()
                sizes[0] = size
                for alpha in (.4, .8):
                    rebuilt.update_mobjects(1 / 30)
                    self.assertEqual(surface.resolution, size)
                    rebuilt.interpolate(alpha), plain.interpolate(alpha)
                    serialize_scene(scene, wire)
                    self.assertEqual(surface.resolution, still.resolution)
                    # To rounding: a column a surface with an updater
                    # blends, one without leaves alone where it is still.
                    np.testing.assert_allclose(surface.get_net(), still.get_net(), atol=1e-6)
                rebuilt.finish()
                serialize_scene(scene, wire)
                surface.update(1 / 30)
                self.assert_draws_as(surface, sheet(size))


GROUPS = {
    "circles and a square": lambda: (Group(Circle(), Circle(fill_opacity=1).shift(RIGHT)), Square(fill_opacity=.5)),
    "circles and a labelled square": lambda: (
        Group(Circle(), Circle(), Circle()), Square(fill_opacity=1).add(Circle(fill_opacity=1, color=RED).scale(.3))),
    "a square where the other has circles": lambda: (
        Group(Square(), Group(Circle(), Circle())), Group(Group(Circle(), Circle().shift(RIGHT), Circle()), Square())),
    "a Group and a VGroup": lambda: (Group(Circle(), Circle()), VGroup(Square(), Circle(), Square())),
    "nothing and a square": lambda: (Group(), Square()),
    "nothing and circles": lambda: (Group(), Group(Circle(), Circle().shift(RIGHT))),
    "three paths and a group in a group": lambda: (VGroup(Square(), Circle(), Square()), Group(Group(Circle(), Square()))),
    "a circle and a group in a group": lambda: (Circle(), Group(Group(Square()), Square())),
    "flat, lit otherwise": lambda: (Group(Square()), Group(Square().set_shading(.5, .2, .1))),
    "solids and a sphere": lambda: (
        Group(Sphere(resolution=(5, 5)), Cube(color=RED).shift(RIGHT)), Sphere(resolution=(9, 5), color=RED)),
    "spheres and a cube": lambda: (Group(Sphere(resolution=(9, 5)), Sphere(resolution=(9, 5)).shift(RIGHT)), Cube()),
    "textured spheres and one": lambda: (
        Group(textured(Sphere(resolution=(5, 5))), textured(Sphere(resolution=(5, 5)).shift(RIGHT))),
        textured(Sphere(resolution=(9, 5)))),
    "nothing and a sphere": lambda: (Group(), Sphere(resolution=(9, 5))),
    "no surface and a sphere": lambda: (SGroup(), Group(Sphere(resolution=(9, 5)))),
    "solid, lit otherwise": lambda: (
        Group(Sphere(resolution=(9, 5))), Group(Sphere(resolution=(9, 5), shading=(0, 0, 0)))),
}


class RevealOfAMesh(unittest.TestCase):
    """A net is revealed row by row. The triangles of an explicit mesh are in
    no order, so the shape comes along its longest side."""

    def test_part_of_it_is_cut_at_both_ends(self):
        disc = Circle3D()
        x = disc.get_points()[:, 0]
        disc.data["rgba"][:, 0] = (x + 1) / 2
        whole = disc.copy()
        covered = lambda x: (x * math.sqrt(1 - x * x) + math.asin(x)) / PI   # of a disc, up to there
        for start, end in ((0, 0), (0, .25), (0, .5), (.25, .5), (.4, .6), (0, .9)):
            with self.subTest(start=start, end=end):
                disc.pointwise_become_partial(whole, start, end)
                self.assertAlmostEqual(area(disc) / area(whole), covered(2 * end - 1) - covered(2 * start - 1), delta=.003)
                x = corners(disc, "point")[:, 0]
                self.assertGreater(x.min(), 2 * start - 1 - .02)
                self.assertLess(x.max(), 2 * end - 1 + .02)
                np.testing.assert_allclose(corners(disc, "rgba")[:, 0], (x + 1) / 2, atol=1e-6)
        disc.pointwise_become_partial(whole, 0, 1)
        self.assertEqual(disc.data.tobytes(), whole.data.tobytes())
        np.testing.assert_array_equal(disc.get_triangle_indices(), whole.get_triangle_indices())

    def test_between_two_letters_it_still_has_a_place(self):
        text = Text("R a g")
        whole, (left, _, right) = text.copy(), text.get_bounding_box()
        for start in np.linspace(0, .97, 30):
            text.pointwise_become_partial(whole, start, start + .01)
            self.assertTrue(np.all((text.get_center() > left - .01) & (text.get_center() < right + .01)))

    def test_in_plays(self):
        for name, build in (("a disc", Circle3D), ("text", lambda: Text("Rag")), ("a group", lambda: Group(Sphere(), Circle3D()))):
            with self.subTest(name):
                shape = build()
                before = [part.data.tobytes() for part in shape.get_family()]
                play(ShowCreation(shape))
                self.assertEqual([part.data.tobytes() for part in shape.get_family()], before)
                self.assertAlmostEqual(area(play(ShowCreation(shape, rate_func=lambda alpha: 1 - alpha))), 0)


class GroupsAndShapes(unittest.TestCase):
    """A plain Group has no rows, nor could it hold a shape's: a Transform
    between the two stopped the scene, and become() raised. The shape is a
    group of itself there. And each member has a lighting of its own, where
    the group's was asked whether it changes."""

    drawn = SizeGoesWithTheRows.drawn

    def assert_draws_as(self, mobject, target):
        """Flat shapes by the content of their rows, whichever batch those are in."""
        if any(isinstance(mob, Surface) for mob in mobject.get_family() + target.get_family()):
            return SizeGoesWithTheRows.assert_draws_as(self, mobject, target)
        messages = [parse_geometry_message(serialize_scene(build_scene(mob), GeometryCache()))[0]
                    for mob in (mobject, target)]
        self.assertEqual(*([(batch["pipeline"], batch["uniforms"], *path) for batch in header["batches"]
                            for path in zip(batch["rows"], batch["row_paints"])] for header in messages))

    def test_one_made_into_the_other_draws_as_it(self):
        for name, pair in GROUPS.items():
            pair = pair()
            for (first, second), (way, take_over), switches in itertools.product(
                    (pair, pair[::-1]), TAKING_OVER.items(), SURFACE_SWITCHES):
                with self.subTest(name, first=str(first), way=way, **switches), patch.dict(os.environ, switches):
                    target = second.copy()
                    self.assert_draws_as(take_over(first.copy(), target), second)
                    self.assert_draws_as(target, second)
                    self.assertEqual(target.get_num_points(), second.get_num_points())

    def test_half_way_the_others_come_out_of_the_shape(self):
        """Fading, where they are flat. A solid one grows: as long as it is
        transparent it would hide what is behind it, and show nothing."""
        for (make, opacity, width), nested, there, switches in itertools.product(
                ((lambda: Square(fill_opacity=1), .5, 2), (lambda: Sphere(resolution=(9, 5)), 1, 1)),
                (False, True), (True, False), SURFACE_SWITCHES):
            with self.subTest(make=str(make()), nested=nested, there=there, **switches), patch.dict(os.environ, switches):
                shape, group = make(), Group(make().shift(2 * LEFT), make().shift(2 * RIGHT))
                if nested:
                    shape, group = Group(Group(shape)), Group(*map(Group, group))
                animation = Transform(*((shape, group) if there else (group, shape)))
                animation.begin()
                animation.interpolate(.5)
                first, other = animation.mobject.family_members_with_points()
                np.testing.assert_allclose((first.get_center(), other.get_center()), (LEFT, RIGHT), atol=1e-5)
                np.testing.assert_allclose((first.get_width(), other.get_width()), (2, width), atol=1e-5)
                np.testing.assert_allclose((first.get_opacity(), other.get_opacity()), (1, opacity), atol=1e-5)

    def test_half_way_each_member_is_lit_half_way(self):
        for name, switches in itertools.product(("flat, lit otherwise", "solid, lit otherwise"), SURFACE_SWITCHES):
            with self.subTest(name, **switches), patch.dict(os.environ, switches):
                one, other = GROUPS[name]()
                wanted = (one[0].uniforms["shading"] + other[0].uniforms["shading"]) / 2
                animation = Transform(one, other)
                animation.begin()
                animation.interpolate(.5)
                np.testing.assert_allclose(one[0].uniforms["shading"], wanted)

    def test_a_shape_comes_back_drawn_as_it_was(self):
        # A group has no depth test and no texture, and gave the shape its own.
        one, other = GROUPS["textured spheres and one"]()
        for way in ("Transform", "become"):
            with self.subTest(way=way):
                sphere = TAKING_OVER[way](other.copy(), one)
                self.assertTrue(sphere.depth_test)
                self.assertEqual(sphere.texture_paths, other.texture_paths)

    def test_a_shape_that_alternates_with_a_group_does_not_grow(self):
        for one, other in ((Square, Circle), (Sphere, Torus)):
            shape, sizes = one(), set()
            for _ in range(4):
                shape.become(Group(other(), other()))
                sizes.add(len(shape.get_family()))
                shape.become(one())
            self.assertEqual(sizes, {3})

    def test_an_updater_moves_the_members_once(self):
        for group, way in itertools.product((Group, VGroup), ("Transform", "become")):
            with self.subTest(group=group.__name__, way=way):
                square = Square().add_updater(lambda mob, dt: mob.shift(dt * RIGHT))
                TAKING_OVER[way](square, group(Circle(), Circle()))
                square.update(1)
                for member in square:
                    np.testing.assert_allclose(member.get_center(), RIGHT, atol=1e-5)


KINDS = {
    "a path": lambda: Square(fill_opacity=.5),
    "a solid": lambda: Sphere(resolution=(9, 9)),
    "a flat mesh": Circle3D,
    "a picture": lambda: ImageMobject(image_path()),
    "a picture on a solid": lambda: TexturedSurface(Sphere(resolution=(9, 9)), image_path()),
    "dots": lambda: DotCloud([LEFT, RIGHT, UP]),
    "faces that are paths": VCube,
    "faces that are solids": Cube,
    "some of each": lambda: Group(Square(), Sphere(resolution=(5, 5))),
}


class OneKindIntoAnother(unittest.TestCase):
    """The rows of a path, a solid, a picture and a cloud of dots do not blend.
    Each is a group in the play: of itself, which shrinks to where the other
    is, and of the other, which grows from there."""

    def look(self, mobject):
        """The rows of all that is seen of it, but for what is worked out of them."""
        look = []
        for part in mobject.family_members_with_points():
            fields = [key for key in ("point", "rgba", "stroke_rgba", "stroke_width", "fill_rgba", "opacity", "im_coords", "radius")
                      if key in part.data.dtype.names]
            shown = [part.data[key][:, -1].any() for key in fields if key.endswith("rgba") or key == "opacity"]
            if any(shown) and np.ptp(part.get_points(), axis=0).any():
                look.append({key: np.round(part.data[key], 5).tolist() for key in fields})
        return look

    def test_it_ends_as_the_other(self):
        for (first, one), (second, other) in itertools.permutations(KINDS.items(), 2):
            for way, take_over in TAKING_OVER.items():
                with self.subTest(first=first, second=second, way=way):
                    target = other().shift(RIGHT)
                    before = self.look(target)
                    self.assertEqual(self.look(take_over(one().shift(LEFT), target)), before)
                    self.assertEqual(self.look(target), before)

    def test_half_way_both_are_there_at_half_their_size(self):
        for first, second in itertools.permutations(("a path", "a solid", "a picture"), 2):
            with self.subTest(first=first, second=second):
                one, other = KINDS[first]().shift(2 * LEFT), KINDS[second]().shift(2 * RIGHT)
                widths = [one.get_width() / 2, other.get_width() / 2]
                animation = Transform(one, other)
                animation.begin()
                animation.interpolate(.5)
                np.testing.assert_allclose([part.get_width() for part in one], widths, atol=1e-5)
                np.testing.assert_allclose([part.get_center() for part in one], np.zeros((2, 3)), atol=1e-5)

    def test_dots_grow_out_of_nothing(self):
        """Not out of a dot of their full size, which has no width to lose."""
        square, cloud = Square(), DotCloud([LEFT, RIGHT], radius=.2)
        animation = Transform(square, cloud)
        animation.begin()
        for alpha, radius in ((0, 0), (.5, .1), (1, .2)):
            animation.interpolate(alpha)
            np.testing.assert_allclose(square[1].get_radii(), radius, atol=1e-6)

    def test_a_scene_goes_on_with_what_came_of_it(self):
        for (first, one), (second, other) in itertools.permutations(KINDS.items(), 2):
            with self.subTest(first=first, second=second):
                mobject = play(Transform(one(), other()))
                target = other()
                for shape in (mobject, target):
                    shape.shift(UP).rotate(1).set_color(RED).set_opacity(.5)
                self.assertEqual(self.look(mobject), self.look(target))
                self.assertEqual(self.look(play(FadeOut(mobject.copy()))), self.look(target))
                self.assertEqual(self.look(mobject.set_opacity(0)), [])
                self.assertEqual(self.look(play(Transform(mobject, one()))), self.look(one()))

    def test_what_a_cloud_gained_is_gone_when_it_is_restored(self):
        cloud = DotCloud([LEFT, RIGHT, UP]).save_state()
        cloud.add(DotCloud([4 * DOWN]))
        self.assertEqual(sum(part.get_num_points() for part in cloud.restore().get_family()), 3)
        cloud.set_opacity(1)
        self.assertEqual(len(self.look(cloud)), 1)


class NothingToSee(unittest.TestCase):
    """What has no opacity is not drawn. A surface, a picture or a cloud of
    dots was, and wrote its depth, so what was behind it was gone."""

    SHAPES = {
        "ball": lambda: Sphere(resolution=(9, 9)),
        "disc": Circle3D,
        "textured": lambda: textured(Sphere(resolution=(9, 9))),
        "picture": lambda: ImageMobject(image_path()),
        "dots": lambda: DotCloud([LEFT, RIGHT]),
    }

    def test_it_is_not_drawn(self):
        for switches in SURFACE_SWITCHES:
            for name, make in self.SHAPES.items():
                with self.subTest(name, **switches), patch.dict(os.environ, switches):
                    shape, wire = make().apply_depth_test(), GeometryCache()
                    scene = build_scene(shape)

                    def drawn(change, *values):
                        for value in values:
                            change(value)
                            yield bool(parse_geometry_message(serialize_scene(scene, wire))[0]["batches"])

                    self.assertEqual([*drawn(shape.set_opacity, 1, 0, 0, .5)], [True, False, False, True])
                    for fade, seen in (FadeIn, [False, True, True]), (FadeOut, [True, True, False]):
                        animation = fade(shape)
                        animation.begin()
                        self.assertEqual([*drawn(animation.interpolate, 0, .5, 1)], seen)


class NetCacheAccounting(unittest.TestCase):
    def test_a_dead_surfaces_entry_is_taken_off_when_its_id_comes_back(self):
        # CPython hands a dead object's id to the next one made, so a
        # surface replaced between two frames can find its predecessor's
        # entry at its own id before any finish_frame saw that one die.
        # The entry was overwritten with its bytes still counted: the
        # budget filled with nothing until it evicted every live net.
        import gc
        from manimcanvas.web.gpu_net_geometry import NetRecipeCache

        def net(cache, surface):
            return cache.source(surface, revision=surface.revision, pixels_per_unit=100, frame_scale=1)

        def program(cache, surface):
            rows = np.zeros((surface.get_num_points(), surface.data.dtype.itemsize // 4), dtype="f4")
            return cache.program_entry(surface, [rows, rows], pixels_per_unit=100, frame_scale=1)

        for what, read in (("source", net), ("program_entry", program)):
            with self.subTest(what):
                cache, surface = NetRecipeCache(), Sphere(resolution=(7, 5))
                cache.begin_frame()
                net(cache, Sphere(resolution=(9, 9)))   # dies before the frame ends
                gc.collect()
                entry = cache.entries.pop(next(iter(cache.entries)))
                self.assertIsNone(entry.owner())
                cache.entries[id(surface)] = entry   # the state an id reuse leaves
                read(cache, surface)
                self.assertIs(cache.entries[id(surface)].owner(), surface)
                self.assertEqual(cache.nbytes, sum(held.net.nbytes for held in cache.entries.values()))
                cache.finish_frame()
                self.assertEqual(cache.nbytes, sum(held.net.nbytes for held in cache.entries.values()))


class NetCacheSweep(unittest.TestCase):
    """finish_frame sweeps only where an entry went unused (B5.5: a frame
    that used every entry, the still frame's case, sweeps nothing), and
    the reservation's rules give what they gave before their memos."""

    def test_a_net_that_is_not_all_numbers_is_refused_and_not_held(self):
        from manimcanvas.web.gpu_net_geometry import NetRecipeCache
        for field in Surface(resolution=(3, 3)).data.dtype.names:
            for value in (np.nan, np.inf, -np.inf):
                with self.subTest(field=field, value=value):
                    cache, surface = NetRecipeCache(), Surface(resolution=(3, 3))
                    surface.data[field][4, -1] = value
                    cache.begin_frame()
                    with self.assertRaisesRegex(ValueError, "net control points must be finite"):
                        cache.source(surface, revision=surface.revision, pixels_per_unit=100, frame_scale=1)
                    self.assertEqual((len(cache.entries), cache.nbytes), (0, 0))

    def test_an_unused_entry_is_swept_and_a_frame_that_used_all_is_not(self):
        from manimcanvas.web.gpu_net_geometry import NetRecipeCache
        cache, a, b = NetRecipeCache(), Sphere(resolution=(7, 5)), Sphere(resolution=(9, 5))

        def read(surface, keep=False):
            if keep:
                return cache.keep(surface)
            return cache.source(surface, revision=surface.revision, pixels_per_unit=100, frame_scale=1)

        cache.begin_frame()
        read(a), read(b), read(a)
        self.assertEqual(cache._used, 2, "an entry used twice counts once")
        cache.finish_frame()
        self.assertEqual(len(cache.entries), 2)
        cache.begin_frame()
        read(a, keep=True), read(a, keep=True)
        cache.finish_frame()
        self.assertEqual(list(cache.entries), [id(a)], "the unused entry is swept")
        self.assertEqual(cache.nbytes, sum(entry.net.nbytes for entry in cache.entries.values()))
        cache.begin_frame()
        read(a, keep=True)
        b.shift(RIGHT)
        read(b), read(b)
        a.shift(RIGHT)
        read(a)   # a new net at a used place counts as the one it replaces
        self.assertEqual(cache._used, 2)
        cache.finish_frame()
        self.assertEqual(set(cache.entries), {id(a), id(b)})
        self.assertEqual(cache.nbytes, sum(entry.net.nbytes for entry in cache.entries.values()))

    def test_a_surface_that_takes_a_denser_size_reserves_within_its_cap(self):
        # The reservation is the surface's, kept from frame to frame. One
        # patch's 32 steps over a dense net's patches passed what a browser
        # allows a buffer, and the frame did not draw.
        from manimcanvas.web.gpu_net_geometry import MAX_NET_STEPS, NetRecipeCache, steps_cap
        cache, surface = NetRecipeCache(), Sphere(resolution=(3, 3))

        def reserved():
            cache.begin_frame()
            entry = cache.source(surface, revision=surface.revision, pixels_per_unit=2000, frame_scale=1)
            cache.finish_frame()
            return entry.capacity, steps_cap(entry.patches, entry.channels * 4)

        self.assertEqual(reserved(), (MAX_NET_STEPS, MAX_NET_STEPS))
        surface.become(Sphere(resolution=(101, 101)))
        capacity, cap = reserved()
        self.assertLess(cap, MAX_NET_STEPS)
        self.assertLessEqual(capacity, cap)
        self.assertEqual(reserved(), (capacity, cap), "and is kept from there")

    def test_the_memoized_rules_are_the_rules(self):
        import numpy as np
        from manimcanvas.web import gpu_net_geometry as g
        for density, ppu, scale in ((0.0, 270.0, 1.0), (.013, 270.0, 1.0), (.2, 270.0, .02), (3.1, 540.0, 1 / 64),
                                    (1e-3, 1e3, 1e-9), (float("inf"), 1.0, 1.0)):
            pixels = float(density) * float(ppu) / float(scale)
            expected = (g.MIN_NET_STEPS if not np.isfinite(pixels) or pixels <= 4.0 else
                        int(min(g.MAX_NET_STEPS, max(g.MIN_NET_STEPS, np.ceil(np.sqrt(np.float32(pixels)))))))
            self.assertEqual(g.steps_needed(np.float32(density), ppu, scale), g.steps_needed(density, ppu, scale))
            self.assertEqual(g.steps_needed(density, ppu, scale), expected)
        uniforms = {"frame_rescale_factors": np.array([.25, 1 / 3, 1.0], dtype=np.float32)}
        self.assertEqual(g.pixels_per_unit(uniforms, (960, 540)),
                         float(np.asarray(uniforms["frame_rescale_factors"], dtype=float)[1]) * 540 / 2.0)
        for needed, previous, cap in ((3, None, 32), (3, 8, 32), (9, 8, 32), (20, None, 12), (20, 12, 12), (3, 32, 12)):
            self.assertEqual(g._reserve(needed, previous, cap), g.reserve_steps(needed, previous, cap))


class NetEvaluationPlan(unittest.TestCase):
    """What both drivers decide before the net stage's one dispatch
    (docs/phase_b4_plan.md, B5.5): the steps, and the grouping."""

    def test_a_reservation_stands_while_it_fits_and_is_then_twice_the_need(self):
        from manimcanvas.web.gpu_net_geometry import reserve_steps
        for needed, previous, cap, reserved in ((3, None, 32, 6), (3, 8, 32, 8), (8, 8, 32, 8), (9, 8, 32, 18),
                                                (20, None, 12, 12), (20, 8, 12, 12), (20, 12, 12, 12)):
            with self.subTest(needed=needed, previous=previous, cap=cap):
                self.assertEqual(reserve_steps(needed, previous, cap), reserved)

    def test_steps_follow_the_kernels_rule_and_stay_within_the_capacity(self):
        from manimcanvas.web.gpu_net_geometry import evaluation_steps
        # 90 pixels per unit at frame scale 1 (180 rows, rescale 1).
        self.assertEqual(evaluation_steps(0, 1.0, 180, 1.0, 8), 2)
        self.assertEqual(evaluation_steps(4 / 90, 1.0, 180, 1.0, 8), 2, "four pixels or fewer: two steps")
        self.assertEqual(evaluation_steps(.2, 1.0, 180, 1.0, 8), 5, "ceil(sqrt(18))")
        self.assertEqual(evaluation_steps(.4, 1.0, 180, 1.0, 8), 6, "sqrt(36) is exactly six")
        self.assertEqual(evaluation_steps(.2, 1.0, 180, .5, 8), 6, "a zoom in raises the pixels per unit")
        self.assertEqual(evaluation_steps(.2, 1.0, 180, .1, 8), 8, "at most the capacity")
        self.assertEqual(evaluation_steps(1e300, 1e300, 180, 1e-30, 8), 8, "an overflow is the capacity")
        self.assertEqual(evaluation_steps(float("nan"), 1.0, 180, 1.0, 8), 2)
        with self.assertRaises(ValueError):
            evaluation_steps(.2, 1.0, 180, 1.0, 40)

    def test_a_dispatch_is_filled_to_the_budget_and_no_further(self):
        from manimcanvas.web.gpu_net_geometry import plan_evaluation
        # (source, its bytes, output bytes, patches): what is read, what is
        # written, and a source read twice, which is gathered once.
        for name, nets, budget in (("read", [("a", 100, 40, 1), ("b", 60, 40, 1)], 160),
                                   ("written", [("a", 100, 400, 2), ("b", 60, 440, 3)], 840),
                                   ("read twice", [("a", 100, 40, 1), ("a", 100, 40, 1)], 100)):
            with self.subTest(name):
                self.assertEqual(len(plan_evaluation(nets, budget=budget)), 1)
                self.assertEqual(len(plan_evaluation(nets, budget=budget - 1)), 2)

    def test_a_frames_nets_group_into_dispatches_within_the_budget(self):
        from manimcanvas.web.gpu_net_geometry import dispatch_shape, pack_table, plan_evaluation
        # One dispatch, each source gathered once, outputs and patches in order.
        plan = plan_evaluation([("a", 100, 400, 2), ("b", 60, 400, 3), ("a", 100, 800, 2)], budget=1 << 20)
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["sources"], [("a", 0, 100), ("b", 100, 60)])
        self.assertEqual(plan[0]["entries"], [(0, 0, 0, 0), (1, 25, 100, 2), (2, 0, 200, 5)])
        self.assertEqual((plan[0]["input_bytes"], plan[0]["output_bytes"], plan[0]["patches"]), (160, 1600, 7))
        # Past the budget in either scratch buffer, the next dispatch; a net
        # larger than the budget alone (read and written in place).
        plan = plan_evaluation([("a", 100, 400, 2), ("b", 100, 400, 3), ("a", 100, 400, 2), ("c", 1000, 4000, 5),
                                ("d", 100, 400, 1)], budget=1000)
        self.assertEqual([[entry[0] for entry in dispatch["entries"]] for dispatch in plan], [[0, 1], [2], [3], [4]])
        self.assertEqual([dispatch["entries"][0][1:] for dispatch in plan[1:]], [(0, 0, 0)] * 3)
        table = np.frombuffer(pack_table([[0, 0, 3, 3, 10, 2, 2, 0], [9, 90, 3, 5, 10, 4, 3, 1]], 3), dtype="<u4")
        self.assertEqual(table.tolist(), [2, 3, 0, 0, 0, 0, 3, 3, 10, 2, 2, 0, 9, 90, 3, 5, 10, 4, 3, 1])
        self.assertEqual(dispatch_shape(7, 65535), (7, 1))
        self.assertEqual(dispatch_shape(70000, 65535), (65535, 2))


class NetRuns(unittest.TestCase):
    """B5.7 (docs/phase_b4_plan.md): a driver draws each net's index pattern
    at the steps it evaluates at, and consecutive nets that can share a
    draw are one batch, a run drawn in one draw over its members' outputs."""

    def test_the_steps_pattern_is_the_capacitys_without_its_zero_area_triangles(self):
        from manimcanvas.web.gpu_net_geometry import net_indices, run_count, run_indices
        for patches, capacity, steps in ((1, 2, 2), (3, 8, 4), (2, 6, 3), (4, 5, 2), (1, 32, 7)):
            with self.subTest(patches=patches, capacity=capacity, steps=steps):
                # The kernel's output: rows and columns past the steps repeat
                # the last, so a vertex stands at (min(a, steps), min(b, steps)).
                side = capacity + 1
                grid = np.array([[patch, min(a, steps), min(b, steps)] for patch in range(patches)
                                 for a in range(side) for b in range(side)])
                full = net_indices(patches, capacity).reshape(-1, 3)
                corners = grid[full]
                u, v = corners[:, 1, 1:] - corners[:, 0, 1:], corners[:, 2, 1:] - corners[:, 0, 1:]
                area = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
                np.testing.assert_array_equal(net_indices(patches, capacity, steps=steps).reshape(-1, 3),
                                              full[area != 0], "the same triangles, in the same order")
                self.assertEqual(run_count([(patches, capacity, steps)]), 6 * patches * steps * steps)
        np.testing.assert_array_equal(net_indices(2, 4, steps=4), net_indices(2, 4))
        with self.assertRaises(ValueError):
            net_indices(1, 4, steps=5)
        members = [(2, 4, 3), (1, 2, 2), (3, 6, 5)]
        np.testing.assert_array_equal(run_indices(members), np.concatenate([
            net_indices(2, 4, 0, 3), net_indices(1, 2, 2 * 25, 2), net_indices(3, 6, 2 * 25 + 9, 5)]))
        self.assertEqual(run_count(members), len(run_indices(members)))

    @staticmethod
    def net(resolution=(7, 5), uniforms=None, pipeline="surface_depth", capacity=4, program=None):
        from manimcanvas.web.triangle_scene import TriangleDraw
        nu, nv = resolution
        patches = ((nu - 1) // 2) * ((nv - 1) // 2)
        return TriangleDraw(pipeline, np.zeros(0, dtype=Sphere().data.dtype), uniforms or {"shading": [0, 0, 0]},
                            count=patches * 6 * capacity ** 2,
                            net=np.zeros((nu * nv, 10), dtype="<f4") + len(pipeline) * nu, net_shape=(nu, nv, 10),
                            net_capacity=capacity, net_density=.1, program=program)

    def test_nets_join_a_run_as_grids_do(self):
        from manimcanvas.web.triangle_scene import coalesce_draws, run_kind
        nets = [self.net(), self.net((9, 7), capacity=6), self.net()]
        run, = coalesce_draws(nets)
        self.assertEqual(run.net_members, tuple(nets))
        self.assertIsNone(run.net)
        self.assertEqual(run.count, sum(draw.count for draw in nets))
        # What cannot share the draw closes the run: another depth mode or
        # uniforms, a textured net, a program's net; and MANIMS_NET_RUNS=0.
        barriers = [self.net(pipeline="surface"), self.net(uniforms={"shading": [.5, 0, 0]}),
                    self.net(pipeline="texsurface_depth"), self.net(program={"kind": "blend", "sources": [], "scalars": [0]})]
        self.assertEqual([run_kind(draw) for draw in barriers], ["net", "net", None, None])
        for barrier in barriers:
            with self.subTest(barrier=barrier.pipeline):
                draws = coalesce_draws([nets[0], nets[1], barrier, nets[2], nets[0]])
                self.assertEqual([len(draw.net_members) if draw.net_members else 1 for draw in draws], [2, 1, 2])
        self.assertEqual(coalesce_draws(nets, net_runs=False), nets)
        # A run's output stays within the run cap.
        with patch.object(triangle_scene_module(), "MAX_RUN_OUTPUT_BYTES", 2 * 6 * 25 * 40):
            self.assertEqual([len(draw.net_members) if draw.net_members else 1
                              for draw in coalesce_draws([self.net()] * 5)], [2, 2, 1])

    def test_a_run_is_one_batch_listing_its_members(self):
        from manimcanvas.web.generated_geometry import MessageParts, encode_draw
        from manimcanvas.web.gpu_net_geometry import vertices_per_patch
        from manimcanvas.web.triangle_scene import coalesce_draws
        nets = [self.net(), self.net((9, 7), capacity=6)]
        run, = coalesce_draws(nets)
        batch = encode_draw(run, {"shading": [0, 0, 0]}, parts := MessageParts(None))
        alone = [encode_draw(draw, {"shading": [0, 0, 0]}, MessageParts(None)) for draw in nets]
        self.assertEqual(batch["net"], [single["net"] for single in alone])
        self.assertEqual(batch["num_verts"], sum(single["num_verts"] for single in alone))
        self.assertEqual(batch["count"], sum(single["count"] for single in alone))
        self.assertEqual(batch["num_verts"], 6 * vertices_per_patch(4) + 12 * vertices_per_patch(6))
        self.assertEqual(set(parts.nets), {single["net"]["hash"] for single in alone})
        self.assertNotIn(batch["hash"], {single["hash"] for single in alone})
        again = encode_draw(coalesce_draws(nets)[0], {"shading": [0, 0, 0]}, MessageParts(None))
        self.assertEqual(again["hash"], batch["hash"])
        swapped = encode_draw(coalesce_draws(nets[::-1])[0], {"shading": [0, 0, 0]}, MessageParts(None))
        self.assertNotEqual(swapped["hash"], batch["hash"], "the members' order is the layout")

    def test_the_switch_changes_nothing_where_there_are_no_nets(self):
        from manimcanvas.web.geometry import GeometryCache, parse_geometry_message, serialize_scene
        from tests.renderer_fixtures import build_scene
        scene, cache = build_scene(Sphere(radius=.5, resolution=(9, 7))), GeometryCache()
        messages = []
        for value in ("1", "0", "1"):
            with patch.dict(os.environ, {"MANIMS_SURFACE": "grids", "MANIMS_NET_RUNS": value}):
                messages.append(parse_geometry_message(serialize_scene(scene, cache, renderer="triangles")))
        self.assertTrue(messages[0][1])
        for header, raw in messages[1:]:
            self.assertEqual(raw, b"", "what was sent is held")
            self.assertTrue(all(batch["cached"] for batch in header["batches"]))

    def test_the_switch(self):
        from manimcanvas.web.geometry import GeometryCache, parse_geometry_message, serialize_scene
        from tests.renderer_fixtures import build_scene
        scene = build_scene(Sphere(radius=.5, resolution=(9, 7)), Sphere(radius=.4, resolution=(7, 5)).shift(RIGHT),
                            resolution=(320, 180), samples=4)
        cache = GeometryCache()
        for value, members in (("1", [2]), ("0", [1, 1]), (None, [2])):
            with self.subTest(runs=value), patch.dict(os.environ, {"MANIMS_SURFACE": "nets"}):
                if value is not None:
                    os.environ["MANIMS_NET_RUNS"] = value
                else:
                    os.environ.pop("MANIMS_NET_RUNS", None)
                header = parse_geometry_message(serialize_scene(scene, cache, renderer="triangles"))[0]
                self.assertEqual([len(batch["net"]) if isinstance(batch["net"], list) else 1
                                  for batch in header["batches"]], members)
                self.assertEqual(cache.net_runs, value != "0")
        with patch.dict(os.environ, {"MANIMS_SURFACE": "nets", "MANIMS_NET_RUNS": "yes"}), self.assertRaises(ValueError):
            serialize_scene(scene, GeometryCache(), renderer="triangles")


def triangle_scene_module():
    from manimcanvas.web import triangle_scene
    return triangle_scene


class ReferenceOrder(unittest.TestCase):
    """The accuracy reference's grid order (tests/surface_fixtures.py,
    grid_ranks, B5.9) is the order grids draw: the surface's triangle
    indices, however sorted."""

    def test_the_grid_order_is_the_surfaces_triangle_indices(self):
        from tests.surface_fixtures import grid_ranks

        sphere = Sphere(radius=1, resolution=(9, 7))
        ranks, order = grid_ranks(sphere)
        self.assertEqual(order, "cells")
        np.testing.assert_array_equal(ranks, np.arange(2 * 8 * 6))
        natural = sphere.get_triangle_indices().reshape(-1, 3).copy()
        sphere.sort_faces_back_to_front(RIGHT)
        ranks, order = grid_ranks(sphere)
        self.assertEqual(order, "sorted")
        drawn = sphere.get_triangle_indices().reshape(-1, 3)
        np.testing.assert_array_equal(drawn[ranks], natural)
        self.assertFalse(np.array_equal(ranks, np.arange(len(ranks))))
        sphere.triangle_indices = sphere.triangle_indices[:-3]
        with self.assertRaises(ValueError):
            grid_ranks(sphere)


@unittest.skipUnless(os.environ.get("MANIMS_TEST_GPU") == "1", "GPU image comparison not requested")
class NetEvaluationOnTheGpu(unittest.TestCase):
    """The driver's net stage against the CPU grid (docs/phase_b2_plan.md)."""

    @classmethod
    def setUpClass(cls):
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        cls.driver = WgpuRenderer()

    @classmethod
    def tearDownClass(cls):
        cls.driver.close()

    def frame(self, scene, nets, cache=None, wire=None):
        from manimcanvas.web.generated_geometry import serialize_generated_frame
        from manimcanvas.web.geometry import GeometryCache, parse_geometry_message
        from manimcanvas.web.triangle_scene import prepare_triangle_frame
        frame = prepare_triangle_frame(scene, leaf_cache=cache, net_surfaces=nets)
        frame.samples, frame.supersample = 4, 2
        header, payload = parse_geometry_message(
            serialize_generated_frame(frame, scene.camera.uniforms, wire or GeometryCache()))
        return header, payload, frame

    def render(self, scene, nets, **kwargs):
        header, payload, frame = self.frame(scene, nets, **kwargs)
        return np.asarray(self.driver.render(header, payload), dtype=int), header, payload, frame

    def test_port_surfaces_scene_matches_the_cpu_grid(self):
        from tests.test_wgpu_port import build_surfaces_scene
        grid, _, _, _ = self.render(build_surfaces_scene(), False)
        net, header, payload, _ = self.render(build_surfaces_scene(), True)
        self.assertEqual([batch["pipeline"] for batch in header["batches"]], ["surface_depth", "texsurface_depth"])
        self.assertTrue(all("net" in batch for batch in header["batches"]))
        self.assertLess(len(payload), 500_000, "the nets and one texture, not two evaluated grids")
        diff = np.abs(grid - net)
        self.assertLessEqual((diff.max(axis=2) > 24).mean(), .005)
        self.assertLessEqual(diff.max(), 8)

    def test_zoomed_sphere_has_no_facets(self):
        """Looking at the sphere's silhouette: at 16x the default sphere's
        grid shows its facets against a four times finer reference, the
        net evaluated at screen density shows far fewer, and at 64x none;
        at the normal view the net is the grid."""
        from tests.renderer_fixtures import build_scene

        def scene(resolution, zoom):
            scene = build_scene(Sphere(radius=1.0, resolution=resolution), resolution=(960, 540), samples=4)
            scene.camera.frame.scale(1 / zoom).move_to([1.0, 0, 0])
            scene.camera.refresh_uniforms()
            return scene

        grid, _, _, _ = self.render(scene((101, 51), 1), False)
        net, header, _, _ = self.render(scene((101, 51), 1), True)
        self.assertLessEqual(np.abs(grid - net).max(), 4, "at the normal view the net is the sample grid")
        for zoom, worst_grid, ratio in ((16, .0005, 2), (64, .001, 10)):
            with self.subTest(zoom=zoom):
                grid, _, _, _ = self.render(scene((101, 51), zoom), False)
                net, header, _, _ = self.render(scene((101, 51), zoom), True)
                fine, _, _, _ = self.render(scene((401, 201), zoom), False)
                facets = (np.abs(grid - fine).max(axis=2) > 24).mean()
                smooth = (np.abs(net - fine).max(axis=2) > 24).mean()
                self.assertGreater(facets, worst_grid, "the reference must expose the grid's facets")
                self.assertLess(smooth, facets / ratio)
                self.assertLessEqual(smooth, .005)
                self.assertGreater(header["batches"][0]["net"]["capacity"], 4)

    def test_every_surface_fixture_is_no_further_from_the_true_surface_as_nets(self):
        """The nets gate since B5.9 (docs/phase_b4_plan.md, "The flips";
        Taylor, 2026-09-29): every Surface fixture drawn from nets is no
        further from the true surface than drawn from Phase A's grids, by
        the pixels over 24/255 from a reference of the same frame (each
        surface's uv_func within 1/32 of a pixel, 16 times the samples per
        pixel, in each stack's order of a surface's triangles). Nets
        against grids, B5.4's gate, is reported and not judged: a net is
        drawn rounder than its grid, so it measured sameness to the old
        look."""
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        from tests.surface_fixtures import SURFACE_FIXTURES, against_reference

        nets, reference = WgpuRenderer(), WgpuRenderer()
        try:
            for name in SURFACE_FIXTURES:
                with self.subTest(fixture=name):
                    result = against_reference(SURFACE_FIXTURES[name](), self.driver, nets, reference)
                    self.assertGreater(result["grid_batches"], 0)
                    self.assertGreater(result["net_batches"], 0)
                    self.assertTrue(result["reference"]["within_tolerance"], result["reference"])
                    self.assertEqual(result["reference"]["net_defined"], 0, "each surface is its function's")
                    self.assertLessEqual(result["nets"]["pixels_rgb_over24"], result["grids"]["pixels_rgb_over24"],
                                         {key: result[key] for key in ("grids", "nets", "nets_vs_grids")})
        finally:
            nets.close()
            reference.close()

    def test_the_reference_is_the_true_surface_and_puts_the_scene_back(self):
        """The reference's own proof (tests/surface_fixtures.py): drawn
        supersampled through the clip transform's tiles, a frame is the
        frame the driver draws, to its edges' antialiasing; with the
        surfaces true it shows the facets a grid has at a zoom and it
        converges (a quarter of the tolerance moves no pixel over 24/255);
        the order of a surface's triangles moves the translucent fixture's
        picture and not an opaque one's; and the scene is put back as it
        was."""
        from unittest.mock import patch
        from manimcanvas.web.geometry import parse_geometry_message
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        from tests import surface_fixtures as fixtures
        from tests.phase_a import GeometryCache, serialize_scene

        reference = WgpuRenderer()
        try:
            for name in ("orbs", "orbit_demo"):
                scene = fixtures.SURFACE_FIXTURES[name]()
                with patch.dict(os.environ, fixtures.PHASE_A):
                    header, payload = parse_geometry_message(
                        serialize_scene(scene, GeometryCache(), renderer="phase_a"))
                plain = np.asarray(self.driver.render(header, payload), dtype=float)
                tiled = fixtures.supersampled(reference, header, payload)
                with self.subTest(fixture=name, check="tiles"):
                    self.assertLess(fixtures.difference(tiled, plain)["fraction_pixels_rgb_over24"], 5e-5)
                    self.assertLess(fixtures.difference(tiled, plain)["mean_rgb"], .1)
            scene = fixtures.SURFACE_FIXTURES["orbs"]()
            surfaces = fixtures.surfaces_of(scene)
            before = [(surface._data, surface._data.tobytes(), surface.resolution, surface.revision)
                      for surface in surfaces]
            grids, header = fixtures.draw(scene, self.driver, "phase_a", fixtures.PHASE_A)
            coarse, records = fixtures.reference_frames(scene, reference, header["camera"], header["resolution"])
            fine, fine_records = fixtures.reference_frames(scene, reference, header["camera"], header["resolution"],
                                                           tolerance=fixtures.REFERENCE_TOLERANCE / 4)
            self.assertGreater(sum(r["triangles"] for r in fine_records), 3 * sum(r["triangles"] for r in records))
            self.assertEqual(fixtures.difference(fine["grid"], coarse["grid"])["pixels_rgb_over24"], 0)
            self.assertEqual(fixtures.difference(coarse["grid"], coarse["net"])["pixels_rgb_over24"], 0,
                             "opaque: the order moves nothing")
            self.assertGreater(fixtures.difference(coarse["grid"], grids)["pixels_rgb_over24"], 1000,
                               "the grids' facets")
            for surface, (rows, data, shape, revision) in zip(surfaces, before):
                self.assertIs(surface._data, rows)
                self.assertEqual(surface._data.tobytes(), data)
                self.assertEqual(surface.resolution, shape)
                self.assertNotIn("get_shader_data", surface.__dict__)
                self.assertGreater(surface.revision, revision)
            again, _ = fixtures.draw(scene, self.driver, "phase_a", fixtures.PHASE_A)
            self.assertTrue(np.array_equal(again, grids))
            scene = fixtures.SURFACE_FIXTURES["translucent"]()
            _, header = fixtures.draw(scene, self.driver, "phase_a", fixtures.PHASE_A)
            orders, _ = fixtures.reference_frames(scene, reference, header["camera"], header["resolution"])
            self.assertGreater(fixtures.difference(orders["grid"], orders["net"])["pixels_rgb_over24"], 100,
                               "where a translucent surface overlaps itself, the order decides what shows")
            # Faces sorted back to front (always_sort_to_camera's updater):
            # grids draw the triangle indices' new order and the grid-order
            # reference follows it (0 pixels over 24/255 from grids here,
            # 8,036 from a reference in the cells' order); a net draws its
            # own order, and its reference does not move.
            for surface in fixtures.surfaces_of(scene):
                surface.sort_faces_back_to_front(scene.camera.get_location() - surface.get_center())
            sorted_grids, header = fixtures.draw(scene, self.driver, "phase_a", fixtures.PHASE_A)
            resorted, records = fixtures.reference_frames(scene, reference, header["camera"], header["resolution"])
            self.assertEqual([record["grid_order"] for record in records], ["sorted", "sorted"])
            self.assertGreater(fixtures.difference(orders["grid"], resorted["grid"])["pixels_rgb_over24"], 1000)
            self.assertEqual(fixtures.difference(orders["net"], resorted["net"])["pixels_rgb_over24"], 0)
            self.assertLess(fixtures.difference(resorted["grid"], sorted_grids)["pixels_rgb_over24"], 50)
        finally:
            reference.close()

    def test_one_dispatch_evaluates_what_changed_and_a_small_zoom_nothing(self):
        """B5.5: every changed net of a frame in one dispatch, gathered and
        copied out, pixel for pixel what evaluating each alone in place
        draws; a pan or a zoom that moves no step count evaluates nothing,
        and a driver that kept its outputs across the moves draws what a
        fresh driver draws."""
        from unittest.mock import patch
        from manimcanvas.web import gpu_net_geometry
        from manimcanvas.web.geometry import GeometryCache, parse_geometry_message, serialize_scene
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        from tests.surface_fixtures import NETS, orbs

        scene, drivers = orbs(), [WgpuRenderer(), WgpuRenderer(), WgpuRenderer()]
        caches = {id(driver): GeometryCache() for driver in drivers}
        evaluated = [[], [], []]
        for driver, calls in zip(drivers, evaluated):
            original = driver._evaluate_nets

            def counting(changed, *args, original=original, calls=calls, **kwargs):
                calls.append(len(gpu_net_geometry.plan_evaluation(
                    [(id(net["source"]), net["source_bytes"], net["size"], net["patches"]) for net in changed],
                    min(gpu_net_geometry.NET_SCRATCH_BUDGET, args[2]))))
                return original(changed, *args, **kwargs)
            driver._evaluate_nets = counting

        def draw(driver, budget=None):
            with patch.dict(os.environ, NETS):
                header, payload = parse_geometry_message(serialize_scene(scene, caches[id(driver)],
                                                                         renderer="triangles"))
            with patch.object(gpu_net_geometry, "NET_SCRATCH_BUDGET", budget or gpu_net_geometry.NET_SCRATCH_BUDGET):
                return np.asarray(driver.render(header, payload)), header

        try:
            gathered, header = draw(drivers[0])
            alone, _ = draw(drivers[1], budget=1)
            # A budget of a few nets: several dispatches reuse one scratch.
            several, _ = draw(drivers[2], budget=400_000)
            # The seventy nets are one run (B5.7), evaluated net by net.
            self.assertEqual([len(batch["net"]) for batch in header["batches"] if "net" in batch], [70])
            self.assertEqual(evaluated[:2], [[1], [70]], "one dispatch; seventy when none may share")
            self.assertGreater(evaluated[2][0], 5)
            self.assertTrue(np.array_equal(gathered, alone), "gathered and copied out, or evaluated in place")
            self.assertTrue(np.array_equal(gathered, several), "in one dispatch or in several")
            for move, evaluates in (("pan", False), (.98, False), (1 / .98, False), (.5, True), (2.2, True)):
                with self.subTest(move=move):
                    if move == "pan":
                        scene.camera.frame.shift([.2, -.1, 0])
                    else:
                        scene.camera.frame.scale(move)
                    scene.camera.refresh_uniforms()
                    before = [len(calls) for calls in evaluated]
                    kept, _ = draw(drivers[0])
                    self.assertEqual(len(evaluated[0]) > before[0], evaluates)
                    fresh_driver = WgpuRenderer()
                    try:
                        with patch.dict(os.environ, NETS):
                            header, payload = parse_geometry_message(
                                serialize_scene(scene, GeometryCache(), renderer="triangles"))
                        fresh = np.asarray(fresh_driver.render(header, payload))
                    finally:
                        fresh_driver.close()
                    # After the zoom out a fresh cache reserves for this
                    # zoom alone and the kept one keeps its larger
                    # reservation: the same steps, the same pixels.
                    self.assertTrue(np.array_equal(kept, fresh), "the kept outputs are what a fresh driver draws")
            self.assertTrue(all(count == 1 for count in evaluated[0]), "each evaluating frame is one dispatch")
        finally:
            for driver in drivers:
                driver.close()

    def test_net_runs_draw_what_each_net_draws(self):
        """B5.7: the orbs' seventy nets are one batch drawn in one draw with
        the index pattern of each member's steps, and draw pixel for pixel
        what seventy batches (MANIMS_NET_RUNS=0) and the capacity's pattern
        (zero-area triangles past the steps) draw, through a zoom walk and a
        play where some members move; the kept driver evaluates only the
        members that moved or whose steps did, and draws what a fresh one
        draws."""
        from unittest.mock import patch
        from manimcanvas.web import gpu_net_geometry
        from manimcanvas.web.geometry import GeometryCache, parse_geometry_message, serialize_scene
        from manimcanvas.web.wgpu_renderer import WgpuRenderer
        from tests.surface_fixtures import NETS, orbs

        scene = orbs()
        movers = [mob for index, mob in enumerate(scene.mobjects) if index % 3 == 0 and hasattr(mob, "resolution")]
        drivers = {name: WgpuRenderer() for name in ("runs", "each", "capacity")}
        caches = {name: GeometryCache() for name in drivers}
        evaluated, drawn = [], []
        original = drivers["runs"]._evaluate_nets

        def counting(changed, *args, **kwargs):
            evaluated.append(len(changed))
            return original(changed, *args, **kwargs)
        drivers["runs"]._evaluate_nets = counting
        pattern = drivers["runs"]._net_pattern

        def patterns(members):
            drawn.append(members)
            return pattern(members)
        drivers["runs"]._net_pattern = patterns
        indices, count = gpu_net_geometry.run_indices, gpu_net_geometry.run_count

        def at_capacity(rule):
            return lambda members: rule([(patches, capacity, capacity) for patches, capacity, _ in members])

        def draw(name, cache=None, driver=None):
            with patch.dict(os.environ, {**NETS, "MANIMS_NET_RUNS": "0" if name == "each" else "1"}):
                header, payload = parse_geometry_message(serialize_scene(
                    scene, caches[name] if cache is None else cache, renderer="triangles"))
            # "capacity" evaluates at the steps and draws the capacity's
            # pattern, as B5.5's driver did.
            with patch.object(gpu_net_geometry, "run_indices", at_capacity(indices) if name == "capacity" else indices), \
                    patch.object(gpu_net_geometry, "run_count", at_capacity(count) if name == "capacity" else count):
                return np.asarray((driver or drivers[name]).render(header, payload)), header

        try:
            moves = [None, .98, .5, .5, 1 / .98, 4, "play", "play", "play"]
            for index, move in enumerate(moves):
                with self.subTest(frame=index, move=move):
                    if move == "play":
                        for mob in movers:
                            mob.shift([.03, .02, 0])
                    elif move is not None:
                        scene.camera.frame.scale(move)
                        scene.camera.refresh_uniforms()
                    before = len(evaluated)
                    runs, header = draw("runs")
                    each, each_header = draw("each")
                    capacity, _ = draw("capacity")
                    fresh_driver = WgpuRenderer()
                    try:
                        fresh, _ = draw("runs", GeometryCache(), fresh_driver)
                    finally:
                        fresh_driver.close()
                    self.assertEqual([len(batch["net"]) for batch in header["batches"]], [70])
                    self.assertEqual(sum("net" in batch for batch in each_header["batches"]), 70)
                    self.assertTrue(np.array_equal(runs, each), "one run draws what seventy batches draw")
                    self.assertTrue(np.array_equal(runs, capacity), "the steps' pattern draws what the capacity's draws")
                    self.assertTrue(np.array_equal(runs, fresh), "the kept run draws what a fresh driver draws")
                    members = drawn[-1]
                    self.assertEqual(len(members), 70)
                    self.assertLess(gpu_net_geometry.run_count(members),
                                    sum(p * gpu_net_geometry.indices_per_patch(c) for p, c, _ in members))
                    if move == "play":
                        self.assertEqual(evaluated[before:], [len(movers)], "only the members that moved")
                    elif move == .98:
                        self.assertEqual(evaluated[before:], [], "a zoom that moves no step count evaluates nothing")
        finally:
            for driver in drivers.values():
                driver.close()

    def test_a_morph_between_unlike_shapes_has_their_pictures(self):
        """The first frame is the one's own and the last the other's, lit as
        they are, and half way there is no less to see than of either at
        half its size."""
        def pictures(mobject, step=lambda alpha: None, alphas=(0,)):
            scene, wire = build_scene(mobject, resolution=(480, 270), samples=4), GeometryCache()
            for alpha in alphas:
                step(alpha)
                header, payload = parse_geometry_message(serialize_scene(scene, wire))
                yield np.asarray(self.driver.render(header, payload), dtype=int)

        def seen(picture):
            return (np.abs(picture - picture[0, 0]).max(axis=2) > 24).sum()

        for (name, pair), switches in itertools.product(UNLIKE_SHAPES.items(), SURFACE_SWITCHES):
            pair = pair()
            with patch.dict(os.environ, switches):
                own = [next(pictures(shape)) for shape in pair]
                for way in (1, -1):
                    with self.subTest(name, first=str(pair[::way][0]), **switches):
                        first, second = pair[::way]
                        animation = Transform(first.copy(), second)
                        animation.begin()
                        start, middle, end = pictures(animation.mobject, animation.interpolate, (0, .5, 1))
                        for frame, wanted in zip((start, end), own[::way]):
                            self.assertLessEqual(np.abs(frame - wanted).max(), 1)
                        self.assertGreater(seen(middle), max(map(seen, own)) / 4.5)

    def test_a_surface_made_into_another_has_its_picture(self):
        """Every way and both ways round (SizeGoesWithTheRows), the frame
        after is the second surface's own, to a level of a channel."""
        def picture(mobject):
            header, payload = parse_geometry_message(serialize_scene(
                build_scene(mobject, resolution=(480, 270), samples=4), GeometryCache()))
            return np.asarray(self.driver.render(header, payload), dtype=int)

        for (name, pair), switches in itertools.product(
                {**UNLIKE_SIZES, **UNLIKE_SHAPES}.items(), SURFACE_SWITCHES[::2]):
            pair = pair()
            with patch.dict(os.environ, switches):
                pictures = [picture(surface) for surface in pair]
                self.assertGreater((np.abs(pictures[0] - pictures[1]).max(axis=2) > 24).sum(), 1000)
                for (first, second, wanted), (way, take_over) in itertools.product(
                        ((*pair, pictures[1]), (*pair[::-1], pictures[0])), TAKING_OVER.items()):
                    with self.subTest(name, first=str(first), way=way, **switches):
                        landed = take_over(first.copy(), second.copy())
                        self.assertLessEqual(np.abs(picture(landed) - wanted).max(), 1)

    def test_a_surface_that_closes_up_has_no_white_in_it(self):
        """EveryRowHasANormal, in the picture: from above, where the tip, the
        middle and the pole are in plain sight, and from the side."""
        from tests.surface_fixtures import viewed

        shapes = {"cone": Cone, "disc": Disk3D, "bowl": bowl}
        for (name, shape), phi, switches in itertools.product(shapes.items(), (0, 60), SURFACE_SWITCHES[::2]):
            with self.subTest(name, phi=phi, **switches), patch.dict(os.environ, switches):
                scene = viewed(shape(color=ORANGE), phi=phi, zoom=2.4, resolution=(480, 270))
                header, payload = parse_geometry_message(serialize_scene(scene, GeometryCache()))
                red, green, blue = np.moveaxis(np.asarray(self.driver.render(header, payload), dtype=int)[..., :3], 2, 0)
                self.assertGreater(np.count_nonzero(red > blue + 50), 1000, "the shape is there, and orange")
                self.assertEqual(np.count_nonzero(np.minimum(green, blue) > 200), 0)

    def test_camera_changes_resend_nothing_and_a_zoom_grows_the_reservation(self):
        from manimcanvas.web.geometry import GeometryCache
        from manimcanvas.web.triangle_scene import LeafCache
        from tests.renderer_fixtures import build_scene
        scene = build_scene(Sphere(radius=1.0), resolution=(480, 270), samples=4)
        cache, wire = LeafCache(), GeometryCache()
        first, payload, frame = self.frame(scene, True, cache=cache, wire=wire)
        self.driver.render(first, payload)
        self.assertTrue(first["net_data"])
        capacity = first["batches"][0]["net"]["capacity"]
        for step in range(4):
            scene.camera.frame.scale(.5).shift([.01, 0, 0])
            scene.camera.refresh_uniforms()
            header, payload, frame = self.frame(scene, True, cache=cache, wire=wire)
            self.driver.render(header, payload)
            self.assertEqual(payload, b"")
            self.assertEqual(header["net_data"], {})
            self.assertTrue(header["batches"][0]["cached"])
            self.assertEqual(frame.cache_stats["gpu_net_updates"], 1)
        self.assertGreater(header["batches"][0]["net"]["capacity"], capacity)
        self.assertGreater(header["batches"][0]["count"], first["batches"][0]["count"])
        # A moved surface is a new net.
        scene.mobjects[0].shift([0.2, 0, 0])
        header, payload, frame = self.frame(scene, True, cache=cache, wire=wire)
        self.assertTrue(payload)
        self.assertTrue(header["net_data"])
        self.assertEqual(frame.cache_stats["gpu_net_updates"], 2)


if __name__ == "__main__":
    unittest.main()
