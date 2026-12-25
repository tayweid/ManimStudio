from __future__ import annotations

import math

import numpy as np

from manimcanvas.constants import OUT
from manimcanvas.utils.bezier import interpolate
from manimcanvas.utils.space_ops import get_norm
from manimcanvas.utils.space_ops import rotation_matrix_transpose

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable
    from manimcanvas.typing import Vect3, Vect3Array


STRAIGHT_PATH_THRESHOLD = 0.01


def straight_path(
    start_points: np.ndarray,
    end_points: np.ndarray,
    alpha: float
) -> np.ndarray:
    """
    Same function as interpolate, but renamed to reflect
    intent of being used to determine how a set of points move
    to another set.  For instance, it should be a specific case
    of path_along_arc
    """
    return interpolate(start_points, end_points, alpha)


def path_along_arc(
    arc_angle: float, 
    axis: Vect3 = OUT
) -> Callable[[Vect3Array, Vect3Array, float], Vect3Array]:
    """
    If vect is vector from start to end, [vect[:,1], -vect[:,0]] is
    perpendicular to vect in the left direction.

    The arc turns about the axis. What vect has along the axis is covered in
    a straight line, alpha of the way at alpha.
    """
    if abs(arc_angle) < STRAIGHT_PATH_THRESHOLD:
        return straight_path
    if get_norm(axis) == 0:
        axis = OUT
    unit_axis = axis / get_norm(axis)

    def path(start_points, end_points, alpha):
        vects = end_points - start_points
        centers = start_points + 0.5 * vects
        if arc_angle != np.pi:
            centers += np.cross(unit_axis, vects / 2.0) / math.tan(arc_angle / 2)
        rot_matrix_T = rotation_matrix_transpose(alpha * arc_angle, unit_axis)
        result = centers + np.dot(start_points - centers, rot_matrix_T)
        # Turning about the axis moves nothing along it.
        along = np.dot(vects, unit_axis)
        if np.any(along):
            result = result + np.multiply.outer(alpha * along, unit_axis)
        return result

    return path


def clockwise_path() -> Callable[[Vect3Array, Vect3Array, float], Vect3Array]:
    return path_along_arc(-np.pi)


def counterclockwise_path() -> Callable[[Vect3Array, Vect3Array, float], Vect3Array]:
    return path_along_arc(np.pi)
