from __future__ import annotations

from manimcanvas.animation.animation import Animation
from manimcanvas.constants import ORIGIN, OUT
from manimcanvas.constants import PI, TAU
from manimcanvas.utils import programs
from manimcanvas.utils.rate_functions import linear
from manimcanvas.utils.rate_functions import smooth
from manimcanvas.utils.space_ops import rotation_matrix_transpose

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from typing import Callable
    from manimcanvas.mobject.mobject import Mobject


class Rotating(Animation):
    def __init__(
        self,
        mobject: Mobject,
        angle: float = TAU,
        axis: np.ndarray = OUT,
        about_point: np.ndarray | None = None,
        about_edge: np.ndarray | None = None,
        run_time: float = 5.0,
        rate_func: Callable[[float], float] = linear,
        suspend_mobject_updating: bool = True,  # CE's Rotating inherits the default
        **kwargs
    ):
        self.angle = angle
        self.axis = axis
        self.about_point = about_point
        self.about_edge = about_edge
        super().__init__(
            mobject,
            run_time=run_time,
            rate_func=rate_func,
            suspend_mobject_updating=suspend_mobject_updating,
            **kwargs
        )

    def note_start(self) -> None:
        self._as_found = self.mobject.copy()
        self._pairs = list(zip(self.mobject.get_family(), self._as_found.get_family()))
        self._members = [(member, list(member.submobjects)) for member in self.mobject.get_family()]
        self._got_others = False

    def create_starting_mobject(self) -> Mobject:
        """The shape as the play found it. A GrowFromCenter that began first has
        shrunk it to a point, which would turn, and stay one."""
        self._found = self.__dict__.pop("_as_found")
        return self._found

    def begin(self) -> None:
        if "_as_found" not in self.__dict__:
            self.note_start()   # begun by hand
        self._frames = 0
        super().begin()
        programs.begin(self.starting_mobject)
        if programs.mode() != "off":
            # After the first frame the CPU path's rotate recomputes the
            # box it rotates about from the rows, which are the start's;
            # the start copy's box, recomputed, is that box.
            self.starting_mobject.refresh_bounding_box(recurse_down=True)
        programs.stamp(self)

    def interpolate_mobject(self, alpha: float) -> None:
        angle = self.rate_func(self.time_spanned_alpha(alpha)) * self.angle
        mode = programs.mode()
        # Counted whichever path draws it: a program may follow CPU frames
        # (programs.admits), and after any frame the box is the start's.
        first = self._frames == 0
        self._frames += 1
        if self._was_given_others():
            # The later of the two has the shape: with its new members it is
            # the start again, and in more than its points, since the Transform
            # fades some in and others out.
            self.mobject.become(self.starting_mobject.copy())
            self._start_from(self.mobject.copy())
        self._got_others |= any(len(member._data) != len(start._data) for member, start in self._pairs)
        if self.lag_ratio or self.mobject.get_family() != [member for member, _ in self._pairs]:
            self._turn_one_by_one(alpha)
            return
        if mode != "off" and self._program_frame(angle, mode, first):
            return
        for member, start in self._pairs:
            self._put_back(member, start)
        if not first:
            # Written through a view, which no box hears of: a box read
            # since the last frame (a label placed beside the shape) is the
            # turned shape's, and turning about it walks the shape away. On
            # the first frame the box is the mobject's own.
            self.mobject.refresh_bounding_box(recurse_down=True)
        self.mobject.rotate(
            angle,
            axis=self.axis,
            about_point=self.about_point,
            about_edge=self.about_edge,
        )

    def _was_given_others(self) -> bool:
        """Whether a Transform of the shape in the same play has given it other
        members, as it does when it begins and when it ends. A reveal takes
        some and gives them back, and an updater may add one."""
        family, starts = self.mobject.get_family(), dict(self._pairs)
        if family == list(starts):
            return False
        new = [member for member in family if member not in starts]
        return (any(member._is_animating for member in new)
                or bool(new) and not starts.keys() <= set(family)
                or any(len(member._data) != len(starts[member]._data) for member in family if member in starts))

    def _start_from(self, start: Mobject) -> None:
        self.starting_mobject = start
        self._pairs = list(zip(self.mobject.get_family(), start.get_family()))
        self._got_others = True

    def finish(self) -> None:
        if not self.mobject._is_animating and (self.starting_mobject is not self._found or self._was_given_others()):
            # The other animation is done, and the shape has its own members again.
            for member, members in self._members:
                member.set_submobjects(members)
            self.mobject.become(self._found)
            self._start_from(self._found)
        super().finish()

    def _put_back(self, member: Mobject, start: Mobject) -> None:
        if self._got_others:
            member.match_data(start)
        for key in member.pointlike_data_keys:
            member.data[key][:] = start.data[key]
        if "orientation" in member.uniforms:   # the camera's frame turns this, and not its points
            member.uniforms["orientation"][:] = start.uniforms["orientation"]

    def _turn_one_by_one(self, alpha: float) -> None:
        """The frame with a lag ratio, or where members come and go: each turns
        in its own time, about the point they all turn about. Turning one takes
        its own members along, which come after it and are put back for their
        own turns, or for good if they are none of the turn's."""
        turning = {member for member, _ in self._pairs}
        others = [(member, member.copy()) for member in self.mobject.get_family() if member not in turning]
        about_point = self.about_point
        if about_point is None and self.about_edge is not None:
            about_point = self.starting_mobject.get_bounding_box_point(self.about_edge)
        alpha = self.time_spanned_alpha(alpha)
        for index, (member, start) in enumerate(self._pairs):
            self._put_back(member, start)
            angle = self.get_sub_alpha(alpha, index, len(self._pairs)) * self.angle
            member.rotate(angle, axis=self.axis, about_point=about_point, about_edge=None)
        for member, as_it_was in others:
            member.match_data(as_it_was)

    def _program_frame(self, angle: float, mode: str, first: bool) -> bool:
        """The frame as an affine program on every member (docs/phase_b3_plan.md):
        the start's points rotated about the point the CPU path rotates
        about, which is the start's, since the points are the start's when
        it is computed. All or nothing, so a family whose members do not
        all align keeps the CPU path, and so does one with an updater, which
        moves the start on before what was recorded over it is read."""
        pairs = [(sm, start) for sm, start in self._pairs if sm.has_points() or start.has_points()]
        if not pairs or self.starting_mobject.has_updaters() or not all(
                hasattr(sm, "affine_program") and sm._aligned_source(start)
                and programs.admits(mode, self, sm) for sm, start in pairs):
            return False
        about_point = self.about_point
        if about_point is None and self.about_edge is not None:
            # The first frame reads the mobject's own box as the CPU path
            # does (nothing is pending yet, so the read costs nothing);
            # every later frame's CPU box is recomputed from the start's
            # points, which the refreshed start copy holds.
            source = self.mobject if first else self.starting_mobject
            about_point = source.get_bounding_box_point(self.about_edge)
        rot_matrix_T = rotation_matrix_transpose(angle, self.axis)
        for sm, start in pairs:
            sm.affine_program(start, rot_matrix_T, about_point, defer=programs.deferred(mode))
        self.mobject.refresh_bounding_box(recurse_down=True)
        return True


class Rotate(Rotating):
    """A turn that takes the shape round at its own size, about its centre
    unless ``about_point`` or ``about_edge`` says otherwise."""

    def __init__(
        self,
        mobject: Mobject,
        angle: float = PI,
        axis: np.ndarray | None = OUT,
        about_point: np.ndarray | None = None,
        about_edge: np.ndarray | None = None,
        run_time: float = 1,
        rate_func: Callable[[float], float] = smooth,
        **kwargs
    ):
        # CE's is a Transform, which is told the path to take. A turn has one.
        for name in ("path_arc", "path_arc_axis", "path_func"):
            kwargs.pop(name, None)
        super().__init__(
            mobject, angle, OUT if axis is None else axis, about_point,
            ORIGIN if about_edge is None else about_edge,
            run_time=run_time,
            rate_func=rate_func,
            **kwargs
        )
