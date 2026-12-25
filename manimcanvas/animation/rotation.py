from __future__ import annotations

from manimcanvas.animation.animation import Animation
from manimcanvas.animation.transform import RECUT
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
    """A turn that takes the shape round at its own size, about its centre
    unless ``about_point`` or ``about_edge`` says otherwise."""

    _noted = False   # whether whoever begins it has called note_start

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
        self.about_edge = ORIGIN if about_edge is None else about_edge
        super().__init__(
            mobject,
            run_time=run_time,
            rate_func=rate_func,
            suspend_mobject_updating=suspend_mobject_updating,
            **kwargs
        )

    def note_start(self) -> None:
        self._noted = True
        self._found = self.mobject.copy()
        self._members = [(member, list(member.submobjects)) for member in self.mobject.get_family()]
        RECUT.difference_update(self.mobject.get_family())

    def create_starting_mobject(self) -> Mobject:
        """The shape as the play found it. A GrowFromCenter that began first has
        shrunk it to a point, which would turn, and stay one."""
        return self._found

    def get_all_families_zipped(self) -> zip[tuple[Mobject]]:
        return zip((member for member, _ in self._members), self.starting_mobject.get_family())

    def begin(self) -> None:
        if not self._noted:
            self.note_start()   # begun by hand
        self._noted = False
        self._pairs = None
        super().begin()
        programs.begin(self.starting_mobject)
        programs.stamp(self)

    def interpolate_mobject(self, alpha: float) -> None:
        angle = self.rate_func(self.time_spanned_alpha(alpha)) * self.angle
        mode = programs.mode()
        first = self._pairs is None
        if first:
            self._pairs = list(self.families)
            self.starting_mobject.refresh_bounding_box(recurse_down=True)   # it turns about this one's
        if not self._is_as_paired():
            self._take_back()
        if self.lag_ratio or not self._is_as_paired():
            self._turn_one_by_one(alpha)
            return
        # Over the first frame only where the rows are still the start's: a program
        # draws those, and would hide what an animation that began before wrote.
        if mode != "off" and (not first or self._is_its_start()) and self._program_frame(angle, mode):
            return
        for member, start in self._pairs:
            self._put_back(member, start)
        self.mobject.rotate(angle, axis=self.axis, about_point=self._middle())
        if angle == 0:
            # Turned by nothing the points are only rounded, and a colour that
            # changes beside the turn would take them for changed and write them.
            for member, start in self._pairs:
                self._put_back(member, start)

    def _middle(self) -> np.ndarray:
        """What it turns about: the start's, which stands still and is worked out
        once. The shape's own may have been read since the last frame, by a label
        placed beside it, and would walk the shape away."""
        if self.about_point is not None:
            return self.about_point
        return self.starting_mobject.get_bounding_box_point(self.about_edge)

    def _is_as_paired(self) -> bool:
        return self.mobject.get_family() == [member for member, _ in self._pairs]

    def _is_its_start(self) -> bool:
        """Whether nothing has written it since, but for what a read works out
        from the points."""
        return all(member._program is None and all(
            member._data[key].tobytes() == start._data[key].tobytes()
            for key in member._data.dtype.names if key not in member.derived_data_keys
        ) for member, start in self._pairs)

    def _take_back(self) -> None:
        """The later of two animations has the shape. Where another has given
        one of these other members, as a Transform does when it begins and when
        it ends, that one is its start again under the members it has now, and in
        more than its points, since a Transform fades some in and others out."""
        starts, members, seen, others = dict(self._pairs), dict(self._members), set(), False
        for member in self.mobject.get_family():
            if member in seen or member not in starts or not self._was_given_others(member, starts, members):
                continue
            member.become(starts[member])
            family = member.get_family()
            starts.update(zip(family, member.copy().get_family()))
            RECUT.update(family)
            seen.update(family)
            others = True
        if others:
            family = dict.fromkeys(self.mobject.get_family())
            self._pairs = [(member, starts[member]) for member in family if member in starts]
            self._pairs += [(member, start) for member, start in starts.items()
                            if member not in family and member not in RECUT]

    @staticmethod
    def _was_given_others(member: Mobject, starts: dict[Mobject, Mobject], members: dict[Mobject, list[Mobject]]) -> bool:
        """A reveal takes members and gives them back, and an updater may add
        one: neither has the shape."""
        if member in RECUT:
            return [starts.get(each) for each in member.get_family()] != starts[member].get_family()
        new = [each for each in member.submobjects if each not in starts]
        return (any(each._is_animating for each in new)
                or bool(new) and not set(members[member]) <= set(member.submobjects))

    def finish(self) -> None:
        if not self.mobject._is_animating and any(member in RECUT for member, _ in self._members):
            # The other animation is done, and what it had has its own members again.
            for member, members in self._members:
                if member in RECUT:
                    member.set_submobjects(members)
            self._pairs, whole = list(self.families), set()
            for member, start in self._pairs:
                if member in RECUT and member not in whole:
                    member.become(start)
                    whole.update(member.get_family())
        super().finish()

    def _put_back(self, member: Mobject, start: Mobject) -> None:
        if len(member._data) != len(start._data):
            RECUT.add(member)
        if member in RECUT:
            member.match_data(start)
            member.set_uniforms(start.uniforms)
            return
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
        about_point, alpha = self._middle(), self.time_spanned_alpha(alpha)
        for index, (member, start) in enumerate(self._pairs):
            self._put_back(member, start)
            angle = self.get_sub_alpha(alpha, index, len(self._pairs)) * self.angle
            member.rotate(angle, axis=self.axis, about_point=about_point, about_edge=None)
            if angle == 0:
                self._put_back(member, start)   # not rounded either
        for member, as_it_was in others:
            member.match_data(as_it_was)

    def _program_frame(self, angle: float, mode: str) -> bool:
        """The frame as an affine program on every member (docs/phase_b3_plan.md):
        the start's points rotated about the point the CPU path rotates
        about. All or nothing, so a family whose members do not all align
        keeps the CPU path, and so does one with an updater, which moves the
        start on before what was recorded over it is read."""
        pairs = [(sm, start) for sm, start in self._pairs if sm.has_points() or start.has_points()]
        if not pairs or self.starting_mobject.has_updaters() or not all(
                hasattr(sm, "affine_program") and sm._aligned_source(start)
                and programs.admits(mode, self, sm) for sm, start in pairs):
            return False
        about_point = self._middle() if angle else ORIGIN   # which rounds nothing
        rot_matrix_T = rotation_matrix_transpose(angle, self.axis)
        for sm, start in pairs:
            sm.affine_program(start, rot_matrix_T, about_point, defer=programs.deferred(mode))
        self.mobject.refresh_bounding_box(recurse_down=True)
        return True


class Rotate(Rotating):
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
            mobject, angle, OUT if axis is None else axis, about_point, about_edge,
            run_time=run_time,
            rate_func=rate_func,
            **kwargs
        )
