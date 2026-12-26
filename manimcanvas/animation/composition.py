from __future__ import annotations

import weakref

from manimcanvas.animation.animation import Animation
from manimcanvas.animation.animation import prepare_animation
from manimcanvas.mobject.mobject import _AnimationBuilder
from manimcanvas.mobject.mobject import Group
from manimcanvas.mobject.types.vectorized_mobject import VGroup
from manimcanvas.mobject.types.vectorized_mobject import VMobject
from manimcanvas.utils.bezier import interpolate
from manimcanvas.utils.iterables import remove_list_redundancies
from manimcanvas.utils.simple_functions import clip

from typing import TYPE_CHECKING, Union, Iterable
AnimationType = Union[Animation, _AnimationBuilder]

if TYPE_CHECKING:
    from typing import Callable, Optional

    from manimcanvas.mobject.mobject import Mobject
    from manimcanvas.scene.scene import Scene


DEFAULT_LAGGED_START_LAG_RATIO = 0.05


class AnimationGroup(Animation):
    _noted = False   # whether whoever begins it has called note_start

    def __init__(
        self,
        *args: AnimationType | Iterable[AnimationType],
        run_time: float = -1,  # If negative, default to sum of inputed animation runtimes
        lag_ratio: float = 0.0,
        group: Optional[Mobject] = None,
        group_type: Optional[type] = None,
        **kwargs
    ):
        animations = args[0] if isinstance(args[0], Iterable) else args
        self.animations = [prepare_animation(anim) for anim in animations]
        self.build_animations_with_timings(lag_ratio)
        self.max_end_time = max((awt[2] for awt in self.anims_with_timings), default=0)
        self.run_time = self.max_end_time if run_time < 0 else run_time
        self.lag_ratio = lag_ratio
        mobs = remove_list_redundancies([a.mobject for a in self.animations])
        if group is not None:
            self.group = group
        elif group_type is not None:
            self.group = group_type(*mobs)
        elif all(isinstance(mob, VMobject) for mob in mobs):
            self.group = VGroup(*mobs)
        else:
            self.group = Group(*mobs)

        super().__init__(
            self.group,
            run_time=self.run_time,
            lag_ratio=lag_ratio,
            **kwargs
        )

    def get_all_mobjects(self) -> Mobject:
        return self.group

    def note_start(self) -> None:
        self._noted = True
        for anim in self.animations:
            anim.note_start()

    def note_end(self) -> None:
        for anim in self.animations:
            anim.note_end()

    def begin(self) -> None:
        if not self._noted:
            self.note_start()   # begun by hand, as turn_animation_into_updater does
        self._noted = False
        self.group.set_animating_status(True)
        for anim in self.animations:
            anim.begin()
        # self.init_run_time()

    def add_to_scene(self, scene: Scene, shown: set[Mobject]) -> None:
        if not _holds_a_succession(self):
            super().add_to_scene(scene, shown)
            return
        for anim in self.animations:
            anim.add_to_scene(scene, shown)

    def turn_ends(self) -> list[float]:
        return [(start + part * (end - start)) / self.max_end_time
                for anim, start, end in self.anims_with_timings for part in anim.turn_ends()]

    def finish(self) -> None:
        self.group.set_animating_status(False)
        for anim in self.animations:
            anim.finish()

    def clean_up_from_scene(self, scene: Scene) -> None:
        for anim in self.animations:
            anim.clean_up_from_scene(scene)

    def update_mobjects(self, dt: float) -> None:
        for anim in self.animations:
            anim.update_mobjects(dt)

    def calculate_max_end_time(self) -> None:
        self.max_end_time = max(
            (awt[2] for awt in self.anims_with_timings),
            default=0,
        )
        if self.run_time < 0:
            self.run_time = self.max_end_time

    def build_animations_with_timings(self, lag_ratio: float) -> None:
        """
        Creates a list of triplets of the form
        (anim, start_time, end_time)
        """
        self.anims_with_timings = []
        curr_time = 0
        for anim in self.animations:
            start_time = curr_time
            end_time = start_time + anim.get_run_time()
            self.anims_with_timings.append(
                (anim, start_time, end_time)
            )
            # Start time of next animation is based on the lag_ratio
            curr_time = interpolate(
                start_time, end_time, lag_ratio
            )

    def interpolate(self, alpha: float) -> None:
        # Note, if the run_time of AnimationGroup has been
        # set to something other than its default, these
        # times might not correspond to actual times,
        # e.g. of the surrounding scene.  Instead they'd
        # be a rescaled version.  But that's okay!
        time = alpha * self.max_end_time
        for anim, start_time, end_time in self.anims_with_timings:
            anim_time = end_time - start_time
            if anim_time == 0:
                sub_alpha = 0
            else:
                sub_alpha = clip((time - start_time) / anim_time, 0, 1)
            anim.interpolate(sub_alpha)


def _holds_a_succession(animation: Animation) -> bool:
    return isinstance(animation, Succession) or (
        isinstance(animation, AnimationGroup) and any(map(_holds_a_succession, animation.animations)))


class Succession(AnimationGroup):
    """The animations one after the other, drawn as if each were played on its
    own: its mobject comes into the scene at its turn, and what it removes is
    gone after it."""

    # The scene that plays it, or None while something else runs it, as
    # turn_animation_into_updater does with mobjects that are on screen
    # already. Weakly, or a checkpoint's copy of it would copy the scene.
    playing_scene: weakref.ref[Scene] | None = None

    def __init__(
        self,
        *animations: Animation,
        lag_ratio: float = 1.0,
        **kwargs
    ):
        super().__init__(*animations, lag_ratio=lag_ratio, **kwargs)

    def begin(self) -> None:
        assert len(self.animations) > 0
        self.playing_scene = None
        self._time_passed = 0
        self.active_index = 0
        self.active_animation = self.animations[0]
        self.active_animation.begin()

    def add_to_scene(self, scene: Scene, shown: set[Mobject]) -> None:
        self.playing_scene = weakref.ref(scene)
        self.active_animation.add_to_scene(scene, shown)

    def turn_ends(self) -> list[float]:
        run_times = [anim.get_run_time() for anim in self.animations]
        ends, start = [], 0
        for anim, run_time in zip(self.animations, run_times):
            ends += [start + part * run_time for part in (*anim.turn_ends(), 1)]
            start += run_time
        return [end / start for end in ends] if start else []

    def note_end(self) -> None:
        self._activate(len(self.animations) - 1)
        self.active_animation.note_end()

    def finish(self) -> None:
        self._activate(len(self.animations) - 1)
        self.active_animation.finish()

    def clean_up_from_scene(self, scene: Scene) -> None:
        if self.playing_scene is None:
            super().clean_up_from_scene(scene)
        else:   # the others were cleaned up at the end of their turns
            self.active_animation.clean_up_from_scene(scene)

    def update_mobjects(self, dt: float) -> None:
        # Told before the step is taken, in which another's turn may come
        self._time_passed = dt

    def interpolate(self, alpha: float) -> None:
        index, subalpha = self._turn_at(alpha)
        self._activate(index)
        self.active_animation.update_mobjects(self._time_passed)
        self._time_passed = 0
        self.active_animation.interpolate(subalpha)

    def _turn_at(self, alpha: float) -> tuple[int, float]:
        """Whose turn it is at ``alpha``, and how far into it: each has the
        part of the whole that its own run time is."""
        run_times = [anim.get_run_time() for anim in self.animations]
        time = max(alpha, 0) * sum(run_times)
        if alpha < 1:
            for index, run_time in enumerate(run_times):
                if time < run_time:
                    return index, time / run_time
                time -= run_time
        return len(run_times) - 1, 1.0

    def _activate(self, index: int) -> None:
        """Finish the active animation and begin the one at ``index``, after
        playing through any between them: a step can be longer than an
        animation, and a skipped play is one step."""
        scene = self.playing_scene and self.playing_scene()
        while self.active_index != index:
            if scene is not None and scene.skip_animations:
                self.active_animation.note_end()
            self.active_animation.finish()
            if scene is not None:
                self.active_animation.clean_up_from_scene(scene)
            self.active_index = min(self.active_index + 1, index)
            turn = self.active_animation = self.animations[self.active_index]
            if scene is not None:
                scene.update_mobjects(0)   # as at the end of any play
                shown = set(scene.get_mobject_family_members())
                if turn.mobject not in shown:
                    turn.mobject.update()   # what it is placed by may have moved
            turn.note_start()
            turn.begin()
            if scene is not None:
                turn.add_to_scene(scene, shown)


class LaggedStart(AnimationGroup):
    def __init__(
        self,
        *animations,
        lag_ratio: float = DEFAULT_LAGGED_START_LAG_RATIO,
        **kwargs
    ):
        super().__init__(*animations, lag_ratio=lag_ratio, **kwargs)


class LaggedStartMap(LaggedStart):
    def __init__(
        self,
        anim_func: Callable[[Mobject], Animation],
        group: Mobject,
        run_time: float = 2.0,
        lag_ratio: float = DEFAULT_LAGGED_START_LAG_RATIO,
        **kwargs
    ):
        anim_kwargs = dict(kwargs)
        anim_kwargs.pop("lag_ratio", None)
        super().__init__(
            *(anim_func(submob, **anim_kwargs) for submob in group),
            run_time=run_time,
            lag_ratio=lag_ratio,
            group=group
        )
