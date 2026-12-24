"""The ``MANIMS_PROGRAMS`` switch (docs/phase_b3_plan.md).

``gpu`` (the default): a supported animation records its program on the
mobject and leaves the rows unwritten; the program is drawn, and a read of
the rows evaluates it on the CPU first (``Mobject.data``), so a reader sees
what is drawn. ``shadow``: the rows are written as well, and the two must
agree to the pixel. ``off``: animations rewrite rows on the CPU and the
renderer draws them. In every mode a program is recorded only over rows its
own animation left there (``admits``, ``stamp``), so a member that another
writer changes in the same play keeps the CPU path, which composes the two,
from that write to the play's end. The play's end is exact in every mode:
``Transform.finish`` writes the final rows.
"""

from __future__ import annotations

import os

MODES = ("off", "shadow", "gpu")
# The mode where MANIMS_PROGRAMS says nothing: what the default renderer
# ("triangles", manimcanvas/web/geometry.py) and the animations under it use,
# since 2026-10-07.
DEFAULT_MODE = "gpu"

# Set by the viewer while a forced renderer is selected ("gpu" for Phase
# B), so the plays that follow write what it draws; None defers to the
# environment and the default. The animations read mode() at their begin,
# the serializer reads what the selected renderer asks for (env_mode() for
# the default, so an export or a checkpoint still made while a forced
# renderer is on screen keeps its own rules).
_override: str | None = None


def env_mode() -> str:
    value = os.environ.get("MANIMS_PROGRAMS", DEFAULT_MODE)
    if value not in MODES:
        raise ValueError("MANIMS_PROGRAMS must be 'off', 'shadow' or 'gpu'")
    return value


def mode() -> str:
    return _override if _override is not None else env_mode()


def set_override(value: str | None) -> None:
    global _override
    if value is not None and value not in MODES:
        raise ValueError(f"program mode must be one of {MODES}")
    _override = value


def deferred(mode: str) -> bool:
    """Whether a program recorded in ``mode`` leaves the rows to the GPU
    (and to the first read), as ``gpu`` does; ``shadow`` writes them as
    well."""
    return mode == "gpu"


def admits(mode: str, animation, member) -> bool:
    """Whether ``animation`` may record a program on ``member`` this frame.
    Never under ``off``; otherwise only while the member is as the animation
    last left it (``animation.program_revisions``, noted by ``stamp``; None
    before the first note): a program is drawn from its sources' rows, so
    over a member that another writer has changed since, a second animation
    of the mobject in the same play or an updater, it would hide what that
    writer put there, which the CPU path keeps. A member whose rows another
    writer has written stays refused until the next begin
    (``animation.program_refused``): the CPU path keeps that write for the
    rest of the play, and the sources never hold it. A change that leaves
    the rows alone (a depth test, a uniform) drops no program and refuses
    the one frame."""
    if mode == "off" or id(member) in animation.program_refused:
        return False
    if animation.program_revisions is None:
        return True
    revision, program = animation.program_revisions.get(id(member), (None, None))
    if revision == member.revision:
        return True
    if member.has_points() and (program is None or member._program is not program):
        # The write dropped the program this animation left pending; where
        # it had left none, nothing says what changed.
        animation.program_refused.add(id(member))
    return False


def stamp(animation) -> None:
    """Note the revisions of ``animation``'s family, and the programs
    pending on it, as it leaves them: at the end of the begin of an
    animation that records programs, and after each of its frames
    (``Animation.interpolate``), for ``admits`` to compare on the next.
    Under ``off`` nothing is noted, so nothing is compared or kept."""
    if mode() == "off":
        animation.program_revisions = None
        return
    animation.program_revisions = {id(member): (member.revision, member._program)
                                   for member in animation.mobject.get_family()}


def begin(*mobjects) -> None:
    """At an animation's begin, make the program sources among ``mobjects``
    (the families it zips) ready (``freshen``). Under ``off`` nothing is
    touched."""
    if mode() != "off":
        for mobject in mobjects:
            freshen(mobject)


def freshen(mobject) -> None:
    """Compute a program source's derived columns (joint angles, unit
    normal) once, at an animation's begin: the renderer refreshes them on
    the animated rows when it reads them, and a program's rows are never
    read, so the sources carry them instead."""
    from manimcanvas.mobject.types.vectorized_mobject import VMobject
    for member in mobject.get_family():
        if isinstance(member, VMobject) and member.get_num_points() >= 3:
            member.get_joint_angles()
            member.get_unit_normal()
            # The base point rows, as get_shader_data sets them on a read.
            member.write_base_points()
