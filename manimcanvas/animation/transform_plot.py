"""One plot into another, part by part, the parts matched by their keys.

Every part of a plot (manimcanvas/plotting/) carries a ``key`` that says
what it stands for: ``("point", 17)`` is row 17 of the data, ``("line",
"yes")`` the line of one group, ``("tick", "x", 10.0, 0)`` the number at
ten. Two plots of the same data hold many of the same keys, so one can
become the other with each thing on the page going to where that same
thing is next. Nothing here knows what a plot is beyond those keys, and
any group whose parts carry them can be animated this way.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import groupby

import numpy as np

from manimcanvas.animation.animation import Animation
from manimcanvas.animation.transform import Transform
from manimcanvas.mobject.mobject import Mobject
from manimcanvas.mobject.types.dot_cloud import DotCloud
from manimcanvas.mobject.types.vectorized_mobject import VMobject
from manimcanvas.scene import function_scene
from manimcanvas.utils.paths import straight_path

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from manimcanvas.scene.scene import Scene


# When each part's paint changes, as a span of the whole. The plot makes
# one move: what leaves is gone early in it and what arrives comes late, so
# two labels that take each other's place are not read through one another.
LEAVING, STAYING, ARRIVING = (0.0, 0.45), (0.0, 1.0), (0.4, 1.0)

# Marks with a key for each row of the data, which leaves their panel out
ROWS = ("point", "residual", "square")
# Marks that stand for a group of rows. One made without telling the
# groups apart matches each group's: a pooled line splits into theirs.
GROUPED = ("line", "band", "area", "centre", "whisker", "mean")
# The rest (axes, ticks, titles, headings) match one for one. A second
# panel's axes appear where they belong: numbers sliding out through the
# first panel's could not be read.

# How a plot writes an axis that measures the same thing with the rest of
# a model held still: "wage adjusted for age" is in the units of "wage"
ADJUSTED = " adjusted for "

# What is drawn over what, as a plot stacks its parts (Panel.PARTS in
# manimcanvas/plotting/marks.py). While panels part or come together the
# marks of all of them are drawn layer by layer, or one panel's dots would
# jump in front of the line they were behind.
LAYERS = ("axes", "tickmark", "area", "band", "square", "bar", "rule", "link", "residual",
          "point", "whisker", "line", "centre", "mean", "gap", "note", "name",
          "tick", "title", "strip", "legend")

# A DotCloud's edge matches a Dot's of the same radius, from 720 lines to
# 2160, with this much blur, in pixels, and this much more radius, in frame
# units: within half a pixel, the most of it toward the sides of the frame,
# where a cloud's dots face the camera and a Dot faces the page.
CLOUD_BLUR, CLOUD_REACH = 0.5, 0.0015


class Part(NamedTuple):
    """One drawn member of a plot and what it stands for."""
    mobject: Mobject
    name: tuple | None          # its key, without the panel
    words: str | None           # what it is a letter of
    piece: int                  # its place among the members of that name
    panel: tuple


class Move(NamedTuple):
    """One thing on screen during the play. ``layer`` is how far forward
    it is drawn, ``shown`` says at which of its two ends it can be seen,
    ``span`` when its paint changes, and ``ride`` how far off its place it
    is at the end it cannot be seen at."""
    start: Mobject
    end: Mobject
    kind: object
    layer: int
    shown: tuple
    span: tuple
    ride: np.ndarray | None = None


def _same_value(value):
    """A tick's value as two plots both have it, whatever each added up
    to reach it."""
    return float(f"{value:.9g}") if isinstance(value, (float, np.floating)) else value


def _named(key, panel: tuple) -> tuple[tuple | None, tuple]:
    """(what a key names, the panel it is in). A key written for a panel
    ends with the panel's own."""
    if key is None:
        return None, panel
    key = key if isinstance(key, tuple) else (key,)
    kind = key[0] if key else None
    if kind in ROWS:
        return key, panel
    if kind in ("tick", "tickmark") and len(key) > 2:
        return (kind, key[1], _same_value(key[2])), key[3:] or panel
    if kind == "title":
        return key[:2], key[2:] or panel
    if panel and len(key) > len(panel) and key[-len(panel):] == panel:
        return key[:-len(panel)], panel
    return key, panel


def _parts(root) -> list[Part]:
    """Every member of `root` that draws, in the order it is drawn."""
    found, titles = [], {}

    def walk(mobject, key, panel, places):
        own = getattr(mobject, "key", None)
        if own is not None:
            key, places = own, defaultdict(int)
            if isinstance(own, tuple) and own[:1] == ("panel",):
                panel = own[1:]
            if isinstance(own, tuple) and own[:1] == ("title",):
                titles[own[1:]] = " ".join(
                    word.string for word in mobject.get_family()
                    if isinstance(getattr(word, "string", None), str))
        name, where = _named(key, panel)
        if isinstance(getattr(mobject, "string", None), str):
            letters(mobject, name, where)
            return
        if mobject.has_points():
            found.append(Part(mobject, name, None, places[None], where))
            places[None] += 1
        for child in mobject.submobjects:
            walk(child, key, panel, places)

    def letters(word, name, where):
        """A text's glyphs, each a letter of its text up to the end of its
        own word: so "wage" and "wage adjusted for age" share their first
        word, and a title that gains words keeps the ones it had."""
        glyphs = word.family_members_with_points()
        so_far, ends = [], []
        for each in word.string.split():
            so_far.append(each)
            ends += [" ".join(so_far)] * len(each)
        if len(ends) != len(glyphs):      # a ligature, or not plain text
            ends = [word.string] * len(glyphs)
        # Words are a name of their own where nothing gave them a key
        name = ("words",) if name is None else name
        found.extend(Part(glyph, name, end, place, where)
                     for place, (glyph, end) in enumerate(zip(glyphs, ends)))

    walk(root, None, (), defaultdict(int))
    # A number on an axis is a value of what the axis measures: ten years
    # of schooling do not become ten of age
    for i, part in enumerate(found):
        if part.name and part.name[0] in ("tick", "tickmark"):
            kind, axis, *value = part.name
            title = titles.get((axis, *part.panel), titles.get((axis,), ""))
            found[i] = part._replace(name=(kind, axis, title.split(ADJUSTED)[0], *value))
    return found


def _alike(a: Part, b: Part) -> bool:
    """Whether one of two marks is the other made without telling some
    groups apart: a pooled line and any group's line. A name in brackets
    is no group's but another sort of line, such as a check on the first."""
    if a.name[0] != b.name[0] or len(a.name) != len(b.name) or a.piece != b.piece:
        return False
    pooled = lambda one, other: all(
        x == y or x in (None, "") and not isinstance(y, tuple) for x, y in zip(one, other))
    return pooled(a.name, b.name) or pooled(b.name, a.name)


def _fits(a: Part, b: Part) -> bool:
    return a.mobject._data.dtype == b.mobject._data.dtype


def _kind(part: Part):
    return part.name[0] if part.name else None


def _match(old: list[Part], new: list[Part]):
    """({new: old}, {new: old} of the copies, {old: new} of those that
    merge), by index. The first are one to one, by what the parts stand
    for: in the same panel, then in any, then a title by its words alone
    (a variable that changes axis) and a mark by the group it pools."""
    partner, taken = {}, set()

    def pair(identity):
        waiting = defaultdict(list)
        for i in reversed(range(len(old))):
            if i not in taken and (key := identity(old[i])) is not None:
                waiting[key].append(i)
        for j, part in enumerate(new):
            if j in partner or (key := identity(part)) is None:
                continue
            if waiting.get(key) and _fits(old[waiting[key][-1]], part):
                partner[j] = waiting[key].pop()
                taken.add(partner[j])

    pair(lambda p: None if p.name is None else p[1:])
    pair(lambda p: None if p.name is None else p[1:4])
    pair(lambda p: (p.words, p.piece) if _kind(p) == "title" and p.words else None)

    old_groups = [i for i, part in enumerate(old) if _kind(part) in GROUPED]
    new_groups = [j for j, part in enumerate(new) if _kind(part) in GROUPED]
    alike = lambda i, j: _alike(old[i], new[j]) and _fits(old[i], new[j])
    for j in new_groups:
        if j not in partner:
            free = next((i for i in old_groups if i not in taken and alike(i, j)), None)
            if free is not None:
                partner[j] = free
                taken.add(free)

    # What is left has no partner of its own. A row drawn once here and
    # in two panels there comes out of its one dot, and the other way it
    # goes into it; a line does the same with its groups' lines.
    first_old, first_new = {}, {}
    for index, parts in ((first_old, old), (first_new, new)):
        for i, part in enumerate(parts):
            if _kind(part) in ROWS or _kind(part) in GROUPED:
                index.setdefault(part[1:4], i)
    copies, merges = {}, {}
    for j, part in enumerate(new):
        if j in partner or _kind(part) not in ROWS + GROUPED:
            continue
        source = first_old.get(part[1:4])
        if source is None and _kind(part) in GROUPED:
            source = next((i for i in old_groups if alike(i, j)), None)
        if source is not None and _fits(old[source], part):
            copies[j] = source
    for i, part in enumerate(old):
        if i in taken or _kind(part) not in ROWS + GROUPED:
            continue
        goal = first_new.get(part[1:4])
        if goal is None and _kind(part) in GROUPED:
            goal = next((j for j in new_groups if alike(i, j)), None)
        if goal is not None and _fits(part, new[goal]):
            merges[i] = goal
    return partner, copies, merges


def _layers(parts) -> list[int]:
    """How far forward each part is drawn. What is no part of a plot stays
    with what it was drawn after."""
    layers, layer = [], -1
    for part in parts:
        if _kind(part) in LAYERS:
            layer = LAYERS.index(_kind(part))
        layers.append(layer)
    return layers


def _moves(source, target) -> list[Move]:
    """What is on screen between the two plots, from the back forward."""
    old, new = _parts(source), _parts(target)
    partner, copies, merges = _match(old, new)
    # Words that come or go ride with the ones that stay: a title that
    # gains "adjusted for age" fades them in beside its "wage" on the way
    comes, goes = {}, {}
    for j, i in partner.items():
        if new[j].words and new[j].name == old[i].name:
            by = old[i].mobject.get_center() - new[j].mobject.get_center()
            comes.setdefault((new[j].name, new[j].panel), by)
            goes.setdefault((old[i].name, old[i].panel), -by)
    ride = lambda rides, part: rides.get((part.name, part.panel)) if part.words else None

    # In the target's order, what leaves just behind what it was behind
    place = {i: j for j, i in partner.items()}
    before, waiting = defaultdict(list), []
    for i, (part, layer) in enumerate(zip(old, _layers(old))):
        what = part.mobject, _kind(part), layer
        if i in place:
            before[place[i]] += waiting
            waiting = []
        elif i in merges:
            goal = new[merges[i]].mobject
            waiting.append(Move(what[0], goal, *what[1:], (1, 0), STAYING))
        else:
            waiting.append(Move(what[0], *what, (1, 0), LEAVING, ride(goes, part)))
    moves = []
    for j, (part, layer) in enumerate(zip(new, _layers(new))):
        what = part.mobject, _kind(part), layer
        moves += before[j]
        if j in partner:
            moves.append(Move(old[partner[j]].mobject, *what, (1, 1), STAYING))
        elif j in copies:
            # Clear at first, or there would be two where there was one
            moves.append(Move(old[copies[j]].mobject, *what, (0, 1), STAYING))
        else:
            moves.append(Move(what[0], *what, (0, 1), ARRIVING, ride(comes, part)))
    return sorted(moves + waiting, key=lambda move: move.layer)


def _discs(dots) -> tuple:
    """(centres, radii, colours, which of them are) of `dots` as filled
    circles: round, flat to the page, one colour and no outline."""
    count = len(dots)
    centres, radii, colours = np.zeros((count, 3)), np.zeros(count), np.zeros((count, 4))
    round_ = np.zeros(count, dtype=bool)
    by_size = defaultdict(list)
    for i, dot in enumerate(dots):
        data = dot.data
        if isinstance(dot, VMobject) and len(data) >= 9 and len(data) % 2 and not dot.depth_test:
            by_size[len(data)].append((i, data))
    for size, members in by_size.items():
        where = np.array([i for i, _ in members])
        rows = np.stack([data for _, data in members])
        points = rows["point"].astype(float)
        ends, handles = points[:, :-1:2], points[:, 1::2]
        middle = ends.mean(axis=1)
        far = np.linalg.norm(ends - middle[:, None], axis=2)
        radius = far.mean(axis=1)
        # The control point of an arc of a circle stands this far out
        out = np.linalg.norm(handles - middle[:, None], axis=2) * np.cos(np.pi / (size // 2))
        near = 5e-3 * radius[:, None]
        fill = rows["fill_rgba"]
        round_[where] = (
            (radius > 0)
            & (np.abs(far - radius[:, None]) <= near).all(axis=1)
            & (np.abs(out - radius[:, None]) <= near).all(axis=1)
            & (np.ptp(points[:, :, 2], axis=1) <= near[:, 0])
            & (np.abs(fill - fill[:, :1]) <= 1e-6).all(axis=(1, 2))
            & (rows["stroke_width"] * rows["stroke_rgba"][:, :, 3:] == 0).all(axis=(1, 2)))
        centres[where], radii[where], colours[where] = middle, radius, fill[:, 0]
    return centres, radii, colours, round_


def _alone(member, shown, ride=None):
    """A copy of one member without what is under it."""
    copy = member.copy()
    if copy.submobjects:
        copy.set_submobjects([])
    if copy.updaters:       # its ends are where it is now
        copy.clear_updaters()
    if not shown:
        copy.set_opacity(0)
        if ride is not None:
            copy.shift(ride)
    return copy


class _Dots(DotCloud):
    """The dots of a scatter while they move, among a VGroup's paths."""

    def get_joint_angles(self, refresh: bool = False):
        """What a VGroup asks of each of its family as an animation of it
        begins and ends. Dots have none."""


def _cloud(like, centres, radii, colours, shown):
    cloud = _Dots(centres, anti_alias_width=CLOUD_BLUR)
    cloud.set_radii(radii + CLOUD_REACH)
    rgba = np.array(colours)
    rgba[:, 3] *= shown
    cloud.data["rgba"][:] = rgba
    cloud.uniforms["is_fixed_in_frame"] = like.uniforms.get("is_fixed_in_frame", 0.0)
    return cloud


class TransformPlot(Transform):
    """Turn the plot `source` into the plot `target`, each part going to
    the part that has its key.

        strip = plot("wage ~ 1", df, kind="strip")
        scatter = plot("wage ~ educ", df)
        add(strip)
        play(TransformPlot(strip, scatter))

    Row 17's dot travels to where row 17 is in the other plot, lines and
    bands bend into their new shapes, numbers both axes have slide to
    their new places, and what the other plot has no such part for fades.
    Where the two split the data differently, a part comes out of the one
    that pooled it: one line becomes each group's, one dot the same row's
    in each panel; and the other way they come together.

    Afterwards `target` itself is in the scene, exactly as it was made,
    where `source` stood in the drawing order, as with
    ReplacementTransform. `source` is out of the scene and unchanged, so
    it can be shown again, or transformed into again. What moves in
    between is copies: a change made to either plot during the play is not
    seen until it is over.

    A scatter's dots move as one DotCloud, whatever their number, so a
    play of thousands costs about what a play of tens does. A dot that has
    been given an outline or another shape moves as it is.
    """
    replace_mobject_with_target_in_scene = True

    def __init__(self, source: Mobject, target: Mobject, *, run_time: float = 2.0, **kwargs):
        for plot in (source, target):
            if not isinstance(plot, Mobject) or plot.has_points() or not plot.submobjects:
                raise TypeError("TransformPlot takes two plots, or groups whose parts have keys, "
                                f"not a {type(plot).__name__}")
        self.source, self.target = source, target
        self._set_aside = None
        super().__init__(source, target, run_time=run_time, **kwargs)

    def _gather(self) -> None:
        """A plot shown part by part, its points and then its line, is made
        one in the scene. A scene does this as it adds an animation's
        mobject, by its members, and those are set aside by then."""
        scene = function_scene._active
        if scene is not None:
            shown = set(scene.get_mobject_family_members())
            if self.source not in shown and shown & set(self.source.get_family()):
                scene.add(self.source)

    def begin(self) -> None:
        self._gather()
        moves = _moves(self.source, self.target)
        self.spans = np.array([move.span for move in moves], dtype=float).reshape(-1, 2)
        starts, ends, self.members = [], [], []
        for kind, run in groupby(range(len(moves)), lambda i: moves[i].kind == "point"):
            run = list(run)
            for where, *pieces in (self._dots(moves, run) if kind else
                                   self._shapes(moves, run)):
                self.members.append(where)
                starts.append(pieces[0])
                ends.append(pieces[1])
        if self.source.depth_test:    # a ThreeDScene gave it depth
            for piece in starts:
                piece.apply_depth_test()
        # The source stands for the whole while it moves. Its own parts are
        # set aside untouched, and clean_up_from_scene puts them back.
        self._set_aside = list(self.source.submobjects)
        self.source.clear()
        self.target_mobject = self.source.get_group_class()()
        for whole, members in ((self.source, starts), (self.target_mobject, ends)):
            Mobject.add(whole, *members)      # a VGroup's own refuses a cloud
        super().begin()

    @staticmethod
    def _shapes(moves, run):
        for i in run:
            start, end, *_, shown, _, ride = moves[i]
            yield i, _alone(start, shown[0], ride), _alone(end, shown[1], ride)

    def _dots(self, moves, run):
        """A run of points as clouds, but for those that are not plain
        dots. A path for each of two thousand dots costs forty times what
        one cloud of them does to draw."""
        start, end = (_discs([getattr(moves[i], which) for i in run]) for which in ("start", "end"))
        shown = np.array([moves[i].shown for i in run], dtype=float)
        plain = start[3] & end[3]
        level = [moves[i].end.z_index for i in run]
        for (whole, z_index), group in groupby(range(len(run)), lambda k: (plain[k], level[k])):
            group = np.array(list(group))
            where = np.array(run)[group]
            if not whole:
                yield from self._shapes(moves, where)
                continue
            clouds = [_cloud(getattr(moves[where[0]], which), *(values[group] for values in end_[:3]),
                             shown[group, side])
                      for side, (which, end_) in enumerate((("start", start), ("end", end)))]
            for cloud in clouds:
                cloud.set_z_index(z_index)
            yield where, *clouds

    def interpolate_mobject(self, alpha: float) -> None:
        # Always on the CPU, never as a GPU program each: a program is a
        # pass of its own, and a label that stands still would cost one
        # where here it costs nothing.
        alpha = self.time_spanned_alpha(alpha)
        moved, painted = self._alphas(alpha, STAYING), self._alphas(alpha, self.spans.T)
        for where, piece, start, end in zip(self.members, *(
                whole.submobjects for whole in
                (self.mobject, self.starting_mobject, self.target_copy))):
            along, paint = moved[where], painted[where]
            if isinstance(where, np.ndarray):
                self._move_cloud(piece, start.data, end.data, along, paint[:, None])
                continue
            piece.interpolate(start, end, along, self.path_func)
            if paint != along:
                for name in piece.data.dtype.names:
                    if "rgba" in name:
                        piece.data[name][:] = (1 - paint) * start.data[name] + paint * end.data[name]
                piece.note_changed_data()

    def _alphas(self, alpha: float, span) -> np.ndarray:
        """How far along each move is in its span. A lag staggers them in
        the order they are drawn, which for points is that of the rows."""
        count, lag = len(self.spans), self.lag_ratio
        first, last = span
        local = np.clip((alpha - first) / (last - first), 0, 1) * np.ones(count)
        if lag:
            local = np.clip(local * ((count - 1) * lag + 1) - lag * np.arange(count), 0, 1)
        values, which = np.unique(local, return_inverse=True)
        return np.array([self.rate_func(float(value)) for value in values])[which]

    def _move_cloud(self, cloud, start, end, along, paint):
        data = cloud.data
        for name in ("radius", "rgba"):
            data[name][:] = (1 - paint) * start[name] + paint * end[name]
        if self.path_func is straight_path:
            data["point"][:] = straight_path(start["point"], end["point"], along[:, None])
        else:                         # a path is given one time for them all
            for alpha in np.unique(along):
                those = along == alpha
                data["point"][those] = self.path_func(
                    start["point"][those], end["point"][those], alpha)
        cloud.note_changed_data()
        cloud.refresh_bounding_box()

    def clean_up_from_scene(self, scene: Scene) -> None:
        Animation.clean_up_from_scene(self, scene)
        source, target = self.source, self.target
        if self._set_aside is not None:
            source.clear()
            source.add(*self._set_aside)
            self._set_aside = None
        if target is source:
            return
        # Added as the scene adds anything (a ThreeDScene gives it depth),
        # then put where the source was, in front of the same things
        scene.remove(target)
        scene.add(target)
        if source in scene.mobjects and source.z_index == target.z_index:
            scene.remove(target)
            scene.replace(source, target)
        scene.remove(source)        # and any part of it that stood alone
