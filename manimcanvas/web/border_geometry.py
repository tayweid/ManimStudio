"""What a path's fill and its border are drawn from, read once while it stands.

A BorderSource is a path's curves as its shader data gathers them, with what
the border stage needs beside them: which curves have a border, and how
densely each is subdivided at a given scale. The strips themselves, Manim's
stroke geometry at the border's half width, are the drivers' to expand
(border_compute.wgsl). Here too is the rule every render cache reuses a read
by: a source's revision, or its bytes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from manimcanvas.mobject.types.vectorized_mobject import VMobject


RENDER_CACHE_ENV = "MANIMS_RENDER_CACHE"
VERIFY_ENV = "MANIMS_VERIFY_LEDGER"


class RenderCacheStale(RuntimeError):
    """A revision-keyed reuse would have drawn stale source arrays."""


def render_cache_policy():
    """``revision`` trusts ``Mobject.revision`` the way the checkpoint ledger
    does; ``bytes`` compares every source array every frame."""
    policy = os.environ.get(RENDER_CACHE_ENV, "revision")
    if policy not in ("revision", "bytes"):
        raise ValueError("MANIMS_RENDER_CACHE must be 'revision' or 'bytes'")
    return policy


def verify_render_cache():
    """With MANIMS_VERIFY_LEDGER=1 every revision-keyed reuse is checked
    against the live arrays and a miss raises naming the attribute, the same
    switch the checkpoint ledger uses. The caches read it, like the policy,
    once per frame in ``begin_frame`` and hand it to their reads."""
    return os.environ.get(VERIFY_ENV) == "1"


_BORDER_DTYPE = np.dtype([("point", "f4", 3), ("fill_rgba", "f4", 4),
                         ("fill_border_width", "f4", 1), ("joint_angle", "f4", 1),
                         ("base_normal", "f4", 3)])
_STANDARD_SOURCE_METHODS = tuple((name, getattr(VMobject, name)) for name in (
    "get_shader_data", "get_shader_vert_indices", "get_outer_vert_indices",
    "get_num_curves", "get_num_points", "get_joint_angles", "get_unit_normal"))
_STANDARD_SOURCE_NAMES = frozenset(name for name, _ in _STANDARD_SOURCE_METHODS)
_STANDARD_SOURCE_CLASSES = {}


def standard_source_methods(mobject):
    """Whether every source getter is VMobject's own: a class-level answer,
    memoized per class, plus a check that no instance overrides one."""
    cls = type(mobject)
    standard = _STANDARD_SOURCE_CLASSES.get(cls)
    if standard is None:
        standard = _STANDARD_SOURCE_CLASSES[cls] = all(
            getattr(cls, name, None) is method for name, method in _STANDARD_SOURCE_METHODS)
    return standard and not (_STANDARD_SOURCE_NAMES & mobject.__dict__.keys())


def _same_bytes(left, right):
    if left is right:
        return True
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    if not left.flags.c_contiguous or not right.flags.c_contiguous:
        return left.tobytes() == right.tobytes()
    return np.array_equal(left.view("u1"), right.view("u1"))


def _readonly(array):
    # Already-frozen canonical arrays are shared across camera-only updates.
    if not array.flags.writeable and isinstance(array.base, np.ndarray) and isinstance(array.base.base, bytes):
        return array
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(eq=False)
class BorderSource:
    """A path's curves, three rows each, as its shader data gathers them:
    geometry only, so a change of paint keeps them, and nothing here follows
    the camera. ``density`` is what a curve's step count follows from at any
    scale, ``active`` the curves with a border to draw; ``raw_data`` and
    ``raw_indices`` are the arrays the read was made from."""

    data: np.ndarray
    density: np.ndarray
    active: np.ndarray
    raw_data: np.ndarray
    raw_indices: np.ndarray
    cacheable: bool

    @classmethod
    def read(cls, mobject, *, previous=None, trusted=False, verify=None):
        """Reuse expanded curves after exact canonical-data comparison, or on
        the caller's word that the source revision is unchanged.

        ``trusted`` says the caller saw the same ``Mobject.revision`` as when
        ``previous`` was read; the checkpoint ledger relies on that counter
        for correctness, and under MANIMS_VERIFY_LEDGER=1 the bytes are still
        compared and a stale reuse raises naming the attribute (``verify`` is
        that switch as the caller's cache read it for the frame; None asks
        the environment). Custom source getters may depend on arbitrary
        state, so their output is read every time. Standard getters also
        honor dirty normals/joints and direct edits of the derived expansion
        indices before taking a fresh snapshot.
        """
        cacheable = mobject.data.flags.c_contiguous and standard_source_methods(mobject)
        current = (cacheable and previous is not None and previous.cacheable
                   and not mobject.needs_new_joint_angles and not mobject.needs_new_unit_normal)
        if current and trusted:
            if verify_render_cache() if verify is None else verify:
                for name, live, kept in (("data", mobject.data, previous.raw_data),
                                         ("outer_vert_indices", mobject.outer_vert_indices,
                                          previous.raw_indices)):
                    if not _same_bytes(live, kept):
                        raise RenderCacheStale(
                            f"{type(mobject).__name__} changed in '{name}' since its last "
                            f"frame without a revision bump")
            return previous
        if (current and _same_bytes(mobject.data, previous.raw_data)
                and _same_bytes(mobject.outer_vert_indices, previous.raw_indices)):
            return previous
        if mobject.needs_new_unit_normal:
            mobject.get_unit_normal()
        expanded = mobject.get_shader_data()
        data = np.empty(len(expanded), dtype=_BORDER_DTYPE)
        for name in _BORDER_DTYPE.names:
            if name != "fill_rgba":
                data[name] = expanded[name]
        # Only wholly invisible segments change the geometry. Leave RGBA
        # interpolation to the independent paint field.
        active = np.any(expanded["fill_rgba"][:, 3].reshape(-1, 3) != 0, axis=1)
        data["fill_rgba"] = 1
        data["fill_rgba"][:, 3] = np.repeat(active, 3)
        points = data["point"].reshape(-1, 3, 3)
        density = _border_density(points)
        active &= np.any(points[:, 0] != points[:, 1], axis=1)
        active &= np.any(data["fill_border_width"].reshape(-1, 3) != 0, axis=1)
        return cls(data, density, active, _readonly(mobject.data), _readonly(mobject.outer_vert_indices), cacheable)

    def arrays(self):
        return (self.data, self.density, self.active, self.raw_data, self.raw_indices)

    def frozen(self):
        return BorderSource(*(_readonly(array) for array in self.arrays()), self.cacheable)


def _border_density(points):
    points = np.asarray(points, dtype="f4")
    if points.ndim != 3 or points.shape[1:] != (3, 3):
        raise ValueError("curve points must have shape (N, 3, 3)")
    if not np.isfinite(points).all():
        raise ValueError("curve points must be finite float32 values")
    area = .5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0],
                                       points[:, 2] - points[:, 0]), axis=1)
    return 100 * np.sqrt(area)


def _density_counts(density, frame_scale):
    frame_scale = float(frame_scale)
    if not np.isfinite(frame_scale) or frame_scale <= 0:
        raise ValueError("frame_scale must be finite and positive")
    frame_scale = np.float32(frame_scale)
    if not np.isfinite(frame_scale) or frame_scale <= 0:
        raise ValueError("frame_scale must be a finite positive float32 value")
    # WGSL round chooses the nearest even integer at ties (§17.5.52).
    # Apply the cap before integer conversion, including very large curves.
    counts = np.minimum(2 + np.rint(density / frame_scale), 32)
    return counts.astype(np.int32)
