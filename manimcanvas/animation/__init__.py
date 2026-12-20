"""The scene and animation API, also available from the Studio star import."""

import manimcanvas as _manimcanvas

# Scene imports animation submodules itself. Resolve only the names a
# caller asks for, using the same CE aliases and classes as the root.
__all__ = list(_manimcanvas._ANIMATION)


def __getattr__(name):
    if name not in _manimcanvas._ANIMATION:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(_manimcanvas, name)


def __dir__():
    return sorted(globals().keys() | _manimcanvas._ANIMATION.keys())
