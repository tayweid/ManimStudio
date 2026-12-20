"""The scene and animation API, also available from the Studio star import."""

import manimstudio as _manimstudio

# Scene imports animation submodules itself. Resolve only the names a
# caller asks for, using the same CE aliases and classes as the root.
__all__ = list(_manimstudio._ANIMATION)


def __getattr__(name):
    if name not in _manimstudio._ANIMATION:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(_manimstudio, name)


def __dir__():
    return sorted(globals().keys() | _manimstudio._ANIMATION.keys())
