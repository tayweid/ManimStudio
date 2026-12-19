"""Choose typography at construction. Displaying a mobject never reflows it."""

from contextlib import contextmanager
from contextvars import ContextVar
from importlib.util import find_spec
import shutil

from manims import _HAS_STUDIO


_portable = ContextVar("manims_portable_text", default=False)


@contextmanager
def portable_text(enabled: bool = True):
    """Build with the notebook fonts even on a machine with Studio installed.

    Use `with m.portable_text():` around construction of a whole figure, including
    its tick labels and equations. The resulting objects work in any scene.
    """
    token = _portable.set(enabled)
    try:
        yield
    finally:
        _portable.reset(token)


def use_portable_text() -> bool:
    return _portable.get() or not _HAS_STUDIO or find_spec("manimpango") is None


def use_portable_math(template: str = "") -> bool:
    if use_portable_text():
        return True
    from manims.utils.tex_file_writing import get_tex_config

    compiler, _ = get_tex_config(template)
    return shutil.which(compiler) is None or shutil.which("dvisvgm") is None
