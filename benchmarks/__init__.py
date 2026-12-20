"""Measurement harnesses, run from the repository root as python -m benchmarks.<name>.

Most compare the default renderer with Phase A, whose fill meshes need the
Lyon helper the tests build (tools/lyon_fill/build.py); importing ``tests``
names it for the run (tests/__init__.py).
"""

import tests  # noqa: F401
