"""Measurement harnesses, run from the repository root as python -m benchmarks.<name>.

Most compare the package's renderer with Phase A, the one before it, which the
tests keep (tests/phase_a). Its fill meshes need the Lyon helper the tests
build (tools/lyon_fill/build.py); importing ``tests`` names it for the run
(tests/__init__.py). Phase A's milliseconds are for scale only since it left
the package (2026-12-24): the reference prepares every frame whole, where the
package keeps the draws that did not change.
"""

import tests  # noqa: F401
