"""The A0 harnesses' name for Phase A's frame, which lives in tests/phase_a."""

import sys
from tests.phase_a import triangle_scene

# Keep archived probes and mock.patch targets bound to the same implementation.
sys.modules[__name__] = triangle_scene
