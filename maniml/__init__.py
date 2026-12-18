"""Compatibility import for the former maniml package."""

import sys
import manims

sys.modules[__name__] = manims
