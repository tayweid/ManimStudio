"""The Lyon mesh helper, the one compiled part of manims.

The animation renderer loads it through ctypes (manims/web/triangle_geometry.py);
stills never do. A build compiles it into the package, which makes the wheel
one platform's. MANIMS_UNIVERSAL=1 leaves it out and builds the wheel every
Python can install, the one a notebook or browser Python gets where no
platform wheel matches. Everything else is in pyproject.toml.
"""

import os

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools_rust import Binding, RustExtension

helper = RustExtension(
    # A C ABI loaded through ctypes; no Python API or Python binding crate.
    "manims.web.manims_lyon_fill",
    path="tools/lyon_fill/Cargo.toml",
    binding=Binding.NoBinding,
    cargo_manifest_args=["--locked"],
    debug=False,
)



class PlatformWheel(bdist_wheel):
    """The helper is a C library, not a Python extension: one wheel a
    platform serves every Python, so tag it py3-none-<platform>."""

    def get_tag(self):
        _, _, platform = super().get_tag()
        return "py3", "none", platform


universal = os.environ.get("MANIMS_UNIVERSAL") == "1"
setup(
    rust_extensions=[] if universal else [helper],
    cmdclass={} if universal else {"bdist_wheel": PlatformWheel},
)
