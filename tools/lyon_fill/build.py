"""Build the Lyon helper for the tests: python tools/lyon_fill/build.py

The package ships no compiled code. Phase A's fill meshes and the CPU border
generator, the references the default renderer is compared against, load
this C library through ctypes (manimstudio/web/triangle_geometry.py) when
MANIMS_LYON_LIBRARY names it. This builds it with Cargo and puts it at
tests/lyon/, where tests/__init__.py finds it and sets that variable for a
test run. Needs a Rust toolchain (tested 1.97.0); nothing else does.
"""

import shutil
import subprocess
import sys
from pathlib import Path

CRATE = Path(__file__).resolve().parent
OUTPUT = CRATE.parents[1] / "tests" / "lyon"
NAMES = ("libmanimstudio_lyon_fill.dylib", "libmanimstudio_lyon_fill.so", "manimstudio_lyon_fill.dll")


def main() -> None:
    target = CRATE / "target"
    subprocess.run(["cargo", "build", "--release", "--locked",
                    "--manifest-path", str(CRATE / "Cargo.toml"), "--target-dir", str(target)], check=True)
    built = [target / "release" / name for name in NAMES if (target / "release" / name).is_file()]
    if len(built) != 1:
        sys.exit(f"expected one of {NAMES} under {target / 'release'}, found {[p.name for p in built]}")
    OUTPUT.mkdir(exist_ok=True)
    for stale in OUTPUT.iterdir():
        stale.unlink()
    shutil.copy2(built[0], OUTPUT / built[0].name)
    print(OUTPUT / built[0].name)


if __name__ == "__main__":
    main()
