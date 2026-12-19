# /// script
# requires-python = ">=3.11"
# dependencies = ["wheel==0.48.0"]
# ///
"""Build a Pyodide wheel alongside the lightweight manims wheel.

    uv run tools/build_pyodide.py manims-*-py3-none-any.whl quickjs_ng-*-pyemscripten_2025_0_wasm32.whl

The Pyodide build supplies the same QuickJS imports as desktop Python. Keep
the binding version and core notices in sync with the project's dependency.
"""

import argparse
from email import policy
from email.parser import BytesParser
from pathlib import Path

from wheel.wheelfile import WheelFile

VERSION = "0.18.0.2"
TAG = "cp310-abi3-pyemscripten_2025_0_wasm32"
CORE_LICENSE = Path(__file__).with_name("quickjs-ng-LICENSE.txt")


def build(base: Path, binding: Path) -> Path:
    if not base.match("manims-*-py3-none-any.whl"):
        raise ValueError("Expected the pure Python manims wheel")
    expected = f"quickjs_ng-{VERSION}-{TAG}.whl"
    if binding.name != expected:
        raise ValueError(f"Expected the original cross-built wheel {expected}")

    parser = BytesParser(policy=policy.default.clone(utf8=True, max_line_length=0))
    with WheelFile(base) as src, WheelFile(binding) as js:
        info, js_info = src.dist_info_path, js.dist_info_path
        data = {
            p: src.read(p) for p in src.namelist() if not p.startswith(src.record_path)
        }
        if parser.parsebytes(data[f"{info}/WHEEL"])["Root-Is-Purelib"] != "true":
            raise ValueError("The base wheel must contain only portable graphics")
        wasm = js.read("_quickjs.abi3.so")
        tags = parser.parsebytes(js.read(f"{js_info}/WHEEL")).get_all("Tag")
        if not wasm.startswith(b"\0asm") or tags != [TAG]:
            raise ValueError(f"Expected a WebAssembly QuickJS module for {TAG}")
        data["_quickjs.abi3.so"] = wasm
        data["quickjs/__init__.py"] = js.read("quickjs/__init__.py")
        top_level = f"{info}/top_level.txt"
        if top_level in data:
            data[top_level] += js.read(f"{js_info}/top_level.txt")
        licenses = {
            "LICENSE.quickjs-ng-python": js.read(f"{js_info}/licenses/LICENSE"),
            "LICENSE.quickjs-ng": CORE_LICENSE.read_bytes(),
        }

    metadata = parser.parsebytes(data[f"{info}/METADATA"])
    requirements = metadata.get_all("Requires-Dist", [])
    pin = f'quickjs-ng=={VERSION}; sys_platform != "emscripten"'
    if requirements.count(pin) != 1:
        raise ValueError(f"The base wheel must require {pin}")
    for name, text in licenses.items():
        metadata["License-File"] = name
        data[f"{info}/licenses/{name}"] = text
    data[f"{info}/METADATA"] = metadata.as_bytes()
    data[f"{info}/WHEEL"] = (
        "Wheel-Version: 1.0\nGenerator: tools/build_pyodide.py\n"
        f"Root-Is-Purelib: false\nTag: {TAG}\n"
    )

    output = base.with_name(base.name.removesuffix("py3-none-any.whl") + TAG + ".whl")
    # WheelFile verifies the inputs on read and writes a new RECORD on close.
    with WheelFile(output, "w") as wheel:
        for name in sorted(data, key=lambda p: (p.startswith(info + "/"), p)):
            wheel.writestr(name, data[name])
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("binding", type=Path)
    args = cli.parse_args()
    print(build(args.base, args.binding))
