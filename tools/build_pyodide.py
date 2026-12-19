# /// script
# requires-python = ">=3.11"
# dependencies = ["wheel==0.48.0"]
# ///
"""Package the WebAssembly build of quickjs-ng until upstream ships it.

    uv run --script tools/build_pyodide.py

Only the distribution name and metadata change. The two runtime files
are byte-for-byte the same as in the cross-built upstream wheel.
"""

import argparse
from email.parser import BytesParser
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import tomllib

from wheel.wheelfile import WheelFile

ROOT = Path(__file__).resolve().parents[1]
CORE_LICENSE = Path(__file__).with_name("quickjs-ng-LICENSE.txt")
TARGETS = {
    "cp310-abi3-pyemscripten_2025_0_wasm32": ("3.13", "0.29.5"),
    "cp310-abi3-pyemscripten_2026_0_wasm32": ("3.14", "314.0.8"),
}
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
PIN, = [dep for dep in PROJECT["dependencies"] if dep.startswith("quickjs-ng==")]
VERSION = PIN.split("==")[1]


def package(binding: Path, out_dir: Path) -> Path:
    parser = BytesParser()
    with WheelFile(binding) as js:
        src = js.dist_info_path
        metadata = parser.parsebytes(js.read(f"{src}/METADATA"))
        wheel = parser.parsebytes(js.read(f"{src}/WHEEL"))
        tag, = wheel.get_all("Tag")
        if (tag not in TARGETS or wheel["Root-Is-Purelib"] != "false"
                or binding.name != f"quickjs_ng-{VERSION}-{tag}.whl"
                or metadata["Name"] != "quickjs-ng" or metadata["Version"] != VERSION
                or metadata.get_all("Requires-Dist")):
            raise ValueError(f"Expected the cross-built {PIN} wheel")
        wasm = js.read("_quickjs.abi3.so")
        if not wasm.startswith(b"\0asm"):
            raise ValueError("Expected a WebAssembly QuickJS module")
        wrapper = js.read("quickjs/__init__.py")
        license_text = js.read(f"{src}/licenses/LICENSE")

    dist = f"manims_quickjs-{VERSION}"
    info = f"{dist}.dist-info"
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"{dist}-{tag}.whl"
    # WheelFile verifies the upstream hashes on read and writes a fresh RECORD.
    with WheelFile(output, "w") as out:
        out.writestr("_quickjs.abi3.so", wasm)
        out.writestr("quickjs/__init__.py", wrapper)
        out.writestr(f"{info}/licenses/LICENSE.quickjs-ng-python", license_text)
        out.writestr(f"{info}/licenses/LICENSE.quickjs-ng", CORE_LICENSE.read_bytes())
        out.writestr(f"{info}/WHEEL", (
            "Wheel-Version: 1.0\nGenerator: tools/build_pyodide.py\n"
            f"Root-Is-Purelib: false\nTag: {tag}\n"
        ))
        out.writestr(f"{info}/METADATA", f"""Metadata-Version: 2.4
Name: manims-quickjs
Version: {VERSION}
Summary: WebAssembly build of quickjs-ng for manims
Requires-Python: {metadata["Requires-Python"]}
Description-Content-Type: text/markdown
Project-URL: Repository, https://github.com/tayweid/ManimStudio
Project-URL: Upstream, https://github.com/genotrance/quickjs-ng
License-File: LICENSE.quickjs-ng-python
License-File: LICENSE.quickjs-ng

# QuickJS for manims on Pyodide

This is an independent WebAssembly build of the unmodified
[quickjs-ng {VERSION}](https://pypi.org/project/quickjs-ng/{VERSION}/) Python binding.
Install `manims` to select the appropriate build automatically.
""")
    return output


def build(out_dir: Path) -> None:
    for tag, (python, sdk) in TARGETS.items():
        with TemporaryDirectory(prefix="manims-wasm-") as directory:
            work = Path(directory)
            env = {**os.environ, "PYODIDE_XBUILDENV_PATH": str(work / "xbuild")}
            command = ["uvx", "--python", python, "--from", "pyodide-build[resolve]==0.39.4", "pyodide"]
            subprocess.run([*command, "xbuildenv", "install", sdk], cwd=work, env=env, check=True)
            subprocess.run([*command, "build", PIN, "-o", "bindings"], cwd=work, env=env, check=True)
            print(package(work / "bindings" / f"quickjs_ng-{VERSION}-{tag}.whl", out_dir))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out-dir", type=Path, default=ROOT / "dist" / "packages")
    build(cli.parse_args().out_dir)
