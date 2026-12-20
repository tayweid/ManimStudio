"""The test suite.

The package ships no compiled code; the tests' Phase A reference needs the
Lyon helper, which tools/lyon_fill/build.py builds into tests/lyon/. Name
it for this run, and for the scene processes it starts, unless one is
named already.
"""

import os
from pathlib import Path

_built = sorted(path for path in (Path(__file__).parent / "lyon").glob("*manimcanvas_lyon_fill.*") if path.is_file())
if _built and not os.environ.get("MANIMS_LYON_LIBRARY"):
    os.environ["MANIMS_LYON_LIBRARY"] = str(_built[0])
