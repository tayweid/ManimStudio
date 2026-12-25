"""The test suite.

The package ships no compiled code; the tests' Phase A reference needs the
Lyon helper, which tools/lyon_fill/build.py builds into tests/lyon/. Name
it for this run, and for the scene processes it starts, unless one is
named already.

The app's list of recent files is in the home folder, where a test that opens
a file would add it, and in time push the user's own out. A run has a list of
its own.
"""

import atexit
import os
import tempfile
from pathlib import Path

_built = sorted(path for path in (Path(__file__).parent / "lyon").glob("*manimcanvas_lyon_fill.*") if path.is_file())
if _built and not os.environ.get("MANIMS_LYON_LIBRARY"):
    os.environ["MANIMS_LYON_LIBRARY"] = str(_built[0])

if not os.environ.get("MANIMS_RECENTS_PATH"):
    _own = tempfile.TemporaryDirectory()
    atexit.register(_own.cleanup)
    os.environ["MANIMS_RECENTS_PATH"] = os.path.join(_own.name, "recents.json")
