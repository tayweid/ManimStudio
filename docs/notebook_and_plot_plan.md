# Plots, flat scenes and two cleanups: the plan

Written 2026-11-26 from a design conversation with Taylor (2026-11-25 and 26).
Rewritten 2026-11-27 after a second review, which read maniml at `4ae9450`
and Knuth's repository, and which Taylor steered. This file is the map. The
other three are the specs:

- `plot_package_plan.md`: plots built from maniml's own objects, and a light
  way to draw them as stills.
- `flat_cells_plan.md`: flat scene files with `# %%` cells, and a viewer that
  can follow cell runs instead of saves.
- `renderer_and_session_plan.md`: two cleanups inside maniml.

## What this is for

1. Statistics plots with manim's feel, for Taylor's lectures first, as still
   figures and as animations from the same objects.
2. Scenes written flat, with no class and no method.
3. A scene edited from Knuth, with the viewer following along.

Taylor on the plots: "i don't love the python data vis packages already
available. i like flexplot in r, and i like how objects in manim are sort of
relative to each other in a way those built on matplotlib are not."

On how to build them, 2026-11-27: "I want it to be built off the basics of
maniml's animation engine, but for static frames, much like how we build
static frames already. but in a way that doesn't require all the heavy
machinery for animations, if that's possible. that's the goal."

On students: lectures only for now, and "i don't want to make any decisions
that block or make harder students being able to run it themselves."

## The plan, in order

| Step | What | Spec | Touches |
| --- | --- | --- | --- |
| 1 | Stop `web/` forcing the viewer on the renderer | `renderer_and_session_plan.md`, 1a | one line, three importers, one test |
| 2 | An SVG writer for mobjects, and `plot("y ~ x", df)` as mobjects | `plot_package_plan.md`, build steps 1 and 2 | new modules in maniml |
| 3 | Flat cell-marked scene files in the engine | `flat_cells_plan.md`, E1 to E5 | `maniml/scene/`, the loader, discovery |
| 4 | The private-member test with its allowlist, then the public names | `renderer_and_session_plan.md`, Part 2 | `maniml/scene/`, `maniml/web/viewer.py` |
| 5 | The rest of the plot cases, `plot(model)`, the light theme | `plot_package_plan.md`, build steps 3 to 5 | maniml |
| 6 | Follow-runs: the run number, the viewer's mode, Knuth's side | `flat_cells_plan.md`, "Following runs instead of saves" | maniml, then Knuth |

What depends on what:

- Step 1 is small and stands alone. Do it first.
- Steps 2 and 3 are independent of each other and of everything else. Either
  can start today.
- Step 4's test should land before step 3 or 6 touch the viewer, so their new
  code uses public names. The renames themselves can follow at any pace.
- Step 6 comes after using flat files in follow-saves for a while. It may turn
  out smaller than planned, or not needed.

Deferred, with their reasons in the specs:

- Moving the renderer out of `web/` (1b).
- A separate plot package, a PyPI release and a uv workspace. These belong to
  student install.

## Decisions made in the conversations

These want entries in `DECISIONS.md`, in the house style, when each ships.

**Plots are maniml mobjects, drawn as stills by a small SVG writer.** Taylor,
2026-11-27, quoted above. This replaces the separate pure-Python package of
2026-11-26.

**Lectures first, and student install stays open.** Five rules in
`plot_package_plan.md` keep it open: the plot code imports only the object
layer, labels go through one function, no new compiled dependency, the SVG
path never needs the renderer, and the object displays itself.

**`plot()` returns an object that displays itself.** There is no hidden
current figure. Taylor, 2026-11-26: "i think you're right that it should be an
object that displays itself."

**Stills are not a second animation engine.** A transition between two plots
shown as an animated SVG under a cell was proposed and refused. Taylor: "hmm,
no i don't like that."

**A scene file can be fully flat.** Taylor: "i guess i want it to just be
fully flat with no class or method." This amends 2026-10-08, "A scene can be a
function; a file cannot be a scene". Class scenes and function scenes stay.

**`# %%` is an alternative to `pause()`.** A cell that draws ends at a
pausepoint. This settles the "Cell-marked scene files" question in `TODO.md`.

**Knuth and maniml are not connected.** Taylor, 2026-11-27: "i've never wanted
knuth to run it's own process... it might be simpler for it to just not be
connected at all, and for the file watcher to do the connecting." Knuth edits
the file. The viewer's process is the only one that runs a scene.

**Polling stays the default, and following runs is an option.** Taylor: "i do
want the option to turn off polling, but only as an option, when i want to be
able to have more precise control over when things update in the viewer...
maybe there's a different kind of polling that just checks for whether the
cell has been rerun." Built as a run number in the cell's own mark, `# %% [3]`, which
the watcher reads from the file it already polls.

**The scene and the viewer get a named interface, on `main`.** Taylor asked
whether the line between engine and viewer had blurred: "it's meant to be both
the code that does the animation but also a viewer. and i'm wondering if those
lines got messy when i was building it." A test with a shrinking allowlist
holds the line while the renames land in small commits.

**No command-line-only install.** A prebuilt maniml wheel on PyPI was offered
and declined: "ok well skip it then." The decision of 2026-09-30, "The
dependency trim, and the app as the product", stands.

## Considered and dropped

Recorded so none of it is re-argued by accident.

- **A separate pure-Python plot package with its own marks, layout and text,
  and a bridge into maniml.** The plan of 2026-11-26. It reimplemented what
  maniml has, and its first animated plot came after a PyPI publish. Its one
  real argument, student install, is kept open by rules and not built yet.
- **Scene cells run in Knuth's kernel with the verbs silenced.** The plan's
  own example failed there, every cell ran twice, and the kernel needed
  maniml.
- **A socket message from the notebook to the viewer.** Replaced by a
  run number in the cell's mark. A separate marker file was also proposed and
  dropped: Taylor, "that seems complicated. why not just store it inside the
  file itself?"
- **Turning the watcher's poll off for a notebook-opened viewer.** It is an
  option now, not a consequence.
- **A scene living in the notebook's kernel with a live viewer.** Re-running a
  cell does not rewind the scene, so objects pile up.
- **maniml as the notebook's kernel.** A project of its own.
- **Transitions as animated SVG in the cell.** Refused by Taylor, above.
- **A maniml wheel on PyPI.** Declined, above.
- **A long-lived branch for the interface work.** See the cleanup spec.

## What was measured

On Taylor's Mac, 2026-11-27, in maniml's environment:

- `import maniml` takes about 60 ms after numpy. It loads `manimpango`,
  `PIL`, `pydub`, `pygments`, `mapbox_earcut`, `svgelements` and
  `isosurfaces`. It does not load `wgpu`, `websockets` or anything under
  `maniml.web`.
- Axes, 50 dots, a plotted curve and a text label, built with no scene, take
  about 400 ms including the import, with the same modules loaded.
- `maniml/web/__init__.py` is one line that imports the viewer, and
  `maniml/camera/camera.py` imports `maniml.web.geometry`, so a headless
  render does load the viewer today.
- `manimpango` is imported in one file, `maniml/mobject/svg/text_mobject.py`.

On Linux x86-64 on 2026-11-26, with `manimpango` stubbed and no GPU. Retake
anything that matters on the Mac:

- manimpango 0.6.1 publishes wheels for macOS and Windows only.
- maniml is not on PyPI (HTTP 404).
- Building 1,000 `Dot`s takes 190 ms and 10,000 take 2.4 s. One `DotCloud`
  of 10,000 points takes 0.2 ms.
- A checkpoint freeze deep-copies arrays and custom objects held in the
  scene's namespace. A 64 MB array cost about 30 ms per freeze. Teaching
  datasets are small. Measure a real scene before changing `_classify_value`.

The import map behind the cleanups:

- Mobjects, animations and utilities never import the viewer or the app.
  There is one lazy import of `maniml.web`, in `maniml/utils/programs.py`.
- `maniml/scene/` imports nothing from `maniml/web/`.
- `maniml/scene/scene.py` names `_web_viewer` on 17 lines.
- `maniml/web/viewer.py` uses 13 of the scene's private names, 23 times.

## What was read in Knuth

On 2026-11-27, at `3915dab`:

- Cells are the percent format (`python/knuth/percent.py`): a marker matches
  `^# ?%%`, `[markdown]` and `scratch` cells hold no code, and a cell's output
  is stored in the file as `#->` comment lines.
- A cell's last expression is shown as `repr(value)`, and figures are captured
  only from matplotlib's pyplot (`python/knuth/session.py`). `_repr_svg_` is
  not called.
- The same session code runs in the local kernel and in Pyodide.
- The kernel runs on the document's own interpreter, built from its PEP 723
  header (`python/knuth/env.py`).

Not read: how often Knuth writes the `.py` to disk while typing, the Claerbout
shell, and the `simlab` plans beyond their opening.

## First prompts for Claude Code

Step 1:

> Read docs/renderer_and_session_plan.md, Part 1. Do 1a only: empty
> maniml/web/__init__.py, fix the importers, and add the test that importing
> the renderer does not import the viewer. Run the suite.

Step 2:

> Read docs/notebook_and_plot_plan.md and docs/plot_package_plan.md. Build
> the SVG writer for VMobjects with save() and its comparison test, then
> plot("y ~ x", df) as a mobject with named, keyed parts. Follow the five
> rules under "Keeping student install open" from the first commit. Show me a
> scatter of 200 random points with a fitted line as an SVG file, the same
> object in a scene, and the test run.

Step 3:

> Read docs/notebook_and_plot_plan.md and docs/flat_cells_plan.md. Build the
> engine work in order, starting with the flat mode of the source map and its
> tests, which need no running scene. Model the tests on
> tests/test_function_scene.py. Stop after the loader runs a three-cell flat
> file headlessly and show me its checkpoints.
