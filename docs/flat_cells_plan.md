# Flat scene files with cells

Written 2026-11-26. Rewritten 2026-11-27 after a second review with Taylor,
against `main` at `4ae9450`. Read `notebook_and_plot_plan.md` first.

The engine half of this file is unchanged. The notebook half is replaced: the
first version ran every cell twice, once in Knuth's kernel and once in the
viewer, and linked the two with a socket message. "What changed" at the end
says why that went.

## What Taylor asked for

"i guess i want it to just be fully flat with no class or method."

"if we use # %% as an alternative to self.pause() in the new flat
configuration, then could we send that checkpoint location to the viewer the
notebook opened?"

And on 2026-11-27, about the link to Knuth: "i've never wanted knuth to run
it's own process. knuth should maybe start a separate viewer, but that's it,
and just as a way to connect knuth to maniml. but it might be simpler for it
to just not be connected at all, and for the file watcher to do the
connecting. i think i do want the option to turn off polling, but only as an
option, when i want to be able to have more precise control over when things
update in the viewer. sometimes it's gotten complicated with polling
constantly. so maybe there's a different kind of polling that just checks for
whether the cell has been rerun, instead of whether anything in the code has
been updated."

## What it looks like

```python
from maniml import *

# %%
Scene()
df = load_wages()

# %%
p = plot("wage ~ educ", df)
add(p)

# %%
play(p.line.animate.set_color(RED))
```

One file is one scene. ManimLive runs it unit by unit with checkpoints, like
any scene. Each cell that draws ends at a pausepoint, so the right arrow steps
cell by cell.

Knuth, or any editor, edits the file. The viewer follows it through the file
watcher. Nothing runs the scene but the viewer's own process.

## How this sits with earlier decisions

- **2026-10-08, "A scene can be a function; a file cannot be a scene".**
  Amended. Class scenes stay the front door for ManimCE files, and function
  scenes stay. A file is a scene only when it is cell-marked. The script form
  was dropped that day because "which lines ran when became a rule a reader
  had to learn". Cells are that rule, and the author can see them. The other
  objection was that `scene = ThreeDScene()` was "a line that never ran". In a
  flat file it runs, in the engine, and it is how the file says what kind of
  scene it is.
- **`TODO.md`, "Cell-marked scene files".** This is that item. Its caution
  stands: "Not while course production runs on the checkpoint engine." A flat
  file is a new kind of file beside class and function scenes, so it changes
  nothing for the episodes, but land it between teaching weeks.
- **2026-08-21, "Pausepoints are authored, not implied by play()".**
  Consistent. A cell boundary is an authored mark.

## The engine's work

Today a flat file fails at load. `load_scene_module` in `maniml/__main__.py`
executes the whole file, so a top-level `play()` runs with no scene and
`active_scene()` in `maniml/scene/function_scene.py` raises "no scene is
running". Nothing in the engine reads `# %%`.

### E1. Recognise a flat file

A file is flat when it calls a scene class at module level, as in `Scene()` or
`ThreeDScene()`, outside any function or class. Its scene is named after the
file.

- `find_scene_classes` in `maniml/web/library.py` finds scenes by syntax tree
  alone, so the landing page never runs user code. Keep that. It should return
  one name for a flat file.
- A file that mixes a top-level scene call with class or function scenes is an
  error with a clear message. Do not guess.
- The class named in the call picks the scene type. That is how a flat file
  says it is 3D.

### E2. Load without running

For a flat file, build the module and fill in maniml's names as
`load_scene_module` does now, but execute nothing at load. The whole module
body becomes the scene's body, and the engine runs it one unit at a time
against the module's namespace, which is what it already does with the body of
`construct()`.

The `Scene()` line is part of the first unit that contains it. When the engine
executes it, it must return the scene that is already running, not build a
second one. `Scene.__new__` in `maniml/scene/scene.py` already special-cases a
single function argument. This is one more case, and it needs the engine to
say that a flat unit is executing. Outside the engine, `Scene()` means what it
means today. Tests and scripts build scenes directly and must not be affected.

An edit to the first cell, where the imports and the scene call sit, takes the
path an edit outside `construct()` takes now: a rebuild from the start.

### E3. Units from cells

`build_units` in `maniml/scene/source_map.py` maps a `construct()` body or a
function scene's body into units. It needs a third source: a module body.

- **Find the markers with `tokenize`.** The syntax tree drops comments, and a
  line search would match `# %%` inside a string.
- **Read Knuth's percent format as Knuth does** (`python/knuth/percent.py`,
  read 2026-11-27). A marker is a line matching `^# ?%%`. `# %% [markdown]`
  is a text cell and `# %% scratch` is a scratch cell whose body is stored
  commented. Both hold no code, so they are never stops. Lines before the
  first marker, where the PEP 723 header sits, belong to the first unit.
- **Plays stay boundaries.** Every play still saves its checkpoint. That is
  what makes stepping and reverse work.
- **A cell's end is a pause.** It must behave exactly as if `pause()` were the
  cell's last statement. A flat file is therefore always pause-anchored, in the
  sense `pause_anchored()` reports.
- **A cell that draws nothing is not a stop.** A cell that only loads data
  would otherwise make the right arrow appear to do nothing in class. Give a
  cell a pause only if it calls a scene verb. This is read from the cell's own
  statements, as boundaries are today, so a helper that plays is not seen.
- **`pause()` still works inside a cell**, for a stop in the middle.

### E4. A reload ignores what is not code

The watcher compares the old and new file line by line
(`CodeDiffer` in `maniml/scene/file_watcher.py`), so a changed comment reads
as an edit. Knuth stores a cell's output in the file as `#->` comment lines,
and a run number sits in the cell's mark (below). A flat file's reload should
ignore output lines and mark lines, or they will replay cells whose code did
not change.

### E5. Tests

Mirror `tests/test_function_scene.py`, which has the same four layers: the
source map, discovery, a headless run with checkpoints, and a pause-anchored
run. Add the new module to the lists in `.github/workflows/ci.yml`, or
`tests/test_ci_module_lists.py` fails.

After E1 to E5 a flat file opens in ManimLive and follows edits from any
editor. Nothing below is needed for that.

## Following runs instead of saves

The viewer gets a second way to follow a file. It is an option. The default
stays as it is.

- **Follow saves** (today, the default). The watcher polls the file once a
  second. A save replays from the edited unit.
- **Follow runs.** The watcher polls the same file, but acts only when a cell's
  run number has changed. An edit that is saved without a run waits.

### The run number

Taylor, 2026-11-27, on a separate marker file: "that seems complicated. why
not just store it inside the file itself? like # %% 3 or something, or as an
output of the cell".

The run number goes in the cell's own mark, as Jupyter's `In [3]` does:

```python
# %% [3]
p = plot("wage ~ educ", df)
add(p)
```

- It is Jupyter's execution count (Taylor, 2026-11-27: "the number is the
  same number that's used to keep track of the order of cell runs in jupyter
  for example. so it restarts when the file is reloaded"). Knuth keeps the
  counter for the session and writes the next number into the cell that was
  run. It starts again at 1 when the document is reopened.
- Because it restarts, a number can go down, so the viewer does not look for
  the highest. It looks for the cell whose number changed since the last
  look. One run changes one mark.
- Numbers are not cleared when a file is loaded (Taylor, 2026-11-27: "lets
  not clear them when we load the file. we just need updates to get the
  maniml viewer to run to that cell"). The one thing the viewer needs is that
  a run changes the mark. So if the counter would write the number the cell
  already carries, as when a cell marked `[1]` last session is the first run
  of this one, Knuth writes the next number.
- The number is not shown anywhere else for now, in Knuth's editor or in the
  viewer. It is only the signal.
- Other percent-format editors (Jupytext, VS Code, Spyder, PyCharm) share
  `# %%` and treat what follows as the cell's title. None stores a run number
  there, so this part is new, and they would show `[3]` as a title. Jupytext
  leaves execution counts out of the text file on purpose.
- Knuth already keeps a mark line verbatim and reads only `[markdown]` and
  `scratch` out of what follows `# %%` (`src/format/percent.ts`), so a
  bracketed number is a program cell to it today. Brackets keep the number
  apart from a cell title: `# %% Intro [3]`. Knuth's autosave already writes
  "cell run [4]" in its commit messages.
- The mark and not the output: a scene cell is not run in Knuth's kernel, so
  it has no output, and an output that did not change would say nothing.
- Nothing is stored outside the file. Any editor can drive the viewer by
  changing a number by hand.
- The cost is that a run changes the file, so it shows in a diff. Knuth's
  autosave commits on every cell run already.

### In the viewer's process

- The poll is `FileWatcher` in `maniml/scene/file_watcher.py`, unchanged: it
  watches the source's modified time and compares content.
- In follow-runs mode a change is acted on only if some cell's run number
  differs from the one last seen. Then the whole difference in the code goes
  to the path `_on_file_changed` uses now. The reload is
  `_handle_file_change` in `maniml/scene/checkpoints.py`, unchanged.
- A mark line is never a code change, in either mode (E4). A run of an
  unedited cell must not replay the file from that cell's first line.
- Then it goes to the pausepoint at the end of the cell whose number changed. The
  viewer already does both moves: `chip` restores a checkpoint for display,
  and `chip_future` fast-forwards to a unit and plays it at real speed. The
  go-to queues as those do, and waits while an edit replays
  (`_replaying_edit`, 2026-10-11).
- The mode is chosen in the viewer and can be given at launch. A scene process
  validates its flags against a fixed set in `maniml/__main__.py`, so a launch
  flag has to be added there.

### In Knuth

Done in Knuth's repository, and small:

- Running a cell of a flat scene file writes the next run number into the
  cell's mark and saves the file. It does not send the cell to Knuth's
  kernel. The kernel has no maniml, and the scene's output is in the viewer
  and its console.
- Knuth needs to know a document is a flat scene file. The same rule as E1
  serves: a scene class called at module level.
- Optional, later: a button that opens the file in ManimLive. That is the
  whole of "Knuth starts a viewer".

Not checked: how often Knuth writes the `.py` to disk while Taylor types. That
decides how noisy follow-saves is with Knuth as the editor, and so how much
follow-runs matters. Taylor, 2026-11-27: keep the plan as it is. Use flat
files in follow-saves first (build step 5).

## Build order

1. E3, the flat mode of the source map, with tests. Pure functions.
2. E1, discovery.
3. E2, the loader and `Scene()` inside the engine, with a headless run.
4. E4, the reload that ignores output lines.
5. Use it from Knuth and from a plain editor, in follow-saves. Decide from
   that whether follow-runs is still wanted.
6. Follow-runs: the run number, the mode, the go-to.
7. Knuth's side.
8. `DECISIONS.md`, `CHANGELOG.md`, the README's usage section, and remove the
   "Cell-marked scene files" question from `TODO.md`.

## Non-goals

- No scene code running in Knuth's kernel.
- No socket between Knuth and maniml.
- No process started by Knuth, beyond perhaps opening ManimLive.
- No replacement of class or function scenes.
- No support for plain Jupyter or Colab as the controller.

## Open questions for Taylor

1. Running a cell that has not changed: replay its animation, or jump to its
   end? Replaying fits "run a cell, watch that cell".
2. Whether a flat file's scene should take its name from the file, or from an
   argument such as `Scene("Intro")`.

## What changed from the first version

- **The kernel run is gone.** The first version ran each cell in Knuth's
  kernel with the verbs silenced. The example above then fails there: in the
  kernel `p` was the plot package's own object, which had no `.animate`, and
  `p.line.animate` is evaluated before the silenced `play` sees it. It also
  needed maniml importable in the kernel, which that version called its
  weakest part, and it ran every cell twice.
- **The socket message became a run number in the cell's mark.** Same
  effect, nothing to connect, and nothing stored outside the file.
- **Polling is not turned off for a notebook-opened viewer.** It stays the
  default, and follow-runs is the option Taylor asked for.
