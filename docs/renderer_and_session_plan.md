# Two cleanups: the renderer's home, and the line between scene and viewer

Written 2026-11-26, against `main` at `4ae9450`. Amended 2026-11-27 after a
second review with Taylor: 1a goes now, 1b is deferred, and Part 2 is done on
`main` behind a test instead of on a branch. Read `notebook_and_plot_plan.md`
first.

## Why

ManimLive is both the code that animates and a viewer. Taylor asked whether
those lines had blurred. An import map of the package says they mostly held:

- Mobjects, animations and utilities never import the viewer or the app.
- `maniml/scene/` imports nothing from `maniml/web/`.
- `maniml/web/server.py` and `maniml/web/app.py` use none of a scene's private
  members.

Two spots are blurry, and each part below fixes one. Neither changes what
ManimLive does. Both are judged by the existing suites staying green.

## Part 1: the renderer leaves `web/`

`maniml/web/` holds three different things:

| Group | Modules | Lines |
| --- | --- | --- |
| Renderer and geometry | `geometry`, `generated_geometry`, `triangle_geometry`, `triangle_scene`, `wgpu_renderer`, `retained_frame`, `border_geometry`, `gpu_border_geometry`, `gpu_net_geometry`, `gpu_program_geometry`, `winding_geometry`, `fill_bounds`, `fill_paint` | 10,211 |
| Viewer | `viewer`, `server`, `export` | 1,802 |
| App | `app`, `library`, `security`, `cli`, `assets`, `present_bundle` | 1,572 |

The renderer is not a web thing. Headless `--render`, the checkpoint stills
and the native capture all use it.

### 1a. Stop forcing the viewer on the renderer

Do this first. It is small and it stands alone.

`maniml/web/__init__.py` is one line: `from maniml.web.viewer import WebViewer`.
Importing any module under `maniml.web` runs it. So when `Camera.capture` in
`maniml/camera/camera.py` imports `maniml.web.geometry`, Python also loads the
viewer, its server, and `websockets` through `maniml/web/assets.py`. A
headless render loads socket-server code it never uses.

The fix:

1. Empty `maniml/web/__init__.py`.
2. `maniml/__main__.py` does `from maniml.web import WebViewer`. Change it to
   import from `maniml.web.viewer`.
3. Search `tests/` and `benchmarks/` for the same import and fix each.
4. Add a test that imports the renderer in a fresh interpreter and asserts
   that `maniml.web.viewer` and `websockets` are absent from `sys.modules`.
   `tests/test_headless_import.py` already runs subprocess checks of this kind.

### 1b. Move the thirteen modules (deferred)

Deferred on 2026-11-27. 1a delivers the real gain, a headless render that
loads no viewer. The move itself buys a better folder name and touches 77
importer files, the helper's build path, the packaging lists and every path
`CLAUDE.md` names. Do it when something needs it, such as a wheel of the
object layer for students (`plot_package_plan.md`), which would want the
renderer cleanly separable. The notes below stand for that day.

Move the renderer group to its own package. The name is open: `maniml/rendering/`
already exists and holds the GL reference path, so a second folder with a
similar name needs care. `maniml/renderer/` is the obvious choice. Renaming the
GL folder to say what it is would help, but is outside this step.

What the move touches, counted at `4ae9450`:

- **Python importers outside `maniml/web/`**: 2 files in `maniml/`
  (`maniml/camera/camera.py` and `maniml/utils/programs.py`), 41 in `tests/`
  and 34 in `benchmarks/`. Inside `maniml/web/`, `viewer.py` and `export.py`
  import the renderer too.
- **The Lyon helper.** `pyproject.toml` builds it to
  `maniml.web.maniml_lyon_fill`. `triangle_geometry._packaged_library()` looks
  for it in its own folder. `app/install-local.mjs` checks that `maniml/web`
  holds exactly one. `.github/workflows/deploy.yml` names the path in its
  comments. The helper moves with `triangle_geometry`.
- **The shaders.** `maniml/web/wgpu_renderer.py` compiles the WGSL files in
  `maniml/web/static/wgsl/`, and the page is served the same files from
  `maniml/web/static/` by `maniml/web/assets.py`. One copy has to stay
  reachable from both. Either leave the files where they are and point the
  renderer at them, or move them with the renderer and have the server mount
  that folder at the URL the page already asks for. The second is cleaner. The
  first is smaller. In both, the page must not change.
- **Packaging lists.** The `[tool.setuptools.package-data]` globs in
  `pyproject.toml`, and `REQUIRED_ASSETS` in `tests/check_wheel.py`, which names
  several of these modules and shaders by path.
- **One import inside the model.** `maniml/utils/programs.py` imports
  `maniml.web.geometry` lazily, to read a default.

How to do it:

- Use `git mv`, then rewrite imports mechanically. One commit.
- Add no compatibility shims at the old paths unless Taylor asks. Scene files
  do not import these modules.
- Leave the archived results under `benchmarks/` alone. Change only the
  harnesses.
- Record no new goldens. `DECISIONS.md` is firm that a golden is never
  re-recorded, and a move changes no byte of any message.

Done when:

- the suite is green in the three ways `DECISIONS.md` describes (2026-09-27):
  flag off, flag on, and on under verify;
- the golden pin passes untouched;
- `tests/check_wheel.py` passes against a built wheel;
- the app smoke test passes (`npm run app:smoke`);
- `maniml/web/` holds only the viewer and the app.

## Part 2: a named interface between scene and viewer

### What is there now

`Scene` is declared as `Scene(CheckpointMixin, InteractionMixin,
PresentationMixin)`. It is the animation engine and the interactive session in
one class. `maniml/scene/checkpoints.py` is 1,815 lines and
`maniml/scene/scene.py` is 1,333.

The two halves talk by reaching into each other.

**The scene asks the viewer**, from inside its frame loop:

- through `self.window`: `init_for_scene`, `is_closing`, `has_undrawn_event`,
  `is_key_pressed`, `focus`, and `_window.dispatch_events`;
- through `self._web_viewer`: `has_clients`, `can_skip_native_capture`,
  `on_frame_rendered`, `begin_animation`, `end_animation`.

`scene.py` names `_web_viewer` on 17 lines, most of them a check for `None`
followed by a call.

**The viewer and its neighbours use the scene's private members:**

| File | Uses | Private names |
| --- | --- | --- |
| `maniml/web/viewer.py` | 23 | `_fast_forwarding`, `_file_watcher`, `_get_source_units`, `_interruptibly`, `_pause_anchored`, `_prepare_presentation`, `_present_mode`, `_presentation_ready`, `_processing_key`, `_replay_to_unit`, `_restore_checkpoint_for_display`, `_scene_has_handles`, `_setup_file_watcher` |
| `maniml/web/export.py` | 6 | `_create_checkpoint_zero`, `_propagate_animation_errors`, `_reset_pacing_clocks`, `_run_all_units`, `_web_viewer` |
| `maniml/web/present_bundle.py` | 3 | `_get_source_units`, `_pause_anchored`, `_scene_filepath` |
| `maniml/__main__.py` | 7 | `_present_mode`, `_print_stills`, `_render_checkpoints`, `_render_mode`, `_scene_filepath` |

These counts match the pattern `scene._name`. They miss private members reached
another way, so treat them as a floor.

### What to build

Start with the test, then two small things, in this order.

**0. The test, with an allowlist.** Write the test that no file outside
`maniml/scene/` uses a private member of a scene, and give it a list of
today's uses (the table above) as allowed exceptions. It passes on day one.
New code cannot add a private use, so `flat_cells_plan.md` lands on public
names without waiting for the rest. Steps 1 and 2 then shrink the list to
nothing.

**1. Give the scene a public surface for what outsiders already use.** Each
private name in the table gets a public name on the scene that says what it is
for, and the callers switch to it. This step is renames and thin wrappers. It
moves no logic. Group the names by what they do, since that is the interface:

- navigation: go to a checkpoint for display, advance to a unit, the list of
  source units, whether the file is pause-anchored;
- busy state: whether a key is being processed, whether a fast-forward is
  running, running something interruptibly;
- presentation: present mode, whether it is ready, preparing it;
- the file: its path, starting and stopping the watcher;
- run modes set from the command line: render, checkpoints, print stills.

**2. Give the viewer a declared shape.** Write down, as a typed protocol, the
eleven calls the scene makes on its window and viewer. Supply a do-nothing
viewer for scenes that have none. The `if self._web_viewer is not None` checks
in `scene.py` then become plain calls.

Stop there unless something still hurts. Moving the session state out of
`Scene` into an object of its own is a larger change, and step 1 already
delivers the named interface.

### Rules

- **No behaviour changes.** No change to the wire format, the checkpoint engine
  or the frame loop.
- **On `main`, in small commits.** The first version of this plan put the
  work on its own branch until the semester ended. A branch that long would
  rot against the flat-cells work in the same files, and the workspace rule is
  to work on `main` (2026-10-13). Renames and thin wrappers are safe to land
  one group at a time, each green. Taylor teaches from `main`, and
  ManimLive.app runs its own bundled copy, so a commit here reaches a lecture
  only through a deploy.
- **The regression suites are the judge.** `tests/test_checkpoint_reload.py`,
  `tests/test_web_viewer.py` and `tests/test_live_interrupt.py` cover the
  interactive loop. Run the full suite the three ways as well.
- **Small commits.** One group of names per commit, each green.

Done when:

- no file outside `maniml/scene/` uses a private member of a scene;
- a test enforces that, by scanning the source the way
  `tests/test_ci_module_lists.py` scans the workflow;
- `scene.py` no longer names `_web_viewer`.

### Relation to the other steps

`flat_cells_plan.md` adds a second way for the watcher to follow a file and a
go-to in the viewer. Step 0's test makes that code use public names from its
first commit, whichever work lands first.

## Non-goals

- No new features.
- No change to how scenes are written.
- No splitting of `Scene` into separate engine and session classes.
- No renaming of the GL reference folder.

## Open questions for Taylor

Both belong to 1b and wait with it.

1. The new package's name, given that `maniml/rendering/` exists.
2. Whether the shaders move with the renderer or stay under `web/static/`.
