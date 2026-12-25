# Performance dogfood

## Archiving a run

Archives live under `results/<name>_<date>/`. Keep what a reader needs to
check a claim and nothing that only makes a clone bigger: a `README.md`
stating the command, machine and commit, a `summary.json` with the key
numbers and source hashes, and at most one complete report JSON. Per-frame
images are not archived unless the README cites a specific crop as evidence
(the 2026-09-10 archives together carry 7 MB of PNGs that nothing cites; they
stay because rewriting history is not worth it, and they are the reason for
this rule).

## Phase A in these harnesses

Phase A, the renderer before Phase B (Lyon fill meshes, surface grids, no
GPU programs), left the package on 2026-12-24 (DECISIONS.md, "Phase A is the
tests'"). The harnesses draw it from `tests/phase_a`, whose meshes need the
[Lyon helper](../tools/lyon_fill/README.md): build it once with `python
tools/lyon_fill/build.py` and every run finds it. Three things changed with
it, and an archive older than that date reads by its own README:

- **Phase A's milliseconds are no longer comparable with the archived
  ones.** The reference prepares every frame whole; the retained frame, which
  made its still frames and camera moves cheap, is the package's. Its
  pictures and bytes are what they were, so a comparison of pixels stands,
  and a ratio of milliseconds to it is no gate.
- **`nets` fills with patches.** It was Phase A's meshes with the surfaces as
  nets (`phase_a_nets` in `browser_frames`).
- **The `strokes` programs are gone**, and with them the variant
  `phase_a_strokes`.

The flips these harnesses were built to judge have all been decided
(`docs/phase_b4_plan.md`, "The flips" and "Phase B as the default"). What
they still measure is a stack's own milliseconds against its past, and its
pixels.

## Harnesses that are gone

Removed on 2026-12-24, once every flip they judged was decided (DECISIONS.md,
"The harnesses that judged the change of renderer are gone"). Their runs stay
in `results/`, whose READMEs name them; the programs are in the history (`git
show 4246a260:benchmarks/<file>`):

- the shared renderer's prototypes and their comparisons, several of which no
  longer ran: `triangle_renderer`, `triangle_scene`, `triangle_wordmark`,
  `analytic_geometry`, `analytic_scene`, `ordered_output`, `earcut_probe`,
  `renderer_quality`, `renderer_aa`, `renderer_paint`, `renderer_motion` and
  `probes/`;
- `generated_output` and `paint_retention`, the first cutover's comparisons.
  What the harnesses below used of them is `measure.py`;
- `test_point`, and the `gate` and `programs` commands of `flip_gates`.

## Vector fill regions

`python -m benchmarks.vector_fill --samples 8` compares the B0 raster
wordmark's full-frame and bounded winding-fill paths on the same geometry,
plus a large single-batch control. Requires `wgpu` and GPU access, and runs
from a checkout to reuse the regression fixture. It checks rendered pixels,
warms pipelines and buffers, and alternates variants. Submission-through-
completion timings include a one-pixel readback; Python command encoding is
reported separately. They are not full viewer frame times or GPU timestamps.

On Apple M3 at 2160x1080, the original 135-batch wordmark measured 48.2 ms
with full-frame fills and 23.4 ms with bounded targets (2.06x), with identical
pixels. A large single batch remained about 1.4–1.5 ms. Per-batch command
encoding remains a separate cost; these changes preserve the batch count.

`live_profile.py` drives the same `--web` process and WebSocket route as the
viewer. It records bounded engine-stage timings through `MANIMS_PERF_PATH` and
a companion summary of socket arrival cadence and bytes.

Example:

```bash
python benchmarks/live_profile.py \
  ../ManimLab/dogfood/03_Code.py animation_0 \
  --renderer gpu --right-steps 1 --back-steps 3 \
  --output /tmp/animation-0-gpu.json
```

The engine profile is opt-in. Ordinary ManimStudio runs retain no samples and
write no profile. Socket arrival is not browser presentation: browser adapter,
GPU submission, and paint measurements must be reported separately rather than
mixing clocks.

For intentionally continuous updater fixtures, use `--continuous-seconds 3`
so the harness samples a bounded active window instead of waiting for idle.

## GPU pass timestamps

`python -m benchmarks.gpu_borders --gpu-timestamps ...` (or
`MANIMS_GPU_TIMESTAMPS=1` for any `WgpuRenderer`) stamps every GPU pass of a
generated frame at its boundaries, the finest grain Metal offers, and puts the
result beside the wall-clock columns. The labels are `rows` (row sources
finalized, under `MANIMS_PATCH_SOURCE=rows`), `programs`, `borders`, `nets`,
`out` and `resolve`. Read two things as costs: `gpu_total_ms`, the
frame on the GPU (first pass begin to latest pass end), and the per-label
`gpu_exclusive_<label>_ms` sums, which add up to it. The other columns are
diagnostics that read like costs and are not: `gpu_pass_<label>_ms` is begin
to end, and for any pass after the first mostly waiting, because a render
pass begins at its vertex stage, which on Apple's tiling GPU starts before
the previous pass's fragments end (`gpu_pass_resolve_ms` is the resolve's
wait, about equal to the out pass, while its exclusive time is ~0.1 ms);
`gpu_sum_ms` adds the pass durations and lands on either side of the total
for different reasons (overlap, or gaps between passes on a many-pass
frame). Independent compute passes, one per changed border batch, run
concurrently and finish out of order on Metal (16-51 of a 259-pass frame's
passes end before an earlier one), so exclusive time is each pass's end past
the latest end before it, zero for a pass that finished inside earlier work:
it attributes a contiguous run of one label and the frame, never a single
pass among concurrent ones. A pass the frame did not encode has no column on
that row, and both harnesses reduce a column over the rows that carry it,
reporting `n`.

Two more facts keep the instrument out of the numbers it sits beside. The
last pass's end sample lands only once the frame's command buffer completes,
so the resolve and its staging copy are one small submission after the
frame's readback, run on the first read of `renderer.gpu_timings` rather
than inside `render()`; the harnesses read it after their timers stop, so no
wall-clock column contains it (`gpu_readback_ms`, about 1.5 ms, is that
cost, recorded). What the flag does perturb is the stamped passes
themselves, roughly 30 µs of wall clock per pass on the M3: below noise on
a 2-3 pass steady-state frame, about 1 ms on a 25-40 pass cold or navigation
frame, 8-9 ms on the 259-pass one. Cold rows under the flag are therefore
not the flag-off navigation cost; read per-pass compute costs on cold frames
from flag-off wall clock, and take the gate's totals from a run without the
flag. Timestamps also do not remove the GPU clock confound: the period is a
fixed nanosecond clock, so pass durations stretch with the M3's clock state,
which follows the whole machine's load (the same cached frame's
`gpu_total_ms` ranged 0.27-0.91 ms across minutes of varying concurrent
load; other GPU clients preempt inside a pass). Measure on a quiet machine,
keep the frame-by-frame rotation, read minima and medians together, and
never compare `gpu_` columns across runs taken under different load. Every
report carries these as `gpu_timing_scope` and `gpu_clock_caveat`. Original
2D and native GL are not instrumented and are never charged the instrument.

## Episode frames

`python -m benchmarks.episode_frames --scene <file.py> <Scene> --output <dir>`
measures the renderer variants on frames of a real course episode, the
"one course episode" the B1 gate needs beside the fixture corpus
(`docs/phase_b_plan.md`, "Decided before the start"). The scene is loaded as
the CLI loads it and its checkpoints are built as present mode builds them;
every pausepoint (or every `--every`-th checkpoint of a file without pauses,
thinned evenly to `--max-frames` keeping the last, with no weighting by
on-screen time or heaviness) is restored in turn and each variant renders it
through `gpu_borders.sample`, warmups then samples in rotated order. One
renderer, cache and queue per variant lasts the whole run, as a viewer
session's do. The course's episodes import seaborn, which this project does
not install: `uv run --with seaborn python -m benchmarks.episode_frames ...`
runs them, here and in the harnesses below. The live viewer draws three
kinds of frame and the harness has a row for each:

- **Pausepoint** (always): the steady-state redraw of the restored frame,
  sources static between rounds. That is the cost of a camera change, not
  the live per-frame cost at a pausepoint whose mobjects have updaters: the
  viewer ticks those every idle frame (`viewer.py`,
  `should_update_mobjects`) and they regenerate what they drive, which is
  exactly the CPU work where Phase A and the patch fill differ.
  `should_update_mobjects` is recorded per frame.
- **Pausepoint, updaters ticking** (`--tick-updaters`): on such frames every
  round is preceded by `scene.update_mobjects(1/fps)`, as the idle loop
  ticks them, so the rows carry that regeneration (`updaters_ticked`).
- **Play** (`--play-frames`): the play leading into each pausepoint (the
  last checkpoint with a `run_time` at or before it) is replayed from the
  checkpoint before it through the scene's own retained replay at
  `camera.fps`, and its middle frames are sampled in turn, one rotation of
  the variants per frame with the scene mid-interpolation. The scene
  changes between rows as it does on screen.
- **Camera moves** (`--camera-moves`): after a frame's pausepoint rounds,
  rounds of `browser_frames`' moves (a pan of 5% of the frame's width, a 2%
  zoom out and the camera put back, `move_camera`), warmups then samples,
  one rotation of the variants per move: what a move costs where it
  re-evaluates something (a surface net's density follows the zoom; a pan
  or an orbit re-evaluates nothing). Rows of phase `camera`, reduced as
  `camera_timing_ms`.

The first row after each restore is kept per frame as `cold` and excluded;
a seek is what cold rows feel like, and they are perturbed by the flag
below, so they are archived, not summarised. A `ThreeDScene`'s ambient
rotation, which turns the camera per update call and whose switch no
checkpoint restores, is switched off before each frame's display pass.
Pixels are compared per frame in `gpu_borders.run_case`'s pairs
(`patch_vs_gpu_border`, `patch_vs_cpu` when `cpu_border` is in rotation,
`patch_vs_original`, `gpu_vs_cpu`, `gpu_vs_original`; the gate reads the
two against CPU-border Phase A and Original 2D), and the table prints them.
`report.json` holds every row; `summary.json` the medians and minimums with
`n`, the pixel pairs, the scene, commit, machine and the scope caveats; the
markdown table is printed and written as `summary.md`.

`gpu_border` and `cpu_border` are Phase A, its borders the GPU's or the
CPU's, and `patch_fill` the default renderer with patches over surface
grids, programs off and its records packed, whatever the defaults are;
`nets` is `patch_fill` with the surfaces as nets, compared by
`nets_vs_gpu_border` (`docs/phase_b4_plan.md`, "The flips").
The variant `retained` is `patch_fill` with the retained frame
(`MANIMS_RETAINED_FRAME=1`, `docs/phase_b4_plan.md`), as the stacks that
ship have it (`default`, `phase_b_retained`, `phase_b_retained_records`);
every other variant runs with the switch at 0, the serializer as it stood
before Phase B4, so `--variants patch_fill retained` measures what the
retained frame changes.
Its bytes are `patch_fill`'s, so the pair `retained_vs_patch_fill` must read
0%, and its rows carry the retained frame's counts (`retained_frame`: leaves
kept, prepared, compared, adopted; batches reused). The variants share one
scene whose reads write to it, so its ticked and play rows are slightly
pessimistic (`retained_scope`). An episode reached through a symbolic link
keeps the link's directory (the path is made absolute, not resolved).
`results/retained_frame_20260926/` is the run on both episodes, taken when
`retained` was Phase A's.

The GPU pass columns above appear under `--gpu-timestamps`, an attribution
run; by default the flag is off and the totals are the gate's. The default
rotation of three renderers serves the pixel pairs, but for the completion
comparison run two at a time (`--variants patch_fill gpu_border`, then
`--variants patch_fill original_2d`): with three, most generated readbacks
follow another renderer's frame (Original 2D's 15-17 ms one at 2160x1080),
the alternation effect `gpu_borders.run_case` records. A gate run is thus
four commands: the two two-variant runs without the flag, one with
`--tick-updaters --play-frames` for the live frames, and one with the flag
for attribution; the report's `gate_scope` names what none of them measures
(the browser driver, cold rows, unselected pausepoints). A variant that
fails on a frame (an unsupported prototype, a singular camera) is recorded
under that frame's `errors` and the frame keeps the rest. Pass the episode by
absolute path (its own `../_Assets` imports resolve from it); TeX is needed;
nothing is written beside the episode. Every variant draws programs off, so
the harness sets `MANIMS_PROGRAMS=off` for the run: a play's animations
decide at their begin whether they write programs, and a default that flips
must not change what a play here records.

## Browser frames

`python -m benchmarks.browser_frames --scene <file.py> <Scene> --output <dir>
--tick-updaters --play-frames` measures the other half of a live frame on the
same episode frames: the JavaScript the browser runs on every geometry
message (`docs/phase_b4_plan.md`, B4.6). The episode is loaded and its
frames chosen exactly as `episode_frames` chooses them (pausepoints thinned
to `--max-frames`, each restored and serialized `--warmups` + `--samples`
times, its updaters ticking before every round under `--tick-updaters`, and
under `--play-frames` the middle frames of the play that leads into it), so
the two harnesses describe the same frames. Each round is one geometry
message serialized as the viewer sends it, one `GeometryCache` per stream
and never reset, so every message is a delta against the one before it:
the first message after a restore re-sends what the cache no longer holds,
as a seek does, and the rest are cached batches with the camera. Two
streams of the same frames are the variants: `phase_a` from Phase A
(`tests/phase_a`) and `phase_b` from the whole Phase B stack
(`MANIMS_SURFACE=nets MANIMS_PROGRAMS=gpu`, its records packed:
`MANIMS_PATCH_SOURCE=records`) through the same driver; `--variants` may
also name `phase_b_rows`, the same stack with its paths sent as rows
(`MANIMS_PATCH_SOURCE=rows`, `docs/phase_b4_plan.md` B5.1; the default
since B5.6), `phase_a_patches`, patches over surface grids with programs
off, and `nets`, the same with the surfaces as nets (B5.4's two flips,
their records packed; the plan's "The flips"). Every variant but `phase_a`
and the forced Phase B streams (`phase_b_forced`, `phase_b_forced_records`,
below) is the default renderer (`triangles`) under its switches, since a recording
names no other. Each is
written under `<dir>/<variant>/` in the export recorder's format
(`scene.json` + `scene.bin.gz`; the player and `geometry_recording.js` read
it, `scene.json`'s frame entries also say what each frame is, and its
`lines` name each recorded group's line, the checkpoint's or the play's, so
the player's chips name the frames), then played in order through the
viewer's renderer selection (`renderer_selection.js`) into the real
`manimcanvas/web/static/webgpu.js` in Node (`benchmarks/browser_frames.cjs`) on
the counting fake device the command tests use
(`tests/webgpu_fake_device.cjs`, with its validation off so the timed frame
pays for nothing but the page's JavaScript).

Per frame: `js_ms`, `performance.now` around the driver's render (the header
parse, the match against the retained slots, the compute stages, the encode
loop, the fake submit and the release of what the frame no longer holds);
`page_ms`, around the selection's render, which is the driver's plus the
selection's own routing (its `renderer` read from the header's first bytes,
since B4.8; before it, a parse of the whole header, or for a message the
same as the one before a comparison) and a promise hop:
what a page pays per message; and the calls the driver made — `draws`,
`set_pipeline_calls`
and the `pipeline_switches` among them, `bind_groups_created`,
`buffers_created` / `buffers_destroyed`, `uniform_writes` (uniform buffers
created with their data plus `queue.writeBuffer` calls into one),
`compute_dispatches`, `bytes_uploaded` — beside `wire_bytes`, the batch
counts and Python's `serialize_ms` for the same message. Rows fall into four
classes, reduced to medians and minima with `n` per variant and per frame:
`pausepoint` (the still redraw rounds after the warmups), `ticked` (the same
on a frame whose updaters tick), `play` (the recorded mid-play frames) and
`cold` (the first message after each restore, delta-encoded against the
previous message as a seek is against the frame on screen: `cached_batches`
says how much the cache still held, and only the stream's first message, or
a frame whose objects all changed, uploads everything; its own class,
excluded from the others). The play class samples a play's middle, so
`--play-edges` records, after every frame's rows (the rows before them stay
the stream without edges, message for message), each frame's play once more
at its edges: the checkpoint before it restored (`play_source`), the play's
first frame (`play_entry`, a class), its last frame (`play_last`) and the
destination on screen after it (`landing`, a class), one row each per play;
the entry and the landing are where a retained frame is made and let go,
and a play's dearest frames. `--camera-moves` records, after each frame's
pausepoint rounds, a pan of 5% of the frame's width, a 2% zoom out and the
camera restored as it was (`move` pan, zoom, back; the class `camera`).
`report.json` holds every row, `summary.json` the reductions with the
scene, commit, machine, Node version and scope strings, and `summary.md`
the table.

`--deltas` records each variant's frames twice, as the format 7 full frames
a receiver that has not negotiated format 8 is sent and as the format 8
stream one that has is sent (`docs/phase_b4_plan.md`, B4.8), the second
through a cache of its own serialized right after the first from the scene
as that left it (the format 7 stream is byte-identical to one recorded
alone): `<dir>/<variant>_delta/`, a variant of the report, whose
`scene.json` says format 8. A frame the stream did not send is an entry of
length 0 and a row of zeros (the page runs nothing; `batches` is the frame
on screen); a delta's row adds its `splices`, `spliced_batches` and
`scalars_ops`. The player does not read such a folder (a delta is no frame
to seek to); `node tests/generated_webgpu_commands.cjs deltaEqualsFull
<dir>/<variant> <dir>/<variant>_delta` checks that the two streams draw
alike, message by message. The stream's `serialize_ms` follows the format 7
serialization of the same frame, so it is not Python's cost of the stream
alone. `--rounds N` replays each variant's streams N times, taking turns
within a round, and reports each frame's median `js_ms` and `page_ms` (the
other columns are checked to be the same every round): the recipe for
gate numbers, with `--realm main`.

`--realm main` replays with the driver and the selection in Node's own realm
instead of the vm sandbox the command tests give it (the device's `realm`
option; every call and count is the same, `tests/test_browser_frames.py`
checks it). The
difference is what a global lookup costs: in the sandbox each one is an
interceptor call, so a loop that names a builtin per value pays for it per
value, and the sandbox's rows overstate a page's JavaScript several times
over on the frames that validate uploads (B4.7's archive,
`browser_frames_20260926/README.md`, "After B4.7", has both). Read the
sandbox rows against the sandbox rows of the same driver's past, and the
main realm's `page_ms` for what a browser pays; gates are set there.

What it is not: Dawn's validation and command encoding behind each call, the
GPU, the canvas present, texture decoding (a stub), the socket or the
viewer's queue. The live viewer marks each drawn frame as a `manimcanvas:render`
span (`performance.measure`) that DevTools' Performance panel shows; that
span is `page_ms` plus any wait behind an earlier frame. Node's garbage collector lands where it lands and
V8 warms over the first frames, so read medians with minima. A repeated
still frame is what the viewer sends a format 7 tab on a camera change or
an updater tick; at rest without either it sends nothing, and that silence
is not a row (under `--deltas` the format 8 stream's silences are). A
cache miss on a recorded stream fails the run. Pass the episode by absolute
path; TeX is needed; nothing is written beside the episode.

## Program plays

`python -m benchmarks.play_frames --scene <file.py> <Scene> --plays <checkpoint>...
--modes off gpu --replays 6 --format 8 --output <dir>` measures chosen
plays of an episode under `MANIMS_PROGRAMS` modes (`docs/phase_b4_plan.md`,
B5.3). The two harnesses above rotate their variants frame by frame over a
play's middle; a program mode cannot rotate that way, because an animation
decides at its begin whether it records programs, so a play is drawn under
one mode from its first frame to its last. Here each replay of a play (from
the checkpoint before it, through the scene's retained replay, as
`episode_frames.replay_play` runs it) is under one mode, the modes taking
turns replay by replay, each through a `GeometryCache` of its own kept
across its replays, and every frame is measured: `serialize_ms`,
`wire_bytes` and `scene_ms` (the scene's own Python since the frame
before: the interpolation and the updaters), each frame's median over the
replays and then the median over the frames after the play's first, which
is reported apart (`entry`) as the frame that packs every program's
sources. The first replay of each mode also records what each message
carries (a full frame's batches and program batches, a delta's splices and
scalars ops) and, at the play's middle frame, the drawn leaves whose
revision moved since the frame before and how many are programs (`movers:
programs`), which is how the plays worth measuring are found. The stack
that ships (nets, rows, the retained frame on) is set whatever the
environment says (`ENVIRONMENT`); the runs archived before 2026-12-24 set
Phase A, their second mode `strokes`. `--format 8` serializes the stream a
negotiated page is sent, `--format 7` full frames.

`--render --format 7` draws each frame with a native `WgpuRenderer` per
mode through its readback (`render_ms`, `complete_ms`: what a program's
compute passes cost), and compares each mode's first replay with the
first mode's frame by frame (`pixels`: the largest channel difference and
the largest fraction of pixels over 24). Run it once without `MANIMS_GPU_TIMESTAMPS`
for the totals and once with it for attribution (`gpu_total_ms`,
`gpu_exclusive_<label>_ms`, `gpu_passes_<label>`), as above. `--browser`
records each mode's play once more in both formats (the checkpoint before
it, then each frame) as `browser_frames` writes a stream, under
`<dir>/streams/`, and replays them through `browser_frames.cjs` in Node's
own realm, `--rounds` times with the streams taking turns: `page_ms` and
the calls, the median over the frames after the entry, the entry apart.
`report.json` holds the per-frame medians, `summary.json` the reductions
with the scene, commit, machine and source hashes, `summary.md` the table.
`results/b53_strokes_20260927/` is the B5.3 run on both episodes.
`--every-play` in place of `--plays` measures every checkpoint that saved a
play, in order.

## Flip gates

`python -m benchmarks.flip_gates` was written to hold the default flips of
`docs/phase_b4_plan.md` ("The flips", B5.4) to their gates. The flips are
decided, and the commands that gave the verdicts are gone; these four
measure. A stack is read on the **browser-side complete frame**, the
measure Taylor set for the patch fill (confirmed 2026-09-27): per frame,
Python's `serialize_ms`, the page's JavaScript (`browser_frames`' `page_ms`)
and the GPU (`gpu_total_ms` from `episode_frames`' attribution run), summed,
then reduced per class (pausepoint, ticked, camera, play) for the flip and
for Phase A, in both wire formats. Each part comes from the harness that
measures it, over the same frames (all three choose them with
`episode_frames.select_frames` and sample a play's middle window alike), so
a run on one episode is six commands, one at a time on a quiet GPU:

```bash
S=(/abs/path/Part_B/B2_Supply/03_Code.py EpisodeB2)
F=(--tick-updaters --play-frames --camera-moves)
python -m benchmarks.episode_frames --scene $S --variants patch_fill gpu_border $F --output <d>/frames
python -m benchmarks.episode_frames --scene $S --variants patch_fill gpu_border $F --gpu-timestamps --output <d>/gpu1
python -m benchmarks.browser_frames --scene $S --variants phase_a phase_a_patches $F --deltas --realm main --rounds 5 --output <d>/browser
python -m benchmarks.flip_gates serialize --flip patches --scene $S $F --output <d>/serialize
python -m benchmarks.episode_frames --scene $S --variants patch_fill gpu_border $F --gpu-timestamps --output <d>/gpu2
python -m benchmarks.flip_gates complete --flip patches --serialize <d>/serialize --browser <d>/browser \
    --gpu <d>/gpu1 <d>/gpu2 --pixels <d>/frames --limit 1.0 --output <d>/complete
```

(`--flip nets` with the variants `nets gpu_border` and `phase_a nets`;
B5.5 took the nets gate again this way, `results/b55_nets_one_dispatch_20260928/`,
and B5.7 over its timed set, `results/b57_net_runs_20260929/`.)

**Surfaces are read by accuracy** (B5.9, Taylor, 2026-09-29). A net is
drawn rounder than its grid, so nets against grids measured sameness to
the old look (B5.7's lattice failed it where its nets were the nearer the
true spheres).

```bash
python -m benchmarks.flip_gates accuracy --scene $S --play-frames 3 --output <d>/accuracy
python -m benchmarks.flip_gates fixtures --output <d>/fixtures
```

`accuracy` draws a scene's measured frames (and, with
`--play-frames N`, N frames spread strictly inside the play into each)
from grids, from nets and from a reference of the same frame drawn from
the true surface (`tests/surface_fixtures.py`, `against_reference`: every
Surface's `uv_func` evaluated patch by patch until its facets are within
1/32 of a pixel of it, drawn as Phase A draws a grid, with 16 times the
samples per pixel through the clip transform's tiles, once in each
stack's order of a surface's triangles, which decides what shows where a
translucent surface overlaps itself: grids' the surface's own triangle
indices, sorted or not, nets' patch by patch), and reduces each stack's
pixels over 24/255 from it over the scene's frames; `fixtures` does the
same for every Surface fixture. A frame where grids and nets are nowhere
more than 24/255 apart is a tie, one picture by the gate's threshold, and
counts for neither (their counts against the references differ there by
noise at the threshold's edge). A run passes when nets are no further from
the true surface than grids over the frames that are not ties. Read it only
where every reference measured the true surface, which both reports say:
within its tolerance, and every surface drawn from its function, not its own
net, which is what nets converge to. Nothing in these two commands is timed.
`surface_scenes.py` holds scenes that are mostly surfaces: `OrbsScene` (the
70 spheres of `tests/surface_fixtures.orbs`), `LatticeScene` (480 small
spheres), and B5.5's two controls, `CobbDouglasScene` and `TranslucentScene`.

`serialize` measures the Python part itself: Phase A and the flip's
stack (`browser_frames`' variant's environment on the default renderer),
each as format 7 full frames and as a negotiated format 8 stream, through a
cache of its own, programs off and the flip's stack with the retained frame
(Phase A too, in the runs before 2026-12-24). The four take
turns so that each is the first reader of what moved, as the viewer's one
cache is (a read refreshes a path's derived columns, so a second reader of
the same change pays less): on a still frame round by round in rotated
order, on a ticked frame one serializer per tick, after each camera move in
rotated order, in a play one per replay, replay by replay. `complete` adds
the parts per frame (a format 8 frame the stream did not send costs its
serialize alone: the page and the GPU do nothing), takes the median over a
class's frames (each measured play frame one value, with its play's page
and GPU medians), and judges flip / Phase A per class and format against
`--limit`; the GPU minimum's ratio is beside it, since the GPU clock
follows the machine's load. Two attribution runs pooled halve that noise.
`--pixels` adds the flip's worst pixel pair against Phase A
(`<flip>_vs_gpu_border`, ≤ 0.5%) from the flag-off run: every measured
pausepoint, and every frame of a play's sampled window strictly inside the
play (`episode_frames`' `pixel_frames`, the warmups included; a short
play's window reaches its landing, which is the pausepoint's own picture),
each frame counted once. `fixtures` draws every Surface fixture
(`tests/surface_fixtures.py`) natively from Phase A's grids and from nets
and writes the pairs, the nets flip's other pixel gate (held in
`tests/test_surface_net.py` under `MANIMS_TEST_GPU=1`).

**The gate's GPU part and the measuring contract disagree where a flip
changes the pass count.** Taylor's gate takes the GPU from the attribution
run, while the contract above ("GPU pass timestamps") takes every gate
number from a run without the flag, because the stamps cost each pass
~30 µs of wall clock. For most frames the two agree; where the flip makes
an object a pass of its own (a surface net, a program), the stamped GPU
charges the stack with more passes that cost per pass: on B4's 479-sphere
zoom, nets read 31.3 ms of stamped GPU against 27.9 ms of flag-off wall
clock from the submit through the full readback, which contains that GPU
work and the readback besides. So `complete` also reports, from the
`--pixels` runs, the same frames with the GPU part their flag-off
`submit_through_full_readback_ms` (`flag_off_check`, the table's last
column): it has no stamps, but its readback (the same in both stacks)
dilutes every ratio, so the two ratios bracket the flip's. The verdict is
read on Taylor's gate as written, and the check is quoted beside it.

## The switches in the harnesses

Every harness's default takes the same switches out of the environment
(`gpu_borders.UNSET`, `browser_frames.UNSET`: surface, programs, patch
source), so a default that flips moves them alike, and every forced Phase B
takes the patch source out, so it is the viewer's selection's. A replay of
`browser_frames`' streams outside the harness should run Node as the harness
does, its stderr a pipe: one of PriceDiscovery's messages reads 2.6 ms that
way and 1.0 without (`b58_rows_one_dispatch_20260929/page_js/coldspread.py`).

**The patch source in the harnesses.** Since B5.6 (`docs/phase_b4_plan.md`)
a path is sent as its rows unless
`MANIMS_PATCH_SOURCE=records` says otherwise, pixel for pixel the same. The
variants named for the viewer's selections follow it: every harness's
`default` and forced Phase B take the switch out of the environment
(`browser_frames`' `phase_b_forced`, `episode_frames`' `phase_b_retained`
through `gpu_borders`' route `phase_b`). The variants whose archives
measured the records packed state them: B6's Phase B is `browser_frames`'
`phase_b_forced_records` and `episode_frames`' `phase_b_retained_records`
(route `phase_b_records`); B5.1's and B5.4's are `browser_frames`' `phase_b`
and `phase_a_patches`, `episode_frames`' `patch_fill` (`gpu_borders.sample`
pins records on every route but `default` and `phase_b`) and with it
`flip_gates`' patches flip. `play_frames` packed records in its archived
runs and sends rows now.

**Net runs in the harnesses.** Since B5.7 consecutive nets that can share
a draw are one batch unless `MANIMS_NET_RUNS=0` sends each net alone,
pixel for pixel the same. Every harness measures nets as they ship: each
variant of `browser_frames`, `gpu_borders.sample` (so `episode_frames`) and
`flip_gates` takes `MANIMS_NET_RUNS` out of the environment. The golden pin
states `0`, as its nets were recorded.

## Phase B as the default: the device

B5.10 (`docs/phase_b4_plan.md`, "Phase B as the default") judged the whole
Phase B stack (patches, nets, GPU programs, rows as the patch source: the
forced Phase B) as the default against Phase A forced, on Taylor's gate of
2026-09-29: the browser-side complete frame, Python serialize + page
JavaScript + GPU, with the page and the GPU measured on the page's own
device (Chrome's Dawn on Metal) rather than the native driver, whose GPU
column overcharges Phase B (B6's archive, "The GPU part is the native
driver's, not the page's"). Classes: pausepoint, ticked, camera, play, and
two navigation classes, a revisit (`navigation`) and a first visit
(`first_visit`), over EpisodeB2, PriceDiscovery through the tree of links,
EpisodeB3, `OrbsScene` and `LatticeScene`. The gate was: no (scene, class)
cell above 1.25× Phase A, and more than half of the cells at or below 1.0×,
in the format 8 stream every shipped page negotiates (format 7 quoted beside
it), each cell's 95% interval beside it and at least three device runs a
scene; pixels, Phase B
against the stack with nets and no programs (`episode_frames`'
`phase_b_vs_nets`, ≤ 0.5% over 24/255), since what nets change is surface
silhouettes, which B5.9's accuracy gate governs (Phase B against Phase A is
reported). Since `nets` fills with patches too, that pair compares the
programs alone, and `patch_vs_gpu_border` the patches. Per scene, one at a
time:

```bash
S=(/abs/path/Part_B/B2_Supply/03_Code.py EpisodeB2)
python -m benchmarks.flip_gates serialize --flip phase_b --scene $S --tick-updaters --play-frames \
    --camera-moves --navigations 4 --record --output <d>/serialize
python -m benchmarks.flip_gates serialize --flip phase_b --scene $S --first-visits --record --output <d>/first
python -m benchmarks.episode_frames --scene $S --variants phase_b_retained nets gpu_border \
    --tick-updaters --play-frames --output <d>/frames
```

then every scene's streams on the device, three runs of each:

```bash
python -m benchmarks.device_frames prepare --serve <serve> --runs 3 \
    --streams EpisodeB2=<d>/serialize/streams EpisodeB2First=<d>/first/streams ...
python -m benchmarks.device_frames serve --serve <serve> --port 8741      # left running
#   open http://127.0.0.1:8741/device_frames.html?campaign in a WebGPU browser (the built-in pane
#   will do); it runs campaign.json's jobs one a page load until "campaign done"
python -m benchmarks.device_frames collect --serve <serve> --scene EpisodeB2 --serialize <d>/serialize \
    --output <d>/device
python -m benchmarks.device_frames collect --serve <serve> --scene EpisodeB2First --serialize <d>/first \
    --output <d>/first_device
python -m benchmarks.flip_gates complete --flip phase_b --serialize <d>/serialize --device <d>/device \
    --first-visits <d>/first --first-visits-device <d>/first_device --pixels <d>/frames --limit 1.25 \
    --output <d>/complete
```

**One set of messages for all three parts.** `serialize --record` writes
every message each serializer made, in order, as a stream folder of its own
(`<output>/streams/<stack>_f<format>/`, the export recorder's layout; a
format 8 stream's unsent frames are entries of length 0), each entry saying
what it was (class, checkpoint, round, play frame, warmup) with its
`serialize_ms`. The device plays exactly those messages, so a message's
serialize, page and GPU are the same bytes' (`flip_gates.device_message`).
The four serializers take turns as before; a ticked frame's serializer
order is now rotated round by round, since an episode's updaters need not
change the same things every tick (EpisodeB2's 8.a read 4.3 or 5.5 ms for
one stack by which ticks it followed). `--diagnostics` adds the flip's
`DIAGNOSTIC_STACKS` (`nets`: when it was run, Phase A with nets, the Default
Phase B replaced) in a run of its own: every serializer that takes a turn
between two of one serializer's leaves less of its work in the processor's
caches (a viewer has one cache), and a stack of more runs loses more
(EpisodeB2's ticks read 1.24× with two serializers turning, 1.34× with
six).

**The navigation classes.** A revisit (`--navigations N`): from every
measured frame after the first, N steps from the frame measured before it,
each serializer in turn restoring that frame and serializing it (the base,
no row) and then restoring this one and serializing it, so each is the
first reader of every restore it serializes; the first round is a warmup,
the rows the later rounds, steps to a checkpoint the process restored
before (a lecture's steps back and forth, every seek to a frame seen
before). A first visit (`--first-visits`): the same step to a checkpoint
the process never restored, which pays what a later restore reuses (on the
orbs Phase A's grid evaluation, 8.7 against 3.2 ms). In a process that
serializes four stacks the first to restore a checkpoint pays it for all,
so each serializer runs in a process of its own (`measure_first_visits`,
`run_first_visits`: four processes one after another, their reports and
streams merged), as a viewer's process serves one stack.

**The device** (`benchmarks/device_frames.html`, served cross-origin
isolated by `device_frames serve`, so `performance.now` has 5 µs
resolution). Each stream is played through the viewer's renderer selection
into the real `webgpu.js`, a new driver per play (as a page load makes one),
each message awaited to the device before the next, so each starts on an
idle GPU as a viewer's messages do; after a warmup round (every stream
played once and dropped: on a fresh page the first plays compile the
driver's JavaScript, which read the same message 9 ms against 2 in the
pilot), the streams take turns, rotated round by round, in rounds that
alternate: plain rounds time `page_ms` (the selection's render: the header
read, the driver's parse or resend comparison, its slots, the compute
stages, the encode and the submit, each WebGPU call serialized for Dawn's
wire) and `done_ms` (from the page's return to `onSubmittedWorkDone`:
Dawn's GPU process, the GPU and the callback's latency); stamped rounds
give the driver's passes `timestampWrites` (the device offers
`timestamp-query`) and take `gpu_ms`, the span from the beginning of the
message's first pass to the end of its present pass. Two stamps a message,
whatever its pass count: stamping both ends of every pass, as the native
instrument does, cost the orbs' program play (73 passes) 4.29 against 3.45
ms, about 12 µs a stamped pass, and a pass that does nothing stamps 0 on
Apple's GPUs. Chrome quantizes a timestamp to 2^17 ns (131 µs): a
message's GPU is the mean of its stamped rounds, unbiased where a median
moves in whole steps. Every stream is served with its `parts.json` (the
whole stream one part, or a stream larger than 512 MB of messages in parts
of whole messages, each read between two messages), so a clean run leaves
the console empty.

**Runs.** A device reading does not repeat within itself: the GPU's clock
follows its load, and the same recorded messages played again read up to
half their GPU time otherwise (B5.10's review: the orbs' camera cell read
2.748 and then 1.373 from the same streams, and the Phase B and Phase A
with nets camera messages, which make the same calls, 2.74 against 1.52
ms of GPU within one run). So `prepare --runs 3` writes a campaign of
every scene three times over, run by run, and the page opened with
`?campaign` runs one job (one run of one scene) a page load: it asks the
server to wait until the GPU reads quiet (`POST quiet/<scene>__run<k>`:
`device_frames.quiet_gpu`, three `ioreg` readings a second apart at or
below 10%, at most 120 s; the reading is stored beside the results and
`collect` reports it), plays the job, the odd runs with the streams in
the reverse order, and reloads for the next. `collect` gathers a scene's
runs with the streams' digests, which `complete` holds to the serialize
run's, and refuses runs on another browser, adapter or rounds.

**The complete frame.** Per unit (a still, ticked, camera, revisit or
first-visit frame; each measured play frame) the serialize median over its
messages, the page's and the GPU's means over every run's rounds (a format
8 message not sent counts 0: what the class costs a message), their sum,
then the median over the units. Each ratio carries a 95% interval
(`device_intervals`: 2,000 seeded resamples of the units, the runs and each
drawn run's rounds, the same draws for both stacks, since a unit is the
same frame in either and a round played every stream of the scene in
turn), printed beside its cell. `device_check` quotes the same with the GPU part the wait for
the device in place of the stamps (no stamps, but the callback's latency
in every message).

## Point reads by kind and phase

The instruction-stream plan's prerequisite: which Python reads of source
points would need synchronization if the points lived on the GPU. Any run
with `MANIMS_PERF_PATH` set counts every read as `raw` (`get_points`, the
interpolation of two endpoints) or `reduce` (bounding box, centre, endpoint,
tracker value), tagged by phase (`play`, `updater`, `idle`) and calling site.
`read_report.py` tabulates one or more profiles as markdown:

```bash
MANIMS_PERF_PATH=/tmp/reads_B0.json python -m manimcanvas 03_Code.py EpisodeB0 --render
python -m benchmarks.read_report /tmp/reads_B0.json
```

Render from a scratch copy of a course episode, never beside its own media.
The 2026-09-11 tables for EpisodeB0, A2 and A3 are in
`docs/read_instrumentation_2026-09-11.md`.

## Curve construction and redraw

`python -m benchmarks.curve_redraw --samples 20` measures the dogfood PPF's
two-curve `always_redraw` updater at alpha 1 and 1.5 across three stages:

- `original`: per-corner appends, the old array resizing, and scalar coordinate
  conversion.
- `bulk_corners`: the bulk construction improvement, with scalar coordinate
  conversion (the behavior at `fcf7dc4f`).
- `batch_coordinates`: bulk construction and the current coordinate batching.

The earlier stages are reconstructed with independent implementations of the
old methods, patched in the same process. Every stage calls the real updater;
scalar equation evaluation, smoothing, and `become` remain part of the timing.
A separate 1,001-anchor path compares just the first two construction stages.
Each stage gets a warmup before 20 measured calls by default, with the order
rotated and reversed across rounds. JSON output reports median milliseconds
and the speedups between stages. This is a CPU microbenchmark, with no scene
rendering or browser frame timing.
