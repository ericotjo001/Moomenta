# CLAUDE.md — Moomenta

CPU-only, low-power modular agent (Thousand-Brains-style columns of SAM cores) that learns
continually from any folder (see README.md). Formerly CpuMind (file magics keep that name).
Console program (`CONSOLE = true`) that serves a local web UI (127.0.0.1 only), distributed as one folder with the kit's installer.
**Do not rewrite the installer unless asked.**

## App modules (`app/src/`)
- `main.rs` web UI by default, headless flags · `web.rs` std HTTP server (localhost; Host check;
  `/api/*` needs header `X-Moomenta: 1`), browser/folder opening · `api.rs` JSON API, background jobs
  that own the Brain · `session.rs` shared operations (make_brain, envs, learn/teach/drill/practice,
  status) · `ui/` index.html, style.css, app.js (embedded with include_str!, no build step)
- `shared.rs` the loaded model, shared: jobs take it per short step (`Shared::step`), user requests
  (`now`: chat, search, builds) go first, so the model stays usable while it trains. **Never hold the
  model for a whole job, or while waiting for Ollama.** `Ctx` = model + stop + log + progress.
- `jobs.rs` long jobs in short steps (learn, drills, practice, builds; teacher in teacher.rs). Round
  jobs take `from`/`total`, save every ~4 min (Checkpoint) and report progress; api.rs keeps a resume record
  `states/models/<name>/job.cfg` (store::Unfinished) → Resume button. `states/last.cfg` = the model
  reopened at start-up. Quit stops the running job after its step and keeps its record.
- `seed.rs` fast start: generated practice dialogues (world facts, stories + questions, word-game
  warm-up; no reversing — it taught backwards answers). Trained into the **base column** (column 0,
  `Cortex::train_base`); teacher lessons go there too. New columns `Sam::inherit` the base's
  vocabulary and dense layers (feature table folded to the smaller size); only routed skills
  (drills, builds, train-file) start new columns. Saving writes only changed columns
  (`Column.dirty`); round jobs save every ~4 min via `jobs::Checkpoint` (`Ctx.mark` → resume record).
- `recall.rs` long-range recall pointer over the last `WINDOW` (1024) words: value-free match
  features (induction "…X Y … X → Y", question words before an earlier word, echo, age) → logit
  boost `th·f + wg·h`. Weights start at 0 (old models unchanged); saved in `CMSAM003` (loader reads
  001/002, recall then starts at 0). Chat keeps `Brain.convo` (≈800 words; `/api/newchat` clears);
  `ask_once` answers without it (exams). Known lines stay as **context** when skipped
  (`Sam::train_masked`). Env MOOMENTA_NO_RECALL switches it off (experiments only).
- `agent.rs` Brain (learn steps, curiosity, memory index, ask/imagine)
- `model.rs` encoder / EMA target (lazy per-row EMA) / predictor, save/load
- `train.rs` batch step: threaded forward/backward, variance anti-collapse, sparse SGD
- `env.rs` folder scanner thread (reservoir sample, tolerant of deletes) + sample making
- `features.rs` hashed sparse features · `linalg.rs` vector ops + RNG
- `memory.rs` budget (sysinfo) · `store.rs` states/ layout, settings
- Cortex: `cortex.rs` (columns = independent SAM cores in `<model>/` and `<model>/col-N/`,
  `cortex.cfg` + `cortex.bin` prototypes; route = 1 column learns a block, wake ≤ k answer and vote;
  pieces whose answer loss < `Power.skip` are skipped; new column when similarity < novelty),
  `router.rs` (fixed hashed-word signature — numbers and STOP words weigh little; blocks/pieces),
  `sam_eval.rs` (read-only losses for skipping and voting). All core calls go through `Brain.core: Cortex`;
  replies are `(column, ids)`. Env MOOMENTA_SKIP overrides the skip level (experiments only).
  Settings `power` (low|balanced|full: threads when `threads = 0`, k, skip) and `columns` (max).
- Talking core SAM (one per column): `sam.rs` (model, train step, reply, save/load), `sam_out.rs` (row-split output
  layer, sampling), `pkm.rs` (product-key memory layer), `rowstore.rs` (sparse bf16 disk table
  + RAM cache in budget), `vocab.rs` (word tokenizer)
- Teacher: `teacher.rs` (lessons → learn → exam → grade loop), `ollama.rs` (std HTTP client).
  Ollama is ONLY a teacher: never call it to produce Moomenta's answers.
- Rewards: `rl.rs` (checkable self-practice tasks; success-weighted policy gradient via
  `Sam::reinforce` — plain policy gradient collapsed, see EXPERIMENTS.md); teacher grades of
  Moomenta's own tries are rewards too (teacher.rs).
- Reasoning: `drills.rs` (step-by-step sums, held-out pairs, quiz), `copyhead.rs` (output pointer);
  match + word-order features in `Sam::feats`. Save/load in `sam_io.rs` (`CMSAM003`, reads 001/002).
  Env MOOMENTA_NO_ORDER / MOOMENTA_NO_MATCH switch features off for experiments only.
- Core files: `core.bin` magic `CMSAM003` (loader also reads `CMSAM001`/`002`), `core.cfg`, `mem-<layer>.bin`. Defaults lr 0.002 dense,
  lr_v 0.5 memory (see EXPERIMENTS.md; env MOOMENTA_LR / MOOMENTA_LRV override for experiments).
- Blob Builders: `blocks.rs` (shapes, relative-move build language, parse, reward = IoU, lessons,
  quiz on trained / new places / new sizes, OBJ+MTL export to `exports/`, hidden faces removed,
  Y up); UI in app.js `Blobs` (isometric canvas). Relative moves, not coordinates: see EXPERIMENTS.md.
- Model file format `CPUMIND1`: change it only with a new magic + loader for the old one.
- The app only READS the environment folder; it never writes there (exception: creating the
  default `ws/<model>-env/` with a README.txt).
- `ws/` in the main folder holds default environments; the app makes it at runtime, releases never
  ship it, and the installer's update keeps it (only `bin/` is replaced).
- Windows: `rowstore.rs` marks table files sparse (FSCTL_SET_SPARSE) — NTFS otherwise reserves
  the whole table size on disk.

## Hard rules
- `appinfo`, `setup` and `xtask` stay **std only** (no crates): setup must build anywhere, fast,
  with no system libraries. The app (`app/`) may use any crates (they are compiled in; the user
  installs nothing).
- Every path comes from `appinfo::paths` (`root()`, `states_dir()`, `resources_dir()`), never the CWD.
- The program binary is never written at runtime; everything the app writes goes in `states/` (and `ws/` environments, `exports/` builds)
  (kept on update). Never write outside the main folder except user-chosen files, OS launchers
  the user agreed to in setup, and the copy setup makes.
- Read-only data shipped with the app goes in `resources/` (copied into releases and installs).
- Keep modules small (~400 lines).

## Versioning
Releases are named `<NAME>-v-<main>-<n>` (`appinfo::VERSION`, e.g. `v-1-0`). For every new
release bump only `<n>` (v-1-1, v-1-2, …); bump `<main>` only when the user says so.
Release file: `dist/<NAME>-v-<main>-<n>.zip` → extracts to `<NAME>-v-<main>-<n>/`.

## Installer behaviour (already implemented — keep it)
1. The release zip holds prebuilt binaries per platform: `bin/<os>-<arch>/<EXE>` + `setup`
   (`windows-x86_64`, `macos-aarch64`, `macos-x86_64`, `linux-x86_64`, …). The user unzips it and
   starts the installer for their OS: `installer-windows/setup.bat` (double-click),
   `installer-macos/setup.command` (double-click; first time right-click → Open; it removes the
   quarantine flag from the folder), `installer-linux/setup.sh`. Each runs `bin/<plat>/setup`
   (ARM falls back to the x86_64 build).
2. `setup` (console prompts; scripted: `--yes --label L --dest DIR --here --extra/--no-extra`):
   - **Label** (default `00` or the current one): several copies can coexist; it names the folder
     `<NAME>-<label>`, the launchers, the window class, and the icon shows its first 2 characters.
   - **Location** (default Desktop; `.` = keep here). Setup copies the folder to
     `<location>/<NAME>-<label>` with **only this platform's program** (no setup binary, no other
     platforms, no `installer-*`, no dev files: `install::SKIP_TOP`).
   - Extra shortcuts: Windows Start menu + Desktop (default yes); Linux applications menu (default no).
3. **Update in place**: pointing a newer installer at an existing `<NAME>-<label>` replaces `bin/`
   (old one moved aside first — fails cleanly if that copy is running on Windows — and restored if
   copying fails) and **keeps `states/`**.
4. Writes `states/install.cfg` (label, version, platform), the labelled icons (`states/icons/`:
   PNG 16–512, ICO, ICNS, SVG, `icon-64.rgba` for the window icon; pure Rust in `setup/src/icon.rs`
   from the font atlas `glyphs.bin`) and launchers in the main folder:
   - Windows: `<NAME>-<label>.lnk` (PowerShell WScript.Shell, label icon) + `.bat`.
   - macOS: `<NAME>-<label>.app` (Info.plist, icns, shell script exec'ing `bin/<plat>/<EXE>`).
   - Linux: `<NAME>-<label>.desktop` (+ `.sh`), `StartupWMClass=<NAME>-<label>`.
   With `CONSOLE = true` they open a terminal (Windows console exe, `open -a Terminal`, `Terminal=true`).
5. Finish: a short message ("installed in …" / "updated, data kept") and "Open the folder now?
   [Y/n]"; the console window closes by itself on success (pauses on errors).

## Folder layout
```
<repo>/                        main folder during development
├── CLAUDE.md, README.md       (CLAUDE.md and all sources are dev-only: not in the zip/installs)
├── Cargo.toml                 workspace: appinfo, app, setup, xtask
├── appinfo/src/lib.rs         identity — edit this;  paths.rs, config.rs (shared helpers)
├── app/                       THE PROGRAM (Moomenta)
├── setup/src/                 the installer: main.rs install.rs launchers.rs icon.rs deflate.rs glyphs.bin
├── xtask/                     cargo xtask build | release
├── installer-windows/setup.bat  installer-macos/setup.command  installer-linux/setup.sh
├── resources/                 optional read-only data (create when needed)
├── states/README.txt          runtime data folder (only the README is shipped)
└── .github/workflows/release.yml   CI/CD: test, build all OSes, zip, release on a new VERSION

Release zip <NAME>-v-X-Y/:  README.md, installer-*/, bin/<plat>/{<EXE>,setup}, states/README.txt, resources/
Installed  <NAME>-<label>/: README.md, bin/<plat>/<EXE>, states/, resources/, <NAME>-<label>.* launchers
```

## Writing the program
- Paths: `appinfo::paths::root()` works for installed copies (`<root>/bin/<plat>/<EXE>`) and for
  `cargo run` (the workspace folder, so dev data lands in `./states/`, git-ignored).
- GUI: use `appinfo::config::wm_class()` ("<NAME>-<label>") as window title and app id, and
  `states/icons/icon-64.rgba` as the window icon (see `app/src/main.rs`). Keep
  `#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]` for GUI apps.
- Settings/data: under `paths::states_dir()` (`config::load/save` for simple key = value files,
  or serde/JSON if the app already depends on it).
- Terminal program: `CONSOLE = true` and remove the `windows_subsystem` line.
- Linux GUI apps built with eframe/winit need the desktop libraries every desktop has
  (`libxkbcommon-x11`, `libGL`/`libEGL`); mention them in README for minimal systems.

## Building releases
- This OS only: `cargo xtask release` → `dist/<NAME>-<VERSION>.zip` (bin/ for this platform).
- Linux + Windows from Linux (needs `apt install gcc-mingw-w64-x86-64`):
  `cargo xtask release --target x86_64-unknown-linux-gnu --target x86_64-pc-windows-gnu`.
  A zip without `bin/windows-x86_64/` makes the Windows installer stop ("no Windows build").
- Several targets from one machine (if their toolchains/linkers exist):
  `cargo xtask release --target x86_64-pc-windows-msvc --target ...`.
- All OSes (CI/CD, `.github/workflows/release.yml`): every push to `main` runs tests and builds
  every OS (zip kept as the run's `release-zip` artifact). If `appinfo::VERSION` has no GitHub
  Release yet, the workflow creates the tag + Release with the zip. **To release: bump VERSION
  and push to main** — never tag by hand (this environment's git proxy refuses tag pushes).
  Pull requests are tested and built but never released. Binaries built elsewhere can be merged: `cargo xtask build --out DIR` on
  each machine, then `cargo xtask release --no-build --collect DIR1 --collect DIR2`.
- Linux binaries are built on ubuntu-22.04 (older glibc = runs on more distros). macOS binaries are
  unsigned: the installer removes the quarantine flag; the user confirms right-click → Open once.

## Testing
- `cargo build` and `cargo clippy`; cross-check other OSes:
  `rustup target add x86_64-pc-windows-gnu aarch64-apple-darwin` then
  `cargo check --target <triple> -p setup -p app -p xtask`.
- Linux/headless: `cargo xtask release`, unzip to a temp dir, then
  `sh <unzipped>/installer-linux/setup.sh --yes --label t1 --dest <tmp>` → check `<tmp>/<NAME>-t1/`
  has `bin/<plat>/<EXE>` (no setup), `states/install.cfg`, `states/icons/`, launchers, and NO
  `installer-*`. Put a file into its `states/`, run the same command again → it says "updated" and
  the file is still there. Start the app with `<NAME>-t1.sh` (`xvfb-run -a` without a display).
- Windows/macOS: ask the user to run the installer and report the final message.
