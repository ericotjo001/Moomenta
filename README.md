# Moomenta

A **CPU-only, low-power, modular** learning agent. No GPU, no big matrix multiplications, no
pre-training data: point it at **any folder** and it learns continually from whatever is in there.
Its knowledge lives in many small learning modules ("columns") — an idea from Jeff Hawkins'
**Thousand Brains** theory — so only a little of it works at any moment. It never uses more than
**half of the memory available** and adjusts while it runs.

## Acknowledgements
Moomenta is an independent hobby project and is **not affiliated with or endorsed by Numenta**;
its name is a playful nod to it. It is inspired by:
- **The Thousand Brains Theory** by **Jeff Hawkins and Numenta** (*A Thousand Brains: A New Theory
  of Intelligence*, 2021) and Numenta's open-source **Thousand Brains Project / Monty**: intelligence
  as many similar learning modules (cortical columns), each a complete learner with its own
  reference frame, that learn locally, stay sparse, and **vote** to agree. Moomenta's cortex
  borrows the modules, sparse wake-up and voting; it does not (yet) implement Monty's
  sensorimotor reference frames — Blob Builders' relative moves are a small step that way.
- **JEPA** by **Yann LeCun** (joint-embedding predictive architectures) — the folder model.
- **Learning from experience** (David Silver and colleagues) — curiosity, self-practice and
  rewards instead of a fixed dataset.
- **Product-key memory** layers (Lample et al., 2019) — the huge, sparse tables of each column.
- A local **Ollama** model (default Gemma) is used only as a **teacher** that writes lessons and
  grades answers; Moomenta never uses it to answer.

## The cortex: Thousand-Brains-style learning modules
```
text block ──cheap fixed signature──► router ──► wakes 1 column to learn, ≤ k columns to answer
column = a complete talking core (SAM) with its own files; columns share only words
```
- **Sparse wake-up**: a block of text gets a fixed signature (hashed words; numbers and everyday
  small words count little). Only the column whose prototype matches best learns it; only the
  few that match a question answer it. Cost per word stays the same however many columns exist.
- **Learn only what surprises**: before learning a piece, the column checks it (a forward pass,
  ~1/3 of a training step) and skips what it already predicts well.
- **Grows modules**: material no column knows starts a new column (up to `columns`, default 16,
  and within the memory budget) — new topics do not overwrite old skills.
- **Votes**: when several columns wake for a question, each proposes an answer and all of them
  score every proposal; the most agreed-on answer wins.
- **Power** (Settings): *Low* = ¼ of the cores, 1 column answers, skips the most · *Balanced*
  (default) = ½ of the cores, 2 columns · *Full* = all cores, 3 columns, re-learns more.
- Measured (EXPERIMENTS.md): one core forgot sums (96% → 31%) while learning to build; the cortex
  kept them (86% → 86%). Topics: food knowledge unchanged after animals + weather (0.43 → 0.43
  vs 0.46 → 0.99 for one core). Skipping known pieces: about 35% less training time.

## Ideas inside each column
- **JEPA (LeCun)** — predict in *embedding space*, not raw bytes: an encoder embeds a piece of
  the world, a predictor guesses the embedding of a related piece, the target comes from a
  slowly-moving (EMA) copy of the encoder. A variance term stops embeddings collapsing.
- **Learning from experience (Silver)** — no fixed dataset: a never-ending stream it collects
  itself. It *chooses where to look* by curiosity: files it still predicts badly (high
  surprise) and rarely-visited files are picked more often.
- **CPU-friendly maths** — bytes are hashed into sparse features (trigrams + words; works for
  text, code, binaries). Layer 1 is a sum of a few rows (embedding bag); the rest are small
  dense matrices (≤ 384 × 384), spread over all cores.

## Each column's talking core: SAM (Sparse Associative Memory)
Moomenta's own language model, built from scratch, CPU only. Huge capacity, tiny activation:
- **Memory layers** (product-key memory): each layer is a table of up to 4.3 billion rows × 256
  (1.1 trillion parameters per layer). A word's query is cut into 4 pieces, each compared with
  only a few hundred sub-keys; a beam joins the best ones into 32 row addresses. Only those
  rows are read — and, when learning, only those rows are changed.
- **Tables live on disk** as sparse bf16 files (rows never written take no space); hot rows are
  cached in RAM inside the memory budget. More disk = more knowledge, same speed.
- **Dense part is small**: hashed word-context features, the JEPA embedding of what was just said,
  norm + residual, and a word output layer split across threads.
- Measured here (4 cores): ~1,200–2,600 words/s when chatting; ~1 million parameters active per
  word even at 2.2 trillion total.
- Settings (`states/settings.cfg`): `memory_rows_log2` (24 = 8.7 billion parameters, 32 = 2.2 trillion
  with 2 layers), `vocab` (default 16000). `core.cfg` in a model's folder fixes its shape.

## The teacher (Ollama, outside Moomenta)
Moomenta never uses Ollama to answer. Ollama is only the **teacher**: the **Teacher** tab (or `--teach N`)
runs rounds of: teacher writes lessons (User/Bot dialogues at the current level, aimed at the
last weaknesses) → Moomenta learns them (plus a replay of older lessons) → the teacher asks
questions, Moomenta answers alone, the teacher grades 0–10 → level up at ≥ 6.
Everything is saved in `states/curriculum/` (lessons, exams, `progress.cfg`).
Setup: install Ollama, `ollama pull gemma4`, keep `ollama serve` running.
Settings: `ollama_url`, `ollama_model` (default `gemma4:latest`), `lessons` per round, `target`.
After each exam the teacher also grades 4 of Moomenta's own tries per question; those grades are
**rewards** (policy gradient: better tries become more likely).
Chat: the **Chat** tab or `--chat "hello"`.

## Reasoning drills
**Reasoning** tab / `--drills N`: built-in lessons that teach sums as a step-by-step procedure
("start three. one four, two five, … answer seven.") instead of a table to memorise. Three core
features make it carry over to pairs never seen: word-order features, match signals (does a recent
word equal a word of the question?) and a copy head (repeat a word by position). `--sum-quiz`
measures drilled vs never-seen pairs. Results: EXPERIMENTS.md (50% → 93% on never-seen pairs
after self-practice).

## Blob Builders
Tab **Blob Builders**: give a goal ("Build a tower of four at two five." — tower, wall, floor, stairs,
bridge, pyramid, ring) and Moomenta writes the moves of three builder blobs on its own
("one put up, two put up, …"); the blobs walk and place the cubes in a little 3D world, with the
target shown as a ghost. **Train** teaches it: built-in lessons, then practice rewarded by how well
each build matches the target. **Export .obj** writes `exports/<name>.obj` + `.mtl` (one colour per
blob) — Blender: File → Import → Wavefront (.obj). Results: EXPERIMENTS.md (100% exact at places
never trained after ~16 rounds; sizes never trained still fail).

## Self-practice (rewards without a teacher)
**Reasoning** tab / `--practice N`: Moomenta makes tasks whose answers the program can check (small sums,
repeating words), tries 8 replies each, and learns from the checked rewards. See EXPERIMENTS.md.

## Forgetting
New knowledge is written fast into the sparse memory rows while the shared dense part learns
slowly, and older lessons are replayed — measured in EXPERIMENTS.md.

## What the folder model learns (three relations)
1. the bytes that come **next** in a file
2. **another part** of the same file
3. a file's **content from its path alone** ("imagine")

## Use
Start `Moomenta-<label>`: a small window shows the address and your browser opens the Moomenta page
(`http://127.0.0.1:8737/`, only reachable from this computer). Close that window (or Settings →
Quit) to stop. Tabs: **Chat** · **Environment** (start/stop learning, switch folder) · **Teacher**
(Ollama lessons) · **Reasoning** (drills, self-practice, quiz) · **Search** (find by meaning,
imagine a file) · **Status** (memory, parameters) · **Settings**. The Activity panel shows progress;
**Stop** ends a running job after its current step.
New model sizes: Small 0.5 billion · Medium 8.7 billion (default) · Large 137 billion · Huge 2.2 trillion
parameters — about the same speed (few rows touched per word); bigger ones hold more and grow on disk as they learn.
Settings → **Reset everything** deletes all models, the whole `ws/` folder and the curriculum (other folders
are only forgotten; settings kept).

Scripted (no browser): `moomenta --model NAME [--new] [--env FOLDER] --learn 5000 --ask "text"` (see `--help`).

## The environment folder
A new model `xyz` gets its own environment `ws/xyz-env/` inside the Moomenta folder (kept on
update); drop files there, or pick any other folder in the Environment tab.
Anything: any depth, any file types, millions of files, empty. Others may add, change or delete
files at any time — it re-scans continually, forgets deleted files, takes another look at
changed ones, and waits if the folder disappears. It only **reads** the environment.
Huge trees: a uniform random sample that fits the memory budget is kept.

## Memory
Budget = 50 % of (available RAM + what Moomenta already uses), re-measured every 2 s.
New models are sized to ≤ ¼ of the budget; the rest is the file list and the "memories"
(embeddings of seen pieces), which shrink when other programs need RAM.
`states/settings.cfg`: `memory_fraction` (max 0.5), `threads` (0 = all cores), `batch`.

## Data
`states/models/<name>/` (model, core tables, `info.cfg`), `states/environments.cfg`, `ws/` (environments), `exports/` (3D builds).

## Getting it to talk (Learn basic)
1. **Fast start** (no Ollama needed): built-in practice conversations made on the fly — greetings,
   names, feelings, simple facts, short stories with questions, word games. A few minutes on a
   small model and it answers simple things ("What color is grass?" → "Grass is green.").
2. **Lessons from a teacher**: a local Ollama model writes lessons and grades answers.
3. **Reasoning**: step-by-step sums. Environment, Blob Builders and Search are under *Advanced*.

**It remembers the conversation** (about the last 800 words; *New conversation* starts over): tell
it your name, your pet's name or a word to remember, and ask later. A small recall pointer looks back
over the conversation for the answer (see EXPERIMENTS.md). Without anything to recall it may guess.

Be realistic: this is a tiny model learning from scratch on a CPU. It learns short, simple
exchanges, not open conversation like a large language model.

## Using it while it learns
- Training never locks you out: chat, search and Blob Builders keep answering while a job runs
  (the job pauses for a moment between its small steps).
- The header shows a progress bar with the time left (folder learning, which has no end, shows a
  step counter).
- Jobs save after every round. Stop or close Moomenta at any time: the next start reopens the last
  model and offers **Resume** (e.g. "3 of 10 rounds done").

## Install (Windows, macOS, Linux)
1. Download `Moomenta-v-X-Y.zip` from the repository's **Releases** page and unzip it.
2. Start the installer for your computer:
   - **Windows**: double-click `installer-windows\setup.bat`
   - **macOS**: double-click `installer-macos/setup.command` (first time: right-click → Open)
   - **Linux**: run `sh installer-linux/setup.sh`
3. Answer the questions: a label (default `00`) and where to put the folder (default: Desktop).
4. Open the folder and start `Moomenta-<label>` from there (a small window opens and your browser shows Moomenta).

**Update**: run the newer installer with the same label and location — the program is replaced,
your models in `states/` and environments in `ws/` are kept. Different labels = independent copies side by side.
