# Experiments (2026-12-15, 4 CPU cores)

Data: three topics of templated User/Bot dialogues (food, weather, animals; 600 lines each to
train, separate held-out test sets). Metric: test loss in nats per word (lower = better).
Training: 3 epochs per phase. Food-test loss is the forgetting measure.

| Run | Setup | food after food | food after weather | food after animals | final weather | final animals |
|---|---|---|---|---|---|---|
| E1 | sequential, 2 memory layers, lr 0.01 / lr_v 0.05 (old defaults) | 0.43 | 1.10 | **1.56** | 1.01 | 0.52 |
| E2 | as E1, 0 memory layers | 0.52 | 1.08 | 1.59 | 1.03 | 0.50 |
| E3 | as E1 + 25% replay of older topics | 0.46 | 0.68 | 0.63 | 0.58 | 0.48 |
| E4 | joint (all topics mixed), old defaults | — | — | 0.53 | 0.45 | 0.53 |
| E5 | sequential, slow dense lr 0.002 + fast memory lr_v 0.5 | 0.34 | 0.67 | 0.86 | 0.60 | 0.41 |
| E6 | as E5, 0 memory layers (control) | 0.35 | 0.98 | 1.42 | 0.97 | 0.44 |
| E7 | E5 + replay (**new defaults**) | 0.34 | 0.46 | **0.50** | 0.47 | 0.42 |

Findings
1. Forgetting was severe: food loss ×3.6 after two new topics (E1).
2. With the old learning rates the sparse memory did nothing (E1 ≈ E2): the shared dense parts
   (word-context embeddings, output layer) carried everything and got overwritten.
3. Slow dense / fast sparse memory (a "complementary learning systems" split) halves forgetting,
   and only with memory layers present (E5 vs E6) — new knowledge goes to separate rows.
4. Replay of older lessons is the strongest single fix (E3). Combined (E7) beats joint training.
→ Defaults now: lr 0.002 (dense), lr_v 0.5 (memory rows); the teacher replays old lessons each round.

Reward learning (self-practice, no teacher, no human): taught only 1-word repeat-back and sums
with both numbers ≤ 4 written as words; then practised on checkable tasks (any 1–3 words; sums
0–9 as words or digits), 8 tries per task, reward = program-checked correctness.

| | before | after 8 rounds | after 20 rounds |
|---|---|---|---|
| repeat-back (1–3 words) | 1% | 34% | 46% |
| sums 0–9 | 5% | 6% | 10% |

Repeat-back generalises from 1 word to 3 through rewards alone. Sums barely move: the answer
depends on combining two numbers, the reward is rare (few lucky hits to learn from), and the
input features treat the question as an unordered bag of words. Next: ordered-pair features or a
reasoning/scratch step, and easier-first task schedules.

# Sums and reasoning (2026-12-16)

Task: "What is A plus B?" for A, B in 0..9. A fixed 30% of the 100 pairs is NEVER used in
training ("never-seen"); the other 70% are drilled. Accuracy = final number correct, near-greedy
reply. Two answer styles: answer-only ("Seven.") and step-by-step (chain of thought by counting up):
"start three. one four, two five, three six, four seven. answer seven."

| Run (after 6–8 drill rounds) | drilled pairs | never-seen pairs |
|---|---|---|
| answer-only, bag of words (old features) | 50% | 17% |
| answer-only + word order | 80% | 3% |
| step-by-step, bag of words | 71% | 20% |
| step-by-step + word order | 96% | 3% |
| step-by-step + word order + match signals | 91% | 23% |
| answer-only + order + match + copy head | 90% | 10% |
| **step-by-step + order + match + copy head** | **100%** | **50%** |
| … + 10 rounds of self-practice, rewards only (success-weighted) | **100%** | **93%** |
| … + 10 rounds of self-practice, plain policy gradient | 11% | 7% (collapsed) |

What each piece fixed (found by reading the failed replies):
1. **Word order** of the question (neighbouring word pairs): needed to tell the two numbers
   apart — but alone it just memorises pairs (drilled ↑, never-seen ↓).
2. **Step-by-step reasoning**: the model learned "next number" perfectly; what failed was
   knowing *when to stop* (the step counter must equal B).
3. **Match signals** (attention-like, value-free): "the word k back equals the word j from the end
   of the question" → the stop decision works for any number.
4. **Copy head** (output pointer): "answer X" must repeat the last counted number, "start X" the
   first number of the question; a learned per-position copy works for any word.
5. **Reward learning** then closes most of the gap without ever showing the answers. Plain policy
   gradient (pushing failures down as hard as successes up) destroyed the skill within 2 rounds;
   learning mostly from successes (failures pushed down 10× more gently) and exploring at
   temperature 0.8 was stable.
Answer-only never generalises (≤ 23%): the step-by-step procedure is what carries over.

Regression check (forgetting, new code): E7 final food/weather/animals 0.50 / 0.49 / 0.41
(before: 0.50 / 0.47 / 0.42); E5 food 0.82 (before 0.86). No regression.
Not yet: sums with digits ("3 plus 4") were never drilled step-by-step (exam incl. digits: 77%);
larger numbers, subtraction, multi-step word problems.

## Blob Builders: coordinates vs. relative moves (v-1-4)
Task: build a block shape from a goal sentence ("Build a tower of four at two five."), 7 shapes,
10×10 ground. Reward = intersection/union with the target. Each round: 300 lessons + 20 goals ×
6 rewarded tries (~5 s). Test: 30 goals each (greedy). Held out: 25% of places; tower 5, wall 4,
bridge 4. Fresh 8.7-billion-parameter model each time.

| Build language | Trained goals (exact) | New places (exact / overlap) | New sizes (exact / overlap) |
|---|---|---|---|
| Absolute coordinates "two zero five, …" (40 rounds) | 83% | 7% / 57% | — |
| Relative blob moves "one put up, two put up, …" (16 rounds) | 100% | **100% / 100%** | 0% / 54% |

Absolute coordinates were memorised place by place. Relative moves make a shape the same
procedure anywhere, so it carries over perfectly to places never trained. Bigger sizes than ever
taught are not extrapolated: it stops at the largest size it learned (like a child who only ever
counted to four) — open problem.

## Cortex: Thousand-Brains-style columns vs. one core (v-1-5)
Small model (0.6 billion parameters per column), same settings except `columns` (1 = one core,
8 = cortex). Balanced power (skip a piece whose answer loss < 0.15 nats/word).

**Skills: sums, then building.** 5 rounds of sum drills, then 15 rounds of Blob Builders.

| | Sums after drills (drilled / never-seen) | Builds after 15 rounds (exact) | Sums after building |
|---|---|---|---|
| One core | 96% / 60% | 90% | **31% / 13%** |
| Cortex (2 columns grew: sums, builds) | 86% / 47% | 90% | **86% / 47%** |

**Topics: food → animals → weather** (3 epochs each, no replay), loss on the food test set:

| | after food | after animals | after weather |
|---|---|---|---|
| One core | 0.46 | 0.82 | **0.99** |
| Cortex (3 columns grew) | 0.43 | 0.43 | **0.43** |

A first signature (all words equal) put weather into the food column (0.54 similar: "you",
"is", "what" dominated) and an earlier one let numbers dominate (sums ≈ builds). Down-weighting
numbers and everyday small words separated topics (≈ 0.15 between topics, ≈ 0.97 within one).

**Low power: skipping what is known.** food-train, 3 epochs, fresh model, 4 cores:

| | time | words learned | test loss (all / answers only) |
|---|---|---|---|
| Learn everything (MOOMENTA_SKIP=0) | 18.7 s | 21,981 | 0.34 / 0.117 |
| Skip known pieces (balanced) | **12.3 s** | 13,213 | 0.46 / 0.152 |

Skipping saves ~35% of the time and 40% of the learning work; the answers get slightly worse
(0.117 → 0.152 nats/word) and the questions are not learned at all (they are never the goal).
Replaying the same file twice more: 11.2 s vs 17.6 s per pass, answers 0.148 vs 0.129.
Open problems: when all columns are used, new topics share the closest one again (forgetting
returns, more slowly); columns do not yet share knowledge (each learns basic words itself).

## Fast start: generated practice dialogues (v-1-7)
Small model. Test = 28 hand-written exchanges in wording the generator never uses (answer loss,
nats/word, lower is better; unknown words cost ln(V)+3). "Lessons" = 45 hand-written Gemma-style
exchanges (a stand-in for one teacher round; no Ollama in the test machine).

| Training | answer loss |
|---|---|
| lessons only, 13 passes | 2.34 – 2.66 |
| fast start 6 rounds (≈ 2 min) | 2.12 |
| fast start + lessons ×3 into the base column | **2.03** |
| fast start + lessons ×13 | 2.04 (no further gain: the lessons are small) |
| fast start + lessons ×3 routed into new columns (old behaviour) | 3.28 → 2.67 with inherited layers |

What we learned on the way:
- A "say it backwards" warm-up taught the model to answer greetings backwards ("Today you are how!
  Hello?") — removed. Repeat / count / first-last word / what comes next stay.
- Routing the seed by topic split basic English over all 8 columns; general language now trains
  column 0 (the base), and new columns inherit its vocabulary and layers.
- Saving every round wrote ~0.9 GB each time (60 s): 6 rounds took 627 s. Saving only changed
  columns, every ~4 minutes: 103 s.
- About 8% of the test's answer words are not in the generator's ~370-word vocabulary; they account
  for about a third of the remaining loss. Broader vocabulary is the next lever.

## Longer context: the recall pointer (v-1-8)
Before, the core saw the current and previous line plus a fading trace of ~32 words, and chat sent
no earlier turns at all. Now chat keeps the conversation (≈800 words) and a recall pointer looks back
over up to 1024 words (induction "…X Y … X → Y" and "question words before an earlier word", with
value-free features, so it works for names it never saw). Its weights start at zero.

Reusing trained parameters: a model trained with v-1-7 (file format CMSAM002, 6 fast-start rounds)
was loaded by the new version — hand-written test unchanged (answers 2.19 → 2.19) — and trained 4
more fast-start rounds that now include long-range conversations (a fact, 1–8 other exchanges, a
question about it). Memory quiz: 40 conversations per gap, values from pools of 20–40 names/words.

| | gap 1 | gap 4 | gap 8 | gap 20 | gap 40 (~600 words) | hand-written test |
|---|---|---|---|---|---|---|
| v-1-7 model as loaded | 0% | 0% | 0% | – | – | 2.19 |
| + 4 rounds, recall on | **100%** | **100%** | **98%** | **92%** | **88%** | 2.20 |
| + 4 rounds, recall off (same data) | 8% | 8% | 8% | – | – | 2.30 |

It was trained on gaps up to 8 only, yet holds up to 40. Training speed is the same with or without
recall (27 s per round; the long conversations themselves make rounds slower than before).
Also needed: when learning skips pieces it already knows, they now stay in the text as context
(`train_masked`), otherwise the fact at the start of a conversation would be cut away.
Limits: it recalls a word that was said; it does not yet reason over several remembered facts.
