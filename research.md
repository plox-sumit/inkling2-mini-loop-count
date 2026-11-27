# Inkling 2 Mini loop-count experiment: how we record it

Status: design for review, 26 Nov 2026. No harness code is written until this is agreed.

## 1. What we test and what is already known

Inkling 2 Mini runs layers 6 to 17 three times per token. The pass count is a setting in the model file (`inkling2_loop.loop.count = 3`), and llama.cpp lets us override it at load time with no retraining. We measure what each pass is worth in accuracy and what it costs in speed, at two thinking-effort levels, on the same math problems.

Established so far:

| Fact | Source |
|---|---|
| Override works for 2 and 3 passes. 3 passes: 5 of 5 easy questions right, 0.7 tokens/s. 2 passes: 2 of 5, 1.0 tokens/s | Smoke test, Colab CPU, 3-bit build, 25 Nov |
| 1 pass is refused: a fixed loop needs at least 2 passes, a "varying" loop at least 1 | llama.cpp `src/models/inkling2-loop.cpp` at b12676 |
| There is no upper limit on passes other than a total layer-slot cap, so 4 and 5 are structurally allowed | Same file. 4 loaded in the smoke test but the machine disconnected before it answered |
| Each extra pass gets its own KV-cache slots (24 + 12 per extra pass), so memory per token of context grows with the pass count | Same file |
| A later pass is not a plain repeat: it receives a gated mix of the previous pass's output | Same file |
| Default thinking effort is 0.9 when none is given; effort is set through `reasoning_effort` in the chat template | Model file header |

Correction to something I said earlier: the tensor with a size-4 axis is one column per control stream (query, key, value, feed-forward), not one per pass. It does not limit the pass count.

Not known: whether 4 and 5 passes produce sensible output, and whether 1 pass can be reached by also overriding `loop.varying` to true (and what else that flag changes).

## 2. Review of the other agent's notes

Keep as written: per-run problem ID, effort, right/wrong, parse failure, tokens, seconds, prompt text, sampling settings, seed, model and llama.cpp version, machine, timestamp, marked retries; raw logs untouched; medians for speed; only two dials vary; no claims beyond this model, this build, this hardware; "we observe", not "we prove".

Change:

| Their text | Problem | Replace with |
|---|---|---|
| Loop count 1/2/3 | 1 does not load | 2 against 3 as the confirmed comparison; 4, 5 and the 1-pass trick as exploratory |
| "600 runs" | Follows from the old design | problems × settings × efforts, fixed before the run (section 7) |
| H1: 2 loops costs under 2% accuracy | Cannot be tested at this size. A 2-point difference needs about 2,000 to 4,000 paired problems; 100 problems detect about 9 to 15 points (power tables in `research/math_evals_and_scoring_statistics.md`). The smoke test also already points the other way | Section 5 |
| H2: 1 loop collapses | Not loadable | Dropped, or exploratory if the `varying` override works |
| "Register hypotheses before results" | We have already seen a 5-question smoke test | Register before the full run and disclose the smoke test; its 5 questions stay out of the problem set |
| Accuracy per setting | No uncertainty, no pairing | Wilson 95% interval per setting; paired test on the same problems against the 3-pass baseline |
| Environment caveat: Colab free GPU | Depends on where we run | Record the machine per row; never mix hardware in one speed comparison |

Add (missing entirely):

- The full raw model output, thinking and answer separately. Without it a grader bug cannot be fixed after the fact, and we already had one ("66" counted as right because it contains "6").
- Why generation stopped: finished, or hit the token cap. A weakened model spirals to the cap; that is a different outcome from a wrong answer and has to be countable.
- Server-side timings (prompt time and generation time separately), so speed does not include loading or waiting.
- Proof that each setting was actually applied: the pass count and the effort line.
- Cost-effectiveness numbers: tokens per correct answer and seconds per correct answer. These are what answer "which dial is the better use of compute".
- A fixed speed benchmark per pass count, because answer length differs by setting and distorts tokens/s.

## 3. Recording design

Three ways to store it:

| Option | For | Against |
|---|---|---|
| A. Append-only JSONL files plus one manifest (recommended) | Plain text, survives crashes, resumable, easy to publish and diff | Aggregation needs a small script |
| B. SQLite database | Easy queries | Binary file, awkward to publish and review, more than under 2,000 rows need |
| C. Experiment tracker service (W&B, MLflow) | Dashboards | Account and upload to a third party, nothing here needs it |

Layout with option A:

```
runs/<run-name>/            written once, never edited
  manifest.json             everything constant for the run
  problems.jsonl            frozen problem set
  attempts.jsonl            one line per request attempt, appended as it happens
  speed.jsonl               fixed speed benchmark, per pass count, before and after its block
  server_<passes>.log       llama-server log for each pass count
analysis/<run-name>/        derived, can be deleted and rebuilt
  graded.csv                one row per answer
  summary.csv               one row per setting
  chart.png
```

### manifest.json (once per run)

| Group | Fields |
|---|---|
| Model | file name, SHA-256, quantisation label, size |
| Software | llama.cpp build string as printed by the server, harness file SHA-256, Python version |
| Hardware | provider, GPU name, VRAM, driver, CPU count, RAM |
| Server settings | GPU layers, context size, batch size, parallel slots (1), prompt cache off |
| Sampling | temperature, top-k, top-p, token cap, seed rule |
| Design | list of pass counts, effort levels, samples per problem, block order |
| Inputs | SHA-256 of `problems.jsonl`, the exact instruction text, SHA-256 of the registered hypotheses file |
| Checks | results of the pre-run checks in section 4 |
| Time | start and end, UTC |

### attempts.jsonl (one line per request attempt)

| Group | Fields |
|---|---|
| Identity | attempt ID, run key = (problem ID, passes, effort, sample index), attempt number, start and end time |
| Dials | passes requested, effort label, effort value |
| Request | full request body as sent, seed |
| Response | full response body as received: answer text, thinking text, finish reason, prompt tokens, completion tokens |
| Timing | prompt milliseconds, generation milliseconds, generation tokens/s (all from the server), wall-clock seconds |
| Status | ok, http error, timeout, server crash; error text if any |
| Machine | host ID, GPU memory in use |

Rules: a failed attempt is logged and retried with the same seed, at most twice; every attempt stays in the file; analysis uses the first attempt with status ok. A completed run key is never run again. Grading is not stored here.

### graded.csv (derived, one row per answer)

Problem ID, source, difficulty tier, passes, effort, sample index, extracted answer, gold answer, parse ok, correct, hit token cap, thinking tokens, answer tokens, total tokens, generation seconds, tokens/s, no-thinking flag (answer produced with an empty thinking section), repetition flag (share of repeated 5-word sequences above a fixed threshold), grader version.

### summary.csv (derived, one row per setting)

| Metric | Definition |
|---|---|
| Accuracy | correct / all, with Wilson 95% interval. Token-cap hits and parse failures count as wrong |
| Lenient accuracy | same, but taking the last number in the answer when the format is missing. Reported beside the strict figure, never instead of it |
| Token-cap rate, parse-fail rate, no-thinking rate, repetition rate | share of answers |
| Tokens | median and interquartile range: total, thinking, answer |
| Seconds per answer | median |
| Speed | median generation tokens/s from the runs, and the fixed-benchmark tokens/s |
| Speed ratio | against 3 passes, beside the ratio expected from layer passes (36, 48, 60, 72 for 2, 3, 4, 5) |
| Tokens per correct answer, seconds per correct answer | totals divided by number correct |
| Paired difference from baseline | accuracy difference against 3 passes at the same effort, bootstrap 95% interval over problems, McNemar mid-p, Holm-corrected across the planned comparisons |

## 4. What can still go wrong, and the control for each

| # | Error | Control |
|---|---|---|
| 1 | Override silently ignored or misapplied | Identity check: 10 problems with no override and with override = 3, same seeds, outputs must match exactly. Speed benchmark must differ between pass counts. Both results go in the manifest; the run aborts if either fails |
| 2 | Effort setting not applied | Render one prompt per effort level through the server's template endpoint and assert the "Thinking effort level" line shows the right value; store the rendered prompt |
| 3 | Model runs on CPU without saying so (happened) | Assert a CUDA device is listed and that benchmark speed is above a floor before any problem is sent |
| 4 | Server fails to start: port in use (happened), stale process, not enough GPU memory | Health check before the first request; kill and wait for the old process; record free GPU memory; abort the block on failure instead of logging 100 errors |
| 5 | Grader counts wrong answers as right (happened) | Required final-answer format, numeric comparison after normalising, grader unit tests (66 vs 6, 3.0 vs 3, 1,000 vs 1000, fractions, negatives, units), and a hand check of 30 random graded rows plus every strict/lenient disagreement |
| 6 | Token cap decides the result | Cap fixed from the pilot and recorded; cap hits reported per setting; cap hits count as wrong in the main figure |
| 7 | Machine disconnects mid-run (happened) | Append and flush after every attempt; copy the log off the machine as it grows; resume by run key |
| 8 | Sampling noise read as an effect | Fixed seeds, the same seed for a problem across all settings, intervals on every number, paired test |
| 9 | "Fixed seed" is not actually repeatable | Send the same request twice at the start; record whether the outputs match. If they do not, say so and rely on the intervals |
| 10 | Earlier requests leak into later ones | One slot, prompt cache off, a fresh conversation per request |
| 11 | Problem set too easy or too hard for any difference to show | Pilot on the baseline; target 60 to 85% baseline accuracy by mixing tiers. The set is frozen before any non-baseline setting is graded |
| 12 | Wrong gold answers or ambiguous problems | Use sets with verified answers; record dataset revision; any problem dropped is dropped by a rule written before the full run |
| 13 | Speed drifts with time, heat or a shared GPU | Fixed benchmark before and after each block; medians; one hardware type for the whole run |
| 14 | 4 or 5 passes load but behave abnormally, or exhaust memory because the KV cache grows with passes | Pilot gate: a pass count enters the run only if it answers the pilot problems without crashing. Labelled exploratory either way. Context size chosen for the largest pass count |
| 15 | We describe the mechanism wrongly | Section 1 is taken from the llama.cpp source; the parts not read (the gate maths, the `varying` flag) are stated as not read |
| 16 | Result is an artefact of the 3-bit build | Stated as a limit. Optional check: repeat 20 problems at 2 and 3 passes on the 4-bit build on the laptop |
| 17 | Numbers copied by hand into the write-up | Every table and the chart are produced by one script from `attempts.jsonl`; the script and logs are published with the write-up |
| 18 | Too many comparisons, one of them "significant" by chance | Primary metric and comparisons fixed in the hypotheses file; everything else is labelled exploratory |
| 19 | Paid compute overruns | Per-run time limit and a spend ceiling agreed before starting |
| 20 | Memorised benchmark problems | All settings share the same weights, so memorisation affects them alike; stated as a limit on the absolute scores |

## 5. Hypotheses to register before the full run

Disclosure to include: a 5-question CPU smoke test was seen first (3 passes 5 of 5, 2 passes 2 of 5).

- H1 (confirmatory): at each effort level, 2 passes scores lower than 3 passes on the same problems.
- H2 (confirmatory): generation speed at 2 passes is 1.33 times the 3-pass speed, within 10%.
- H3 (confirmatory): 2 passes hits the token cap more often than 3 passes.
- E1 (exploratory): 4 or 5 passes does not beat 3 passes.
- E2 (exploratory): seconds per correct answer, 2 passes at high effort against 3 passes at low effort. This is the "loop deeper or think longer" question.

## 6. Next steps

1. Sumit: choose where the GPU comes from.
2. Sumit: confirm or change the defaults in section 7.
3. Freeze the problem set and write its hash.
4. Write the harness and grader to this design, with the grader tests.
5. Pilot on the GPU: 10 problems at every pass count and both efforts. This runs the checks in section 4, decides which pass counts enter, sets the token cap and gives a measured time estimate.
6. Write the hypotheses file and timestamp it publicly (a commit in a public repository).
7. Full run.
8. Analysis script, chart, summary table.
9. Write-up and tweet.

## 7. Defaults I chose, change any of them

| Decision | Default | Why |
|---|---|---|
| Problems | 200: half easy word problems, half harder short-answer problems, exact sources checked when the set is built | 100 detects about 9 to 15 points; 200 detects about 6 to 10 |
| Samples per problem | 1 | More problems buys more than more samples at this size |
| Sampling | The settings shipped in the model file (temperature 1.0, top-k 50), fixed seeds | It is what people actually run; greedy decoding is not the recommended setting |
| Effort levels | low (0.2) and high (0.9) | 0.9 is the model's default |
| Pass counts | 2 and 3 confirmed; 4, 5 and 1 only if they pass the pilot | Section 1 |
| Build | 3-bit, whole model on GPU | The only one that fits a T4 |
| Size and cost | 200 × 3 pass counts × 2 efforts = 1,200 answers, about 12 GPU hours if answers average 1,000 tokens | Measured 26.8 tokens/s; the answer length is an assumption until the pilot |
