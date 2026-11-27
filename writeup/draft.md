# Inkling 2 Mini only works at the loop count it was trained with

*Draft, 26 Nov 2026. Not published. Numbers copied from `log.md` and `analysis/`.*

## Abstract

Inkling 2 Mini runs its middle 12 layers (6 to 17) three times per token. llama.cpp lets you change that count when the model loads, so in principle you can trade quality for speed with no retraining. We tested 1, 2, 4 and 5 passes against the shipped 3 on 200 math problems, using the 3-bit build on one Tesla T4. Speed follows the layer count almost exactly: 2 passes is 1.36× faster, and 5 passes 0.63×. Accuracy collapses: from 96% at 3 passes to 6% at 2, 4% at 4 and 2% at 1. The only partial survivor is 5 passes, at 30% on a 50-problem subset. A replication with a 4-bit build gives the same result (97% at 3 passes, 7% at 2). Changing the loop count is not a usable speed setting for these weights.

## Why test this

Looped ("recurrent-depth") models reuse the same layers several times. One hope for them is that the number of loops becomes a knob at inference time: fewer for easy questions, more for hard ones. Inkling 2 Mini stores its loop count as a plain number in the model file (`inkling2_loop.loop.count = 3`), and llama.cpp reads it at load time, so the knob costs nothing to try. We wanted to know whether it works on the weights as shipped.

## Setup

| | |
|---|---|
| Model | Inkling 2 Mini, `UD-Q3_K_XL` 3-bit GGUF, SHA-256 `e2d03e8c…797273639` |
| Engine | llama.cpp b12676, CUDA 12.8, one Tesla T4 per setting (Modal) |
| Loop settings | 3 passes (shipped), 2; exploratory 1 (needs `varying=true` to load), 4, 5 |
| Problems | 200: 100 GSM8K test, 20 each from MATH-500 levels 1 to 5, integer answers only, each checked by an independent solver; set frozen before the run (SHA-256 `50066923…7f111929`) |
| Exploratory subset | first 25 easy plus first 5 per MATH level (50) |
| Sampling | temperature 1.0, top-k 50, one sample, seed per problem shared across settings |
| Thinking effort | low (0.2) and high (0.9) |
| Limits | 2,048 output tokens, 4,096 context |
| Grading | strict: the number on the last "Final answer:" line; a cut-off reply counts as wrong |

Hypotheses were written down before the full run, after a 10-problem pilot, and are disclosed with the pilot results in `hypotheses.md`.

Sanity checks ran on every container: the GPU was present, the effort setting reached the prompt, and the same seed gave the same output. Loading with `loop.count = 3` gave answers identical to loading with no override (20 of 20 in the pilot).

## Results

Strict accuracy, low / high effort, with 95% intervals:

| Passes | Problems | Low effort | High effort | Cut off at cap (low / high) | Speed, tokens/s | Speed vs 3 (expected) |
|---|---|---|---|---|---|---|
| 1* | 50 | 2% (0.4–10.5) | 0% (0–7.1) | 98% / 96% | 57.1 | 2.15× (2.00) |
| 2 | 200 | 6.0% (3.5–10.2) | 3.5% (1.7–7.0) | 69% / 88% | 36.0 | 1.36× (1.33) |
| **3** | 200 | **96.0%** (92.3–98.0) | **93.5%** (89.2–96.2) | 3% / 6% | 26.5 | 1.00× |
| 4 | 50 | 4% (1.1–13.5) | 0% (0–7.1) | 78% / 96% | 21.3 | 0.80× (0.80) |
| 5 | 50 | 30% (19.1–43.8) | 22% (12.8–35.2) | 46% / 64% | 16.6 | 0.63× (0.67) |

\* 1 pass only loads with `varying=true`, which also changes other behaviour, so it is not a pure loop-count change.

On the same 50-problem subset, 3 passes scored 48 / 47 of 50.

![accuracy against speed](../analysis/full1+explore1/chart.svg)

- **2 against 3 passes (confirmatory):** −90 points at both effort levels, paired bootstrap 95% interval −94 to −85.5, McNemar mid-p < 0.0001 after Holm correction.
- **Speed is predictable, quality is not.** Throughput tracks the number of layer passes per token to within 8% at every setting. Accuracy shows no such smooth trade-off: it falls off a cliff on both sides of 3.
- **5 beats 4.** 15 against 2 (low) and 11 against 0 (high) on 50 problems. We have no explanation, and with only two odd counts above 1 we cannot say whether odd counts are special.
- **What failure looks like.** Replies at other pass counts start as normal reasoning and decay into repeated fragments ("place Placeplace Place placing…"), or the model writes its own end-of-message token and starts a new message instead of stopping. Most run to the 2,048-token cap.
- **Effort did not help.** At 3 passes, high effort scored 2.5 points lower than low effort and used longer answers (median 370 against 252 tokens). At every broken setting, high effort scored lower again; a plausible but untested reason is that longer thinking gives the decay more room.

### Replication with a 4-bit build

The same 3 against 2 passes test was repeated with ggml-org's `IQ4_NL` 4-bit build (a different quantisation method as well as more bits), at low effort only, on all 200 problems. The file does not fit a T4, so it ran on 24 GB A10-class GPUs. Its predictions were written down before the run.

| Build | 3 passes | 2 passes | Difference (95% interval) | Speed, 2 vs 3 passes |
|---|---|---|---|---|
| 3-bit `UD-Q3_K_XL` | 96.0% | 6.0% | −90 (−94 to −85.5) | 1.36× |
| 4-bit `IQ4_NL` | 97.0% | 7.0% | −90 (−94 to −85.5) | 1.35× |

The collapse is not an artefact of the 3-bit build.

## What this does and does not show

- It shows these released weights, in this build and engine, do not tolerate a different loop count. It does not show the architecture cannot be trained to: a model trained with a varying number of loops might degrade gracefully.
- Two quantised builds (3-bit, and 4-bit for the main comparison only). Full precision was not tested; it needs more than 24 GB of GPU memory.
- One engine. We read llama.cpp's loop code (`src/models/inkling2-loop.cpp`): extra passes get their own cache slots and a gated mix of the previous pass. We did not check that this matches Thinking Machines' reference implementation for counts other than 3.
- Math problems with integer answers only, one sample each.
- Strict grading. Counting answers with a malformed final line as right moves 2 passes from 6% to about 11%; no conclusion changes. 30 random grades and every 3-pass miss were checked by hand.

## Cost

14.4 T4-hours for the 3-bit runs, plus about 2 A10-hours for the 4-bit replication. Modal metered $16.87 in total including two pilots, all covered by the monthly free credit.

## Reproduce

`harness/modal_app.py` (runner), `harness/grader.py`, `harness/analyze.py`, `data/problems.jsonl`. Raw replies: `runs/full1/`, `runs/explore1/`.
