# Loop Count Is Not a Free Knob

**Changing the recurrence depth of Inkling 2 Mini at inference time.** Sumit Kumar Jha, 2026.

Paper: [`paper/Inkling2Mini_loop_count_paper.pdf`](paper/Inkling2Mini_loop_count_paper.pdf)

![Summary of results](writeup/tweet_summary.png)

Inkling 2 Mini runs its middle 12 layers (6 to 17) three times for every token. The loop count is stored in the model file, and llama.cpp can override it at load time. This repo tests whether that makes it a usable speed setting. It does not.

| Loops per token | Problems | Solved, low effort | Solved, high effort | Speed vs 3 loops |
|---|---|---|---|---|
| 1* | 50 | 2% | 0% | 2.15× |
| 2 | 200 | 6.0% | 3.5% | 1.36× |
| **3 (trained)** | 200 | **96.0%** | **93.5%** | 1.00× |
| 4 | 50 | 4% | 0% | 0.80× |
| 5 | 50 | 30% | 22% | 0.63× |

\* 1 loop only loads with `loop.varying=true`, so it is not a pure loop-count change.

- Speed follows the number of layer passes per token almost exactly. Accuracy collapses on both sides of the trained count.
- At 2 loops most replies never finish: 68.5% run to the 2,048-token cap (3% at 3 loops). Per correct answer, 2 loops spends 783 s of generation against 15 s.
- A second, 4-bit build gives the same result: 97% at 3 loops, 7% at 2.
- The hypotheses were written down before the main run: [`hypotheses.md`](hypotheses.md).

## Setup

- Model: Inkling 2 Mini, 3-bit [unsloth UD-Q3_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) GGUF (main runs) and 4-bit [ggml-org IQ4_NL](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) GGUF (replication). The SHA-256 of each is recorded in the run files.
- Engine: [llama.cpp b12676](https://github.com/ggml-org/llama.cpp/releases/tag/b12676), CUDA 12.8. One GPU container per setting on [Modal](https://modal.com): Tesla T4 for the 3-bit build, A10-class for the 4-bit build.
- Problems: 200 integer-answer problems, 100 from GSM8K test and 20 from each level of MATH-500, each checked by an independent solver. The set was frozen before the run. Sampling: temperature 1.0, top-k 50, one sample, same seed per problem across settings.
- Grading: strict. The number on the last `Final answer:` line counts, and a reply cut off at the cap counts as wrong.

## Layout

| Path | What it is |
|---|---|
| `paper/` | The paper (HTML source and PDF), its figures, `make_figures.py` and `stats.json` |
| `harness/` | `modal_app.py` runner, `grader.py`, `analyze.py`, `build_problems.py` |
| `data/` | Raw GSM8K and MATH-500 test files, candidate pool, solver verdicts, frozen problem sets |
| `runs/` | Every raw request and response: `pilot2` (10-problem pilot), `full1` (2 vs 3 loops, 200 problems), `explore1` (1, 4, 5 loops, 50 problems), `q4full1` (4-bit replication) |
| `analysis/` | Graded answers and summary tables per run |
| `hypotheses.md` | Predictions written before the main run |
| `log.md` | Lab log, in order |
| `research.md`, `research/` | Experiment design and background reading |
| `writeup/` | Short write-up and the summary charts |

In the run files, the `host` field originally held Modal container IDs. They are replaced with `container-1`, `container-2`, … per run, so it is still visible where a run resumed on a new container.

## Reproduce

Needs a [Modal](https://modal.com) account. The model is downloaded into a Modal volume on the first run.

```
pip install modal matplotlib
python -m modal setup
python -m modal run harness/modal_app.py --run full1 --problems data/problems.jsonl --settings 3,2 --cap 2048
python -m modal run harness/modal_app.py --run explore1 --problems data/problems_exploratory.jsonl --settings 1v,4,5 --cap 2048
python -m modal run harness/modal_app.py --run q4full1 --problems data/problems.jsonl --settings 3,2 --cap 2048 --quant q4 --gpu A10G --efforts low
python harness/analyze.py full1 explore1
python harness/analyze.py q4full1
python paper/make_figures.py
```

`python harness/grader.py` runs the grader's self-checks. The original runs cost $16.87 of metered compute in total.

## Citation

```
Sumit Kumar Jha. Loop Count Is Not a Free Knob: Changing the Recurrence Depth of Inkling 2 Mini at Inference Time. 2026.
https://github.com/plox-sumit/inkling2-mini-loop-count
```
