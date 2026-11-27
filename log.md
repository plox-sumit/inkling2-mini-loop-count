# Experiment log

Dated record of what was done, measured and decided, written for the later write-up. Newest entries at the bottom. Numbers here are copied from tool output at the time; the run logs under `runs/` are the source of truth once runs exist.

## 24 Nov 2026

- Research plan and six research notes copied into `research/` (handed over from another session).
- Target chosen: Inkling 2 Mini (26.4B parameters, released 20 Nov 2026), the only family member that fits consumer hardware.
- Laptop (RTX 4050 6 GB, RAM full at the time), llama.cpp b12676, 4-bit build `Inkling-2-Mini-IQ4_NL.gguf` (17.6 GB, SHA-256 `cbdf3fa9…a81af4`): CPU only 13.05 tokens/s reading, 5.98 writing; 6 GPU layers 21.33 reading, 4.54 writing. Too slow for a study.
- Tinker research grant application written (`grant/tinker-research-grant-application.md`) and filled into the form with the personal Gmail. Whether it was submitted is not confirmed here.

## 25 Nov 2026

- Free Colab T4 speed test, 3-bit build `UD-Q3_K_XL` (13.6 GB), whole model on GPU: 310.22 tokens/s reading, 26.84 writing. 4-bit build split with CPU (22 GPU layers): 13.06 reading, 0.85 writing.
- Context limit on the T4 with the 3-bit build: an 8,192-token prompt runs (232 tokens/s); 16,384 fails with CUDA out of memory, also with batch size 512.
- Mistake: the first Colab attempt ran on the CPU (1.07 tokens/s) because the notebook replaced `LD_LIBRARY_PATH` instead of adding to it. Fixed; every later run asserts a CUDA device first.
- Topic chosen: change the model's loop count at load time. Model file header read on the laptop: `inkling2_loop.loop.start = 6`, `loop.end = 18`, `loop.count = 3`, `loop.varying = false`, `loop.gate_rank = 64`; default thinking effort in the chat template is 0.9.
- Colab's free GPU allowance ran out ("cannot currently connect to a GPU due to usage limits").
- Mistake: browser automation was routed to a colleague's Chrome connected to the same Claude account. Only Colab pages were opened there; nothing was uploaded. Corrected by selecting the laptop's browser.
- Loop-override smoke test on Colab CPU, 3-bit build, 5 easy questions, low effort, cap 600 tokens (`colab/inkling2mini_loop_test.ipynb`):
  - 3 passes: 5 of 5 right, 0.7 tokens/s.
  - 2 passes: 2 of 5 right, 1.0 tokens/s. Right: capital of Australia, derivative of x^3 at 2. Wrong: 17 × 23 (600-token arithmetic spiral, empty thinking section), primes between 10 and 30 (answered 66), 3x + 7 = 31 (ran out of tokens while thinking).
  - 1 pass: llama.cpp refuses to load ("invalid loop core [6, 18) with block size 6, 1 passes or gate rank 64 for 24 layers").
  - 4 passes: loaded past the validity check; the Colab machine disconnected before any answer. Cause unknown.
- Mistakes in that test: port 8080 was already used by Colab (changed to 8777); the checker counted "66" as right because it looked for "6" inside the reply (the script printed 3 of 5 for 2 passes; the true score is 2).

## 26 Nov 2026

- llama.cpp source read (`src/models/inkling2-loop.cpp` at b12676): a fixed loop needs at least 2 passes, a "varying" loop at least 1; no upper limit except a total layer-slot cap; each extra pass gets its own KV-cache slots; a later pass receives a gated mix of the previous pass's output. Not read: the gate maths and what else the `varying` flag changes.
- Design written and approved by Sumit: `research.md`.
- Another agent's reporting notes reviewed; changes recorded in `research.md` section 2.
- Modal: new workspace (Starter plan, $30 monthly credit, $0 spent), connected from the laptop; total usage limit set to $20 including credits. Modal client upgraded 1.5.5 to 1.6.4 because the workspace's image builder (2026.10) refused the old client.
- Prices read from modal.com/pricing: T4 $0.000164/s, CPU $0.0000131 per core per second, memory $0.00000222 per GiB per second. A T4 container with 2 cores and 16 GiB is about $0.81 an hour.
- Problem set: 240 candidates drawn with seed 20261126 (120 GSM8K test problems with integer answers; 24 per level from MATH-500 with integer answers and no drawn figure). One agent solved all 240 independently: 227 keep, 13 drop (12 GSM8K, 1 MATH-500 level 5). One GSM8K reference answer is wrong (gsm8k-119); two more disagreed with the agent through unclear wording (gsm8k-675, gsm8k-962). Five more dropped by me from the agent's risk list (four "N times more" items, one duplicate). Frozen set: `data/problems.jsonl`, 200 problems (100 easy, 20 at each of 5 hard levels), SHA-256 `50066923676348b9cb268cdbb1ec5c19b007c2e1880b952bc65efc79f7111929`. Verdicts: `data/verdicts.jsonl`. No problem text was rewritten.
- Raw source files: `data/raw/gsm8k_test.jsonl` SHA-256 `3730d312…c39d14`, `data/raw/math500_test.jsonl` SHA-256 `35dc4108…a06132`.
- Harness written: `harness/grader.py` (17 self-checks pass), `harness/modal_app.py`, `harness/analyze.py` (tested on made-up data), `harness/build_problems.py`.
- Pilot `pilot1` launched on Modal: 10 problems outside the candidate pool (`data/pilot_problems.jsonl`), settings none, 3, 2, 4, 5 and 1 with `varying=true`, both efforts, cap 2,048 tokens. First launch failed before spending anything (client version); second launch is running.
- `pilot1` result: all six containers stopped at the GPU check within seconds. Cause: the llama.cpp release binaries need glibc 2.38 and the image was Ubuntu 22.04; the Tesla T4 itself was present (driver 620.70.06). The model download completed and is stored on the Modal volume; 3-bit model SHA-256 `e2d03e8c92ac21cff0e3309b95f40dfd27d1825184f0d2bc09db249797273639`. Files kept in `runs/pilot1_failed_glibc/`.
- `pilot2` launched with an Ubuntu 24.04 image, otherwise identical.
- `pilot2` result (10 problems, 120 answers, 0 failed attempts, all checks passed on all six settings: GPU listed, effort line present at both levels, same seed gives the same output). Strict accuracy low / high effort: 3 passes 10/10 and 9/10; no override identical to override = 3 on 20 of 20 answers; 2 passes 1/10 and 0/10; 4 passes 0/10 and 0/10; 5 passes 1/10 and 3/10; 1 pass with `varying=true` 0/10 and 0/10. Token-cap rate 0.4 to 1.0 at every non-trained pass count, 0 to 0.1 at 3. Replies at other pass counts start coherent and decay into repeated fragments.
- `pilot2` speed (fixed benchmark, tokens/s): 1 pass 54.5, 2 passes 36.4, 3 passes 27.0, 4 passes 19.7, 5 passes 17.9. Ratios against 3 passes: 2.02, 1.35, 1.00, 0.73, 0.66; expected from layer passes 2.00, 1.33, 1.00, 0.80, 0.67. Model load about 81 to 93 s.
- `pilot2` baseline answer length: median 237 tokens, 95th percentile 1,424, maximum 2,022. Seconds per answer at the 2,048 cap: 38 (1 pass), 58 (2), 108 (4), up to 120 (5); 3 passes averaged 20.
- `pilot2` cost: 2.31 GPU-container hours, estimated $1.87 from the price table (not read from Modal's bill).
- The repetition flag (repeated 5-word sequences over the whole reply) stayed at 0 even on visibly looping replies, because the loop is a small share of a 2,048-token reply. It is not a usable metric as defined.
- Hypotheses file written with the pilot disclosed: `hypotheses.md`. Exploratory settings cut to 50 problems to fit the $20 limit.
- Sumit approved the reduced design (2 against 3 passes on 200 problems; 1, 4 and 5 passes on 50) and chose no public commit of the hypotheses. Local record instead: `hypotheses.md` SHA-256 `6816ef9cdddd517b826da5bc89ae30f74a788dc597d59f4956c6178857c384f7` at 2026-11-25T20:48:24Z, before the full run was launched. This is not an independent timestamp.
- Full run launched on Modal: `full1` (settings 3 and 2, `data/problems.jsonl`) and `explore1` (settings 1v, 4, 5, `data/problems_exploratory.jsonl`), cap 2,048, detached.
- `full1` 3-pass block finished at about 04:30 IST (400 answers). `explore1` finished at 05:05 IST (wall clock 166.9 min).
- `explore1` result (50 problems, 300 answers, 0 failed attempts, all checks passed on all three containers). Strict accuracy low / high effort: 1 pass (`varying=true`) 1/50 and 0/50; 4 passes 2/50 and 0/50; 5 passes 15/50 (95% interval 19 to 44%) and 11/50 (13 to 35%). Cap rate: 1 pass 0.98 / 0.96, 4 passes 0.78 / 0.96, 5 passes 0.46 / 0.64. Benchmark speed: 1 pass 57.1, 4 passes 21.3, 5 passes 16.6 tokens/s. GPU container time 6.39 h, estimated $5.19. Comparison against 3 passes waits for `full1`.
- `full1` finished at 08:09 IST (wall clock 350.6 min; the 2-pass block took 350 min because most of its answers ran to the cap). 800 answers, 0 failed attempts, all checks passed on both containers.
- Results (`analysis/full1/` for the confirmatory test, `analysis/full1+explore1/` for everything, including `chart.svg`):
  - 3 passes, 200 problems: low 192/200 = 96.0% (92.3 to 98.0), high 187/200 = 93.5% (89.2 to 96.2). Cap rate 0.03 / 0.06. Median answer 252 / 370 tokens.
  - 2 passes, 200 problems: low 12/200 = 6.0% (3.5 to 10.2), high 7/200 = 3.5% (1.7 to 7.0). Cap rate 0.685 / 0.875.
  - On the 50 exploratory problems, 3 passes scored 48/50 low and 47/50 high; 2 passes 3 and 2; 1 pass 1 and 0; 4 passes 2 and 0; 5 passes 15 and 11.
  - Speed (benchmark tokens/s, ratio to 3 passes, expected): 1 pass 57.1 (2.15, 2.00); 2 passes 36.0 (1.36, 1.33); 3 passes 26.5; 4 passes 21.3 (0.80, 0.80); 5 passes 16.6 (0.63, 0.67).
  - By difficulty, 3 passes low / high: easy 98 / 97 of 100; MATH level 1 20 / 20, level 2 20 / 19, level 3 20 / 19, level 4 18 / 17, level 5 16 / 15 of 20. 2 passes never exceeded 3 of 20 at any level.
- Hypotheses:
  - H1 holds: 2 minus 3 passes = −90 points at both efforts, bootstrap 95% interval −94 to −85.5, McNemar mid-p below 0.0001, Holm below 0.0001.
  - H2 holds: 1.36× against 1.33× predicted (2% off).
  - H3 holds: cap hits 137 against 6 (low) and 175 against 12 (high).
  - E1 holds: 4 and 5 passes both lose, by −92 / −94 points (4) and −66 / −72 points (5).
  - E2 holds: −94 points.
  - E3 holds on these 50 problems: 5 passes 15 / 11 against 4 passes 2 / 0.
  - E4 holds: at 3 passes high effort scored 2.5 points lower than low effort (not tested for significance) and used a longer median answer (370 against 252 tokens).
  - Holm p-values in the combined summary mix confirmatory and exploratory tests; the confirmatory values are the ones in `analysis/full1/summary.csv`.
- Grading checks:
  - 30 random graded rows read by hand against the reply text: all 30 graded correctly.
  - Strict and lenient grading disagree on 18 answers, none at 3 passes. 10 were cut off at the cap. The 8 that were not end in a malformed line such as "Final answer: 28Final answer: 28", or in leaked chat-format tokens followed by a second "Final answer" message; the strict rule counts these as wrong, as registered. Counting all 18 as right would move 2 passes to about 11% (low) and leave every conclusion unchanged.
  - Every 3-pass miss read (21: 8 low, 13 high): 18 hit the cap, mostly while still working on long intermediate-algebra or precalculus problems; 3 answers on 2 problems are plain arithmetic or reading errors with correct references (gsm8k-420: 21000 against 17000; gsm8k-1019: 113 against 98 at both efforts, ignoring the 15 late checkouts).
- New qualitative finding: at 2 passes the model sometimes writes its end-of-message token and then a new message header inside the answer, which means it does not stop where it should. The reply then continues to the cap. Seen in the hand-checked rows; not counted systematically.
- Actual spend from `modal billing summary` (08:2x IST): $13.94 metered for the whole workspace (both pilots plus both full runs), $13.94 covered by credits, $0.00 billed. Estimated from the price table for the full runs alone: $11.73 for 14.44 GPU-container hours. No Modal apps left running.
- Chart labels staggered in `harness/analyze.py` (they overlapped). Drafts written locally, nothing published: `writeup/draft.md`, `writeup/tweets.md`. Stopped here as instructed; no further runs started.
- Sumit approved the 4-bit replication. Budget left under the $20 limit: $6.06. Design: `IQ4_NL` (ggml-org, 17,627,940,768 bytes) on one A10G per setting (the file does not fit a T4; Modal rates at 11:0x IST: A10G $1.10/h, L4 $0.80/h, T4 $0.59/h; the A10G has about twice the L4's memory bandwidth, so it should finish sooner and cost less overall), settings 3 and 2, low effort only, 200 problems. Both efforts would have been about $7 to $8, over the limit. Hypotheses R1 to R3 added to `hypotheses.md`; SHA-256 `e4840e9632bcb77d73e17dc4db929b6a9df8d5ac124a129021185e757a20374f` at 2026-11-26T05:36:08Z, before launch. `harness/modal_app.py` gained `--quant`, `--gpu` and `--efforts` options; the defaults reproduce the 3-bit runs.
- `q4full1` launched at 11:06 IST. The model downloaded to the volume; SHA-256 `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`, which matches the laptop copy. The local console printed nothing after "Created objects" (output buffering in detached mode), so progress was read from the volume instead. At 11:37 both containers had passed all checks. Modal assigned an "NVIDIA A10G" to the 2-pass block and an "NVIDIA A10" to the 3-pass block, both 23,028 MiB, so the speed ratio between them carries a small hardware caveat. Model load took 12 to 15 s from the volume. Benchmark: 3 passes 44.7 / 45.5, 2 passes 60.1 / 61.6 tokens/s.
- `q4full1` finished at about 12:50 IST (wall clock 103.5 min). Modal pre-empted the 2-pass container once; the function restarted on a new machine (an A10) and resumed from the attempt log. All 400 answers are present, each exactly once, with 0 failed attempts. Because the block file was rewritten on restart, its 20.2-minute duration covers only the restarted container.
- `q4full1` result (4-bit, low effort, 200 problems):
  - 3 passes: 194/200 = 97.0% (93.6 to 98.6), cap rate 0.02, median 228 tokens.
  - 2 passes: 14/200 = 7.0% (4.2 to 11.4), lenient 11.5%, cap rate 0.67.
  - Difference −90 points, bootstrap 95% interval −94 to −85.5, McNemar mid-p below 0.0001.
  - Benchmark 45.2 against 61.2 tokens/s, a ratio of 1.35.
  - The 3-bit low-effort figures were 96.0% and 6.0%.
- Replication hypotheses: R1 holds; R2 holds (7%, below 20%); R3 holds (1.35 against 1.33, with the A10 / A10G caveat). The collapse is not specific to the 3-bit build.
- Actual spend: `modal billing summary` shows $16.87 metered for the workspace, so $2.93 for this run. Covered by credits, $0.00 billed. No apps left running.
- Paper drafted as a PDF: `paper/Inkling2Mini_loop_count_paper.pdf` (14 pages), built from `paper/paper.html` with headless Chrome; 8 figures produced by `paper/make_figures.py`, extra numbers in `paper/stats.json`. Failed runs left out at Sumit's request. New analyses for the paper:
  - At 2 passes, no problem was solved that 3 passes missed: 180 / 12 / 8 / 0 (only 3 / both / neither / only 2) at low effort, 180 / 7 / 13 / 0 at high, 180 / 14 / 6 / 0 at 4 bits.
  - Thinking-channel skip: an empty thinking section always comes with leaked chat-format tokens in the answer. Rates: 36% / 27% of 2-pass replies (3-bit low / high), 38% at 4 bits, 0 of 600 at 3 passes. Replies with and without the skip are equally wrong (4/72 against 8/128).
  - Distinct-word share in the first 64 words: 77.0% at 3 passes; 65.5% at 1, 68.2% at 2, 70.1% at 4, 74.1% at 5. At 2 passes it falls to 32.1% by about 1,250 words.
  - Problems solved at 2 passes by both builds: 3, against 0.84 expected by chance.
- Observation, not a registered hypothesis: 5 passes keeps far more ability than 4. Whether odd pass counts do better in general cannot be tested with this design (only 3 and 5 are odd above 1); it is a lead for later, not a finding.
