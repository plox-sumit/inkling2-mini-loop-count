# Registered hypotheses: Inkling 2 Mini loop-count experiment

Written 26 Nov 2026, before the full run. To be committed publicly before the full run starts.

## What was already seen (disclosure)

- A 5-question CPU smoke test on 25 Nov: 3 passes 5 of 5 right, 2 passes 2 of 5.
- A 10-problem GPU pilot on 26 Nov (`runs/pilot2`, problems outside the test set), strict grading, low / high effort:
  - 3 passes: 10 of 10 / 9 of 10. The shipped model with no override gave identical answers on all 20.
  - 2 passes: 1 of 10 / 0 of 10. 4 passes: 0 / 0. 5 passes: 1 of 10 / 3 of 10. 1 pass with `varying=true`: 0 / 0.
  - Benchmark speed against 3 passes: 2 passes 1.35×, 4 passes 0.73×, 5 passes 0.66×, 1 pass 2.02×.

The hypotheses below were written after seeing these and are therefore predictions that the pilot pattern holds on the full set, not blind predictions.

## Fixed design

- Model: Inkling 2 Mini, `Inkling-2-Mini-UD-Q3_K_XL` (3-bit), SHA-256 `e2d03e8c92ac21cff0e3309b95f40dfd27d1825184f0d2bc09db249797273639`, llama.cpp b12676, one Tesla T4 per setting on Modal.
- Problems: `data/problems.jsonl`, 200 problems, SHA-256 `50066923676348b9cb268cdbb1ec5c19b007c2e1880b952bc65efc79f7111929`.
- Sampling: temperature 1.0, top-k 50, top-p 1.0, one sample per problem, seed fixed per problem and shared by all settings. Token cap 2,048. Context 4,096.
- Effort levels: low (0.2) and high (0.9).
- Primary metric: strict accuracy. An answer that hits the token cap or has no parsable "Final answer" line counts as wrong.
- Confirmatory comparison: 2 passes against 3 passes, all 200 problems, each effort level. Paired on problems, McNemar mid-p, Holm-corrected across the two effort levels.
- Exploratory: 1 pass (`varying=true`), 4 passes and 5 passes on the first 25 easy problems and the first 5 at each hard level (50 problems).

## Hypotheses

- H1 (confirmatory): at each effort level, 2 passes scores lower than 3 passes.
- H2 (confirmatory): benchmark generation speed at 2 passes is 1.33 times the 3-pass speed, within 10%.
- H3 (confirmatory): 2 passes hits the token cap more often than 3 passes.
- E1 (exploratory): neither 4 nor 5 passes beats 3 passes.
- E2 (exploratory): 1 pass with `varying=true` scores below 3 passes.
- E3 (exploratory): 5 passes scores higher than 4 passes. The pilot hinted at this; with 10 problems it may be noise.
- E4 (exploratory): at 3 passes, high effort does not beat low effort on this set, and uses more tokens.

## Replication at 4 bits (added 26 Nov 2026, after the 3-bit results, before this run)

- Model: `Inkling-2-Mini-IQ4_NL.gguf` from `ggml-org/Inkling-2-Mini-GGUF`, 17,627,940,768 bytes. It is a different quantisation method as well as more bits, so this tests whether the collapse is specific to the 3-bit build, not bit width alone.
- GPU: one A10G (24 GB) per setting, because the file does not fit a T4. Absolute speeds are therefore not comparable with the 3-bit run; only the ratio between settings is.
- Settings 3 and 2, low effort only (about $6 was left under the $20 limit), same 200 problems, seeds, cap, context and grader as `full1`.
- R1: 2 passes scores lower than 3 passes. Fails if the 95% bootstrap interval for the difference includes zero.
- R2: the 4-bit 2-pass score stays below 20% (3-bit: 6%). If it is far higher, quantisation is part of the story.
- R3: the 2-pass benchmark speed is 1.33 times the 3-pass speed, within 10%.

## What would change the conclusion

- H1 fails if the 95% interval for the accuracy difference (2 minus 3) includes zero at either effort level.
- Limits stated in advance: one 3-bit build, one inference engine, math problems only. A collapse at other pass counts shows these weights do not tolerate the change in this implementation; it does not show the architecture could not be trained to.
