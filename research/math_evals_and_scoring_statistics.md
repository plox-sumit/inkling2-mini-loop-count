# Math evaluation benchmarks and the statistics of scoring language models (state of the art, 24 November 2026)

Scope note for the report writer. Part 1 (five questions) covers math benchmarks and grading. Part 2 (eight questions) covers the statistics of scoring. Coding benchmarks, coding contamination and token/time efficiency metrics are left to the other researcher; efficiency appears here only as scoring mathematics. Every item under "Cited Findings" comes from a page opened during this research. Numbers I computed myself from a cited formula are under "Inferences" and say so. Several pages were read through an automatic page summariser; where the summary and the page disagreed, or two parts of a source disagreed, the conflict is stated.

Reference point for the base model (used throughout): Inkling is an open-weights model released 15 July 2026 under Apache-2.0, 975B total / 41B active parameters, sparse mixture-of-experts, text+image+audio in, text out. Its model card reports (at effort=0.99) AIME 2026 97.1%, HLE text-only 29.7%, HLE with tools 46.0%, GPQA Diamond 87.2% — [Hugging Face model card](https://huggingface.co/thinkingmachines/inkling). An independent tracker lists FrontierMath Tiers 1-3 (v2) 33%, FrontierMath Tier 4 (v2) 5%, OTIS Mock AIME 2024-2025 89% — [Epoch AI model page](https://epoch.ai/models/inkling).

Notation used in Part 2: n items; s_i the score of item i (0/1, or a mean over samples); p_hat or s_bar the mean score; z_{0.975} = 1.960; z_{0.80} = 0.842.

---

## Part 1, Q1: Which math benchmarks are saturated or contaminated, and which still discriminate between strong models?

### Takeaway
Short-answer sets up to olympiad level (GSM8K, MATH, AIME, HMMT, miniF2F, and PutnamBench for specialised provers) are saturated or flawed by late 2026; the base model already scores 97.1% on AIME 2026, so these can only show regressions. Sets that still separate open-weights models are FrontierMath v2 (Inkling 33% / 5%), the MathArena platform's fresh monthly sets (ArXivMath, BrokenArXiv, ArXivLean, Apex, proof competitions), SOOHAK, the HLE, and perturbation sets (Putnam-AXIOM variations, MATH-Perturb) used as a paired robustness delta.

### Cited Findings

**Saturated, contaminated or noisy**
- GSM8K: frontier models were already at about 95% in 2024 (GPT-4o 95.2%, o1-preview 94.9% on the full set) — [GSM-Symbolic, arXiv 2410.05229 HTML](https://arxiv.org/html/2410.05229).
- GSM8K contamination: a fresh look-alike set (GSM1k) showed accuracy drops "of up to 8%", systematic overfitting in several model families, and a positive relationship (Spearman r² = 0.36) between a model's probability of generating GSM8K examples and its GSM8K-to-GSM1k gap; frontier models showed "minimal signs of overfitting" (NeurIPS 2024 D&B) — [GSM1k, arXiv 2405.00332](https://arxiv.org/abs/2405.00332).
- Label errors: "pervasive label errors can compromise these evaluations"; the authors revised fifteen popular benchmarks into "platinum" versions and found frontier models still fail on simple tasks such as elementary math word problems — [Do LLM Benchmarks Test Reliability?, arXiv 2502.03461](https://arxiv.org/abs/2502.03461).
- MATH: the public leaderboard's MATH scoring was wrong for format reasons, not ability; after the grader was fixed models solved on average 61 more problems (+4.66 points), and the MATH-Hard top 20 was reshuffled — [Hugging Face Math-Verify blog](https://huggingface.co/blog/math_verify_leaderboard).
- AIME: "strong signs of contamination in AIME 2024"; most models scored 10-20 points above what their AIME 2025 results predict, one open model (QwQ-Preview-32B) by nearly 60 points — [MathArena, arXiv 2505.23281](https://arxiv.org/abs/2505.23281); [MathArena HTML v3](https://arxiv.org/html/2505.23281v3).
- AIME and HMMT 2026: the benchmark maintainers say final-answer AIME and HMMT are saturated and now mainly useful for smaller models and as standard references; GPT-5.5 reports 97% on both — [MathArena 2026 platform paper, arXiv 2605.00674 HTML](https://arxiv.org/html/2605.00674v2).
- AIME 2026 for open-weights models: Inkling 97.1%, GLM 5.2 99.2%, DeepSeek V4 Pro 96.7%, Kimi K2.6 96.4%, Kimi K2.5 95.8%, Nemotron 3 Ultra 94.2% (vendor-reported table) — [Hugging Face model card](https://huggingface.co/thinkingmachines/inkling).
- miniF2F (Lean): a 6B-active-parameter Apache-2.0 prover reports 100% on both validation and test (vendor claim, 2 July 2026) — [Leanstral 1.5 announcement](https://mistral.ai/news/leanstral-1-5/).
- miniF2F is also flawed: formal and informal statements disagree for more than half the problems; the best end-to-end pipeline rose from about 36% (the abstract also says 40%) to 70% on the corrected miniF2F-v2 — [miniF2F-Lean Revisited, arXiv 2511.03108](https://arxiv.org/abs/2511.03108v1).
- PutnamBench (Lean): 672 problems; the official leaderboard page's featured ranking is "Lean — all 672 solved (cheapest first)"; 346 problems have an answer placeholder the prover must infer — [PutnamBench leaderboard](https://trishullab.github.io/PutnamBench/leaderboard.html). An open-weights Lean prover reports 587/672 at pass@8 with a 4M-token budget per attempt, about $4 per problem (vendor claim) — [Leanstral 1.5 announcement](https://mistral.ai/news/leanstral-1-5/).
- Lean benchmarks in general: an audit of five widely used Lean benchmarks and their forks produced 4,833 static-checker findings and 398 mechanically certified issues (counterexamples, vacuous theorems, unsound axioms); defects "can both inflate and deflate" prover scores (ICML 2026) — [Faults in Our Formal Benchmarking, arXiv 2606.29493](https://arxiv.org/abs/2606.29493).
- ProofNet: 371 examples of undergraduate pure mathematics, each with a Lean 3 statement, a natural-language statement and a natural-language proof; tasks are autoformalisation and formal proving — [ProofNet, arXiv 2302.12433](https://arxiv.org/abs/2302.12433).

**Perturbation / robustness sets**
- GSM-Symbolic: 100 templates from GSM8K test questions x 50 instances = 5,000 items per variant; variants M1 (one clause removed), P1 (one added), P2 (two added), NoOp (irrelevant clause); evaluated 8-shot chain-of-thought with greedy decoding; 25 models of which 21 open-weight (2B-27B); ICLR — [arXiv 2410.05229](https://arxiv.org/abs/2410.05229); [HTML](https://arxiv.org/html/2410.05229).
- GSM-Plus: 1,319 GSM8K seed questions x 8 perturbations = 10,552 variations; perturbation types are numerical substitution, digit expansion, integer-decimal-fraction conversion, adding operation, reversing operation, problem understanding, distractor insertion, critical thinking; 25 LLMs; ACL 2024 — [arXiv 2402.19255](https://arxiv.org/abs/2402.19255); [HTML](https://arxiv.org/html/2402.19255).
- MATH-Perturb: 279 level-5 MATH problems, each with a "Simple" perturbation (same solution method) and a "Hard" perturbation (original method no longer applies); arXiv preprint Feb 2025 — [arXiv 2502.06453](https://arxiv.org/abs/2502.06453).
- Putnam-AXIOM: 522 Putnam problems plus 100 "functional variations" generated programmatically by changing variables and constants (37 constant+variable, 63 variable-only; unlimited fresh snapshots from Python scripts); boxed-answer scoring; data and code on GitHub; arXiv licence CC BY 4.0 — [arXiv 2508.08292](https://arxiv.org/abs/2508.08292); [HTML](https://arxiv.org/html/2508.08292).

**Large static competition sets (2024)**
- Omni-MATH: 4,428 text-only competition problems, 33+ sub-domains, difficulty 0-10 from AoPS ratings in four tiers; judged by GPT-4o (or the open Omni-Judge); a rule-checkable subset "Omni-MATH-Rule" has 2,821 problems; o1-mini 60.54%, o1-preview 52.55% at release — [arXiv 2410.07985](https://arxiv.org/abs/2410.07985); [HTML](https://arxiv.org/html/2410.07985).
- HARP: 5,409 problems from US competitions (A(J)HSME, AMC, AIME, USA(J)MO), 4,780 with answers checkable automatically (SymPy), six difficulty levels, hardest bracket 197 problems (o1-mini 41.1%, Gemini 1.5 Pro 9.6% there), 4,110 also available as multiple choice, about two human solutions per problem; construction and grading code on GitHub — [arXiv 2412.08819](https://arxiv.org/abs/2412.08819).
- U-MATH: 1,100 unpublished university-level open-ended problems from teaching materials, six subjects, 20% multimodal, graded by an LLM judge; the current arXiv abstract reports top accuracy 93.1% on text tasks and 58.5% on visual tasks, and a best judge F1 of 90.1% on the companion μ-MATH judge benchmark — [arXiv 2412.03205](https://arxiv.org/abs/2412.03205).

**Fresh or private sets that still discriminate**
- MathArena platform (as of Nov 2026): every model is run four times per problem; "expected performance" ranks GPT-6.2 Astra (max) 92.9% ±2.1%, GPT-6.2 Sol (max) 91.2% ±2.1%, Gemini 4 Carbon (high) 85.4% ±3.0%, and the best open model, Kimi K3.1 Pro (max), 54.3% ±5.8%. Monthly ArXivMath, BrokenArXiv and Lean sets run to 10/2026 (the page marks an ArXivMath entry "Deprecated" while still adding October ArXivMath results on 18 Nov; which version is deprecated was not readable); competitions listed include AIME 2026, HMMT Feb 2026, USAMO 2026, Putnam 2025, IMC 2025, Miklós Schweitzer 2025, Apex, Project Euler — [matharena.ai](https://matharena.ai/).
- MathArena set sizes and grading (May 2026 paper): Kangaroo 2025 168 (visual), AIME 2026 30, HMMT Feb 2026 33, Apex 12, Apex Shortlist 48, IMC 2025 10 (human graders), Miklós Schweitzer 2025 10 and Putnam 2025 12 (official juries), USAMO 2026 6 (LLM jury + full manual review), ArXivMath 103 (final answer, 01/26-04/26), BrokenArXiv 87 (LLM judge), ArXivLean 41 (Lean verification with Comparator); tool calling is off for research sets — [arXiv 2605.00674 HTML](https://arxiv.org/html/2605.00674v2).
- MathArena open-weights scores (May 2026): DeepSeek-v4-Pro (Max) final-answer 76.1%, USAMO 2026 60.7%, ArXivMath 59.8%, BrokenArXiv 14.2%; Kimi K2.6 (Think) 72.5 / 51.2 / 56.2 / 13.7; Step 3.5 Flash 66.1 / 44.6 / 45.0 / 0.0; GPT-5.5 (xhigh) 92.3 / 98.2 / 74.1 / 71.7 and ArXivLean 17.1% — [arXiv 2605.00674 HTML](https://arxiv.org/html/2605.00674v2).
- MathArena open-weights scores on the 2025 final-answer competitions (average of AIME/HMMT/BRUMO/CMIMC 2025): GPT-OSS-120B (high) 89.32, DeepSeek-v3.2 (Think) 88.28, DeepSeek-R1-0528 81.93, GPT-OSS-20B (high) 80.42 — [MathArena HTML v3](https://arxiv.org/html/2505.23281v3).
- FrontierMath: after the v2 update of 12 June 2026 there are 338 problems (295 in Tiers 1-3, 43 in Tier 4); 12 are public (10 + 2), the rest private. v2 fixed errors that "affected 42% of problems" (123 corrected in Tiers 1-3, 12 in Tier 4; 5 and 7 removed). OpenAI funded the benchmark and has exclusive access to a subset. Models submit a Python `answer()` function returning an integer or SymPy object; hard limit 1,000,000 tokens, forced submission at 660,000 — [Epoch AI FrontierMath benchmark page](https://epoch.ai/benchmarks/frontiermath); [Tier 4 v2 page](https://epoch.ai/benchmarks/frontiermath-tier-4-v2); [Tiers 1-4 page](https://epoch.ai/frontiermath/tiers-1-4).
- FrontierMath at release (Nov 2024): state-of-the-art models solved under 2% — [arXiv 2411.04872](https://arxiv.org/abs/2411.04872). Now: best listed scores are 95% (Tiers 1-3 v2) and 100% (Tier 4 v2); Inkling 33% and 5% — [Epoch AI model page](https://epoch.ai/models/inkling).
- FrontierMath Tier 4 open-weights ranking (third-party aggregator of Epoch's dashboard, "data through Nov 2026"): DeepSeek V4.1 Flash 1017 46.3%, Kimi K3 39.0%, GLM 5.2 29.3%, Kimi K2.6 25.6%, Inkling Small 17.1%, Inkling 4.9% — [llmrun.dev](https://llmrun.dev/benchmark/frontiermath-tier-4).
- FrontierMath also now has an "Open Problems" track (computationally verifiable solutions) and "FrontierMath Erdős" (complete Lean proofs or disproofs required) — [epoch.ai/frontiermath](https://epoch.ai/frontiermath).
- Humanity's Last Exam: 2,500 questions, 24% multiple choice and the rest exact match, about 14% need an image; judged by o3-mini with structured output; a private held-out set exists; the public set's estimated expert disagreement rate is 15.4% — [arXiv 2501.14249](https://arxiv.org/abs/2501.14249); [HTML](https://arxiv.org/html/2501.14249). Open-weights text-only scores: Inkling 29.7%, GLM 5.2 40.1%, Kimi K2.6 35.9%, DeepSeek V4 Pro 35.9% — [Hugging Face model card](https://huggingface.co/thinkingmachines/inkling).
- SOOHAK (May 2026): 439 new problems written by mathematicians (340 "Challenge" at graduate/research-adjacent level, 99 "Refusal" ill-posed problems) plus a 702-item "Mini" set; Avg@3 on Challenge: Gemini-3-Pro 30.39, GPT-5 26.37, Kimi-2.5 13.87, GPT-OSS-120B 11.27, GLM-5 9.61, Qwen3-235B-thinking 8.04; on Mini: GPT-5 72.22, Kimi-2.5 66.07, GLM-5 63.11, GPT-OSS-120B 61.02. The full set is embargoed with public release planned for late 2026; evaluations are on request until then — [SOOHAK, arXiv 2605.09063](https://arxiv.org/html/2605.09063v3).
- LiveBench: monthly-updated, objective ground truth scored "without the use of an LLM judge", six categories including Math, ICLR 2025 spotlight; top models scored below 70% at release — [arXiv 2406.19314](https://arxiv.org/abs/2406.19314); [GitHub repository](https://github.com/LiveBench/LiveBench). The public math dataset has 368 rows, 3 tasks and 19 subtasks; visible rows are fill-in-the-blank proof-ordering questions from USAMO/IMO 2023-2024 with release dates from 2024-06-24 to 2024-08-31 — [Hugging Face livebench/math](https://huggingface.co/datasets/livebench/math). The site now titles itself "LiveBench 2.0 - A challenging, contamination-free long-horizon AI benchmark" — [livebench.ai](https://livebench.ai/).
- Proof-grading corpora usable as benchmarks: ProofBench (145 problems, 435 expert-graded solutions, ICLR 2026) — [arXiv 2510.13888](https://arxiv.org/html/2510.13888v2); QEDBench (272 upper-undergraduate/early-graduate proof problems, 1,300+ proofs, 48 expert graders) — [arXiv 2602.20629](https://arxiv.org/html/2602.20629v1); Open Proof Corpus (5,000+ human-evaluated proofs) — [arXiv 2506.21621](https://arxiv.org/abs/2506.21621).

### Inferences
- For a base model at Inkling's level, a benchmark is informative for *improvement* only where the baseline is well below the ceiling. On AIME 2026 (30 problems, 97.1%) there is about one missed problem per run, so no variant can show a measurable gain; such sets are useful only as a regression guard ("did the adapter or distillation break something easy").
- The same easy sets regain discriminating power for self-distilled or smaller variants, which are expected to score lower. A suite for this project therefore needs a difficulty ladder, not one hard set.
- FrontierMath and SOOHAK cannot be self-run in full (private or embargoed), and FrontierMath's 12 public problems are far too few to compare variants. They are reference points for the base model only.
- "Fresh" is relative to the base model's training data. Inkling was released 15 July 2026, so MathArena's monthly sets dated 08/2026-10/2026 were published after the release and cannot be in the base weights. The team's own fine-tuning or distillation data is a separate contamination path that must be checked against every test item.
- Public static sets (Omni-MATH, HARP, HLE, MATH) may be in the base model's training data. That inflates absolute scores but is less harmful for a paired comparison of variants of the same base model, provided the fine-tuning data does not contain them.

### Gaps
- MathQA: I could not open a source that quantifies its noise. A search result attributed a figure of about 27% formula/answer mismatches to the ASDiv paper, but the page I opened for that paper ([arXiv 2106.15772](https://arxiv.org/abs/2106.15772)) does not state it; treat as unverified.
- Dataset licences were confirmed only as far as the arXiv paper licence for Putnam-AXIOM (CC BY 4.0), HLE (CC BY 4.0), U-MATH (CC BY 4.0) and Omni-MATH (CC0); separate dataset licences for GSM-Symbolic, GSM-Plus, MATH-Perturb, HARP, PutnamBench, LiveBench and MathArena were not found on the pages opened. MATH-Perturb's data release is not stated on its abstract page.
- The share of HLE questions that are mathematics was not on any page I could read.
- LiveBench 2.0 content, question counts and current math scores could not be read (the site is script-rendered).
- Inkling's training-data cutoff is not on the model card. Its AIME 2026 figure is vendor-reported; I found no independent MathArena row for Inkling on the pages that rendered.
- The PutnamBench leaderboard table (system names, dates, costs) did not render; "all 672 solved" is from the page header only.

---

## Part 1, Q2: Robustness evidence — how much do scores fall when numbers or names change, or an irrelevant clause is added?

### Takeaway
The 2024 evidence showed large drops for small open models (up to 65% with an irrelevant clause), but 2026 re-analyses find that many of those per-model drops are not statistically significant, that part of the effect is a larger-numbers confound, and that current frontier models lose only 0-2 points when the distractor is truly irrelevant. At harder levels (level-5 MATH, Putnam) drops of roughly 13-20 points were measured on 2024-2025 models and have not been re-measured on late-2026 models.

### Cited Findings
- GSM-Symbolic headline claims: performance of all models declines when only numbers change; it deteriorates as clauses are added; an irrelevant clause causes drops "of up to 65%"; there is noticeable variance across instantiations of the same question — [arXiv 2410.05229](https://arxiv.org/abs/2410.05229).
- GSM-Symbolic numbers (percentage points): Gemma2-9B 85.3 → 79.1; Phi-3-mini 83.7 → 80.7; GPT-4o 95.2 → 94.9; o1-preview 94.9 → 92.7. With added clauses: Gemma2-9B 79.1 → 44.0 (P1) → 41.8 (P2); Phi-3-mini 80.7 → 63.4 → 37.5. NoOp: Phi-3-mini 80.7 → 18.0; o1-preview 94.9 → 77.4. Spread across the 50 instantiations: over 12 points best-to-worst for Gemma2-9B, about 15 for Phi-3.5-mini; per-model standard deviations about ±2 to ±6 points. Name-only changes cause less variance than number changes (reported in a figure only) — [GSM-Symbolic HTML](https://arxiv.org/html/2410.05229).
- One model went the other way: Llama3-8B scored higher on GSM-Symbolic (74.6) than on GSM8K (55.8 full set, 61.0 on the 100-question subset) — [GSM-Symbolic HTML](https://arxiv.org/html/2410.05229).
- Statistical re-analysis (May 2026, revised Sept 2026): binomial mixed models with a random intercept per question template, template-level bootstrap (2,000 resamples), Holm correction across models. Only 8 of the 20 open-weight models show a statistically significant variant effect under the original prompt. Variant questions contain systematically larger integers than the base set (two-sample Kolmogorov-Smirnov D = 0.1201, p < 0.001); the large-number effect is significant for 4 of those 8 models and removes the variant effect for 3. After correction a variant effect remains in only 3 model-prompt cases. Scope limit: only open models under 30B parameters — [The Importance of Being Statistically Earnest, arXiv 2605.28700](https://arxiv.org/html/2605.28700).
- 2026 frontier re-test (blog post, not peer reviewed, June 2026): GPT-4o, Claude Opus 4.6, Claude Haiku 4.5 on 1,000 GSM-Symbolic questions. The NoOp set was never released, so distractors were regenerated by an LLM and audited; only 117 of 945 (12.4%) were judged truly irrelevant. On unaudited distractors the drop resembled the original paper; on audited ones drops were 0-2 points, "none statistically distinguishable from zero". The two auditors agreed poorly (kappa = 0.32) — [LessWrong, Revisiting GSM-Symbolic](https://www.lesswrong.com/posts/Ze4C99Dasj74YKCFh/revisiting-gsm-symbolic-do-2026-frontier-models-still-fail).
- GSM-Plus: GPT-4 93.25% → 85.58% (performance drop rate 8.23%); GPT-3.5-Turbo 73.62% → 61.19% (16.88%); humans show no drop (96.77% → 98.75%). Hardest perturbations are "critical thinking" (a needed condition is removed and the model should say so) and distractor insertion; adding an operation costs over 40% for most models — [GSM-Plus HTML](https://arxiv.org/html/2402.19255).
- GSM-Plus metrics: PDR = 1 − (accuracy on variations / accuracy on originals); ASP = share of seed-variation pairs where both are answered correctly — [GSM-Plus HTML](https://arxiv.org/html/2402.19255).
- MATH-Perturb: on the Hard perturbations o1-mini falls 16.49% and gemini-2.0-flash-thinking 12.9%; the failure mode is applying the memorised method without checking that it still fits the changed problem — [arXiv 2502.06453](https://arxiv.org/abs/2502.06453).
- Putnam-AXIOM: o1-preview scores 41.9% on the 522 originals and drops 19.6 points (46.8% relative) on the paired variations; the other 18 models show the same direction, ten with non-overlapping 95% intervals. Variations were run over five trials with fresh random snapshots — [arXiv 2508.08292](https://arxiv.org/abs/2508.08292); [HTML](https://arxiv.org/html/2508.08292). Conflict: the paper's Table 2 as read lists o1-preview at 51 (original) vs 43 (variation) on the 100 paired problems, which does not match the abstract's 19.6-point figure — [Putnam-AXIOM HTML](https://arxiv.org/html/2508.08292).
- Putnam-AXIOM open-weights pairs (variation vs original, out of 100): DeepSeek-Distilled-Qwen-32B 24 vs 33; DeepSeek-R1-Distill-Qwen 12 vs 23; Qwen2-Math-7B-Instruct 14 vs 18; Llama-3.1-70B 6 vs 11 — [Putnam-AXIOM HTML](https://arxiv.org/html/2508.08292).
- Ill-posed and false-statement probes still expose large gaps in 2026: on SOOHAK's Refusal subset no model exceeds 50% and Qwen3-235B-thinking scores 2.69% — [SOOHAK](https://arxiv.org/html/2605.09063v3); on BrokenArXiv (does the model try to prove a false statement) GPT-5.5 scores 71.7% and the best open model 14.2% — [MathArena 2026 paper](https://arxiv.org/html/2605.00674v2).

### Inferences
- The defensible reading in November 2026: surface perturbation of grade-school problems no longer hurts strong models; what remains measurable is (a) method-changing perturbations of hard problems and (b) failure to notice ill-posed or false problems. Both are worth measuring on Inkling variants because fine-tuning on solved problems can plausibly worsen both.
- For this project the useful quantity is the *paired gap* (original minus perturbed accuracy on matched items) for each variant, compared across variants. A fine-tuned adapter that raises original-item accuracy but widens the gap has learned the test distribution, not the skill.
- The GSM-Symbolic dispute is itself a methods lesson: instances from one template are not independent, so analysis must cluster by template (cluster-robust errors or a mixed model), and variants must be checked for unintended shifts such as larger numbers.
- LLM-generated distractors are unreliable (only 12.4% survived audit in the 2026 re-test); a home-made NoOp set needs human audit before any conclusion.

### Gaps
- No late-2026 re-measurement of MATH-Perturb or Putnam-AXIOM gaps on current models was found; whether the 13-20 point drops persist for a model of Inkling's class is unknown.
- GSM-NoOp was not released by its authors (per the 2026 re-test), so the original 65% figure cannot be replicated directly.
- Exact per-model name-only versus number-only drops in GSM-Symbolic exist only as a chart.

---

## Part 1, Q3: Answer checking — exact match, symbolic equivalence, numeric tolerance, LLM judges, Lean verification; common grading errors

### Takeaway
Grading error can be larger than the effect being measured (a grader fix alone moved MATH scores by 4.66 points on average). The reliable pattern is: boxed final answer → rule-based parse → symbolic/numeric equivalence, cross-checked by an LLM judge with humans resolving disagreements. LLM judges for proofs are lenient unless given a reference solution and marking scheme; Lean verification is only trustworthy with an axiom check and a trusted statement file.

### Cited Findings

**Final-answer grading**
- Failure modes found in a major leaderboard's MATH grader: correct answers marked wrong because the model did not use the exact closing phrase or used `\boxed{}`; SymPy parsing failed on parametric equations, intervals, percent signs and matrices; the comparator lacked rounding (1/3 vs 0.333333), numerical evaluation, variable assignment, set and matrix comparison. Effect of the fix: +61 problems (+4.66 points) on average, Algebra +8.27, Prealgebra +6.93, some model families doubled or nearly tripled, several models moved 200+ places — [Hugging Face Math-Verify blog](https://huggingface.co/blog/math_verify_leaderboard).
- Math-Verify extracts answers from `\boxed{}`, LaTeX and plain expressions; handles sets, intervals, equations, matrices; does numeric rounding/evaluation and symbolic equivalence — [Hugging Face Math-Verify blog](https://huggingface.co/blog/math_verify_leaderboard).
- MathArena's procedure: extract from `\boxed{}`; a custom rule-based parser turns LaTeX into SymPy and checks equivalence; an LLM judge (Gemini-2.5-Flash) independently checks semantic equivalence; if parser and judge disagree a human inspects and the parser is updated; a GUI flags suspiciously short outputs (possible truncation), parser errors, and cases where the right answer is in the reasoning but was not extracted — [MathArena HTML v3](https://arxiv.org/html/2505.23281v3).
- Putnam-AXIOM's equivalence function normalises strings, parses with SymPy and simplifies the difference to zero — [Putnam-AXIOM HTML](https://arxiv.org/html/2508.08292).
- FrontierMath avoids text parsing: the model submits a Python function `answer()` returning an integer or SymPy object, with a 30-second runtime limit — [Epoch AI FrontierMath page](https://epoch.ai/benchmarks/frontiermath).
- The Inspect framework has a built-in `math()` scorer that "compares answers for mathematical equivalence" (install `inspect-ai[math]`); it parses without evaluating Python, uses a per-phase timeout, and raises a scoring error if no reference answer parses — [Inspect scorers](https://inspect.aisi.org.uk/scorers.html); [Inspect scorer reference](https://inspect.aisi.org.uk/reference/inspect_ai.scorer.html).

**LLM judges for final answers**
- Omni-MATH: GPT-4o as judge agreed with human annotation 98% of the time on a 100-sample check; the open Omni-Judge agrees with humans about 86% and with GPT-4o about 91% — [Omni-MATH HTML](https://arxiv.org/html/2410.07985).
- HLE: o3-mini judge with structured decoding returns extracted answer, reasoning, yes/no, confidence; "yes" if the answers match or are within a small numeric margin — [HLE HTML](https://arxiv.org/html/2501.14249).
- SOOHAK: the judge (GPT-5-Mini) sees only the parsed final answer and the gold answer, not the question — [SOOHAK](https://arxiv.org/html/2605.09063v3).
- U-MATH's judge meta-benchmark: best LLM judge F1 90.1% (current abstract) — [arXiv 2412.03205](https://arxiv.org/abs/2412.03205).

**LLM judges for proofs**
- ProofBench (0-7 scale, expert-graded): the best evaluator uses a strong reasoning model + reference solution + problem-specific marking scheme + five runs aggregated by median, reaching mean absolute error 0.926 against experts. Single pass with reference and scheme: MAE 0.964, RMSE 1.273, Kendall tau 0.502, 76.5% within one point. With no context: MAE 1.680 and an upward bias of +0.924. Human graders agreed within one point on 87.5% of double-graded solutions. Some evaluators scored their own model family higher — [ProofBench, arXiv 2510.13888](https://arxiv.org/html/2510.13888v2).
- QEDBench (7 judges x 5 solvers, university-level proofs): human pass rate 67.7%; judge pass rates 72.2% (DeepSeek-V3), 74.1% (GPT-5.2 Pro), 90.2% (Llama 4 Maverick, 74.8% leniency rate); mean score inflation up to +0.18 (Claude Opus 4.5), +0.30 (Qwen 2.5 Max), +0.36 (Llama 4 Maverick); best correlation with experts r ≈ 0.69. Rubric prompting barely changed alignment — [QEDBench, arXiv 2602.20629](https://arxiv.org/html/2602.20629v1).
- USAMO 2026 on MathArena: an LLM jury ensemble's totals matched human grades closely (95.2% vs 95.2% for GPT-5.4; 73.8% vs 74.4%; 46.4% vs 47.0%), but "some individual judges scored notably higher than humans", and every solution was still manually reviewed — [MathArena 2026 paper](https://arxiv.org/html/2605.00674v2).
- Olympiad proof grading study (Oct 2026): 20 models tested as graders on expert-graded USAMO 2025 solutions; "state-of-the-art models still leave considerable room for improvement"; a bandit-style grader beat ProofGrader by 26.4% in quadratic weighted kappa — [arXiv 2610.36767](https://arxiv.org/abs/2610.36767).
- Open Proof Corpus: over 5,000 human-evaluated proofs; an 8B model fine-tuned on it judges proof correctness on par with Gemini-2.5-Pro — [arXiv 2506.21621](https://arxiv.org/abs/2506.21621).
- Human proof grading in MathArena: experts write a grading scheme first, solutions are anonymised, two independent judges grade each solution on 7 points — [MathArena HTML v3](https://arxiv.org/html/2505.23281v3).

**Formal verification with Lean**
- Validation levels: (1) editor check marks; (2) `#print axioms` — only `propext`, `Classical.choice`, `Quot.sound` are standard; `sorryAx` means an incomplete proof; axioms with `_native` mean compiled evaluation was trusted; (3) `lean4checker` replays declarations through the kernel; (4) the "gold standard" for untrusted or AI-generated proofs is `comparator` (`lake comparator`): a trusted challenge file holds the statement, the proof is built in a sandbox and replayed by the kernel and/or an independent checker, and native evaluation must be avoided. Remaining assumption: "the challenge statement really means what it appears to mean" — [Lean Language Reference, Validating Proofs](https://lean-lang.org/doc/reference/4.36.0/ValidatingProofs/).
- Benchmark statements themselves are often wrong (see the 398 certified issues and the miniF2F findings in Q1) — [arXiv 2606.29493](https://arxiv.org/abs/2606.29493); [arXiv 2511.03108](https://arxiv.org/abs/2511.03108v1).
- PutnamBench asks submitters to identify the benchmark commit, any modified inputs, and the "answer-faithfulness review procedure" — [PutnamBench leaderboard](https://trishullab.github.io/PutnamBench/leaderboard.html).

**Correcting scores for an imperfect judge**
- With judge sensitivity q1 and specificity q0, the judged pass rate p relates to true accuracy θ by `E[p_hat] = q1*θ + (1 − q0)*(1 − θ)`; the corrected estimate is `θ_hat = (p_hat + q0_hat − 1) / (q0_hat + q1_hat − 1)`, valid when q0 + q1 > 1. The raw judged score over-estimates when θ < (1 − q0)/(2 − q0 − q1) and under-estimates above it (ICML 2026) — [How to Correctly Report LLM-as-a-Judge Evaluations, arXiv 2511.21140](https://arxiv.org/html/2511.21140).
- Raw LLM-judge scores "inflate false positives", with the risk peaking at "almost perfect" human-LLM agreement; prediction-powered inference with a small human-labelled set corrects this — [evalstats, arXiv 2609.35815](https://arxiv.org/abs/2609.35815).

### Inferences
- A grading pipeline for this project, in order of trust: (1) force a `\boxed{}` final answer; (2) parse with Math-Verify or Inspect's `math()`; (3) run an LLM equivalence judge that sees only the extracted answer and the gold answer; (4) hand-check every parser/judge disagreement and every empty or truncated output; (5) log extraction failures separately from wrong answers.
- Grading errors to guard against, each traceable to a finding above: answer-format mismatch counted as wrong; truncation at a token cap counted as wrong (inflates differences between variants that reason at different lengths); decimal versus fraction; units and percent signs; sets, intervals and tuples; multiple acceptable forms; wrong gold labels (HLE 15.4% expert disagreement, FrontierMath 42% of problems needing correction before v2).
- A fine-tuned or distilled variant may change output *format* more than ability. Because format failures look like accuracy changes, the extraction-failure rate must be reported per variant, and a comparison is only valid if that rate is similar across variants or the failures are hand-resolved.
- For proofs, an LLM judge should not be used as the sole grader for a claim of improvement. If used, give it a reference solution and marking scheme, use a judge from a different model family than the model under test (self-preference), run it several times and take the median, and validate it on at least 100-200 human-graded items (the calibration-size guidance is in Part 2, Q12).
- For Lean, "compiles" is not a pass. A pass needs: unchanged statement, only the three standard axioms, no `sorry`, no native evaluation, checked in a clean environment.

### Gaps
- No source gave a head-to-head percentage of correct grading for Math-Verify against other graders.
- Numeric tolerance conventions are not standardised; sources only say "within a small margin" (HLE) or describe rounding support (Math-Verify).
- The ProofBench and QEDBench results are for 2025-era judges; reliability of late-2026 judges on proofs is only partly covered (MathArena's USAMO 2026 ensemble and the Oct 2026 study, whose absolute kappa values were not on the abstract page).

---

## Part 1, Q4: Measures beyond accuracy

### Takeaway
Four extra measurements are well supported and cheap: accuracy over repeated samples (mean, any-of-k, all-of-k, and agreement between runs), calibration of stated confidence (ECE / RMS calibration error / Brier), accuracy as a function of reasoning-token budget, and behaviour on ill-posed or false problems. Error-type coding and arithmetic-load curves exist but have no standard benchmark.

### Cited Findings

**Consistency across samples**
- Self-consistency: sample several reasoning paths and take the most common answer; gains over single chain-of-thought of +17.9% on GSM8K, +11.0% SVAMP, +12.2% AQuA (ICLR 2023, on 2022 models) — [arXiv 2203.11171](https://arxiv.org/abs/2203.11171).
- Current practice is to report the mean over runs, not a vote: MathArena runs each model four times per problem and reports the average ("pass@1, no majority voting") — [MathArena HTML v3](https://arxiv.org/html/2505.23281v3); SOOHAK reports Avg@3 (mean correctness over three samples) and Pass@3 (any of three correct) — [SOOHAK](https://arxiv.org/html/2605.09063v3).
- Agreement metrics for repeated runs: TARr@N (all N runs give the identical raw output) and TARa@N (all N runs give the same parsed answer); with five LLMs set to be "deterministic" on eight tasks over 10 runs, accuracy varied by up to 15% across runs and the best-possible versus worst-possible gap reached 70% — [Non-Determinism of "Deterministic" LLM Settings, arXiv 2408.04667](https://arxiv.org/abs/2408.04667).
- Inspect ships reducers for repeated epochs: `mean_score`, `median_score`, `mode_score`, `max_score`, `majority_score`, `pass_at(k)` (at least one of k correct, using the unbiased estimator), `at_least(k)`, and `pass_k` (all k attempts succeed, computed as C(correct, k)/C(total, k)) — [Inspect scorer reference](https://inspect.aisi.org.uk/reference/inspect_ai.scorer.html).

**Calibration**
- Perfect calibration: `P(Y_hat = Y | P_hat = p) = p` for all p. With M equal-width confidence bins B_m: `acc(B_m) = (1/|B_m|) Σ 1(y_hat_i = y_i)`, `conf(B_m) = (1/|B_m|) Σ p_hat_i`, `ECE = Σ_{m=1..M} (|B_m|/n) * |acc(B_m) − conf(B_m)|`, `MCE = max_m |acc(B_m) − conf(B_m)|`; the paper used M = 15 — [On Calibration of Modern Neural Networks, via ar5iv](https://ar5iv.labs.arxiv.org/html/1706.04599).
- Brier score: `BS = (1/N) Σ (f_t − o_t)^2`, range 0-1, lower is better. Decomposition `BS = REL − RES + UNC` with `REL = (1/N) Σ_k n_k (f_k − o_bar_k)^2`, `RES = (1/N) Σ_k n_k (o_bar_k − o_bar)^2`, `UNC = o_bar(1 − o_bar)`. Skill score `BSS = 1 − BS/BS_ref` — [Wikipedia, Brier score](https://en.wikipedia.org/wiki/Brier_score).
- HLE asks every model for an answer plus a 0-100% confidence and reports RMS calibration error; listed values are very poor (e.g. Gemini 3 Pro 38.3% accuracy with 57.2% calibration error; GPT-5 25.3% / 50.0%; DeepSeek-R1 8.5% / 73.0% on the text-only subset); a missing confidence defaults to 100 — [lastexam.ai](https://lastexam.ai/); [HLE HTML](https://arxiv.org/html/2501.14249).

**Accuracy versus reasoning budget**
- Across 53 LLMs on 14 dynamically generated basic-math tasks, reasoning models produced about 18x more tokens than standard models, sometimes with lower accuracy; under token limits accuracy collapsed by up to about 36%; GPT-5 and o-series showed no gain from low → medium → high effort on these tasks; the paper's "Overthinking Score" is a harmonic mean of accuracy and token efficiency (ACL 2026 Findings) — [Do LLMs Overthink Basic Math Reasoning?, arXiv 2507.04023](https://arxiv.org/abs/2507.04023).
- On Omni-MATH, accuracy generally declines as the reasoning chain gets longer even after controlling for difficulty; a higher effort setting gave only a marginal accuracy gain for substantially more tokens on every problem — [arXiv 2502.15631](https://arxiv.org/abs/2502.15631).
- A budget curve reported in practice (Lean, PutnamBench problems solved versus tokens per attempt): 44 at 50k, 244 at 200k, 493 at 1M, 587 at 4M — [Leanstral 1.5 announcement](https://mistral.ai/news/leanstral-1-5/).
- FrontierMath fixes the budget instead: 1,000,000-token hard limit with forced submission at 660,000 — [Epoch AI FrontierMath page](https://epoch.ai/benchmarks/frontiermath).

**Error types**
- Step-level coding of solutions from four models on arithmetic, algebra and number theory items found "procedural slips" the most frequent and most damaging error type, with conceptual misunderstandings less frequent — [Mathematical Computation and Reasoning Errors by LLMs, arXiv 2508.09932](https://arxiv.org/abs/2508.09932).
- On hard perturbed problems the dominant failure is applying a learned method without checking it still applies — [MATH-Perturb](https://arxiv.org/abs/2502.06453).
- In proof grading, graders "reward surface structure", misjudge fatal errors as minor, or penalise early missteps in otherwise correct proofs — [ProofBench](https://arxiv.org/html/2510.13888v2).
- Arithmetic failures should be separated from reasoning failures: "failures due to arithmetic capabilities should not, in our opinion, be classified as reasoning errors" — [arXiv 2605.28700](https://arxiv.org/html/2605.28700).
- The construct-validity review's recommendation 7 is "Conduct an error analysis": analyse common failure modes qualitatively and quantitatively and check whether failures correlate with confounders — [Measuring what Matters, arXiv 2511.04703 HTML](https://arxiv.org/html/2511.04703).

**Arithmetic length**
- A controlled multiplication benchmark defines "arithmetic load" C = (total number of digits) x (number of non-zero digits); accuracy falls sharply as C rises, "often approaching zero once C exceeds 100"; C predicts accuracy with R² > 0.5; models read the numbers with over 99% accuracy, so the failure is computational (ACL 2026 Findings) — [Multiplication in Multimodal LLMs](https://aclanthology.org/2026.findings-acl.2025/).

**Other**
- Teacher-forced accuracy (share of reference-solution tokens predicted correctly given the true prefix) correlates about 0.66 with boxed accuracy on MATH and 0.52 on Putnam-AXIOM; it needs log-probabilities, which open weights provide — [Putnam-AXIOM HTML](https://arxiv.org/html/2508.08292).

### Inferences
- A practical secondary-metric set for each Inkling variant, all computable from K ≥ 4 samples per item: mean accuracy; majority-vote accuracy; any-of-K (`pass_at`); all-of-K (`pass_k`); TARa@K (answer agreement). A variant that raises mean accuracy but lowers all-of-K or agreement has become less reliable.
- Calibration needs the model to state a confidence. With K samples there is also a free proxy: the share of samples agreeing with the modal answer can be scored with ECE/Brier against correctness. This proxy is my suggestion, not taken from a source.
- A self-distilled or fine-tuned variant may become over-confident or lose the habit of refusing ill-posed problems (I found no measurement either way); a small ill-posed/false-statement probe (in the style of SOOHAK Refusal, BrokenArXiv, or GSM-Plus "critical thinking") measures that directly.
- For budget curves, record tokens used per item and report accuracy at several caps with truncated runs counted as wrong; differences between variants at a fixed cap are the comparable numbers (definitions in Part 2, Q11).
- An error-type code that is small enough to apply by hand to about 50-100 failures per variant, assembled from the sources above: arithmetic/procedural slip; wrong setup or misread problem; method applied where it does not fit; unjustified or missing step; ill-posed problem not flagged; format/extraction failure. This list is a synthesis, not a published standard.

### Gaps
- No standard, maintained benchmark reports late-2026 LLM accuracy by number of digits for addition or multiplication; the length-generalisation literature found is mostly about small transformers trained from scratch.
- No consensus error taxonomy exists; the full category list and rubric of the step-level study were not on its abstract page.
- A reported budget sweep on AIME for a 32B reasoning model was found only via a social-media post and is not used here.
- The RMS calibration error formula used by HLE was not on the pages read (it is attributed to Hendrycks et al., 2022).

---

## Part 1, Q5: A compact recommended math suite for a small team

### Takeaway
No source prescribes a suite; this section is my recommendation built from the findings above. Use four tiers: a large auto-graded set for statistical power, a perturbation pair for robustness, a fresh post-release set for contamination-free signal, and a small reliability probe — about 1,500-3,500 items with 4 samples each on the smaller sets.

### Cited Findings
- New evals should have "at least 1,000 questions" to detect a 3-point difference in the worked example of the standard reference — [Adding Error Bars to Evals, arXiv 2411.00640](https://arxiv.org/html/2411.00640).
- Prediction (sampling) noise usually exceeds data noise, so averaging repeated runs raises power; on MATH500 the data standard error is typically less than half the prediction standard error — [Measuring all the noises of LLM Evals, arXiv 2512.21326](https://arxiv.org/html/2512.21326v2).
- Rule-checkable large sets: Omni-MATH-Rule 2,821 items — [Omni-MATH HTML](https://arxiv.org/html/2410.07985); HARP 4,780 auto-checkable items with six difficulty levels — [arXiv 2412.08819](https://arxiv.org/abs/2412.08819).
- Perturbation pairs: MATH-Perturb 279 originals + 279 Simple + 279 Hard — [arXiv 2502.06453](https://arxiv.org/abs/2502.06453); Putnam-AXIOM 522 originals + 100 regenerable variations — [arXiv 2508.08292](https://arxiv.org/abs/2508.08292).
- Fresh sets with public sizes: ArXivMath 103, Apex Shortlist 48, HMMT Feb 2026 33, AIME 2026 30, BrokenArXiv 87, ArXivLean 41, with monthly new versions of the arXiv-based sets — [MathArena 2026 paper](https://arxiv.org/html/2605.00674v2).
- Cost reference points: MathArena's expected cost per run per problem is $0.86 (GPT-6.2 Sol, max), $2.46 (GPT-6.2 Astra, max), $3.70 (Kimi K3.1 Pro, max, best open model), $15.70 (Gemini 4 Carbon, high) — [matharena.ai](https://matharena.ai/); $0.84 for DeepSeek-v4-Pro (Max) in May 2026 — [MathArena 2026 paper](https://arxiv.org/html/2605.00674v2); the whole 2025 MathArena paper cost about USD 2,000 in API spend — [MathArena HTML v3](https://arxiv.org/html/2505.23281v3).
- Self-hosting scale: the model has 975B total parameters with BF16 and NVFP4 builds — [Hugging Face model card](https://huggingface.co/thinkingmachines/inkling); a third-party estimate is about 572 GB of VRAM at 4-bit quantisation — [llmrun.dev](https://llmrun.dev/benchmark/frontiermath-tier-4).
- Small informative subsets are possible but depend on a pool of previously evaluated models: about 100 curated examples per scenario estimate performance within roughly 2% average error, and estimates degrade for specialised models and under distribution shift — [tinyBenchmarks HTML](https://arxiv.org/html/2402.14992).

### Inferences
Recommended suite (my synthesis):

| Tier | Set | Items | Samples per item | Grading | What it answers |
|---|---|---|---|---|---|
| A. Power set | Omni-MATH-Rule (2,821) or HARP auto-checkable (4,780), stratified by difficulty; 1,000-2,000 items | 1,000-2,000 | 1 (or 2) | SymPy / Math-Verify | Is there a 2-3 point change overall, and at which difficulty? |
| B. Robustness pair | MATH-Perturb (279 x 3) and/or Putnam-AXIOM (100 paired originals + 5 fresh variation snapshots; optionally all 522 originals) | about 840-1,500 | 1-4 | boxed + SymPy equivalence | Does the variant widen the original-versus-perturbed gap? |
| C. Fresh set | Latest MathArena monthly ArXivMath + Apex Shortlist + HMMT/AIME 2026 | about 150-215 | 4 | parser + LLM-judge cross-check | Contamination-free signal on hard problems |
| D. Reliability probe | BrokenArXiv-style / SOOHAK-Refusal-style ill-posed items, plus an AIME-level regression guard | about 90-130 | 4 | LLM judge validated by hand | Has the variant lost the habit of flagging bad problems? Did anything easy break? |

- Why this shape: Tier A supplies the item count that the power tables in Part 2, Q7 require; Tier C alone (about 200 items, one sample each) can only detect differences of roughly 6-9 points even with pairing (see the minimum-detectable-effect table in Part 2, Q7); four samples per item improve this but it remains a sanity check, not the decision set.
- Item-count rule: pick the smallest gain worth acting on, then read the required count from the paired power table in Part 2, Q7. For a 3-point gain at 80% power with 10-20% of items changing outcome between variants, that is roughly 860-1,740 paired items.
- Cost arithmetic (my calculation, using the per-problem API prices cited above as a proxy for a hard-problem run at maximum reasoning effort): Tier C at 200 items x 4 runs = 800 runs; at $0.84-$3.70 per run that is about $670-$2,960 per variant. Tier A items are easier and should cost a small fraction of that per item, but I have no sourced per-item figure for them. Self-hosted cost is hardware time, covered by the other researcher.
- Hold out a confirmation half of Tier A and Tier B before any tuning (see Part 2, Q8).
- Lean/formal proving is optional: add ArXivLean (41) or a PutnamBench subset only if formal proof is a project goal; miniF2F should not be used (saturated and mis-formalised).

### Gaps
- Token usage per problem for Inkling on these sets is unknown, so the cost figures are proxies from other models' API prices.
- Whether MATH-Perturb's data and MathArena's monthly sets are downloadable under a licence that permits this use was not confirmed on the pages opened (MathArena links Hugging Face and GitHub from its site). The MathArena site marks an ArXivMath entry "Deprecated"; check which monthly set is current before adopting it.
- No published baseline for Inkling on Omni-MATH, HARP, MATH-Perturb or Putnam-AXIOM was found; a pilot run is needed to confirm the baseline sits between roughly 30% and 85%.

---

## Part 2, Q6: Uncertainty of a single score — standard error, Wilson and bootstrap intervals, clustered standard errors

### Takeaway
Report every score with a standard error or 95% interval: CLT/Wald for large n, Wilson (or an exact/Bayesian interval) when n is under a few hundred or the score is near 0 or 1, and cluster-robust errors whenever items share a source or template — clustered errors have been measured at up to three times the naive ones.

### Cited Findings
- Standard error by the central limit theorem: `SE_CLT = sqrt( (1/(n−1)) Σ_i (s_i − s_bar)^2 / n )`; for 0/1 scores `SE_Bernoulli = sqrt( s_bar(1 − s_bar)/n )`; 95% interval `s_bar ± 1.96 × SE` — [Adding Error Bars to Evals, arXiv 2411.00640](https://arxiv.org/html/2411.00640).
- Clustered standard error (clusters c, items i, j within a cluster): `SE_clustered = ( SE_CLT^2 + (1/n^2) Σ_c Σ_i Σ_{j≠i} (s_{i,c} − s_bar)(s_{j,c} − s_bar) )^(1/2)`. Measured ratios of clustered to naive SE: DROP 3.05, MGSM 1.88, RACE-H 1.10 — [arXiv 2411.00640](https://arxiv.org/html/2411.00640).
- "Clustered standard errors on popular evals can be over three times as large as naive standard errors"; cluster by the unit of randomisation — [Anthropic, A statistical approach to model evaluations](https://www.anthropic.com/research/statistical-approach-to-model-evals).
- Design effect for clustered data: `Deff = 1 + (m − 1)ρ` (m = average cluster size, ρ = intraclass correlation); effective sample size `n_eff = n / Deff` — [Wikipedia, Design effect](https://en.wikipedia.org/wiki/Design_effect).
- Wald interval: `p_hat ± z sqrt(p_hat(1 − p_hat)/n)`. Wilson score interval: centre `(p_hat + z^2/(2n)) / (1 + z^2/n)`, half-width `z sqrt( p_hat(1 − p_hat)/n + z^2/(4n^2) ) / (1 + z^2/n)`. Clopper-Pearson (exact): `B(α/2; x, n−x+1) < p < B(1−α/2; x+1, n−x)`. Agresti-Coull: `n~ = n + z^2`, `p~ = (x + z^2/2)/n~`, interval `p~ ± z sqrt(p~(1−p~)/n~)`. Jeffreys: equal-tailed quantiles of Beta(x + 1/2, n − x + 1/2). Rule of three: with zero failures (or successes) in n trials the 95% bound is 3/n — [Wikipedia, Binomial proportion confidence interval](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval).
- The Wald interval fails for small n or p near 0 or 1 ("narrows to zero width (falsely implying certainty)" and can leave [0, 1]); Wilson methods "have been shown to be the most accurate" among the approximations; Clopper-Pearson is "usually conservative" — [Wikipedia, Binomial proportion confidence interval](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval).
- CLT-based error bars on small benchmarks usually "dramatically underestimat[e] uncertainty"; the authors recommend simple frequentist and Bayesian alternatives and release a library (`bayes_evals`) (ICML 2025 position paper) — [Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints, arXiv 2503.01747](https://arxiv.org/abs/2503.01747).
- For N < 100 one 2026 paper also warns against bootstrap confidence intervals — [evalstats, arXiv 2609.35815](https://arxiv.org/abs/2609.35815). N > 100 is described elsewhere as moderately large enough for CLT z-scores — [arXiv 2512.21326](https://arxiv.org/html/2512.21326v2).
- Rule of thumb for one answer per question: `SE(A) ≈ sqrt(p(1 − p)/N)` — [arXiv 2512.21326](https://arxiv.org/html/2512.21326v2).
- Tooling: Inspect's `stderr(cluster=...)` takes a metadata key and computes clustered standard errors; `bootstrap_stderr(num_samples=1000)` gives a bootstrap standard error; `grouped(metric, group_key)` reports a metric per subgroup — [Inspect scorer reference](https://inspect.aisi.org.uk/reference/inspect_ai.scorer.html).
- Practice in the field is poor: only 16.0% of 445 reviewed benchmarks used uncertainty estimates or statistical tests — [Measuring what Matters, arXiv 2511.04703 HTML](https://arxiv.org/html/2511.04703); "most benchmarks do not report statistical significance of their results" — [BetterBench, arXiv 2411.12990](https://arxiv.org/abs/2411.12990).

### Inferences
- When to use which (my summary of the sources):

| Situation | Method |
|---|---|
| n ≥ a few hundred, score between about 10% and 90%, independent items | CLT standard error, mean ± 1.96 SE |
| n < a few hundred, or score near 0% / 100% | Wilson interval (Clopper-Pearson if a conservative bound is wanted; Jeffreys/Beta posterior as the Bayesian option) |
| Items share a passage, template, seed problem or competition | Clustered SE, or bootstrap that resamples whole clusters |
| K samples per item | Average per item first, then treat the n item means as the data (equivalently, cluster by item) |
| Non-binary scores (partial credit, 0-7 proof marks) | CLT SE on item scores; bootstrap for medians or ratios |

- Bootstrap procedure (standard percentile method; Inspect's default is 1,000 resamples): draw n items with replacement, recompute the mean, repeat B ≥ 1,000 times, take the 2.5th and 97.5th percentiles. Resample clusters, not rows, when data are clustered.
- Worked examples (computed by me from the formulas above):
  - 160/200 correct: Wald 74.5%-85.5%; Wilson 73.9%-85.0%. The two agree.
  - 29/30 correct (an AIME-sized set): Wald 90.2%-103.1% (impossible upper end); Wilson 83.3%-99.4%.
  - The two Tier 4 figures quoted in Q1 for Inkling (4.9%) and Inkling Small (17.1%) are consistent with 2/41 and 7/41 (my reading of the percentages). Wilson intervals: 1.3%-16.1% and 8.5%-31.3%. They overlap, so that ranking is not established by those data.
  - Clustering: 5,000 GSM-Symbolic items are 100 templates x 50 instances. If instances of a template correlate at ρ = 0.3, Deff = 1 + 49 × 0.3 = 15.7 and the set behaves like about 318 independent items. Four runs of 30 AIME problems with ρ = 0.6 between runs of the same problem: Deff = 2.8, so 120 attempts ≈ 43 independent ones. (The ρ values are illustrative.)

### Gaps
- The specific frequentist and Bayesian alternatives recommended by the "Don't use the CLT" paper, and its treatment of paired and clustered data, were not on the abstract page.
- evalstats' specific interval and correction choices for N < 100 were not on its abstract page.

---

## Part 2, Q7: Comparing two systems on the same items — paired tests and power analysis

### Takeaway
Always compare variants on the same items and analyse per-item differences: the variance of a paired difference is the unpaired variance minus twice the covariance, and item scores of related models are strongly correlated, so a paired design needs roughly half to one tenth as many items. At 80% power, detecting a 3-point gain needs about 3,550 items per model unpaired but about 360-1,780 paired items, depending on how often the two variants disagree.

### Cited Findings
- Unpaired: `SE_{A−B} = sqrt(SE_A^2 + SE_B^2)`, interval `(μ_A − μ_B) ± 1.96 SE_{A−B}`, `z = (μ_A − μ_B)/SE_{A−B}` — [arXiv 2411.00640](https://arxiv.org/html/2411.00640).
- Paired: with per-item difference d_i = s_{A,i} − s_{B,i}, `SE_paired = sqrt( Var(d)/n )`; `Var_paired = Var_unpaired − 2 Cov(x_A, x_B)/n`; equivalently `SE_paired = sqrt( SE_A^2 + SE_B^2 − 2 SE_A SE_B Corr(s_A, s_B) )` — [arXiv 2411.00640](https://arxiv.org/html/2411.00640).
- Paired and clustered: `SE = (1/n) ( Σ_c Σ_i Σ_j (d_{i,c} − d_bar)(d_{j,c} − d_bar) )^(1/2)` — [arXiv 2411.00640](https://arxiv.org/html/2411.00640).
- Measured correlations of item scores between two models: MATH 0.50, HumanEval 0.64, MGSM 0.37 — [arXiv 2411.00640](https://arxiv.org/html/2411.00640); frontier models' question scores correlate "between 0.3 and 0.7", making the paired test a free variance reduction; report mean differences, standard errors, confidence intervals and correlations — [Anthropic, A statistical approach to model evaluations](https://www.anthropic.com/research/statistical-approach-to-model-evals).
- Sample size: `n = (z_{α/2} + z_β)^2 (ω^2 + σ_A^2/K_A + σ_B^2/K_B) / δ^2`, where `ω^2 = Var(x_A) + Var(x_B) − 2 Cov(x_A, x_B)` is the variance across items of the difference in per-item expected scores, σ^2 is the average within-item sampling variance of each model, K the number of samples per item, δ the difference to detect. Worked example in the source: σ = 0, ω^2 = 1/9, δ = 0.03, α = 0.05, power 80% → n ≈ 969 — [arXiv 2411.00640](https://arxiv.org/html/2411.00640).
- Minimum detectable effect: `δ = (z_{α/2} + z_β) sqrt( (ω^2 + σ_A^2/K_A + σ_B^2/K_B) / n )`. Worked example in the source: n = 198, ω^2 = 1/9, σ^2 = 1/6: raising K from 1 to 10 lowers the minimum detectable effect from 13.2% to 7.5% — [arXiv 2411.00640](https://arxiv.org/html/2411.00640).
- Independent-samples formula (two proportions, group-size ratio κ): `n_2 = (z_{α/2} + z_β)^2 ( p_1(1 − p_1)κ + p_2(1 − p_2) ) / (p_1 − p_2)^2`; pooled test statistic `z = (p_1 − p_2) / sqrt( p(1 − p)(1/n_1 + 1/n_2) )`; interval `(p_1 − p_2) ± z_{α/2} sqrt( p_1(1−p_1)/n_1 + p_2(1−p_2)/n_2 )` — [Wikipedia, Two-proportion Z-test](https://en.wikipedia.org/wiki/Two-proportion_Z-test).
- One-sample version against a fixed reference p_0: `N ≥ [ ( z_{1−α} sqrt(p_0(1−p_0)) + z_{1−β} sqrt(p_1(1−p_1)) ) / δ ]^2`, with z_{1−α/2} for a two-sided test; worked example p_0 = 0.10, p_1 = 0.20, one-sided α = 0.05, power 90% → N ≈ 102 (112 with continuity correction) — [NIST/SEMATECH e-Handbook, section 7.2.4.2](https://www.itl.nist.gov/div898/handbook/prc/section2/prc242.htm).
- McNemar's test for paired 0/1 outcomes: let b = items A right and B wrong, c = items A wrong and B right. `χ^2 = (b − c)^2 / (b + c)` with 1 degree of freedom; continuity-corrected `χ^2 = (|b − c| − 1)^2 / (b + c)`; exact two-sided p (n = b + c): `P = 2 Σ_{i=b..n} C(n, i) 0.5^n`; mid-p = exact p − C(n, b) 0.5^n. The exact and continuity-corrected versions are overly conservative in simulations; mid-p is nearly as powerful as the asymptotic test without exceeding the nominal level; when b + c is small power is low however large N is; "the binomial sign test gives an exact test for the McNemar's test" — [Wikipedia, McNemar's test](https://en.wikipedia.org/wiki/McNemar%27s_test).
- Paired permutation test: keep each pair intact and randomly swap labels within pairs (equivalently flip the sign of each difference), recompute the statistic, and take the share of permutations at least as extreme; valid under exchangeability, works with any statistic; with 10,000 random permutations a p-value near 0.05 is known to about ±0.005 — [Wikipedia, Permutation test](https://en.wikipedia.org/wiki/Permutation_test).
- For 0/1 correctness evals the bootstrap, the sign test and the direct variance estimator give the same answer; with one answer per question the paired total variance is close to p(1 − p), so `SE[A − B] ≈ SE[A] ≈ sqrt(p(1 − p)/N)`; on HumanEval (N = 164, accuracy 0.5) the minimum detectable difference is about 8% paired versus 12% unpaired, and 2-4% with pairing plus averaging over repeated runs — [arXiv 2512.21326](https://arxiv.org/html/2512.21326v2).
- Under-powered comparisons are common in NLP and exaggerate findings; a typical 2,000-sentence translation test set has about 75% power to detect 1 BLEU point (EMNLP 2020) — [With Little Power Comes Great Responsibility, arXiv 2010.06595](https://arxiv.org/abs/2010.06595).
- A standard guide for choosing a significance test in NLP found significance testing "often ignored or misused" in 2017 ACL/TACL papers (ACL 2018) — [The Hitchhiker's Guide to Testing Statistical Significance in NLP](https://aclanthology.org/P18-1128/).
- In use: MathArena derives rank intervals from a paired permutation test — [MathArena HTML v3](https://arxiv.org/html/2505.23281v3); the GSM-Symbolic re-analysis uses binomial mixed models `Correct ~ Variant + (1|Id)` with template-level bootstrap — [arXiv 2605.28700](https://arxiv.org/html/2605.28700).

### Inferences
All numbers in this subsection are my calculations from the cited formulas, two-sided α = 0.05, power 80%, so (z_{0.975} + z_{0.80})^2 = (1.960 + 0.842)^2 = 7.849. For 90% power multiply every n by 1.34 ((1.960 + 1.282)^2 = 10.51).

**Formulas to copy**
```
Unpaired (independent item samples), items per model:
  n = (z_{1-α/2} + z_{1-β})^2 * [ p_A(1-p_A) + p_B(1-p_B) ] / δ^2

Paired (same items), items:
  n = (z_{1-α/2} + z_{1-β})^2 * σ_d^2 / δ^2
  σ_d^2 = p_A(1-p_A) + p_B(1-p_B) - 2ρ sqrt( p_A(1-p_A) p_B(1-p_B) )     (ρ = correlation of item scores)
  For 0/1 scores with one sample per item:  σ_d^2 = π_d - δ^2,  π_d = (b + c)/n = share of items where the two systems differ

Minimum detectable effect for a fixed n (paired):
  δ_min = (z_{1-α/2} + z_{1-β}) * sqrt( σ_d^2 / n )

LaTeX:  n = \frac{(z_{1-\alpha/2}+z_{1-\beta})^2\,\sigma_d^2}{\delta^2}, \qquad
        \sigma_d^2 = \sigma_A^2+\sigma_B^2-2\rho\,\sigma_A\sigma_B
```
The paired formula is the cited sample-size formula with K = 1 and all variance folded into σ_d^2; the π_d form follows because for 0/1 differences E[d^2] = π_d.

**Worked example.** Base model 70%, adapter hoped to reach 73% (δ = 0.03).
- Unpaired: n = 7.849 × (0.70×0.30 + 0.73×0.27) / 0.03^2 = 7.849 × 0.4071 / 0.0009 = 3,550 items per model.
- Paired, ρ = 0.7: σ_d^2 = 0.4071 − 2×0.7×sqrt(0.21×0.1971) = 0.4071 − 0.2848 = 0.1223; n = 7.849 × 0.1223 / 0.0009 = 1,066 items.
- Check against the source's own example (ω^2 = 1/9, δ = 0.03): 7.849 × 0.1111 / 0.0009 = 969. Matches.

**Items needed, baseline accuracy 70%**

| Gain to detect | Unpaired (per model) | Paired ρ = 0.5 | Paired ρ = 0.7 | Paired ρ = 0.9 |
|---|---|---|---|---|
| 2 points | 8,076 | 4,039 | 2,424 | 809 |
| 3 points | 3,550 | 1,776 | 1,066 | 357 |
| 5 points | 1,248 | 625 | 376 | 127 |
| 10 points | 290 | 147 | 89 | 31 |

Baseline 50% (worst case), unpaired: 9,803 / 4,353 / 1,562 / 385; paired ρ = 0.5: 4,902 / 2,176 / 781 / 192. Baseline 85%, unpaired: 4,721 / 2,033 / 683 / 137; paired ρ = 0.7: 1,422 / 616 / 212 / 52.

**Items needed by share of discordant items (paired, 0/1 scores)** — the most practical form, because π_d can be measured in a pilot run:

| Discordant share π_d | 2 points | 3 points | 5 points | 10 points |
|---|---|---|---|---|
| 5% | 973 | 428 | 149 | 31 |
| 10% | 1,954 | 864 | 306 | 71 |
| 15% | 2,935 | 1,300 | 463 | 110 |
| 20% | 3,917 | 1,736 | 620 | 149 |
| 30% | 5,879 | 2,608 | 934 | 228 |

**Minimum detectable gain for existing set sizes (80% power)**

| n items | Unpaired, p = 0.7 | Paired, π_d = 10% | Paired, π_d = 20% |
|---|---|---|---|
| 30 (AIME) | 33.1 pts | 16.2 | 22.9 |
| 100 | 18.2 | 8.9 | 12.5 |
| 279 (MATH-Perturb) | 10.9 | 5.3 | 7.5 |
| 500 | 8.1 | 4.0 | 5.6 |
| 1,000 | 5.7 | 2.8 | 4.0 |
| 2,000 | 4.1 | 2.0 | 2.8 |
| 5,000 | 2.6 | 1.3 | 1.8 |

**Worked McNemar example.** 500 paired items; adapter right and base wrong on b = 38, the reverse on c = 22. Difference = (38 − 22)/500 = 3.2 points. χ^2 = 16^2/60 = 4.27, asymptotic p = 0.039; exact binomial p = 0.052; mid-p = 0.040. Paired SE = sqrt((60/500 − 0.032^2)/500) = 1.54 points; 95% interval 0.2 to 6.2 points. The result is borderline: a 3-point effect on 500 items is at the edge of detectability, as the tables predict.

**Which test when (my summary)**

| Data | p-value | Interval |
|---|---|---|
| 0/1 per item, one sample each | McNemar mid-p (or exact sign test if b + c < 25) | paired difference ± 1.96 × paired SE |
| Mean of K samples per item, or partial credit | paired z/t on item differences; sign-flip permutation test | same, or paired bootstrap over items |
| Items clustered (templates, shared source) | cluster bootstrap or mixed model with item/template random effect | clustered paired SE |
| n < 100 | exact sign test / permutation | exact or Bayesian interval; avoid CLT |

- Why variants of one base model are a favourable case: adapters and distillations of the same model agree with the base on most items, so π_d is small and ρ is high, which pushes the requirement toward the right-hand columns. This needs confirming in a pilot, because sampling at temperature > 0 with one sample per item pushes the paired variance back up toward p(1 − p) (the "SE[A − B] ≈ SE[A]" finding above), i.e. toward ρ ≈ 0.5. Averaging K samples per item restores the advantage.
- Unpaired analysis of paired data is not wrong, only wasteful: when item scores are positively correlated it over-states the standard error of the difference.

### Gaps
- I could not read the body of the two classic NLP significance-testing papers (ACL 2018 guide; the 2012 EMNLP paper on the paired bootstrap), so their test-by-metric recommendations and the exact paired-bootstrap recipe are not quoted.
- A published closed-form sample-size formula specifically for McNemar's test was not opened; the π_d form above is my derivation from the cited general formula.
- No measured discordance rate between Inkling and any fine-tuned or distilled variant exists yet; the tables bracket it.

---

## Part 2, Q8: Multiple comparisons and the winner's curse

### Takeaway
When many variants are tried, the best observed score is biased upward and some "significant" differences are false. Control this with Holm (few confirmatory comparisons) or Benjamini-Hochberg (many exploratory ones), and report the winner on items never used for selection — measured optimism from selecting on small sets is 13-20 points with 16 items and 1-5 points with 256.

### Cited Findings
- Bonferroni: reject H_i if `p_i ≤ α/m`. Holm step-down: sort p-values P_(1) ≤ … ≤ P_(m); for k = 1, 2, …, reject while `P_(k) ≤ α/(m + 1 − k)` and stop at the first failure; adjusted p-value `p~_(i) = max_{j ≤ i} min(1, (m − j + 1) P_(j))`. Holm controls the family-wise error rate with no assumption about dependence and is uniformly more powerful than Bonferroni — [Wikipedia, Holm-Bonferroni method](https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method).
- Benjamini-Hochberg step-up: find the largest k with `P_(k) ≤ (k/m) α` and reject H_(1) … H_(k); controls the false discovery rate under independence or positive dependence. Benjamini-Yekutieli for arbitrary dependence: `P_(k) ≤ (k / (m c(m))) α` with `c(m) = Σ_{i=1..m} 1/i`. FWER = P(at least one false rejection); FDR = expected share of false rejections among rejections; FDR control has more power but permits more type I errors — [Wikipedia, False discovery rate](https://en.wikipedia.org/wiki/False_discovery_rate).
- Example of use in an LLM evaluation: Holm correction across 20 models, separately per effect — [arXiv 2605.28700](https://arxiv.org/html/2605.28700).
- Winner's curse in tuning: if benchmark items are reused during prompt/program search, the winning configuration's score "may not reflect" performance on fresh data; winner-based reporting "can be optimistic" and can change deployment conclusions. The proposed protocol (SIREN) freezes the post-search shortlist, separates the selection split from the held-out evaluation split, repeats the split, and uses an item-level bootstrap for intervals (NeurIPS 2026) — [Correcting the Winner's Curse in Adaptive Benchmarking, arXiv 2605.05973](https://arxiv.org/abs/2605.05973).
- Measured size in self-improvement loops (keep a change if it scores better on a small set): with 16 selection items the selection-set score exceeded held-out accuracy by 13 to 20 points; with 256 items by 1 to 5 points. Re-scoring the starting and current versions on 64 items never used for selection removes the average bias, though single estimates remain off by about 6 points. Conclusion: "Self-improvement studies should report held-out gains with their uncertainty" — [The Winner's Curse in LLM Self-Improvement Loops, arXiv 2610.09239](https://arxiv.org/abs/2610.09239).
- Selective reporting at leaderboard scale: one provider privately tested 27 model variants before a release and published the best; choosing which score to disclose biases the ranking — [The Leaderboard Illusion, arXiv 2504.20879](https://arxiv.org/abs/2504.20879).
- "Many agent benchmarks have inadequate holdout sets"; the authors call for held-out evaluation to prevent overfitting and shortcuts — [AI Agents That Matter, arXiv 2407.01502](https://arxiv.org/abs/2407.01502).
- Benchmarks themselves keep private held-out items for this reason: HLE — [arXiv 2501.14249 HTML](https://arxiv.org/html/2501.14249); FrontierMath — [Epoch AI](https://epoch.ai/benchmarks/frontiermath).
- When ranking many models, simultaneous (multiplicity-corrected) intervals are wider than per-model ones; one large leaderboard reports both because the correction is conservative — [Chatbot Arena, arXiv 2403.04132 HTML](https://arxiv.org/html/2403.04132).

### Inferences
- Size of the curse (my simulation of the expected maximum of K independent standard normal draws): 0.85 standard errors for K = 3, 1.16 for K = 5, 1.54 for K = 10, 1.87 for K = 20, 2.25 for K = 50. With a paired standard error of about 1.5-2 points (n ≈ 500), the best of 10 variants that are all truly equal to the base will look about 2.3-3.1 points better. Variants of one model are positively correlated, which makes the real inflation somewhat smaller than this independent-draw figure.
- Protocol for this project:
  1. Before any tuning, split each large set into a development half and a confirmation half, stratified by difficulty and source. Never look at confirmation items during development.
  2. Use the development half freely to choose prompts, adapters, distillation settings.
  3. Freeze a short list (ideally 1-3 variants) and the primary metric in writing.
  4. Run the confirmation half once. Report that number with its paired interval against the base.
  5. If several frozen variants are compared against the base, apply Holm across those comparisons. For wide exploratory sweeps on the development half, use Benjamini-Hochberg and label the results exploratory.
- Splitting halves the items available for confirmation, so the power tables in Q7 must be read against the confirmation-half size.
- A fresh monthly set released after the variants are frozen (Part 1, Tier C) is a natural second confirmation that cannot have been tuned on.
- Number of comparisons m grows quickly: 6 variants x 4 benchmarks x 2 metrics is 48 tests; at α = 0.05 about 2.4 false positives are expected with no real effects.

### Gaps
- The SIREN paper's quantitative estimate of optimism was not on its abstract page.
- I did not open a source for many-to-one procedures designed for "several variants versus one control" (Dunnett-type); Holm is the cited fallback.
- The "Leaderboard Illusion" estimate of the score inflation from best-of-N disclosure was not on the abstract page.

---

## Part 2, Q9: Run-to-run variance — temperature, seeds, provider nondeterminism, repeated runs, variance decomposition

### Takeaway
Total variance of a benchmark mean splits into item (data) variance and within-item sampling (prediction) variance; the second is usually the larger and is reduced by averaging K samples per item, not by lowering temperature. Even "deterministic" settings vary between runs, so every reported number should be a mean over repeated runs with an interval computed over items.

### Cited Findings
- Decomposition: `Var(μ_hat) = ( Var(x) + E[σ_i^2] ) / n`, where x_i is item i's expected score and σ_i^2 its sampling variance. With K samples per item the second term becomes `E[σ_i^2]/K`. Illustration (item difficulty uniform on [0, 1], 0/1 scores): Var(x) = 1/12, E[σ_i^2] = 1/6, so `Var(μ_hat | K) = Var(μ_hat | K = 1) × (1 + 2/K)/3`; variance falls by 1/3 at K = 2, 1/2 at K = 4, 5/9 at K = 6, with a ceiling of 2/3 — [arXiv 2411.00640](https://arxiv.org/html/2411.00640).
- Using next-token probabilities instead of sampled answers removes the sampling term entirely where that is possible (no chain of thought) — [arXiv 2411.00640](https://arxiv.org/html/2411.00640).
- Do not lower temperature to reduce variance: in the worked examples moving from T = 1 to T = 0 tripled or quintupled the between-item variance and shifted the mean — [arXiv 2411.00640](https://arxiv.org/html/2411.00640).
- Law of total variance form: `Var_{x,ε}[A] = Var_x[E_ε[A]] + E_x[Var_ε[A]]` (data noise + prediction noise). Empirically the prediction noise typically exceeds the data noise (on MATH500 the data SE is typically less than half the prediction SE); at temperatures of about 0.7-1 prediction noise dominates, at low temperature data noise can dominate while total noise stays similar. Use the 1/(K − 1) small-sample correction when estimating the components. Caveat: averaging misleads if the target metric is itself a vote. Eval builders should release question-level results with multiple predictions per question — [Measuring all the noises of LLM Evals, arXiv 2512.21326](https://arxiv.org/html/2512.21326v2).
- Nondeterminism under "deterministic" settings: five LLMs, eight tasks, 10 runs each; accuracy varied up to 15% across runs; no model gave repeatable accuracy on all tasks or identical outputs consistently — [arXiv 2408.04667](https://arxiv.org/abs/2408.04667).
- Greedy decoding versus sampling: greedy generally scores higher than sampling on most tasks; evaluations should account for non-determinism instead of relying on a single output per example — [Evaluation of LLMs Should Not Ignore Non-Determinism, arXiv 2407.10457](https://arxiv.org/abs/2407.10457).
- Training-seed variance and benchmark design: seed variance across initialisations is measurable on standard benchmarks; recasting multiple-choice tasks as completion tasks can reduce variance for models around 7B parameters; item analysis and item response theory "struggle to meaningfully reduce variance" — [Quantifying Variance in Evaluation Benchmarks, arXiv 2406.10229](https://arxiv.org/abs/2406.10229).
- Numbers of repeated runs used in practice: 4 per problem with the provider's recommended hyperparameters and no tuning (MathArena) — [MathArena HTML v3](https://arxiv.org/html/2505.23281v3); 5 trials on fresh variation snapshots (Putnam-AXIOM) — [Putnam-AXIOM HTML](https://arxiv.org/html/2508.08292); 3 samples (SOOHAK) — [SOOHAK](https://arxiv.org/html/2605.09063v3); 5 judge runs with median (ProofBench) — [arXiv 2510.13888](https://arxiv.org/html/2510.13888v2); 10 runs for a repeatability study — [arXiv 2408.04667](https://arxiv.org/abs/2408.04667).
- Tooling: resampling each question and averaging is done with the `epochs` parameter in Inspect — [Anthropic, A statistical approach to model evaluations](https://www.anthropic.com/research/statistical-approach-to-model-evals); metrics can receive per-epoch ("unreduced") or per-sample ("reduced") scores — [Inspect scorer reference](https://inspect.aisi.org.uk/reference/inspect_ai.scorer.html).
- Serving-stack effects exist: the noise study lists outliers tied to a specific inference server — [arXiv 2512.21326](https://arxiv.org/html/2512.21326v2). The base model ships in BF16 and NVFP4 numerics and 49 community quantisations — [Hugging Face model card](https://huggingface.co/thinkingmachines/inkling).

### Inferences
- Estimating the two components from K samples on n items with 0/1 scores (standard one-way random-effects estimators, consistent with the 1/(K − 1) correction cited above; my formulation):
```
s_bar_i = mean of the K scores for item i
σ_pred^2 (prediction) = mean over i of [ K/(K-1) * s_bar_i (1 - s_bar_i) ]
σ_data^2 (item)       = Var_i(s_bar_i) - σ_pred^2 / K
Var(mean score)        = ( σ_data^2 + σ_pred^2 / K ) / n
```
- How many runs (my calculation): with r = σ_pred^2 / σ_data^2, the variance of the mean is proportional to 1 + r/K. The sources put r at about 2 (the uniform-difficulty illustration) to above 4 (MATH500, where the data SE is under half the prediction SE, so the variance ratio exceeds 4). For r = 2: K = 4 cuts variance by 50%, K = 8 by 58%, ceiling 67%. For r = 4: K = 4 cuts it by 60%, K = 8 by 70%, K = 16 by 75%, ceiling 80%. K = 4 is a reasonable default; K = 8-16 for a small fixed set where n cannot be increased.
- With a fixed compute budget n × K, more items beats more samples whenever more valid items are available, because items reduce both terms. Repeats are the tool for small fixed sets.
- Reporting: mean over the K runs, with a standard error computed over the n item means (not over n × K rows). State temperature, top-p, seed policy, reasoning-effort setting, quantisation, serving software and hardware.
- For a comparison of variants: same items, same sampling settings, same numerics build and serving stack for all variants; if seeds can be fixed on self-hosted weights, use the same seed list across variants so runs are paired at the run level too.
- Majority-vote accuracy is a different metric from mean accuracy; report it separately rather than as a variance-reduction step.

### Gaps
- No published measurement of Inkling's run-to-run variance, or of the effect of NVFP4 versus BF16 on its scores, was found.
- The recommended temperature and top-p for Inkling are not on the model card.
- The detailed spread figures of the greedy-versus-sampling paper were not on its abstract page.

---

## Part 2, Q10: Ranking and aggregation — Elo, Bradley-Terry, item response theory, small informative subsets, win rates, effect sizes, cross-benchmark aggregation

### Takeaway
For a handful of variants scored on the same items, paired differences against the base are sufficient and simpler than any rating model; Bradley-Terry/Elo is for pairwise-preference data (for example a judge comparing two proofs), and item response theory is for imputing missing results or building small subsets but needs a large pool of previously evaluated models. Aggregate across benchmarks with an explicit rule (per-benchmark results first; equal weight per benchmark or mean win rate for a headline), since plain averaging lets one large or easy benchmark dominate.

### Cited Findings
- Bradley-Terry: `P(i beats j) = p_i / (p_i + p_j)`; with p_i = exp(β_i), `P(i beats j) = 1 / (1 + exp(β_j − β_i))` and `logit P(i beats j) = β_i − β_j` (a logistic regression). Iterative maximum-likelihood update with w_ij = number of times i beat j: `p_i' = [ Σ_j w_ij p_j/(p_i + p_j) ] / [ Σ_j w_ji/(p_i + p_j) ]`. Elo is the same model with base 10 and scale 400: `P(i beats j) = 1 / (1 + 10^((R_j − R_i)/400))` — [Wikipedia, Bradley-Terry model](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model).
- At scale: coefficients are fitted by logistic regression with inverse-probability weights for non-uniform pair sampling; intervals come from the pivot bootstrap or sandwich (robust) standard errors (the authors chose sandwich); a model is ranked above another only when their intervals separate, `R_m = 1 + Σ_{m'} 1{ inf C_{m'} > sup C_m }` — [Chatbot Arena, arXiv 2403.04132 HTML](https://arxiv.org/html/2403.04132).
- Item response theory: 3PL `p_i(θ) = c_i + (1 − c_i) / (1 + exp(−a_i(θ − b_i)))` with a = discrimination, b = difficulty, c = guessing; 2PL sets c = 0; 1PL shares one discrimination. Item information (2PL) `I_i(θ) = a_i^2 p_i(θ)(1 − p_i(θ))`; test information is the sum over items; `SE(θ) = 1/sqrt(I(θ))`. Assumptions: one latent trait, local independence — [Wikipedia, Item response theory](https://en.wikipedia.org/wiki/Item_response_theory).
- tinyBenchmarks: a multidimensional 2PL model `P(Y = 1) = 1 / (1 + exp(−α_i^T θ_l + β_i))`; items chosen by stratified sampling, clustering on correctness patterns ("anchor points"), or clustering on IRT parameters; about 100 curated examples per scenario estimate performance within roughly 2% average error on MMLU, the Open LLM Leaderboard, HELM and AlpacaEval 2.0; caveats are distribution shift, specialised models and extrapolation as capabilities rise, so item parameters need periodic refitting (ICML 2024) — [arXiv 2402.14992](https://arxiv.org/abs/2402.14992); [HTML](https://arxiv.org/html/2402.14992).
- metabench: from six benchmarks (28,632 items) and more than 5,000 LLMs, a subset under 3% of the original size reconstructs each benchmark's score with about 1.24% RMSE and the total with 0.58% RMSE; a single common factor correlates r = 0.94 (Spearman) with the total score (ICLR 2025) — [arXiv 2407.12844](https://arxiv.org/abs/2407.12844).
- Fluid Benchmarking: IRT plus adaptive item selection (as in computerised adaptive testing) gives "higher validity and less variance with fifty times fewer items" on MMLU (COLM 2025) — [arXiv 2509.11106](https://arxiv.org/abs/2509.11106).
- A dissenting result: item analysis and IRT "struggle to meaningfully reduce variance" — [arXiv 2406.10229](https://arxiv.org/abs/2406.10229).
- IRT in live use: MathArena's "expected performance" averages normalised scores with each question weighted equally, fills missing results with a two-parameter IRT model, and derives intervals by simulating binary outcomes from the fitted means and refitting; a model needs at least 42 answered questions to appear — [matharena.ai](https://matharena.ai/). The earlier paper instead weighted each competition equally regardless of problem count and used paired permutation tests for rank intervals — [MathArena HTML v3](https://arxiv.org/html/2505.23281v3).
- Aggregation rules: on BIG-Bench Hard (24 tasks, 4,507 models) mean win rate was the most robust to benchmark-specific tuning (median robustness 22 of 24 tasks) versus the arithmetic mean (13), median (12) and pairwise majority (12) (NeurIPS 2026) — [How Hard Is It to Rig a Benchmark?, arXiv 2605.23628](https://arxiv.org/abs/2605.23628).
- Aggregate rankings are fragile to design choices: removing a single low-ranked model can change which model leads; a correct ranking can be recovered from a fraction of the examples, often cutting computation by 100x or more (NAACL) — [Efficient Benchmarking of Language Models, arXiv 2308.11696](https://arxiv.org/abs/2308.11696).
- Combining evidence across evals: `z_bar = Σ_i w_i z_i / (Σ_i w_i^2)^(1/2)`, with equal weights as the recommended baseline — [arXiv 2512.21326](https://arxiv.org/html/2512.21326v2).
- Effect size for two proportions, Cohen's h: `h = 2 arcsin(sqrt(p_1)) − 2 arcsin(sqrt(p_2))`; conventions 0.2 small, 0.5 medium, 0.8 large, which Cohen advised replacing with field-specific values where possible — [Wikipedia, Cohen's h](https://en.wikipedia.org/wiki/Cohen%27s_h).

### Inferences
- For this project (one base model, a few variants, same items): report per-benchmark paired differences against the base with intervals. A rating model adds nothing and hides the item-level pairing.
- Where Bradley-Terry does help: if proofs or free-form solutions are judged by pairwise preference (judge sees two anonymised solutions and picks the better), fit Bradley-Terry by logistic regression and bootstrap over problems for intervals.
- IRT is not fittable from this project's own data: the published small-subset methods relied on hundreds to thousands of previously evaluated models. Options are to reuse published item parameters where they exist, or simply to stratify by the benchmark's own difficulty labels (Omni-MATH and HARP provide them). A subset tuned on older general models may be mis-calibrated for a fine-tuned or distilled variant (the "specialised models" caveat).
- Cohen's h puts gains at different baselines on one scale (my calculations): 70% → 75% is h = 0.112; 90% → 95% is h = 0.192; 50% → 55% is h = 0.100. A 5-point gain near the ceiling is a larger effect than the same gain mid-range.
- Aggregation recipe that avoids one benchmark dominating (my recommendation): (1) show every benchmark separately; (2) for a headline, average per-benchmark differences with equal weight per benchmark, with standard error `sqrt(Σ SE_b^2)/B` for B independent benchmarks; or combine paired z-scores with the cited formula; (3) never pool raw items across benchmarks unless the larger benchmark is meant to count more; (4) mean win rate is robust but depends on which models are in the pool, so it suits leaderboards more than a base-versus-variant study.
- Rank claims need intervals too: say "variant A ranks above B" only when the paired interval for A − B excludes zero after the multiple-comparison correction of Q8.

### Gaps
- No pre-fitted IRT item parameters for the math sets recommended in Part 1 were found.
- Treatment of ties in Bradley-Terry was not on the page read.
- Sources on geometric-mean or normalised-score aggregation for LLM leaderboards were only seen as search snippets and are not cited.

---

## Part 2, Q11: Efficiency-aware scoring — the mathematics only

### Takeaway
Report accuracy together with what it cost: accuracy at a fixed token or cost cap, the accuracy-versus-budget curve (and its area), and the cost-accuracy Pareto frontier. For "any of k attempts" use the unbiased pass@k estimator, not 1 − (1 − p)^k. (Token and time efficiency metrics in general belong to the other researcher.)

### Cited Findings
- pass@k: generate n ≥ k samples per problem, count the c correct ones, and estimate `pass@k = E_problems[ 1 − C(n − c, k) / C(n, k) ]`. The naive `1 − (1 − p_hat)^k` "results in a consistent underestimate". The source used n = 200, k ≤ 100. Numerically stable form: `if n − c < k: return 1.0; else 1.0 − prod(1.0 − k / arange(n − c + 1, n + 1))` — [Codex paper, via ar5iv 2107.03374](https://ar5iv.labs.arxiv.org/html/2107.03374).
- Inspect implements `pass_at(k)` with that estimator and `pass_k` (all k attempts succeed) as `C(correct, k) / C(total, k)` — [Inspect scorer reference](https://inspect.aisi.org.uk/reference/inspect_ai.scorer.html).
- Cost alongside accuracy in a live math leaderboard: average cost of a single run on one problem in USD, with symmetric bootstrap intervals on cost and a log-linear fit for missing costs — [matharena.ai](https://matharena.ai/).
- Joint optimisation: evaluating on accuracy alone is misleading; cost and accuracy should be optimised jointly, and model developers and downstream developers need different benchmarks — [AI Agents That Matter, arXiv 2407.01502](https://arxiv.org/abs/2407.01502).
- A combined score in the literature: the "Overthinking Score", a harmonic mean of accuracy and token efficiency; accuracy collapsed by up to about 36% under token limits — [arXiv 2507.04023](https://arxiv.org/abs/2507.04023).
- Budget curve example: problems solved at 50k / 200k / 1M / 4M tokens per attempt = 44 / 244 / 493 / 587 of 672, with cost about $4 per problem at the top setting — [Leanstral 1.5 announcement](https://mistral.ai/news/leanstral-1-5/).
- Fixed-budget design: 1,000,000-token hard limit, forced answer at 660,000 — [Epoch AI FrontierMath page](https://epoch.ai/benchmarks/frontiermath).
- Higher effort can buy little: marginal accuracy gain for substantially more reasoning tokens on every problem — [arXiv 2502.15631](https://arxiv.org/abs/2502.15631).
- A size-versus-score "efficiency frontier" (best score at a given parameter count or smaller) is published by one aggregator — [llmrun.dev](https://llmrun.dev/benchmark/frontiermath-tier-4).

### Inferences
Definitions to use (standard constructions, stated here in my words):
```
Accuracy at budget B:      acc(B) = (1/n) Σ_i 1[ item i answered correctly using ≤ B tokens ]
                           (a run that exceeds B counts as wrong)
Area under the curve:      AUC = ∫ acc(b) d(log b) / ( log B_max − log B_min ), trapezoid rule over the
                           budgets actually run; log scale because budgets span orders of magnitude
Cost per solved problem:   total cost of all runs / number of problems solved
Pareto frontier:           variant V is dominated if another variant has accuracy ≥ V's and cost ≤ V's,
                           with at least one strict; report the non-dominated set
```
- All of these inherit the uncertainty of the accuracy they are built from: compute them inside a paired bootstrap over items so that "variant A dominates B" carries an interval.
- pass@k worked example (my calculation): n = 10 samples, c = 2 correct, k = 5. Unbiased: 1 − C(8,5)/C(10,5) = 1 − 56/252 = 0.778. Naive: 1 − 0.8^5 = 0.672.
- A single harmonic-mean score hides the trade-off; prefer the curve or the frontier, and use one number only when a decision rule needs it.
- Self-distilled variants are the case where this matters most: a distilled model that is 2 points less accurate at one fifth of the tokens can sit on the frontier while losing on accuracy alone.

### Gaps
- No standard, named "area under the accuracy-versus-cost curve" metric with an agreed budget range was found in the sources opened; the definition above is a construction, not a citation.
- The exact formula of the Overthinking Score was not on the abstract page.

---

## Part 2, Q12: Agreement and judge reliability

### Takeaway
An LLM judge is a measuring instrument with its own error; validate it against human labels with a chance-corrected statistic (Cohen's kappa for two raters, weighted kappa for graded scores, Krippendorff's alpha for several raters or missing labels), estimate its sensitivity and specificity, and correct the judged accuracy. Uncorrected judge scores are biased upward for proofs and can create false "significant" differences.

### Cited Findings
- Cohen's kappa: `κ = (p_o − p_e) / (1 − p_e)`, with p_o the observed agreement and `p_e = (1/N^2) Σ_k O_{k,·} O_{·,k}` the agreement expected from the two raters' marginals. Weighted kappa: `κ_w = 1 − ( Σ_ij W_ij O~_ij ) / ( Σ_ij W_ij E~_ij )` with linear weights `W_ij = |i − j|` or quadratic `W_ij = (i − j)^2`. Landis-Koch labels (0.41-0.60 moderate, 0.61-0.80 substantial, 0.81-1 almost perfect) are "by no means universally accepted". Kappa depends on prevalence, on rater bias, and on the number of categories — [Wikipedia, Cohen's kappa](https://en.wikipedia.org/wiki/Cohen%27s_kappa).
- Krippendorff's alpha: `α = 1 − D_o / D_e` (observed over expected disagreement); works for any number of raters, missing data, and nominal, ordinal, interval or ratio scales; common practice treats α ≥ 0.800 as reliable, 0.667-0.800 as grounds for tentative conclusions only, and discards below 0.667 — [Wikipedia, Krippendorff's alpha](https://en.wikipedia.org/wiki/Krippendorff%27s_alpha).
- Judge bias correction: `θ_hat = (p_hat + q0_hat − 1) / (q0_hat + q1_hat − 1)` (q1 sensitivity, q0 specificity, need q0 + q1 > 1). Asymptotic variance with test size n and human-labelled calibration counts m0 (truly incorrect) and m1 (truly correct): `Var(θ_hat) = [ p_hat(1−p_hat)/n + (1−θ_hat)^2 q0_hat(1−q0_hat)/m0 + θ_hat^2 q1_hat(1−q1_hat)/m1 ] / (q0_hat + q1_hat − 1)^2`. As n grows only the calibration set limits precision; for a judged rate of 0.3 an interval shorter than 0.1 needs about 200 calibration examples. Allocation: `m0 ≈ (1/p − 1) sqrt(κ) m1` with `κ = (1 − q0)/(1 − q1)` — [How to Correctly Report LLM-as-a-Judge Evaluations, arXiv 2511.21140](https://arxiv.org/html/2511.21140).
- Raw judge scores inflate false positives in hypothesis tests, worst at "almost perfect" agreement; prediction-powered inference with a small human-labelled set corrects nine tests including rank-based ones; a judge validated at "substantial agreement" would have produced a spurious finding in the paper's demonstration — [evalstats, arXiv 2609.35815](https://arxiv.org/abs/2609.35815).
- Measured judge biases in math: upward bias of +0.924 on a 0-7 scale without a reference solution, and self-preference for the judge's own model family — [ProofBench](https://arxiv.org/html/2510.13888v2); leniency from 72% to 90% pass rates against a human 67.7% — [QEDBench](https://arxiv.org/html/2602.20629v1); "considerable room for improvement" for 20 graders on olympiad proofs, evaluated with quadratic weighted kappa — [arXiv 2610.36767](https://arxiv.org/abs/2610.36767).
- Human-level reference points: two expert graders agree within one point on 87.5% of proofs — [ProofBench](https://arxiv.org/html/2510.13888v2); two LLM auditors of "is this clause irrelevant" agreed at only kappa = 0.32 — [LessWrong re-test](https://www.lesswrong.com/posts/Ze4C99Dasj74YKCFh/revisiting-gsm-symbolic-do-2026-frontier-models-still-fail).
- For final answers judges are far more reliable: 98% agreement with humans on a 100-item check — [Omni-MATH HTML](https://arxiv.org/html/2410.07985).
- Panel grading in tooling: `model_graded_qa` accepts a list of grader models; the default reducer is "majority" (more than half must agree or the sample is left unscored); if no grader model is set the evaluated model may grade itself — [Inspect scorer reference](https://inspect.aisi.org.uk/reference/inspect_ai.scorer.html).
- Cross-checking design: rule-based parser and LLM judge run independently, humans resolve disagreements — [MathArena HTML v3](https://arxiv.org/html/2505.23281v3).

### Inferences
- Judge validation protocol for this project: (1) draw 100-200 items stratified by judge verdict and by variant; (2) have a person grade them blind to the judge and to which variant produced the answer; (3) report raw agreement, kappa (quadratic-weighted for graded proofs), sensitivity and specificity; (4) apply the correction formula and propagate the calibration uncertainty into the interval.
- Differential bias check: estimate sensitivity and specificity separately for each variant. A fine-tune changes writing style, and a judge that favours one style will manufacture a difference. If the per-variant error rates differ, correct each variant with its own rates.
- Worked correction (my calculation): judged accuracy 0.80, judge sensitivity 0.95, specificity 0.85 → θ_hat = (0.80 + 0.85 − 1)/(0.85 + 0.95 − 1) = 0.8125. With sensitivity 0.9, specificity 0.7 and true accuracy 0.5, the judge would report 0.60 (the source's setting, arithmetic mine).
- High raw agreement is not enough when almost everything is correct or almost everything is wrong; kappa exposes that, but kappa itself falls with extreme prevalence, so report the 2x2 table as well.
- Always set the grader model explicitly and choose one from a different family than the model under test.

### Gaps
- Absolute quadratic-weighted-kappa values for current judges on olympiad proofs were not on the abstract page of the Oct 2026 study.
- evalstats' full procedure (which correction for which test, minimum calibration-set size) was not on its abstract page.
- No study was found of judge bias specifically between a base model and its own fine-tuned or distilled variants.

---

## Part 2, Q13: Guidance documents and checklists for rigorous evaluation reporting

### Takeaway
The guidance converges on one checklist: report uncertainty, cluster where items are related, pair comparisons, plan sample size by power analysis, repeat runs, hold out data, validate judges, analyse errors, and state what the benchmark is supposed to measure. The Inspect framework implements most of the mechanics.

### Cited Findings
- Five recommendations: (1) compute standard errors of the mean with the central limit theorem; (2) cluster standard errors when questions come in related groups; (3) reduce variance by resampling answers and by using next-token probabilities; (4) analyse question-level paired differences when comparing two models; (5) use power analysis to decide whether an eval can test the hypothesis of interest — [Adding Error Bars to Evals, arXiv 2411.00640](https://arxiv.org/html/2411.00640); [Anthropic summary](https://www.anthropic.com/research/statistical-approach-to-model-evals).
- Inspect (UK AI Security Institute): built-in scorers `includes`, `match`, `pattern`, `answer`, `exact`, `f1`, `choice`, `math`, `model_graded_qa`, `model_graded_fact`; most report `accuracy` and `stderr` by default — [Inspect scorers](https://inspect.aisi.org.uk/scorers.html); metrics `stderr(cluster=)`, `bootstrap_stderr(num_samples=1000)`, `mean`, `std`, `grouped`; reducers for repeated epochs; multi-model grading with majority vote; `multi_scorer` — [Inspect scorer reference](https://inspect.aisi.org.uk/reference/inspect_ai.scorer.html).
- Non-determinism: do not rely on a single output per example — [arXiv 2407.10457](https://arxiv.org/abs/2407.10457); settings believed deterministic are not, and agreement-rate metrics TARr@N / TARa@N quantify it — [arXiv 2408.04667](https://arxiv.org/abs/2408.04667).
- BetterBench: 46 best-practice criteria across the benchmark lifecycle applied to 24 benchmarks; most do not report statistical significance and are hard to replicate; checklist site at betterbench.stanford.edu (NeurIPS 2024 spotlight) — [arXiv 2411.12990](https://arxiv.org/abs/2411.12990).
- Construct validity: review of 445 LLM benchmarks by 29 experts (NeurIPS 2025 D&B). Eight recommendations: "Define the phenomenon"; "Measure the phenomenon and only the phenomenon"; "Construct a representative dataset for the task"; "Acknowledge limitations of reusing datasets"; "Prepare for contamination"; "Use statistical methods to compare models"; "Conduct an error analysis"; "Justify construct validity". Findings: 47.8% of phenomenon definitions are contested; 27.0% use convenience sampling; 38.2% reuse existing benchmarks or human exams; 81.3% use exact matching at least partly; 17.1% use an LLM judge; 16.0% use uncertainty estimates or statistical tests — [Measuring what Matters, arXiv 2511.04703](https://arxiv.org/abs/2511.04703); [HTML](https://arxiv.org/html/2511.04703).
- Small samples: do not use CLT intervals below a few hundred items — [arXiv 2503.01747](https://arxiv.org/abs/2503.01747); calibrated methods and judge corrections for N < 100 — [arXiv 2609.35815](https://arxiv.org/abs/2609.35815).
- Noise accounting: report paired standard errors, separate prediction and data noise, release question-level results with repeated predictions — [arXiv 2512.21326](https://arxiv.org/html/2512.21326v2).
- Power: under-powered comparisons are common and exaggerate effects; plan power in advance — [arXiv 2010.06595](https://arxiv.org/abs/2010.06595).
- Selection and holdouts: separate selection from held-out evaluation — [arXiv 2605.05973](https://arxiv.org/abs/2605.05973); report held-out gains with uncertainty — [arXiv 2610.09239](https://arxiv.org/abs/2610.09239); adequate holdout sets and cost reporting — [arXiv 2407.01502](https://arxiv.org/abs/2407.01502).
- Statistical rigour for claims about reasoning: "statistical validation not as an optional refinement, but as a prerequisite for credible claims" — [arXiv 2605.28700](https://arxiv.org/html/2605.28700).
- Benchmark hygiene from maintainers: reproduce provider-reported results before publishing, retire saturated sets, deprecate old models — [MathArena 2026 paper](https://arxiv.org/html/2605.00674v2); publish corrections and version the benchmark (v2 after errors in 42% of problems) — [Epoch AI FrontierMath page](https://epoch.ai/benchmarks/frontiermath).

### Inferences
Reporting checklist for the Inkling experiments (my consolidation of the sources above):
1. State the question each benchmark answers and why it is a valid measure of it (construct).
2. For every score: n, number of samples per item, mean, standard error or 95% interval, and the interval method (CLT, Wilson, clustered, bootstrap).
3. For every comparison: same items, paired difference, its standard error and interval, the discordant counts b and c, the correlation of item scores, the test used and its p-value.
4. Before running: the smallest gain worth detecting and the power calculation that justifies n and K.
5. Multiple comparisons: how many variants and metrics were tried, the correction used, and which results are confirmatory versus exploratory.
6. Selection: which items were used for tuning and which were held out; the held-out result for the chosen variant.
7. Run settings: temperature, top-p, reasoning effort, token cap, seeds, numerics/quantisation build, serving software, hardware, date.
8. Grading: extraction method, equivalence checker and version, extraction-failure and truncation rates per variant, judge model and prompt, judge validation numbers (agreement, kappa, sensitivity, specificity), and any correction applied.
9. Contamination: release dates of test items relative to the base model's release and to the fine-tuning data; an explicit overlap check of fine-tuning data against test items.
10. Robustness and reliability: original-versus-perturbed gap, behaviour on ill-posed items, all-of-K and agreement rates.
11. Error analysis: a coded sample of failures per variant.
12. Cost: tokens and cost per item alongside accuracy; accuracy at a fixed budget.
13. Release item-level results (per item, per sample, per variant) so others can recompute everything.

### Gaps
- BetterBench's individual 46 criteria and lifecycle stage names were not on the abstract page.
- Inspect's dedicated pages on metrics, epochs and model grading could not be located by URL; details above come from the scorers page and the API reference.
- I found no single 2026 document that consolidates statistical reporting standards for LLM evaluation; the checklist above is assembled from separate sources.
