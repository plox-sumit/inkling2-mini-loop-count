# Weight-level and activation-level methods to improve a large open-weights MoE model without full retraining (state as of 24 November 2026)

Reading notes for the report writer:

- All sources below were opened on 24 Nov 2026. Where only the arXiv abstract was read, the line says "(abstract)". Where the full HTML paper was read, it says "(full text)".
- "Vendor-reported" means the numbers come from the company that sells the product or hardware and were not independently replicated in anything I found.
- Facts about the target model that I could confirm from the model cards: Inkling is 975B total / 41B active, 66 layers, 256 routed experts per layer with top-6 routing plus 2 shared experts, Apache-2.0, shipped in BF16 and NVFP4 — [Inkling model card](https://huggingface.co/thinkingmachines/Inkling). Inkling-Small is 276B total / 12B active, 42 layers, same 256 / top-6 / 2-shared layout — [Inkling-Small model card](https://huggingface.co/thinkingmachines/Inkling-Small). So the "reported, unverified" sizes in the brief match the model cards. Small mismatch: the Hugging Face safetensors metadata shows 952B and 266B — same two cards.
- The model was already post-trained with supervised fine-tuning on synthetic data from open-weight teachers, then RL with more than 30M rollouts (release claim, repeated by an independent architecture write-up) — [Raschka, Inkling architecture and benchmark notes](https://www.sebastianraschka.com/blog/2026/inkling-architecture-benchmark-notes.html).
- Reported scores at release: AIME 2026 97.1%, SWE-bench Verified 77.6%, SWE-bench Pro (public) 54.3%, Terminal-Bench 2.1 63.8, HLE (text only) 29.7% — [Inkling model card](https://huggingface.co/thinkingmachines/Inkling). The Inkling-Small card lists AIME 2026 95.5%, SWE-bench Verified 80.2%, SWE-bench Pro 55.9%, Terminal-Bench 2.1 64.7% — [Inkling-Small model card](https://huggingface.co/thinkingmachines/Inkling-Small). The smaller model is listed higher on three coding rows; I could not reconcile this and it should be checked before anyone relies on it.

## 1. Parameter-efficient fine-tuning: LoRA and its variants, target modules, and LoRA on MoE models

### Takeaway
Plain LoRA with a tuned learning rate, applied to all linear layers including the MoE expert MLPs, is the reliable choice; two independent 2026 studies find the named variants (DoRA, PiSSA, MiLoRA and others) land within about 1-2% of tuned vanilla LoRA, and three sources agree that attention-only LoRA is clearly worse. I found no published task-accuracy result for LoRA on any MoE model above 100B parameters: the tooling exists at that scale (Tinker, PEFT, vLLM, NVIDIA NeMo), but measured gains are only published for models of 30B and below.

### Cited Findings

Variants versus plain LoRA
- With the learning rate tuned per method, vanilla LoRA, PiSSA, MiLoRA, Init[AB] and DoRA reach the same peak within small margins: spread of 0.52% on Gemma-3-1B math, 0.43% (math) and 1.75% (code) on Llama-2-7B; on Qwen3-0.6B LoRA leads DoRA by 0.15%. Tasks: MetaMathQA to GSM8K/MATH, CodeFeedback to HumanEval/MBPP. Models only up to 7B. PiSSA needs a learning rate about 10x lower than LoRA. Rank-dependent reversals exist: PiSSA is up to 1.67% behind at r <= 32 and slightly ahead at r = 128-256; DoRA gains up to about 1.1% at r = 8 on math only — [Learning Rate Matters: Vanilla LoRA May Suffice, arXiv:2602.04998 (full text, v1)](https://arxiv.org/html/2602.04998v1). Note: v1 compares four variants; a conference listing mentions more, which I did not verify.
- A second 2026 paper argues batch size is a hidden confound in LoRA-variant comparisons and that properly tuned vanilla LoRA "often matches" complex variants — [Beware of the Batch Size, arXiv:2602.09492 (abstract)](https://arxiv.org/abs/2602.09492).
- Origin claims, for reference. DoRA: splits weights into magnitude and direction, claims to "consistently outperform" LoRA on LLaMA/LLaVA/VL-BART with no extra inference overhead once merged — [arXiv:2402.09353 (abstract)](https://arxiv.org/abs/2402.09353). LoRA+: different learning rates for A and B, claims 1-2% accuracy and up to 2x speed — [arXiv:2402.12354 (abstract)](https://arxiv.org/abs/2402.12354). VeRA: shared random matrices plus trained scaling vectors, claims the same accuracy as LoRA with far fewer parameters (parity, not improvement), shown on 7B and 13B models — [arXiv:2310.11454 (abstract)](https://arxiv.org/abs/2310.11454). AdaLoRA: adaptive rank allocation, gains mainly in low-budget settings — [arXiv:2303.10512 (abstract)](https://arxiv.org/abs/2303.10512). QLoRA: LoRA on a 4-bit NF4 base, claims to preserve 16-bit fine-tuning performance and to fine-tune a 65B model on one 48 GB GPU — [arXiv:2305.14314 (abstract)](https://arxiv.org/abs/2305.14314).
- The PEFT library documents rsLoRA (scaling alpha/sqrt(r), "stabilizes adapters" at high rank), PiSSA, OLoRA, EVA, CorDA, LoftQ, LoRA-FA, DoRA (more overhead than LoRA until merged; linear and Conv2D only), Arrow and aLoRA as options; these are the library's descriptions of claimed benefits, not measurements — [Hugging Face PEFT LoRA developer guide](https://huggingface.co/docs/peft/developer_guides/lora).
- The same analysis that produced the 10x learning-rate rule notes LoRA+ and Unsloth-style scaling changes collapse onto a two-dimensional hyperparameter space, i.e. they are re-parametrisations of things a learning-rate sweep already covers — [LoRA Without Regret (Thinking Machines blog)](https://thinkingmachines.ai/blog/lora).

When LoRA matches full fine-tuning, and when it does not
- On small-to-medium instruction and reasoning datasets LoRA matches full fine-tuning; when the dataset exceeds adapter capacity, LoRA learns less efficiently (no hard floor). Optimal LoRA learning rate is about 10x the full fine-tuning rate (fitted multiplier 9.8 over 14 Llama and Qwen models) and nearly rank-independent. LoRA tolerates large batch sizes worse than full fine-tuning, and raising rank does not fix that. Models: Llama 3 and Qwen3 up to 8B dense plus Qwen3-30B-A3B MoE; ranks 1-512; measured with log loss, not sampled evals — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora).
- Rule of thumb from the fine-tuning service: LoRA parameter count should be at least the number of completion tokens in the dataset; default rank 32; keeping the full fine-tuning learning rate is "a common mistake" — [Tinker LoRA primer](https://tinker-docs.thinkingmachines.ai/tinker/lora-primer/).
- Llama-2-7B, code and math: on instruction data LoRA r=256 matches full fine-tuning (HumanEval 0.498 vs 0.497; GSM8K 0.634 vs 0.642), but on 20B-token continued pre-training it stays behind (code 0.224 vs 0.263; math 0.203 vs 0.293). Ranks 16-64 were not enough for code. LoRA is far more learning-rate sensitive than full fine-tuning. LoRA forgets less (code instruction tuning: source-domain score 0.509 vs 0.414). Recommended: alpha = 2r, sweep learning rate 1e-5 to 5e-4 — [LoRA Learns Less and Forgets Less, arXiv:2405.09673 (full text)](https://arxiv.org/html/2405.09673).

Which target modules matter
- Attention-only LoRA "significantly underperforms" MLP-only LoRA, and adding attention on top of MLP gives no further benefit; holds for dense Llama-3.1-8B and for the MoE Qwen3-30B-A3B. Not a parameter-count effect: attention-only rank 256 (0.25B params) loses to MLP-only rank 128 (0.24B) — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora).
- Same finding on Llama-2-7B: attention-only underperforms MLP or all modules, and most of the "all modules" gain comes from MLP — [arXiv:2405.09673 (full text)](https://arxiv.org/html/2405.09673).
- Direct (small) evidence on Inkling-Small itself: a community rank-32 adapter trained on Tinker with 284 examples; the all-linear version (attention + expert MLPs) scored 18/18 on a small agentic check, the attention-only variant 12/18, and the base model 18/18. The adapter is 7.9 GB in F32, about 96% of it in expert MLPs — [deburky/inkling-small-claude-code model card](https://huggingface.co/deburky/inkling-small-claude-code).

How LoRA is applied to MoE models
- Service approach: a separate LoRA per expert, with per-expert rank = total rank divided by the number of active experts (8 for Qwen3 MoE), to keep the LoRA-to-full parameter ratio consistent; "MLP/MoE LoRA essential". How LoRA variants behave on MoE layers is listed as an open question — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora).
- Library approach: PEFT `target_parameters` puts LoRA on the fused 3D expert weight tensors (e.g. `mlp.experts.gate_up_proj`, `mlp.experts.down_proj`); the docs suggest `effective_r = max(1, r // num_experts)` via `rank_pattern`; PEFT materialises the LoRA delta for every expert so merging before serving is recommended; vLLM serves fused-MoE expert LoRA since v0.11.2 — [PEFT LoRA developer guide](https://huggingface.co/docs/peft/developer_guides/lora).
- Unsloth: example targets `q_proj, k_proj, v_proj, o_proj, gate_up_proj, down_proj`; the router is not trained by default ("not a good idea"); bitsandbytes 4-bit QLoRA is not supported for MoE so use BF16 LoRA; gpt-oss-20b fine-tunes in 12.8 GB VRAM and Qwen3-30B-A3B 16-bit LoRA in 63 GB. Supported list: Qwen3 MoE, gpt-oss 20B/120B, GLM 4.5-4.7, DeepSeek V3/R1/V3.1/V3.2. Inkling and Kimi are not on that page — [Unsloth "Faster MoE" docs](https://unsloth.ai/docs/basics/faster-moe).
- Expert-specialised fine-tuning (ESFT), tested on DeepSeek-V2-Lite: train only the experts the task routes to (about 5-15% of experts per layer), freeze everything else. On DeepSeek-V2-Lite: average over 8 specialised tasks 49.4 (ESFT-Token) and 50.2 (ESFT-Gate) vs 44.9 for LoRA r=8 and 51.0 for full fine-tuning; general-ability retention 61.5 / 60.6 vs 59.1 (LoRA) and 58.8 (full) against 62.4 for the untouched model. On math and code specifically the gains are small or negative: MATH 19.6 to 22.6-23.2, GSM8K 55.9 to 64.9-66.0, HumanEval 42.1 to 41.5-43.3, MBPP 44.6 to 41.8-42.6. Only tested on one small model — [ESFT, arXiv:2407.01906 (full text)](https://arxiv.org/html/2407.01906).
- Expert-selective tuning again: fine-tuning only the experts identified as relevant "matches or surpasses" full fine-tuning (context-faithfulness tasks) — [Router Lens / CEFT, arXiv:2508.19594 (abstract)](https://arxiv.org/abs/2508.19594).

Evidence at large scale (above 100B)
- LoRA training is sold on MoE models up to 2.8T total parameters, including Inkling (975B / 41B active), Inkling-Small (276B / 12B), Inkling 2 Small (594B / 17B), Kimi-K2.6 (1T / 32B), GLM-5.3 (753B / 40B), DeepSeek-V4.1-Flash (552B / 16B), Qwen3.5-397B-A17B and GPT-OSS-120B. This shows availability, not measured gains — [Tinker models and pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/).
- NVIDIA publishes LoRA and full fine-tuning recipes for Inkling 2 Small (594B): LoRA rank 8 / alpha 32 on attention projections and routed experts using 32 GB200 GPUs; full fine-tuning using 256 GB200 GPUs. Recipes only, 50-100 steps, no accuracy numbers — [NVIDIA NeMo AutoModel, Inkling-2-Small](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/thinkingmachines/Inkling-2-Small.md).
- On Inkling-Small (276B) the one write-up with a behavioural check found no gain: held-out loss fell from 1.5374 to 0.7486 but the adapter did not beat base (18/18 both), needed 2-3x the turns on a harder task and lost a useful citation habit. The author's own reading: the loss drop is mostly fitting the dataset's phrasing — [deburky/inkling-small-claude-code](https://huggingface.co/deburky/inkling-small-claude-code).
- The Hub lists 12 adapters and 16 fine-tunes for Inkling and 53 adapters and 8 fine-tunes for Inkling-Small — [Inkling card](https://huggingface.co/thinkingmachines/Inkling), [Inkling-Small card](https://huggingface.co/thinkingmachines/Inkling-Small).

### Inferences
- For the team: use vanilla LoRA, all linear layers including expert MLPs, rank 32 as a start, and spend the tuning budget on a learning-rate sweep (and thinking-effort sweep, which the Inkling cookbook explicitly recommends — [Tinker Inkling cookbook](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/)). The variants are not worth an experiment slot.
- ESFT's advantage over LoRA should be discounted: its LoRA baseline was rank 8 with a four-point learning-rate search, which later work shows is the kind of comparison that flatters the new method. On math and code ESFT's own table shows almost no gain over the base model.
- The Inkling-Small negative result is the most relevant single data point: a few hundred supervised examples of something the base model already does well produce a lower loss and no better behaviour. Supervised LoRA is only worth running when the data carries something the base model lacks (a private codebase, an unusual output format, a new language).
- Because Inkling's routed experts hold almost all of the 975B parameters and only 6 of 256 fire per token, a small dataset will touch each expert's adapter rarely; expert-MLP LoRA may need more data per effective parameter than on a dense model. No source tests this.

### Gaps
- No published benchmark-level (coding or math) result for LoRA on DeepSeek-V3/R1, Kimi K2, GLM or Qwen3-235B was found; the evidence above 100B is recipes, price lists and loss curves.
- I did not open Axolotl's docs, Together's or Fireworks' supervised fine-tuning model lists.
- The PEFT method-comparison benchmark exists but its results are in an interactive dashboard I could not read — [PEFT method_comparison](https://github.com/huggingface/peft/tree/main/method_comparison).
- Leads seen only in search snippets, not opened: a 2026 short paper on a stability probe for LoRA-variant fragility; "Router Prior Bias" (EMNLP Findings 2026) numbers (see section 6).

## 2. Reinforcement-learning fine-tuning on verifiable rewards (GRPO-style)

### Takeaway
RL on unit-test pass or exact-match answers is the weight-level method with the largest reported gains on coding and math, it works with very low LoRA rank, and it is feasible through a managed API (Tinker; Fireworks has withdrawn its managed version). The warnings are serious: gains concentrate at pass@1 and appear bounded by what the base model can already do at high k, some headline gains reproduce with random rewards on one model family, and all published gains are on models far smaller and weaker than Inkling, which has already had more than 30M RL rollouts.

### Cited Findings

Reported gains
- Managed-API recipe, code: Qwen3.5-4B with LoRA rank 32, learning rate 4e-5, group size 8, 128 groups per batch; LiveCodeBench v6 pass@1 23.6% to 52.4% and pass@8 34.3% to 76.0% after 190 steps. Needs a code sandbox (local Docker SandboxFusion or Modal) — [Tinker cookbook code_rl README](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/code_rl).
- Managed-API recipe, math: Qwen3.5-9B; MATH test accuracy 0.838 after 180 steps (lr 2e-5, group size 16, 64 groups per batch, max 512 tokens); GSM8K 0.9621 after 220 steps. The README gives no "before" numbers — [Tinker cookbook math_rl README](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/math_rl).
- LoRA + RL on a 1.5B model (DeepSeek-R1-Distill-Qwen-1.5B, rank 32, attention and dense modules): six-benchmark average (AIME24/25, AMC23, MATH500, GPQA, Minerva) from 41.18 to as high as 50.60; best checkpoint cost about USD 9 including evaluation, on two L40S GPUs; all experiments about USD 526. Rank ablation: 16 best (48.92), 64 worst (46.95). Coding untested — [Tina, arXiv:2504.15777 (full text)](https://arxiv.org/html/2504.15777).
- Full-parameter RL at mid scale: Qwen2.5-32B reaches 50 points on AIME 2024 — [DAPO, arXiv:2503.14476 (abstract)](https://arxiv.org/abs/2503.14476). Llama3-SWE-RL-70B reaches 41.0% on SWE-bench Verified using a rule-based similarity reward on open-source pull-request data, with improvements on five out-of-domain tasks where a supervised baseline degraded — [SWE-RL, arXiv:2502.18449 (abstract)](https://arxiv.org/abs/2502.18449).
- LoRA matches full fine-tuning for RL even at rank 1 (Llama-3.1-8B on MATH/GSM8K; Qwen3-8B-Base on DeepMath, checked on AIME 2024/2025). Explanation offered: policy gradient delivers about one bit per episode, so 10,000 problems x 32 samples is about 320,000 bits, well inside a rank-1 adapter's 3M parameters — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora). The service docs repeat this: "for RL, small ranks perform equivalently to larger ranks" — [Tinker LoRA primer](https://tinker-docs.thinkingmachines.ai/tinker/lora-primer/).

Negative and cautionary results
- RL-trained models beat the base at small k but the base model has higher pass@k at large k; six RLVR algorithms behave similarly; conclusion: current RLVR "does not elicit fundamentally new reasoning patterns", whereas distillation from a stronger teacher can — [arXiv:2504.13837 (abstract)](https://arxiv.org/abs/2504.13837).
- On Qwen2.5-Math-7B with GRPO, random rewards give +21.4 points on MATH-500 versus +29.1 for correct rewards; the effect comes from GRPO's clipping term amplifying behaviour the model already had (code-style reasoning rising from 65% to over 90%) and does not carry over to Llama3 or OLMo2. The authors ask that RL methods be validated on more than one model family — [Spurious Rewards, arXiv:2506.10947 (abstract)](https://arxiv.org/abs/2506.10947).

Sample cost and stability
- Recipe scale: 180 steps x 64 groups x 16 samples (math) and 190 steps x 128 groups x 8 samples (code), i.e. roughly 185,000-195,000 rollouts per run — [math_rl README](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/math_rl), [code_rl README](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/code_rl).
- Service guidance: learning rate 1e-6 to 1e-4, start at 1e-5 (too high causes instability); group size 2-16; KL penalty 0.01-0.1 against the base model to guard against reward hacking, catastrophic forgetting and mode collapse; advantages mean-centred without dividing by standard deviation (cites Dr. GRPO: std normalisation adds difficulty and length bias) — [Tinker RL hyperparameters](https://tinker-docs.thinkingmachines.ai/tutorials/advanced/rl-hyperparams/).

Managed-API feasibility
- Tinker exposes RL through user-written rollout loops plus built-in losses (importance sampling, PPO, CISPO, DRO and others), with ready recipes for math RL, code RL (sandboxed execution), Harbor/Terminal-Bench-format tasks and Prime Intellect "verifiers" environments — [Tinker docs home](https://tinker-docs.thinkingmachines.ai/), [Tinker cookbook recipes](https://tinker-docs.thinkingmachines.ai/cookbook/recipes/).
- Inkling and Inkling-Small are listed with training prices, so RL on them is purchasable; the Inkling cookbook page itself does not state RL support explicitly — [Tinker models and pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/), [Tinker Inkling cookbook](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/).
- Fireworks' managed reinforcement fine-tuning "is no longer offered"; RL now runs on its Training API with the customer's own rollout code computing rewards — [Fireworks RFT docs](https://docs.fireworks.ai/fine-tuning/reinforcement-fine-tuning-models).

### Inferences
- Before paying for RL, measure the base model's pass@k (k = 8 or 16) on the target tasks. If pass@k is not well above pass@1 there is little for RL to sharpen; this check costs only sampling tokens. (The Tinker code recipe did raise pass@8 beyond the base's pass@8, so the "bounded by base" claim is not absolute at small k.)
- Every RL experiment needs a control arm (random or shuffled rewards, same steps) to rule out the spurious-reward effect, and a held-out benchmark that was not the training reward.
- AIME-style math is saturated for Inkling (97.1%); the measurable headroom is in coding-agent tasks (SWE-bench Pro 54.3%, Terminal-Bench 63.8). Those need long trajectories, which makes each rollout expensive.
- All large published gains start from weak or non-reasoning bases (4B-32B). Expected gain on a model that already had 30M+ RL rollouts is unknown and probably much smaller; a narrow, private task distribution is the most plausible place to see a gain.

### Gaps
- No published RL fine-tune of a 100B+ MoE with before/after coding or math scores was found.
- Total cost and wall time of the Tinker recipes are not stated; my estimates are in section 9.
- I did not open OpenAI's reinforcement fine-tuning docs or Together's docs; the DeepSeek-R1 paper and the DeepCoder write-up that the code recipe replicates were also not opened.

## 3. Model editing (ROME, MEMIT, AlphaEdit and 2025-2026 follow-ups)

### Takeaway
Model editing changes individual facts and nothing in the literature shows it improving coding or math ability; under realistic evaluation even the fact edits succeed far less often than first reported, and many edits in sequence damage general ability. It is not a capability-improvement method and should not get an experiment slot.

### Cited Findings
- Under a realistic question-answering evaluation (no teacher forcing), editing methods reach 38.5% success versus the 96.8% previously reported, and "fail drastically" with only 1,000 sequential edits — [The Mirage of Model Editing, arXiv:2502.11177 (abstract)](https://arxiv.org/abs/2502.11177).
- Four popular editing methods on three LLMs across eight tasks: editing degrades general abilities (reasoning, natural-language inference, question answering), attributed to over-large weight changes that overfit the edited facts — [Model Editing Harms General Abilities, arXiv:2401.04700 (abstract)](https://arxiv.org/abs/2401.04700).
- AlphaEdit (ICLR 2025 oral) projects the edit onto the null space of preserved knowledge and reports an average 36.7% improvement for locate-then-edit methods (the ROME/MEMIT family); tested on LLaMA3, GPT2-XL and GPT-J, i.e. small models, and the metric is fact-editing success — [AlphaEdit, arXiv:2410.02355 (abstract)](https://arxiv.org/abs/2410.02355).
- 2026 follow-up (ACL 2026): the collapse is tied to repeated edits disturbing the dominant singular directions of the pretrained weights; REVIVE filters those components and is tested up to 20,000 sequential edits, claiming preserved general ability — [arXiv:2601.11042 (abstract)](https://arxiv.org/abs/2601.11042).

### Inferences
- The 2025-2026 work is about making fact edits less destructive, not about making the model better at tasks. The best case is "no harm"; no paper I opened claims a positive effect on reasoning, coding or math.
- These methods also need direct weight access and per-layer covariance statistics, which for a 975B model means self-hosting; and they have only been shown on small dense models. No MoE result was found, and it is unclear which of 256 experts a fact would live in.

### Gaps
- I did not open the original ROME and MEMIT papers; they are referenced here only as the method family AlphaEdit builds on.
- No source tested model editing on an MoE model or on any model above 100B.
- Leads seen only in search snippets: a 2026 paper tying collapse to growth of edited MLP weight norms (arXiv:2602.02543) and an ICML 2026 paper on lifelong normalisation (arXiv:2605.11836).

## 4. Activation steering and representation engineering (steering vectors, CAA, ReFT, SAE feature steering)

### Takeaway
Steering extracted from contrasts or sparse autoencoders mainly shifts behaviour and style, is unreliable across inputs, and loses to plain prompting and to fine-tuning in the one large benchmark; the only solid math gains come from steering vectors that are *trained* with RL, which is really a very small adapter, and part of that gain is a first-token effect. I found no evidence of coding gains from steering.

### Cited Findings
- AxBench (Gemma-2-2B and 9B): for steering, prompting beats every method, fine-tuning is second; sparse autoencoders "are not competitive"; difference-in-means is best for concept detection; the authors' ReFT-r1 is competitive — [AxBench, arXiv:2501.17148 (abstract)](https://arxiv.org/abs/2501.17148).
- Steering vectors are highly variable across inputs in-distribution, and for several concepts brittle to reasonable prompt changes; "significant technical difficulties" remain for use at scale — [arXiv:2407.12404 (abstract)](https://arxiv.org/abs/2407.12404).
- ReFT/LoReFT trains interventions on hidden states with the base frozen; 15x-65x fewer parameters than LoRA; evaluated on commonsense, arithmetic, instruction tuning and GLUE, "almost always" beating other PEFT methods — [ReFT, arXiv:2404.03592 (abstract)](https://arxiv.org/abs/2404.03592).
- Trained steering vectors for math: one vector per layer added to the residual stream at every position, base frozen, trained with online RL (binary reward on the boxed answer). Six-benchmark averages, steering vs full fine-tuning: Qwen2.5-7B 36.4 vs 37.1; Qwen2.5-14B 42.3 vs 41.3; Qwen2.5-Math-7B 43.3 vs 43.5; Llama3.1-8B 9.1 vs 11.5 (about 70% of the gain). Only 245K trainable parameters on the 14B model; step time 0.11 s vs 9.94 s. On GSM8K-trained runs steering is behind LoRA (e.g. Qwen2.5-1.5B 73.84 vs 76.49; Llama3.1-8B 70.36 vs 74.24). The authors note LoRA on the MLP down-projection closed most remaining gaps — [Steering LLM Reasoning Through Bias-Only Adaptation, arXiv:2505.18706 (full text)](https://arxiv.org/html/2505.18706v3).
- Mechanistic follow-up: the last-layer vector acts as a token-substitution bias on the first generated token (boosting "To", "Step"); the penultimate-layer vector works through the MLP and unembedding, raising process words — [Small Vectors, Big Effects, arXiv:2509.06608 (abstract)](https://arxiv.org/abs/2509.06608).
- MoE-specific steering: switching selected experts on or off at inference (no training) changes behaviour: safety up to +20%, faithfulness up to +27%, and it can also remove safety guardrails entirely. Six models, 11 benchmarks; no math or coding accuracy reported — [SteerMoE, arXiv:2509.09660 (abstract)](https://arxiv.org/abs/2509.09660).

### Inferences
- "Steering" splits into two things. Extracted vectors (contrastive activation addition, SAE features) are behaviour controls and are a poor bet for task accuracy. Trained vectors are parameter-efficient fine-tuning under another name; where they work, a low-rank LoRA works at least as well, and LoRA is what the managed API offers.
- Part of the trained-vector math gain being a first-token bias suggests a cheap prompt-level control (prefix the answer the same way) should be run before crediting any steering result.
- None of the extracted-steering methods can be run through a LoRA-only API; they need hooks on activations, so they need self-hosted weights.

### Gaps
- No paper was found showing steering improves code-generation correctness (HumanEval, LiveCodeBench, SWE-bench). Two searches returned nothing.
- I could not confirm from the abstract whether LoReFT trails LoRA on arithmetic reasoning; the full paper would settle it.
- No steering study on a model above 100B was found; AxBench tops out at 9B, the trained-vector work at 14B.
- Leads seen only in search snippets: an SAE-vs-mean-difference comparison claiming SAEs do better on math reasoning (arXiv:2510.01246); a 2026 paper reporting +5.0 on MATH-500 from transferable vectors (arXiv:2604.02113); feature-selection work claiming SAE steering becomes competitive with LoRA (arXiv:2505.20063).

## 5. Model merging and task arithmetic (TIES, DARE, model soups, evolutionary merging; merging LoRA adapters)

### Takeaway
Merging needs several fine-tuned models of the same base, which barely exist for Inkling, so its only practical use here is combining the team's own LoRA adapters; for two skills a learned concatenation of adapters has beaten data mixing once on a 7B model, but for more skills simply training one adapter on the mixed data is as good or better.

### Cited Findings
- At scale (1B to 64B, up to 8 fully fine-tuned experts): larger models merge more easily, stronger base models merge better, merged models often generalise to held-out tasks better than multitask training, and averaging, task arithmetic, DARE and TIES perform "very similarly" at larger sizes — [What Matters for Model Merging at Scale?, arXiv:2410.03617 (abstract)](https://arxiv.org/abs/2410.03617).
- Merging a math LoRA (MetaMathQA) and a code LoRA (Code Alpaca) on Llama-7b, evaluated on GSM-Hard (math problems solved by writing code): base 5.91%, code-only 8.04%, math-only 14.18%, training on mixed data 18.8%, learned concatenation (CAT) 21.11%. TIES and DARE were worse than data mixing. CAT learns per-layer mixing weights on at least 5% of each skill's data. Limits: only two skills; in a three-way test every merging method lost to data mixing — [LoRA Soups, arXiv:2410.13025 (full text)](https://arxiv.org/html/2410.13025v2).
- Evolutionary merging searches over weight-space and layer-routing combinations of *different* open models (it produced a Japanese math model); it presupposes a pool of diverse fine-tunes — [arXiv:2403.13187 (abstract)](https://arxiv.org/abs/2403.13187).
- Tooling: PEFT `add_weighted_adapter` merges LoRA adapters with `linear`, `cat`, `svd`, `ties`, `dare_ties`, `dare_linear`; `cat` sums the ranks and can run out of memory; `svd` is not supported in float16/bfloat16 — [PEFT LoRA developer guide](https://huggingface.co/docs/peft/developer_guides/lora). PEFT's Arrow router combines several task LoRAs per token without training — same page.
- The pool for Inkling is small: 12 adapters and 16 fine-tunes on the Hub for Inkling, 53 adapters and 8 fine-tunes for Inkling-Small — [Inkling card](https://huggingface.co/thinkingmachines/Inkling), [Inkling-Small card](https://huggingface.co/thinkingmachines/Inkling-Small).

### Inferences
- With one base model and no ecosystem of strong fine-tunes, TIES/DARE/evolutionary merging have nothing to merge. A "soup" of the team's own adapters (different seeds or checkpoints of one run) is possible but I found no evidence for it at LLM scale in the sources opened.
- The only merging experiment with a positive, on-topic result (math + code adapters) is cheap to copy once two adapters exist: it costs one short extra training pass for the mixing weights. But the baseline to beat is one adapter trained on both datasets, and that baseline usually wins beyond two skills.
- On an MoE model, expert-MLP adapters for different tasks may collide less than on a dense model because different tasks route to different experts (see ESFT and EASY-EP in section 6); this is untested.

### Gaps
- I did not open the origin papers for TIES, DARE or model soups; they are covered here through the at-scale study and the PEFT docs.
- No merging study on MoE models or above 64B was found.

## 6. MoE-specific interventions (expert pruning, router retuning, expert specialisation, top-k changes, expert-level quantization)

### Takeaway
This is the one family with direct evidence on very large MoE models and on coding and math: training-free changes to routing gave about +1 to +2 points on Qwen3-235B, and domain-aware expert pruning removed half the experts of DeepSeek-R1 (671B), Qwen3-Coder-480B and Kimi-K2 (about 1T) at a cost of roughly one point in-domain with up to 3x throughput. The price is specialisation: pruned models collapse outside the calibration domain, and all of it needs self-hosted weights.

### Cited Findings

Routing changes at inference (no training)
- Ban&Pick: "Pick" finds a few domain "key experts" from calibration data and boosts their routing; "Ban" drops low-value experts per token and layer. Qwen3-235B-A22B: AIME24 84.67 to 86.67, MATH-500 96.00 to 96.00, GPQA 71.21 to 72.73, LiveCodeBench 92.75 to 93.25, HumanEval+ 78.05 to 78.66 (average +1.33). Qwen3-30B-A3B: AIME24 80.67 to 84.66, LiveCodeBench 91.75 to 92.85, HumanEval+ 71.34 to 72.56 (average +1.99). DeepSeek-V2.5 (236B): +0.5 to +2.67. Speed: about 1.25x in vLLM with average experts per token falling from 8 to about 4.83. Caveats: most benchmarks run once, AIME is small so some differences may be noise; Ban alone lowered HumanEval+ on the 30B model (71.34 to 70.12); boosting several domains at once gave smaller gains — [Ban&Pick, arXiv:2509.06346 (full text)](https://arxiv.org/html/2509.06346v2).

Expert pruning
- EASY-EP on DeepSeek-R1 (671B, 256 routed experts per layer): keep 128 of 256 experts chosen from 25 in-domain demonstrations, one forward pass, no training. Average of eight benchmarks 67.20 to 66.55; AIME-24 77.08 to 79.17; AIME-25 66.67 to 68.33; LiveCodeBench 63.32 to 61.11; AgentBench-OS 40.51 to 37.92. Throughput 2.99x (4.33x at 64 experts, but average falls to 45.22). Cross-domain cost: the math-pruned model scores 46.11 on LiveCodeBench; the coding-pruned model scores 38.00 on AIME-24. Mixed-domain pruning keeps about 90% (61.47). The full model needs about 1,500 GB in BF16 or 750 GB in FP8 and two 8xH800 nodes; the half-pruned one fits one node — [EASY-EP, arXiv:2504.06792 (full text)](https://arxiv.org/html/2504.06792v2).
- REAP (Cerebras): one-shot pruning scored by router gate value x expert activation norm. Qwen3-Coder-480B-A35B at 50% of experts removed: SWE-bench Verified 0.540 to 0.522, code average 0.636 to 0.619. Kimi-K2 at 50%: code average 0.631 to 0.624, but tool-calling (BFCL) 0.666 to 0.564. Qwen3-30B at 25%: math average 0.888 vs 0.887 baseline. Across smaller models: about 1.9% coding loss at 25% and 6.9% at 50%. Expert *merging* loses over 5% at 25% and over 20% at 50%; frequency-based pruning collapses (about 0.010 code average on the 480B model). Calibration domain is decisive: general-text (C4) calibration alone can take code accuracy to 0%. Large models were single-seed — [REAP, arXiv:2510.13999 (full text)](https://arxiv.org/html/2510.13999v2).
- Earlier small-scale origin: post-training expert pruning and skipping reduce size and raise speed with "satisfactory" performance — [arXiv:2402.14800 (abstract)](https://arxiv.org/abs/2402.14800).

Expert specialisation and selective tuning
- Task routing concentrates on a few experts; training only those (5-15% per layer) nearly matches full fine-tuning and preserves general ability better (DeepSeek-V2-Lite; numbers in section 1) — [ESFT, arXiv:2407.01906 (full text)](https://arxiv.org/html/2407.01906).
- Switching behaviour-linked experts on or off steers safety and faithfulness without training — [SteerMoE, arXiv:2509.09660 (abstract)](https://arxiv.org/abs/2509.09660).

Router retuning
- Practitioner default is to leave the router frozen during LoRA fine-tuning ("not a good idea to fine-tune the router layer") — [Unsloth "Faster MoE" docs](https://unsloth.ai/docs/basics/faster-moe).
- A 2026 method keeps the router trainable but biases expert selection toward the frozen base router's preferences during training, to stop routing drift; implemented for Moonlight-16B-A3B (64 experts, top-6) — [Router Prior Bias code repository](https://github.com/naver-ai/rpb). I could not open the paper's results (see Gaps).

Expert-level quantization
- Post-training quantization of MoE models suffers from uneven calibration across experts; balanced sampling plus affinity-weighted quantization improves HumanEval by more than 10 points at 4-bit on DeepSeekMoE-16B relative to prior methods — [MoEQuant, arXiv:2505.03804 (abstract)](https://arxiv.org/abs/2505.03804).
- A shipped example of per-layer expert precision: the default Inkling 2 Small checkpoint stores experts as NVFP4 in layers 0-39 and MXFP8 in layers 40-47 — [NVIDIA NeMo AutoModel, Inkling-2-Small](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/thinkingmachines/Inkling-2-Small.md).

### Inferences
- Inkling's expert layout (256 routed experts per layer) is the same count as DeepSeek-R1/V3, the models EASY-EP was run on, so EASY-EP is the closest published analogue. Differences: Inkling routes top-6 (not 8) and has 2 shared experts; EASY-EP did not study shared experts.
- "Pick"-style boosting is the only intervention in this whole catalogue that reports an accuracy *gain* on a 235B MoE with no training at all. The gain is small (1-2 points), partly within noise on AIME, and unreplicated; it still has the best evidence-to-cost ratio among the self-hosted options.
- Pruning is a cost lever, not a quality lever: it buys 2-3x throughput (or fitting on one node) for a known domain at about one point. For a team without a cluster this matters mainly if they self-host; it does not help through a managed API.
- Calibration data must come from the target domain and should include the model's own outputs (EASY-EP) — a general-text calibration set is the documented way to destroy coding ability (REAP).
- Reasoning-heavy and tool-calling behaviour degrade first under pruning (DeepSeek-R1 worse than V3; Kimi-K2 tool calling), so agentic coding benchmarks, not single-shot ones, should be the acceptance test.

### Gaps
- No evidence was found that *raising* top-k at inference improves quality; the only top-k evidence is for lowering it (Ban).
- Router-only fine-tuning with task-accuracy results: the one paper with numbers (Router Prior Bias, EMNLP Findings 2026) could not be read (PDF did not parse). A search snippet attributes to it 45.77 in-domain math accuracy versus 31.91 with a load-balancing loss and 29.44 unanchored on Moonlight-16B-A3B; treat as unverified.
- None of these methods has been reported on Inkling itself.
- Leads seen only in search snippets: neuron-level pruning inside experts (TENP, arXiv:2606.09885), batch-level expert subsets for serving (arXiv:2602.07265), higher-order expert pruning (arXiv:2609.18916), router fine-tuning for expert reuse under memory limits (arXiv:2605.27081).

## 7. Compression that changes weights (quantization, pruning, low-rank factorisation; quantize-then-recover)

### Takeaway
Four-bit weight quantization is close to free on large models (about 1 point or less on math and coding benchmarks above 30B, slightly more on small models and on the hardest tasks), three-bit is where real losses start, and the vendor already ships Inkling in NVFP4. Low-rank "recovery" after compression clearly helps at 3-bit on small models, but there is little to recover at 4-bit on a model this size, and 4-bit LoRA training on MoE models is poorly supported.

### Cited Findings

Measured loss from quantization
- Reasoning models, five-benchmark average (AIME-120, MATH-500, GSM8K, GPQA, LiveCodeBench), 4-bit weight-only: 1.5B -2.1 (AWQ) / -2.4 (GPTQ); 7B -2.1 / -1.6; 14B -1.1 / -1.6; 32B -0.4 / -1.9; QwQ-32B -0.8 / -0.9; 70B -0.8 / -1.1. At 3-bit: -3.9 to -18.6. Example at 32B, AWQ 4-bit: LiveCodeBench 56.0 to 54.6, AIME-120 61.7 to 63.6. Harder tasks lose more; smaller models lose more. The paper's summary: "4-bit is nearly lossless, but 3-bit becomes risky" — [Quantization Hurts Reasoning?, arXiv:2504.04823 (full text)](https://arxiv.org/html/2504.04823v2).
- Llama-3.1 family, over 500,000 evaluations: FP8 effectively lossless, well-tuned INT8 1-3% loss, INT4 weight-only "more competitive than expected" — [Give Me BF16 or Give Me Death?, arXiv:2411.02355 (abstract)](https://arxiv.org/abs/2411.02355).
- NVFP4 (4-bit float, FP8 scale per 16-value block, about 4.5 bits per value, about 3.5x smaller than FP16 and 1.8x smaller than FP8; runs on Blackwell tensor cores). DeepSeek-R1-0528, FP8 to NVFP4: LiveCodeBench 77 to 76, MATH-500 98 to 98, AIME 2024 89 to 91, GPQA 81 to 80, MMLU-Pro 85 to 84. Vendor-reported, rounded from a chart — [NVIDIA: Introducing NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference).
- NVFP4 across sizes: about 99% of BF16 accuracy for 70B-235B models, 97-99% around 30B, 95-98% for 7B-14B; HumanEval mostly within 1-2%; Qwen3-235B-A22B is about 3.3x smaller than BF16. No math benchmark reported; throughput not reported. Vendor-reported — [Red Hat Developer, NVFP4 quantization](https://developers.redhat.com/articles/2026/02/04/accelerating-large-language-models-nvfp4-quantization).
- Inkling is distributed in BF16 and NVFP4, but neither card reports a quality difference between them — [Inkling card](https://huggingface.co/thinkingmachines/Inkling), [Inkling-NVFP4 card](https://huggingface.co/thinkingmachines/Inkling-NVFP4). Inkling-Small is 532 GB in BF16 and 171 GB in NVFP4 — [deburky/inkling-small-claude-code](https://huggingface.co/deburky/inkling-small-claude-code).
- Community dynamic 3-bit GGUF of DeepSeek V3.1 scored 75.6% on Aider Polyglot (vendor-reported; no same-page full-precision baseline); the same page warns that 1-bit quants are unsuitable for agentic or tool-calling use — [Unsloth dynamic GGUFs](https://unsloth.ai/docs/basics/unsloth-dynamic-ggufs-on-aider-polyglot).

Pruning (see section 6 for numbers)
- For MoE models, removing half the experts with domain calibration costs about one point in-domain and gives up to 2.99x throughput; expert merging is much worse than pruning on generative tasks — [EASY-EP (full text)](https://arxiv.org/html/2504.06792v2), [REAP (full text)](https://arxiv.org/html/2510.13999v2).

Quantize, then recover with low-rank weights
- QLoRA trains LoRA on a frozen 4-bit base and claims to preserve 16-bit fine-tuning performance — [arXiv:2305.14314 (abstract)](https://arxiv.org/abs/2305.14314). LoftQ initialises the adapter to minimise quantization error; PiSSA is also claimed to reduce quantization error relative to QLoRA (library descriptions) — [PEFT LoRA developer guide](https://huggingface.co/docs/peft/developer_guides/lora).
- Training-free recovery: EoRA adds low-rank matrices fitted to the compression error; on LLaMA3-8B at 3-bit it recovers +10.84 points on ARC-Challenge, +6.74 on MathQA and +11.45 on GSM8K — [EoRA, arXiv:2410.21271 (abstract)](https://arxiv.org/abs/2410.21271).
- Small measured cost of training on a 4-bit base: in test-time training on a 1B model, QLoRA solved 26 tasks versus 29 with full-precision LoRA — [arXiv:2411.07279 (full text)](https://arxiv.org/html/2411.07279v2).
- MoE obstacles: bitsandbytes 4-bit QLoRA does not support MoE models, so BF16 LoRA is advised — [Unsloth "Faster MoE" docs](https://unsloth.ai/docs/basics/faster-moe). NVIDIA's training loader for Inkling 2 Small dequantizes NVFP4/MXFP8 expert weights to floating point and "does not establish numerical equivalence" with the quantized inference runtime; quantized-activation training is "not qualified" — [NVIDIA NeMo AutoModel, Inkling-2-Small](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/thinkingmachines/Inkling-2-Small.md).
- Merging an adapter into a quantized base re-quantizes the weights; unmerging is not exact and repeated cycles accumulate rounding error — [PEFT LoRA developer guide](https://huggingface.co/docs/peft/developer_guides/lora).

### Inferences
- For Inkling, quantization is not an experiment to run for quality; the 4-bit version already exists and the literature says the loss at this size is about a point or less. The useful measurement is a one-off confirmation of BF16 versus NVFP4 on the team's own coding and math evals, since the vendor publishes no delta.
- "Quantize then recover with LoRA" pays off where quantization hurts (3-bit and below, small models). At NVFP4 on a 276B-975B model the gap to recover is about 1%, which is inside benchmark noise, so a recovery experiment would be hard to read.
- An adapter trained against dequantized weights and then served on the NVFP4 base is an untested combination (NVIDIA says so explicitly). If the team trains on a managed API and serves a quantized base themselves, the adapter's gain must be re-measured on the served stack.
- Reasoning-length and tool-calling tasks are the first to degrade under aggressive compression (3-bit AIME drops, Kimi-K2 tool calling under pruning, the 1-bit warning), so agentic coding should be the compression acceptance test.

### Gaps
- No source measured generic unstructured pruning or low-rank factorisation of base weights on coding or math benchmarks at large scale; I found nothing recent to support low-rank factorisation as a useful method for this purpose.
- No measured BF16-vs-NVFP4 delta for Inkling or Inkling-Small was found; no speed numbers for NVFP4 either.
- No measured result for LoRA trained on, or merged into, an NVFP4 MoE base.

## 8. Test-time and inference-time methods that touch weights or state (test-time training, per-task LoRA, KV/cache methods)

### Takeaway
Training a small throwaway LoRA per task at inference gives large gains when each task arrives with worked examples (ARC: 18.3% to 47.1% on an 8B model; BBH 10-shot: +7.3 points), at a cost of minutes to hours of GPU per task; there is no comparable evidence for ordinary coding or math benchmarks, where tasks come without demonstrations. Trained KV caches cut the cost of long contexts but do not raise accuracy above in-context prompting.

### Cited Findings
- Test-time training on ARC: per-task LoRA (rank 128, on query/value, MLP and output projections), trained for 2 epochs on leave-one-out versions of the task's own demonstrations plus geometric augmentations (up to 250 examples per task). Fine-tuned Llama-3 8B: 18.3% to 47.1% on the public set; 53.0% combined with another neural model; 61.9% ensembled with program synthesis (human average 60.2%); 47.5% on the semi-private set. Ablations on an 80-task subset with the 1B model: per-task adapters beat one shared adapter (29 vs 24, reported as tasks solved as far as I could tell; the text I read mixed task counts and percentages, so treat the exact figures with caution), and removing the augmentations hurts. Cost: about 12 hours on one A100 for 100 tasks — [arXiv:2411.07279 (full text)](https://arxiv.org/html/2411.07279v2).
- Same paper on BIG-Bench Hard with Llama-3.1 8B, 10-shot: in-context 50.5% to 57.8% with test-time training; about 15 minutes per task on one A100; step-by-step tasks such as Boolean Expressions got *worse*; on BBH a shared adapter helped, unlike ARC. The authors flag possible pretraining leakage and that hyperparameters were tuned on the ablation subset — [arXiv:2411.07279 (full text)](https://arxiv.org/html/2411.07279v2).
- ARC Prize 2024: private-set state of the art rose from 33% to 55.5%, with test-time training named among the techniques responsible — [ARC Prize 2024 Technical Report, arXiv:2412.04604 (abstract)](https://arxiv.org/abs/2412.04604).
- Test-time RL without labels: use majority vote over the model's own samples as the reward; Qwen-2.5-Math-7B pass@1 on AIME 2024 improves by about 211% (relative) — [TTRL, arXiv:2504.16084 (abstract)](https://arxiv.org/abs/2504.16084).
- Trained KV cache ("cartridge"): a small KV prefix trained offline on a corpus by self-generated question-answer study; matches in-context quality with 38.6x less memory and 26.4x higher throughput, and extends usable context from 128k to 484k tokens on one benchmark; training by plain next-token prediction on the corpus did not match in-context learning — [Cartridges, arXiv:2506.06266 (abstract)](https://arxiv.org/abs/2506.06266).
- Activated LoRA (aLoRA) switches the adapter on only after an invocation token so the base model's KV cache can be reused; it often needs a higher rank and cannot be merged — [PEFT LoRA developer guide](https://huggingface.co/docs/peft/developer_guides/lora).

### Inferences
- Test-time training needs something to train on. ARC and few-shot BBH supply demonstrations per task; a LiveCodeBench or SWE-bench problem does not. For coding the natural analogue is training an adapter on the target repository (its code, tests, history) before working in it, which the sources opened do not evaluate.
- The TTRL result is on Qwen2.5-Math-7B, the exact model on which random rewards also produce large gains (section 2), so its headline number should be treated with caution until replicated on another family.
- Per-task adapters are compatible with a managed API in principle (one short training run per task), but the per-run overhead and price make it sensible only for a small number of high-value task groups, not per problem.
- Cartridges and aLoRA are cost and latency tools. They belong in the plan only if long shared contexts (a large codebase, a spec) dominate the team's token bill.

### Gaps
- No test-time-training result on a model above 8B, on an MoE model, or on a mainstream coding benchmark was found.
- Which base models the Cartridges paper used is not in the abstract.
- I did not open work on retrieval-based test-time fine-tuning (e.g. selecting nearest training examples per query).

## 9. For each method: minimum realistic hardware or managed service, rough cost of one experiment, and smallest experiment that gives a clear signal

### Takeaway
For Inkling-sized models the only realistic training route for a team without a cluster is a managed LoRA API priced by active parameters: a supervised adapter on Inkling-Small is a few dollars and an RL pilot tens to low hundreds of dollars, with evaluation tokens often costing as much as training. Everything that needs raw weight or activation access (routing changes, pruning, steering, editing) needs hundreds of gigabytes of GPU memory for Inkling-Small and should be piloted on a small MoE (gpt-oss-20b, Qwen3-30B-A3B) on one GPU first.

### Cited Findings

Prices and platform facts (read 24 Nov 2026; USD per million tokens)
- Inkling-Small (276B / 12B active): prefill 0.58 (cached 0.116), sample 1.44, train 1.73 (3.47 for the 256K-context variant). Inkling (975B / 41B active): prefill 1.87, sample 4.68, train 5.61 (11.23 at 256K). Inkling 2 Mini (26B / 5.4B active): sample 0.50, train 0.75. Qwen3.5-4B: sample 1.005, train 0.737. Qwen3.5-9B: sample 0.807, train 1.463. GPT-OSS-20B: sample 0.45, train 0.396. "MoE models are priced by active parameters" — [Tinker models and pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/).
- Trained LoRA weights can be exported (`save_weights_external`, signed URLs, or `tinker checkpoint download`), then merged into a standalone Hugging Face model or converted to a PEFT adapter for vLLM or SGLang — [Tinker weights tutorial](https://tinker-docs.thinkingmachines.ai/tutorials/core-concepts/weights/). Downloads were blocked for Inkling 2 Mini until a fix on 22 Nov 2026 — [tinker-feedback issue #159](https://github.com/thinking-machines-lab/tinker-feedback/issues/159).
- The service is LoRA training (dense and MoE, "from 1B to 1T+ parameters") — [Tinker docs home](https://tinker-docs.thinkingmachines.ai/).

Hardware facts
- Self-hosted fine-tuning of these models is cluster work: NVIDIA's LoRA recipe for Inkling 2 Small (594B) uses 32 GB200 GPUs across 8 nodes; full fine-tuning uses 256 — [NeMo AutoModel, Inkling-2-Small](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/thinkingmachines/Inkling-2-Small.md). The Inkling-Small recipe runs on 8 nodes with expert parallelism across 64 ranks — [NeMo AutoModel, Inkling-Small](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/thinkingmachines/Inkling-Small.md).
- Weight footprint: Inkling-Small 532 GB (BF16) or 171 GB (NVFP4); an expert-MLP rank-32 adapter is 7.9 GB in F32, and serving "realistically requires a quantized base on multiple GPUs" — [deburky/inkling-small-claude-code](https://huggingface.co/deburky/inkling-small-claude-code). For scale, DeepSeek-R1 (671B) needs about 1,500 GB in BF16 and was served on two 8xH800 nodes — [EASY-EP (full text)](https://arxiv.org/html/2504.06792v2).
- Small MoE proxies fit one GPU: gpt-oss-20b LoRA in 12.8 GB; Qwen3-30B-A3B 16-bit LoRA in 63 GB — [Unsloth "Faster MoE" docs](https://unsloth.ai/docs/basics/faster-moe).
- Reference costs from papers: LoRA + RL on a 1.5B model, about USD 9 for the best checkpoint on two L40S GPUs — [Tina (full text)](https://arxiv.org/html/2504.15777). Test-time training, about 12 hours of one A100 per 100 ARC tasks — [arXiv:2411.07279 (full text)](https://arxiv.org/html/2411.07279v2). EASY-EP calibration: 25 demonstrations and one forward pass — [EASY-EP (full text)](https://arxiv.org/html/2504.06792v2). REAP calibration for models of 110B and above: 12,228 samples of up to 16,384 tokens — [REAP (full text)](https://arxiv.org/html/2510.13999v2).

Smallest experiments that have produced a readable signal in the literature
- Supervised LoRA: 284 training examples, rank 32, 2 epochs on Inkling-Small produced a clear loss change and a clear behavioural difference between attention-only and all-linear adapters on an 18-case check — [deburky/inkling-small-claude-code](https://huggingface.co/deburky/inkling-small-claude-code).
- RL: 190 steps on a 4B model moved LiveCodeBench v6 pass@1 by 29 points — [Tinker code_rl README](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/code_rl).
- Routing/pruning: 25 demonstrations per domain were enough to choose experts on a 671B model — [EASY-EP (full text)](https://arxiv.org/html/2504.06792v2).

### Inferences

All dollar figures below are my arithmetic from the price list above with stated assumptions; none is a quoted price for a job.

| Method | Minimum realistic route | Rough cost of one experiment | Smallest readable experiment |
|---|---|---|---|
| Supervised LoRA (all-linear incl. experts) | Managed LoRA API on Inkling-Small | 500 examples x 4K tokens x 3 epochs = 6M train tokens: about USD 10 on Inkling-Small, about USD 34 on Inkling | 300-500 examples, rank 32, 3-4 learning rates; compare against base on a held-out task set of 100+ items |
| RL on verifiable rewards (LoRA) | Managed API with own rollout loop and a code sandbox | Pilot of 30 steps x 32 groups x 8 samples x about 3K tokens = about 23M tokens sampled and trained: about USD 73 on Inkling-Small, about USD 29 on Inkling 2 Mini, about USD 237 on Inkling. A full recipe-sized run (about 195K rollouts at an assumed 4K tokens) would be about USD 2,500 on Inkling-Small and about USD 8,000 on Inkling | Rank 8-32, one narrow task family, plus a random-reward control arm; read pass@1 and pass@8 on held-out problems |
| Evaluation (needed by every method) | Managed sampling | 300 problems x about 8K reasoning tokens = 2.4M sampled tokens: about USD 3.5 on Inkling-Small, about USD 11 on Inkling, per run and per seed; agentic coding runs with long trajectories cost far more | At least 3 seeds; benchmark noise is 1-2 points on small sets |
| Routing boost / expert banning | Self-hosted weights with router hooks | No training cost; needs enough GPU memory to hold the model (Inkling-Small NVFP4 is 171 GB) | Pilot on Qwen3-30B-A3B (one 80 GB GPU) with a few hundred calibration problems, then repeat on Inkling-Small if hardware is rented |
| Domain expert pruning | Self-hosted weights | One calibration forward pass plus evaluation | 25+ in-domain demonstrations; measure in-domain and out-of-domain together |
| Quantization check | Use the shipped NVFP4 weights | Evaluation cost only | BF16 vs NVFP4 on the team's own eval set, 3 seeds |
| Test-time / per-task LoRA | Managed API (one short run per task group) or one GPU on a small proxy | A few dollars per task group at Inkling-Small prices if each run is under 1M tokens | 5-10 task groups that each have 10+ worked examples |
| Extracted steering, SAE steering | Self-hosted weights with activation hooks | Hardware rental dominates | Not recommended (section 4) |
| Model editing | Self-hosted weights | Hardware rental dominates | Not recommended (section 3) |
| Adapter merging | Managed API to train, local PEFT to merge | Cost of two adapters plus a short mixing run | Two adapters (e.g. math and code) versus one adapter trained on both datasets |

- Full Inkling in BF16 is about 1.95 TB by arithmetic (975B x 2 bytes), and roughly 550-630 GB in NVFP4 using the 3.1-3.5x ratios above; that is about eight or more 80 GB GPUs just to hold the quantized weights, before activations. Inkling-Small in NVFP4 (171 GB) fits on three 80 GB GPUs on paper. I found no official hardware requirement to confirm either figure.
- Because training is priced per token and evaluation with reasoning produces many tokens, the evaluation budget (several seeds, base and treated model) will often exceed the training budget for supervised experiments. Plan the eval set size first.
- Running the first version of every experiment on Inkling-Small is well supported by the price list (about 3.2x cheaper to train and sample than Inkling) and by architecture (same 256 / top-6 / 2-shared expert layout, 42 vs 66 layers). Whether a gain on Inkling-Small transfers to Inkling is untested.

### Gaps
- Tinker's per-job overheads, rate limits, checkpoint storage prices and wall-clock times were not read.
- No official minimum-hardware statement for serving Inkling or Inkling-Small was found on either model card.
- Prices for other services (Together, Fireworks training API) and for GPU rental were not collected.
- I could not confirm whether training-token charges apply to every sampled RL token exactly as assumed in the estimates.

## 10. Which three to five methods have the best ratio of expected gain to cost for a small team

### Takeaway
On the literature, the best bets in order are: (1) low-rank LoRA with RL on verifiable rewards for a narrow task family, (2) plain all-linear LoRA with a learning-rate sweep on data the base model has not seen, (3) training-free expert-routing boosts and domain expert pruning if the team can self-host, and (4) per-task-group test-time LoRA where worked examples exist; quantization is a free cost saving already shipped rather than an experiment. Model editing, extracted or SAE steering, LoRA variants and third-party merging have the weakest case.

### Cited Findings
- RL has the largest reported coding and math gains and needs only low rank: LiveCodeBench v6 pass@1 23.6% to 52.4% on a 4B model in 190 steps — [Tinker code_rl README](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/code_rl); rank-1 LoRA matches full fine-tuning for RL — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora); about USD 9 for a 1.5B model — [Tina (full text)](https://arxiv.org/html/2504.15777). Its limits: gains bounded by base-model pass@k — [arXiv:2504.13837](https://arxiv.org/abs/2504.13837); random rewards can mimic gains on one model family — [arXiv:2506.10947](https://arxiv.org/abs/2506.10947).
- Supervised LoRA matches full fine-tuning on small-to-medium instruction data when applied to MLP/expert layers with a tuned learning rate — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora), [arXiv:2405.09673 (full text)](https://arxiv.org/html/2405.09673); variants add at most 1-2% — [arXiv:2602.04998 (full text)](https://arxiv.org/html/2602.04998v1); but on Inkling-Small a 284-example adapter did not beat base behaviour — [deburky/inkling-small-claude-code](https://huggingface.co/deburky/inkling-small-claude-code).
- Training-free routing boost: +1.33 average on Qwen3-235B-A22B, +1.99 on Qwen3-30B-A3B, with a 1.25x speed-up from banning — [Ban&Pick (full text)](https://arxiv.org/html/2509.06346v2). Domain expert pruning: half the experts removed from 480B-1T models for about one point and up to 2.99x throughput — [EASY-EP (full text)](https://arxiv.org/html/2504.06792v2), [REAP (full text)](https://arxiv.org/html/2510.13999v2).
- Test-time per-task LoRA: 18.3% to 47.1% on ARC and +7.3 points on BBH for 8B models, where demonstrations exist — [arXiv:2411.07279 (full text)](https://arxiv.org/html/2411.07279v2).
- Four-bit quantization costs about 1 point or less above 30B — [arXiv:2504.04823 (full text)](https://arxiv.org/html/2504.04823v2), [NVIDIA NVFP4 blog](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference).
- Weak cases: editing succeeds 38.5% under realistic evaluation and fails by 1,000 edits — [arXiv:2502.11177](https://arxiv.org/abs/2502.11177); SAE steering is "not competitive" and prompting beats all steering methods — [AxBench](https://arxiv.org/abs/2501.17148); TIES/DARE lose to data mixing for skill composition — [LoRA Soups (full text)](https://arxiv.org/html/2410.13025v2).

### Inferences
- Ranking by expected gain per dollar for this team:
  1. RL on verifiable rewards with a rank 8-32 LoRA on Inkling-Small, one narrow task family (for example unit-tested functions in the team's own stack), with a random-reward control. Highest ceiling; cost is dominated by sampling; the chief risk is that a model already trained with 30M+ rollouts has little left to gain on public-benchmark-style tasks.
  2. Supervised all-linear LoRA on data that is new to the model, with a learning-rate and thinking-effort sweep. Cheapest experiment in the catalogue (single-digit to low double-digit dollars). Expect a real gain only where the base model is measurably weak; expect nothing where it is already strong.
  3. Training-free expert routing boost (Pick) on a self-hosted copy, piloted first on Qwen3-30B-A3B. Small but direct accuracy evidence at 235B and zero training cost; blocked by hardware for Inkling itself.
  4. Test-time or per-repository LoRA for task groups with worked examples. Large gains in its home setting, unproven for coding; worth one small trial because the managed API makes each run cheap.
  5. Domain expert pruning and NVFP4, as cost reducers if the team ever self-hosts: they make later experiments cheaper rather than making the model better.
- A sensible order of work is 2, then 1, because the supervised run establishes the evaluation harness, the learning-rate range and the token costs that the RL run needs.
- The whole catalogue has one structural hole: nobody has published a before/after coding or math score for any weight-training method on an MoE model above 100B. The team's first clean Inkling-Small result, positive or negative, would be new information.

### Gaps
- No source compares these methods head to head on one model, so the ranking combines results from different models, sizes and benchmarks.
- Expected gain on Inkling specifically cannot be estimated from the literature; every training result above is from models at or below 70B, and every large-MoE result is training-free.
- Self-distillation, self-training and agent-run experimentation were excluded by assignment and are not ranked here.
