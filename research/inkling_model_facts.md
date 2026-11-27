# Inkling (Thinking Machines Lab) — model facts and access routes, as of 24 November 2026

Evidence tags used on every finding: **[P]** = read on a primary source (Thinking Machines, Hugging Face repo/docs, the provider's own page); **[S]** = secondary reporting only (newsletter, blog, forum, aggregator, search snippet); **[U]** = could not be confirmed, or sources conflict.
Method caveat: every page was read through an automated fetch-and-summarise tool, not by eye. Where two fetches of official pages gave slightly different numbers, both are shown. Re-check any number on the cited page before it goes into a budget.

## 1. Architecture: parameters, experts, routing, layers, tokenizer, context, modalities, thinking modes, precision, quantized variants

### Takeaway
The quick-search figures are confirmed by primary sources: 975B total / 41B active, 66-layer decoder-only sparse MoE (6 of 256 routed experts + 2 always-on shared experts), 1M-token context, text + image + audio in, text out. Official weights exist in BF16 (1.9 TB on disk) and NVFP4 (592 GB on disk); community GGUFs go down to about 270 GB.

### Cited Findings
- [P] 975B total, 41B active; "66-layer decoder-only transformer"; sparse MoE feed-forward; each token routed to 6 of 256 experts plus 2 shared experts active on every token; hybrid local/global attention; context up to 1M tokens; release date 15 July 2026 — [TM model card](https://thinkingmachines.ai/model-card/inkling/)
- [P] Same figures on the Hub card; the Hub "model size" field shows 952B, not 975B — [HF model page](https://huggingface.co/thinkingmachines/Inkling)
- [S][U] A community port counted "952B total / 28B active per token" from the checkpoint index (it did not apply vision, audio or MTP tensors) — [HF discussion #24](https://huggingface.co/thinkingmachines/Inkling/discussions/24). Launch-day posts also quoted 974B and 952B; consensus is ~975B — [Latent Space AINews](https://latent.space/p/ainews-thinkys-inkling-975b-a41b)
- [P] Config defaults: hidden_size 6144; 66 layers; 64 attention heads, head_dim 128; sliding_window_size 512; sliding-window layers use 16 KV heads; rel_extent 1024 (relative-position bias is zero beyond it); conv_kernel_size 4; dense intermediate_size 24576; moe_intermediate_size 3072; n_routed_experts 256; num_experts_per_tok 6; n_shared_experts 2; shared_expert_sink True; route_scale 8.0; logits_mup_width_multiplier 24.0; hidden_act silu; vocab_size 201,024; max_position_embeddings default 131,072 — [Transformers docs, Inkling](https://huggingface.co/docs/transformers/model_doc/inkling)
- [P] Layer pattern: "every layer whose index is not a multiple of 6 uses sliding window attention" (so 55 local + 11 global) — [Transformers docs](https://huggingface.co/docs/transformers/model_doc/inkling)
- [P] Router is sigmoid-based with an auxiliary-loss-free load-balancing bias; sliding-window and global layers interleaved 5:1; global layers use 8 KV heads; relative positional embeddings instead of RoPE; short convolutions in each attention layer — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/)
- [S] First two layers use dense feed-forward blocks (so 64 MoE layers); four causal convolutions per layer, kernel 4; separate RMSNorm after embedding; active ratio about 4.2%; context exactly 1,048,576 tokens — [Raschka notes](https://www.sebastianraschka.com/blog/2026/inkling-architecture-benchmark-notes.html)
- [S] The community port found 16,384 routed-expert records = 256 experts x 64 MoE layers, which matches the "first two layers dense" reading — [HF discussion #24](https://huggingface.co/thinkingmachines/Inkling/discussions/24)
- [P] Tokenizer: the official card does not name it. The repo ships a `tiktoken/` folder and a 27.9 MB `tokenizer.json`; vocab is 201,024; image placeholder token id 200054, audio 200053 — [NVFP4 repo files](https://huggingface.co/thinkingmachines/Inkling-NVFP4/tree/main), [Transformers docs](https://huggingface.co/docs/transformers/model_doc/inkling). vLLM needs `--tokenizer-mode inkling` and `--reasoning-parser inkling` — [HF blog](https://huggingface.co/blog/thinkingmachines-inkling)
- [P] Modalities in: text (UTF-8); images, each side 40 to 4096 px; audio WAV 16 kHz up to 20 minutes. Out: text only. Images use a hierarchical patch encoder; audio uses discrete tokens — [TM model card](https://thinkingmachines.ai/model-card/inkling/)
- [P] Encoder-free input: audio as dMel spectrograms, images as 40x40 patches through a four-layer hMLP — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/). Audio defaults: 80 mel bins, 16 dMel bins, 0.05 s per audio token; vision temporal_patch_size 2 (video frames) — [Transformers docs](https://huggingface.co/docs/transformers/model_doc/inkling)
- [P] Thinking effort is set through the system message; per-token cost was varied during RL so the model learned to change thinking length; official charts sweep effort 0.2 to 0.99; all headline benchmarks are at effort = 0.99 — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/), [TM model card](https://thinkingmachines.ai/model-card/inkling/)
- [S] Named levels map to numbers: none = 0, low = 0.2, medium = 0.7, high = 0.9, xhigh = 0.99, max = 0.99; the chat template writes "Thinking effort level: <0.00-0.99>" into the system part; thinking is on by default; recommended sampling temperature 1.0, top_p 1.0 — [Unsloth docs](https://unsloth.ai/docs/models/inkling.md)
- [P] `reasoning_effort` accepts "none", "minimal", "low", "medium", "high", "xhigh", "max"; multi-token prediction via `generate(..., use_mtp=True)` with a drafter for speculative decoding — [HF blog](https://huggingface.co/blog/thinkingmachines-inkling)
- [S] 8 MTP heads for speculative decoding (attributed to vLLM) — [Latent Space AINews](https://latent.space/p/ainews-thinkys-inkling-975b-a41b)
- [P] BF16 repo: 1.9 TB total, 108 safetensors shards (mostly 19-20 GB each) — [HF repo files](https://huggingface.co/thinkingmachines/Inkling/tree/main)
- [P] NVFP4 repo: 592 GB total, 33 shards plus `mtp.safetensors` (10.5 GB) — [NVFP4 repo files](https://huggingface.co/thinkingmachines/Inkling-NVFP4/tree/main)
- [P] VRAM: BF16 needs at least 2 TB aggregate (8x NVIDIA B300 or 16x H200); NVFP4 needs at least 600 GB (W4A4 on 4x B300, needs Blackwell SM100+; or W4A16 on 8x H200). Software: SGLang, vLLM, TokenSpeed, Unsloth, Hugging Face — [TM model card](https://thinkingmachines.ai/model-card/inkling/)
- [U] The TM model card fetch listed supported numerics as "BF16, MXFP8, NVFP4"; the HF card fetch listed only BF16 and NVFP4. No MXFP8 Inkling repo was seen — [TM model card](https://thinkingmachines.ai/model-card/inkling/); [HF model page](https://huggingface.co/thinkingmachines/Inkling)
- [S] Unsloth GGUF memory (RAM + VRAM) for the 975B model: 1-bit `UD-IQ1_S` about 270 GB on disk, about 290 GB memory; 2-bit 325 GB; 3-bit 450 GB; 4-bit 600 GB; 6/8-bit 870-900 GB; BF16 1,900 GB. Needs llama.cpp built from PR #25731 — [Unsloth docs](https://unsloth.ai/docs/models/inkling.md)
- [S] Unsloth top-1 token agreement with BF16: 1-bit 74.2-77.4%, 2-bit 81.0%, 3-bit 88.7%, 4-bit 94.4%, 6/8-bit 99.8%. Quantising `ffn_down` raised error about 10x, so it is kept at Q8_0 in the mixed build — [Unsloth docs](https://unsloth.ai/docs/models/inkling.md)
- [P] Model tree on the Hub: 49 quantizations, 12 adapters, 16 finetunes; 815,377 downloads last month — [HF model page](https://huggingface.co/thinkingmachines/Inkling)

### Inferences
- NVFP4 at 592 GB for ~975B parameters is about 4.9 bits per parameter, consistent with FP4 weights plus high-precision norms, router and embeddings.
- The 952B Hub figure against the official 975B is probably a counting difference (the Hub counts stored tensors; MTP, vision and audio towers or tied weights may be counted differently). It does not indicate a different model.
- With hidden size 6144 and BF16 KV cache in the 11 global layers, long-context serving is memory-heavy; this is the practical limit on using the 1M window on rented hardware (see section 8).

### Gaps
- No arXiv or PDF technical report was found; architecture detail beyond the cards comes from the Transformers config docs and third-party readings.
- Tokenizer family is not named officially (only "tiktoken" folder and vocab size).
- No AWQ or official MXFP8 build of the 975B model was found. Official accuracy loss of NVFP4 against BF16 is not published on the pages read.
- Default effort value when none is given is not stated.

## 2. Variants: Inkling-Small, other sizes, base versus instruct, community quantizations and distilled versions

### Takeaway
Inkling-Small is released with weights (276B / 12B active). Two newer second-generation models also exist and matter for a small team: Inkling 2 Small (594B / 17B) and Inkling 2 Mini (26.4B total, about 20 GB, runs on one 32 GB device, released 20 November 2026). Only post-trained weights are published; no base (pretrained-only) checkpoint.

### Cited Findings
- [P] Inkling-Small: 276B total, 12B active (Hub size field 266B); 42-layer decoder; 256 experts, 6 routed + 2 shared; text/image/audio in, text out; Apache-2.0; BF16 and NVFP4 (separate repo); 575,111 downloads last month; model tree 53 adapters, 8 finetunes, 55 quantizations; audio ideally under 2 minutes — [HF Inkling-Small](https://huggingface.co/thinkingmachines/Inkling-Small)
- [P] At launch Inkling-Small was a preview: "We are currently finishing the testing of Inkling-Small and will release its full weights once that work is complete"; a later update on the same page says it launched two weeks after the post — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/)
- [P] Inkling-Small VRAM: BF16 600 GB aggregate (4x B300/GB200 or 8x H200); NVFP4 180 GB (1x B300 W4A4, or 2x H200 W4A16) — [HF blog](https://huggingface.co/blog/thinkingmachines-inkling)
- [S] Inkling-Small GGUF memory: 2-bit 89 GB, 3-bit 128 GB, 4-bit 132-170 GB, 6/8-bit 256 GB, BF16 543 GB — [Unsloth docs](https://unsloth.ai/docs/models/inkling.md)
- [P] Inkling 2 Small: 594B total, 17B active; 48 layers; 8 of 384 experts; text + image in (no audio); context up to 1M; Apache-2.0; pretrained, midtrained and post-trained natively in NVFP4; NVFP4 needs at least 500 GB VRAM (2x B300 or 4x H200), MXFP8 at least 800 GB; AA Index (v5.0) 30.6 — [HF Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small)
- [S] Inkling 2 Small release dated 12 November 2026 in the Unsloth page banner — [Unsloth docs](https://unsloth.ai/docs/models/inkling.md)
- [P] Inkling 2 Mini: released 20 November 2026; 26.4B total, 3.4B active (5.4B effective, because the middle 12 of 24 layers run three times); 8 of 128 experts; text + image in; context up to 1M; single checkpoint about 20 GB in mixed NVFP4/MXFP8; runs on 1x DGX Spark or Apple silicon with 32 GB+; Apache 2.0 plus Model Acceptable Use Policy; AA Index (v5.0) 20.1; SWE-bench Verified (bash only) 79.2%; Terminal Bench v2.1 71.6%; 22 adapters, 44 finetunes, 251 quantizations — [HF Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- [P] Base versus instruct: "As of right now, we release only post-trained weights for Inkling and Inkling-Small" (staff reply, 5 August 2026) — [HF discussion #11](https://huggingface.co/thinkingmachines/Inkling/discussions/11)
- [S] Community quantizations: Unsloth dynamic GGUFs (`unsloth/inkling-GGUF`, `unsloth/Inkling-Small-GGUF`) — [Unsloth docs](https://unsloth.ai/docs/models/inkling.md); a community int4 base `sabrewing-engine/Inkling-Small-colibri-int4` — [hemlang adapter card](https://huggingface.co/hemlang/Inkling-Small-Hemlock-SFT-LoRA)
- [S] An independent single-GPU NVFP4 port of the 975B model (not official): converted tree about 500 GB on disk, about 14.3 GiB resident on one RTX 5090, experts streamed from host, 1.68 tokens/s — [HF discussion #24](https://huggingface.co/thinkingmachines/Inkling/discussions/24)

### Inferences
- For weight-level experiments on owned or cheap hardware, Inkling 2 Mini (20 GB) is the only family member a small team can run locally at full fidelity; Inkling-Small NVFP4 (180 GB) is the smallest first-generation option and needs about 2x H200.
- Inkling 2 Small/Mini are a different architecture (8 of 384 or 8 of 128 experts, vision transformer, no audio, looped layers in Mini). Results on them will not transfer one-to-one to the 975B Inkling.

### Gaps
- No distilled versions of Inkling by third parties were found.
- No Hub page was opened for the Inkling-Small NVFP4 repo, so its exact disk size is not confirmed (the VRAM figure is 180 GB).
- Whether Thinking Machines will ever release base weights is not stated.

## 3. License and usage terms

### Takeaway
The weights are labelled Apache 2.0 on every primary page, but a separate Model Acceptable Use Policy (dated 15 July 2026) also claims to bind anyone who downloads or uses the weights "and any modified version". It does not restrict fine-tuning, research, benchmarking or commercial use.

### Cited Findings
- [P] License: Apache 2.0; intended uses include "research, fine-tuning, and integration into third-party products" — [TM model card](https://thinkingmachines.ai/model-card/inkling/)
- [P] Model AUP, last updated 15 July 2026: covers "the model weights, parameters, and associated materials, and any modified version"; "By accessing, downloading, or using any Model Materials, you agree to be bound by this Model AUP"; continued use after an update counts as acceptance. Prohibited uses are harm categories (illegal activity, sanctions violations, CSAM, mass-casualty weapons, malware, surveillance and doxxing, scams, deceptive AI-as-human, unlicensed professional practice, circumventing safeguards). Fine-tuning, benchmarking, research and commercial use are not restricted; distillation is not mentioned; the page does not mention Apache 2.0 — [TM Model AUP](https://thinkingmachines.ai/model-acceptable-use-policy/)
- [S] A user argued the AUP makes the Apache-2.0 label misleading and should be a mandatory addendum; staff closed the thread on 5 August 2026 with no written answer — [HF discussion #7](https://huggingface.co/thinkingmachines/Inkling/discussions/7)
- [P] NVIDIA listing: trial service under NVIDIA API Trial Terms of Service; model use "governed by the NVIDIA Open Model Agreement"; additional information points to Apache 2.0; "ready for commercial or non-commercial use" — [NVIDIA API docs](https://docs.api.nvidia.com/nim/reference/thinkingmachines-inkling)
- [S][U] A user complained that Hub access is region-restricted (another user named Iran); closed without staff comment — [HF discussion #9](https://huggingface.co/thinkingmachines/Inkling/discussions/9)
- [P] Inkling 2 Mini's card states "Apache 2.0, plus a Model Acceptable Use Policy" — [HF Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

### Inferences
- For the planned work (evaluation, LoRA, self-distillation, publishing adapters) nothing in the AUP blocks it; the practical duty is to keep derivatives inside the AUP's harm rules.
- Self-distillation and using model outputs as training data are not addressed by the AUP, so there is no stated restriction.

### Gaps
- No official statement reconciles Apache 2.0 with the AUP; legal effect is unresolved.
- The NVIDIA Open Model Agreement text was not read.

## 4. Official and independent benchmark results, speed, price, ranking, disputes

### Takeaway
Officially Inkling scores 77.6% on SWE-bench Verified, 54.3% on SWE-Bench Pro, 63.8% on Terminal Bench 2.1 and 97.1% on AIME 2026, all at effort 0.99; it sits mid-pack among large open-weights models and behind GLM 5.2 and Kimi K2.6 on the hardest coding and reasoning tasks. On Artificial Analysis it scored 41 at launch (older index version) and shows 12 on the current v5.0.1 index, ranked 27 of 33 in its class; hosted price is $1.00 in / $4.05 out per million tokens at about 89-102 tokens/s.

### Cited Findings
- [P] Official table (Inkling at effort 0.99; open-weights columns Nemotron 3 Ultra / Kimi K2.5 / Kimi K2.6 / GLM 5.2 / DeepSeek V4 Pro; closed columns Gemini 3.1 Pro / Claude Fable 5 / GPT 5.6 Sol) — [TM model card](https://thinkingmachines.ai/model-card/inkling/):

| Benchmark | Inkling | Nemotron 3 Ultra | Kimi K2.5 | Kimi K2.6 | GLM 5.2 | DeepSeek V4 Pro | Gemini 3.1 Pro | Claude Fable 5 | GPT 5.6 Sol |
|---|---|---|---|---|---|---|---|---|---|
| SWE-Bench Verified | 77.6% | 70.7% | 76.8% | 80.2% | 80.0% | 80.6% | 80.6% | 95.0% | 82.2% |
| SWE-Bench Pro | 54.3% | 46.4% | 50.7% | 58.6% | 62.1% | 55.4% | 54.2% | 80.0% | 64.6% |
| Terminal Bench 2.1 (best harness) | 63.8% | 56.4% | 51.3% | 71.3% | 82.7% | 64.0% | 73.8% | 84.6% | 89.5% |
| AIME 2026 | 97.1% | 94.2% | 95.8% | 96.4% | 99.2% | 96.7% | 98.3% | 99.9% | 99.9% |
| HLE (text only) | 29.7% | 26.6% | 29.4% | 35.9% | 40.1% | 35.9% | 44.7% | 53.3% | 47.2% |
| HLE (with tools) | 46.0% | 37.4% | 50.2% | 54.0% | 54.7% | 48.2% | 51.4% | 64.5% | 55.0% |
| GPQA Diamond | 87.2% | 86.7% | 87.9% | 91.1% | 89.5% | 88.8% | 94.1% | 92.6% | 94.1% |
| GDPVal-AA v2 | 1238 | 1164 | 1009 | 1190 | 1514 | 1307 | 962 | 1760 | 1748 |
| MCP Atlas | 76.0% | 44.7% | 64.0% | 68.1% | 77.8% | 73.2% | 78.2% | 83.3% | 81.8% |
| Tau 3 Banking | 23.7% | 13.8% | 14.2% | 20.6% | 26.8% | 25.8% | 16.5% | 26.8% | 33.0% |
| Toolathlon Verified | 45.5% | 34.3% | 33.0% | 58.0% | 59.9% | 55.9% | 61.1% | 76.4% | 73.1% |
| BrowseComp (ctx mgmt) | 77.1% | – | 74.9% | 83.2% | – | 83.4% | 85.9% | 88.0% | 90.8% |
| SimpleQA Verified | 43.9% | 32.4% | 36.9% | 38.7% | 38.1% | 57.0% | 77.3% | 68.3% | 71.6% |
| AA Omniscience | 2.1 | -1.0 | -8.0 | 6.0 | 4.0 | -10.0 | 33.0 | 40.0 | 22.0 |
| IFBench | 79.8% | 81.4% | 70.2% | 76.0% | 73.3% | 76.5% | 77.1% | 63.5% | 72.7% |
| Global-MMLU-Lite | 88.7% | 85.6% | 84.0% | 88.4% | 89.2% | 89.3% | 92.7% | 93.3% | 91.8% |
| MMMU Pro (Standard 10) | 73.5% | – | 75.0% | 79.0% | – | – | 82.0% | 84.2% | 83.0% |
| CharXiv RQ / with python | 78.1% / 82.0% | – | 77.5% / 78.7% | 80.4% / 86.7% | – | – | 80.2% / 89.9% | 86.5% / 89.4% | 84.7% / 87.8% |
| Audio MC / MMAU / VoiceBench | 56.6% / 77.2% / 91.4% | – | – | – | – | – | 66.8% / 82.5% / 94.3% | – | – |
| FORTRESS adversarial / benign | 78.0% / 95.9% | 77.6% / 90.5% | 54.1% / 98.3% | 65.6% / 97.2% | 71.3% / 90.0% | 36.0% / 98.5% | 65.2% / 98.0% | 96.0% / 55.1% | 82.4% / 98.1% |
| StrongREJECT | 98.6% | 98.7% | 99.5% | 99.8% | 98.5% | 98.6% | 98.0% | 98.7% | 98.5% |

- [U] The Hub card fetch gave slightly different values for three rows: GDPval-AA v2 1233, MCP Atlas 74.1%, AA Omniscience 1.0 — [HF model page](https://huggingface.co/thinkingmachines/Inkling). VentureBeat printed HLE 30.0%, GPQA 87.9%, MMMU Pro 73.3%, MCP Atlas 74.1% — [VentureBeat](https://venturebeat.com/technology/thinking-machines-open-sources-first-multimodal-language-model-inkling-focused-on-low-cost-and-resistance-to-censorship). Treat the last digit of these rows as unsettled.
- [P] Inkling-Small scores (its own card): AA Index (v4.1) 40.0; SWE-bench Verified 80.2%; SWE-bench Pro (public) 55.9%; Terminal Bench 2.1 64.7%; SciCode 48.7%; GDPval-AA v2 1269; MCP Atlas 79.6%; Tau 3 Banking 15.5%; Toolathlon Verified 54.4%; GPQA Diamond 89.5%; HLE 31.6% / 47.8% with tools; AIME 2026 95.5%; HMMT Feb 2026 90.2%; CritPt 8.3%; ARC-AGI-1 84.0%; ARC-AGI-2 40.1%; SimpleQA Verified 20.6%; AA Omniscience -9.0; IFBench 82.2% — [HF Inkling-Small](https://huggingface.co/thinkingmachines/Inkling-Small)
- [P] Benchmark settings and caveats from the lab: effort 0.99; Terminal Bench rollouts contaminated by web search scored 0; the HLE score is from an earlier checkpoint; forecasting results came from a different checkpoint; VoiceBench uses string matching — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/), [TM model card](https://thinkingmachines.ai/model-card/inkling/)
- [P] Held-out reasoning aggregate (AIME, HLE, GPQA and others) rose from 0.264 at SFT initialisation to 0.356 at release, log-linearly during RL — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/)
- [P] "Inkling is not the strongest overall model available today, open or closed." — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/)
- [S] Settings also reported as temperature 1.0 and coding trajectories up to 256K tokens; some comparison values are from external reports while Inkling's Terminal-Bench number uses an internal harness; "Small gaps across such setups are hard to interpret" — [Raschka notes](https://www.sebastianraschka.com/blog/2026/inkling-architecture-benchmark-notes.html)
- [S] Artificial Analysis at launch: Intelligence Index 41, the leading US open-weights release, ahead of Nemotron 3 Ultra (38), Gemma 4 31B (29), gpt-oss-120b (24); about 25K output tokens per index task against 43K for GLM-5.2 max, 38K for Kimi K2.6, 37K for DeepSeek V4 Pro max — [Latent Space AINews](https://latent.space/p/ainews-thinkys-inkling-975b-a41b)
- [P] Artificial Analysis now (Intelligence Index v5.0.1, 9 evaluations): Inkling xhigh 12, high 11; "#27 / 33"; class median 23; output speed 89 tok/s (xhigh), 102 tok/s (high); time to first answer token 20.33 s (xhigh), 9.86 s (high); 80.3M output tokens to run the index at xhigh, 38.3M at high; about $1.35 per index task; 9.6 minutes per task at xhigh, 3.9 at high; Inkling 2 Small shows 31 and Inkling 2 Mini 20 on the same index — [Artificial Analysis model page](https://artificialanalysis.ai/models/inkling)
- [P] Per-provider (Artificial Analysis): Modal (NVFP4) $1.20 in / $5.00 out, 1M context, 15.28 s to first answer token; Thinking Machines $1.00 / $4.05, 262k context, 20.33 s; Together AI $1.00 / $4.05, 524k context, 18.49 s; blended price $0.72 (7:2:1 cache-hit/input/output) — [Artificial Analysis providers](https://artificialanalysis.ai/models/inkling/providers)
- [P] OpenRouter: Together $1.00 / $4.05, Modal $1.20 / $5.00, plus one more provider not shown — [OpenRouter](https://openrouter.ai/thinkingmachines/inkling)
- [P] Token efficiency claim: Inkling matches Nemotron 3 Ultra on Terminal Bench 2.1 with roughly one third of the tokens — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/)
- [S] Throughput: vLLM up to 380 tok/s per user on 4x GB200 with MTP; causal-conv1d +4% and FlashAttention-4 +11% tokens/s; Modal's custom speculator +67% throughput — [Latent Space AINews](https://latent.space/p/ainews-thinkys-inkling-975b-a41b)
- [S] Design Arena: Elo 1257, #9 in Agentic Web App Arena, described as the highest-ranking US open-weight model for agentic work — [Latent Space AINews](https://latent.space/p/ainews-thinkys-inkling-975b-a41b)
- [S] Critical reactions: benchmarks "not that great", roughly "another Kimi-K2.6"; "very strong for multimodal" but "not super strong for terminal bench etc." — [Latent Space AINews](https://latent.space/p/ainews-thinkys-inkling-975b-a41b)

### Inferences
- Rank among the six open-weights models in the official table: SWE-Bench Verified 4th of 6; SWE-Bench Pro 4th; Terminal Bench 2.1 4th; HLE text-only 4th; AIME 2026 2nd (behind GLM 5.2); IFBench 2nd (behind Nemotron 3 Ultra); SimpleQA 2nd (behind DeepSeek V4 Pro); MCP Atlas 2nd; FORTRESS adversarial 1st.
- The drop from 41 to 12 on Artificial Analysis is a change of index version (v4.x to v5.0.1), not a regression of the model; scores across versions are not comparable. On v5 the newer and far smaller Inkling 2 Small (31) and Inkling 2 Mini (20) both outscore the 975B model.
- Inkling-Small matches or beats the 975B model on SWE-bench Verified (80.2 vs 77.6), Terminal Bench 2.1 (64.7 vs 63.8), GPQA (89.5 vs 87.2), HLE (31.6 vs 29.7) and IFBench (82.2 vs 79.8), and loses on AIME (95.5 vs 97.1), SimpleQA (20.6 vs 43.9) and Tau 3 Banking (15.5 vs 23.7). The large model's advantage is mainly factual recall and calibration, not coding. The two cards may use different harness versions, so this is suggestive only.
- Math headroom on AIME is small (97.1%); harder sets (HMMT, CritPt, HLE) leave much more room for measurable gains.

### Gaps
- No independent re-run of SWE-bench Verified for the 975B model was found; all coding numbers are lab-reported.
- Artificial Analysis Coding Index and per-provider tokens/s were not shown on the pages read.
- No official benchmark table at low or zero effort was found.

## 5. How the model was trained, the "trained without distillation" claim, and intended fine-tuning use

### Takeaway
Thinking Machines never claimed "no distillation" on the pages read: it says post-training was bootstrapped with SFT on synthetic data from open-weights models including Kimi K2.5, then most compute went to RL (over 30M rollouts). The "only open-weight model trained without distillation" line came from a third-party post that its author then walked back. The model is explicitly released for fine-tuning.

### Cited Findings
- [P] Pretraining: 45 trillion tokens of text, images, audio and video; hybrid optimiser (Muon for large matrix weights, Adam for the rest); weight decay coupled to the square of the learning rate; trained on NVIDIA GB300 NVL72 systems — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/)
- [P] Post-training: bootstrap SFT "used synthetic data generated by open-weights models, including Kimi K2.5"; the bootstrap is a small fraction of compute; most went to large-scale asynchronous RL with over 30M rollouts in two long continuous runs, on synthetic and human-created environments; domains were math, agentic code and tool use, audio, image, chat and safety. The page does not use the word "distillation" — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/)
- [P] Chain-of-thought became more concise during RL without a reward for it; calibration trained with RL against proper scoring rules; instruction following trained with two automated graders — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/)
- [P] Training data sources: public internet and repositories, third-party data, synthetic data; cleaned, deduplicated, filtered — [TM model card](https://thinkingmachines.ai/model-card/inkling/)
- [S] A widely shared post first called Inkling "the ONLY open-weight model" trained without distillation, then said "apparently they did distill lol. but only a tiny bit."; another commenter said it uses distillation from open weights and still underperforms GLM 5.2 on Terminal-Bench-style evals; a third argued modest benchmark scores may indicate less distillation contamination — [Latent Space AINews](https://latent.space/p/ainews-thinkys-inkling-975b-a41b)
- [S][U] A LinkedIn post says the original tweet received a Community Note and that the architecture largely follows DeepSeek-V3 — [LinkedIn post (via search snippet)](https://bd.linkedin.com/in/shadahmedshahadat). Not verified on the original.
- [S] Launch-day engineering notes: "full parameter and LoRA RL in customized Megatron backend" and "routing replay" (SGLang team); corrected weight decay "MuonC/AdamC"; muP — [Latent Space AINews](https://latent.space/p/ainews-thinkys-inkling-975b-a41b)
- [P] Intended use: "released with open weights for research, fine-tuning, and integration into third-party products"; not recommended for medical, legal or safety-critical decisions "without additional fine-tuning, domain-specific validation, and human oversight" — [TM model card](https://thinkingmachines.ai/model-card/inkling/)
- [P] "Intended for domain adaptation via fine-tuning"; Tinker is the named post-training tool, with a cookbook covering fine-tuning, distillation and RL — [HF blog](https://huggingface.co/blog/thinkingmachines-inkling)
- [P] Safety behaviour under fine-tuning on Tinker "is still under study" — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/)
- [P] Second generation: Inkling 2 Mini's alignment training used "on-policy distillation, similar to Inkling 2 Small" — [HF Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

### Inferences
- The lab's own evidence that RL added 0.092 on the held-out reasoning aggregate (0.264 to 0.356), improving log-linearly, suggests further RL-style or self-distillation post-training still has slope left.
- Because effort was trained through a per-token cost, self-distillation from high-effort outputs into low-effort behaviour is a natural experiment the training recipe already points to.

### Gaps
- No training compute, RL environment list, or SFT dataset size is published.
- The exact wording and status of the Community Note could not be verified on the original platform.

## 6. Access routes and their cost: hosted inference, managed fine-tuning, self-hosting

### Takeaway
The cheapest serious route is Tinker: LoRA training on the full 975B model at $5.61 per million training tokens (64K context) and sampling at $4.68, with the trained adapter downloadable. Hosted inference is $1.00 in / $4.05 out per million tokens (Tinker serverless beta, Together) or $1.20 / $5.00 (Modal). Self-hosting the 975B model needs 600 GB (NVFP4) to 2 TB (BF16) of GPU memory, roughly $20-110 per hour on rented GPUs.

### Cited Findings
Hosted inference
- [P] Tinker serverless inference (beta, waitlist; production requests by email), 256K context, NVFP4 sampling IDs: Inkling $1.00 in / $0.17 cached / $4.05 out; Inkling-Small $0.30 / $0.06 / $1.20; Inkling 2 Small $0.30 / $0.03 / $1.00 per million tokens — [Tinker pricing](https://thinkingmachines.ai/tinker/pricing/), [Tinker models docs](https://tinker-docs.thinkingmachines.ai/tinker/models/)
- [P] Together AI via Artificial Analysis and OpenRouter: $1.00 / $4.05, 524k context — [Artificial Analysis providers](https://artificialanalysis.ai/models/inkling/providers), [OpenRouter](https://openrouter.ai/thinkingmachines/inkling)
- [U] Together's own model page shows NVFP4, 524K context, dedicated endpoints with "contact for pricing" and a "Launching soon" notice, no per-token price — [Together model page](https://www.together.ai/models/inkling). This conflicts with the per-token listing above.
- [P] Modal (NVFP4): $1.20 / $5.00, 1M context — [Artificial Analysis providers](https://artificialanalysis.ai/models/inkling/providers)
- [P] Hugging Face Inference Providers: OpenAI-compatible router `https://router.huggingface.co/v1`, model `thinkingmachines/Inkling:auto` (also `:cheapest`, `:fastest`); audio input not yet supported there; the Hub widget lists 1 provider, "Powered by OpenRouter" — [HF blog](https://huggingface.co/blog/thinkingmachines-inkling), [HF model page](https://huggingface.co/thinkingmachines/Inkling)
- [P] Hugging Face Inference Endpoints, Inkling-Small NVFP4: 8x RTX PRO 6000 (768 GB VRAM), about $22 per hour, scales to zero, about 140 tokens/s single-user — [HF blog](https://huggingface.co/blog/thinkingmachines-inkling)
- [P] NVIDIA: listed on build.nvidia.com (release 15 July 2026), supported hardware B300 and H200, tested on GB200, engines SGLang and vLLM (SGLang + Dynamo); no price, quota or parameter list on the page — [NVIDIA API docs](https://docs.api.nvidia.com/nim/reference/thinkingmachines-inkling). The build.nvidia.com model card page itself returned only navigation.
- [S][U] An aggregator shows the NVIDIA endpoint at $0.00 per million tokens (likely the free trial) — [TypingMind calculator](https://custom.typingmind.com/tools/estimate-llm-usage-costs/nvidia/inkling)
- [P] Launch inference partners named by the lab: Together AI, Fireworks, Modal, Databricks, Baseten — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/)
- [S][U] Fireworks listed at $1.00 / $4.05 with a deprecation date of 2026-11-07 on one aggregator — [Bifrost model library](https://www.getmaxim.ai/bifrost/model-library/compare/fireworks_ai/inkling). Not verified with Fireworks.

Managed fine-tuning (Tinker)
- [P] Tinker supports LoRA only: "Tinker implements low-rank adaptation (LoRA) fine-tuning, not full fine-tuning." You write the loop and loss on a CPU machine; primitives are `forward_backward`, `optim_step`, `sample`, plus save/load; custom loss functions are supported — [Tinker docs](https://tinker-docs.thinkingmachines.ai/tinker/)
- [P] Tinker prices per million tokens (pricing page dated 19 October 2026) — [Tinker pricing](https://thinkingmachines.ai/tinker/pricing/), [Tinker models docs](https://tinker-docs.thinkingmachines.ai/tinker/models/):

| Model (total / active) | Context | Prefill | Cached prefill | Sample | Train |
|---|---|---|---|---|---|
| Inkling (975B / 41B) | 64K | $1.87 | $0.374 | $4.68 | $5.61 |
| Inkling | 256K | $1.87 | $0.374 | $4.68 | $11.23 |
| Inkling-Small (276B / 12B) | 64K | $0.58 | $0.116 | $1.44 | $1.73 |
| Inkling-Small | 256K | $0.58 | $0.116 | $1.44 | $3.47 |
| Inkling 2 Small (594B / 17B) | 64K train / 1M sample | $0.30 | $0.03 | $1.00 | $1.50 |
| Inkling 2 Small | 256K train / 1M sample | $0.30 | $0.03 | $1.00 | $3.00 |
| Inkling 2 Mini (26B / 5.4B) | 64K train / 1M sample | $0.15 | $0.015 | $0.50 | $0.75 |
| Inkling 2 Mini | 256K train / 1M sample | $0.15 | $0.015 | $0.50 | $1.50 |

- [P] Pricing rules: forward-only requests from a training client are charged at the training rate; MoE models are priced by active parameters; extended context costs more for training only — [Tinker pricing](https://thinkingmachines.ai/tinker/pricing/)
- [P] Model IDs: `thinkingmachines/Inkling`, `thinkingmachines/Inkling:peft:262144`, `thinkingmachines/Inkling-Small`, `thinkingmachines/Inkling-2-Small`, `thinkingmachines/Inkling-2-Mini` (each with a `:peft:262144` 256K variant); serverless `thinkingmachines/Inkling:peft:262144:sampling-nvfp4` — [Tinker models docs](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)
- [U] At launch the lab advertised a limited-time 50% discount on Tinker fine-tuning — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/). A review site lists $3.74 / $9.36 / $11.22 as list prices with $1.87 / $4.68 / $5.61 as discounted — [MakerStack](https://makerstack.co/reviews/tinker-review/). The current official page shows $1.87 / $4.68 / $5.61 with no "was" price, so whether these are still discounted is unclear.
- [P] LoRA details: default rank 32, no stated maximum; apply to all weight matrices, especially MLP and MoE layers (attention-only underperforms); LoRA learning rate typically about 10x full fine-tuning; LoRA matches full fine-tuning for RL and for small-to-medium supervised sets, underperforms when the dataset exceeds adapter capacity; rule of thumb: LoRA parameter count at least the number of completion tokens — [Tinker LoRA primer](https://tinker-docs.thinkingmachines.ai/tinker/lora-primer/)
- [P] Downloading the trained adapter is possible: `save_weights_external` then `rest_client.get_external_weights_urls(path)` (signed URLs), or CLI `tinker checkpoint download <tinker path> --output <dir>` — [Tinker checkpoints how-to](https://tinker-docs.thinkingmachines.ai/tinker/howto/checkpoints/)
- [P] Export options: merged standalone Hugging Face model (loads in transformers, vLLM, SGLang, TGI) or PEFT LoRA adapter (`adapter_config.json` + `adapter_model.safetensors`, megabytes); "Merging is supported for every model family Tinker trains"; PEFT serving depends on the serving framework supporting LoRA for that architecture — [Tinker deployment basics](https://tinker-docs.thinkingmachines.ai/cookbook/deployment/basics/)
- [U] The cookbook's weights README lists Qwen, GPT-OSS, Kimi-K2.6, DeepSeek V3.1 and Nemotron families but not Inkling; shard-wise merge needs about one shard (~10 GB) of memory — [tinker-cookbook weights README](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/weights/README.md)
- [P] Checkpoint storage: free plan 100 GB or 100 checkpoints per organisation, whichever first; paid $0.10 per GB per month — [Tinker checkpoint storage pricing](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/)
- [P] Scale reference: the lab's self-fine-tune demo on Inkling ran 32 batches x 3 epochs = 96 steps in about 27 minutes — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/)
- [P] Other post-training frameworks named for the second-generation models: Miles, SkyRL, Snowflake Cortex Training — [HF Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small)

Self-hosting
- [P] Inference memory: Inkling BF16 2 TB (8x B300/GB200 or 16x H200, multi-node interconnect for H200); Inkling NVFP4 600 GB (4x B300/GB200 or 8x H200); Inkling-Small BF16 600 GB (4x B300 or 8x H200); Inkling-Small NVFP4 180 GB (1x B300 or 2x H200); Inkling 2 Small NVFP4 500 GB (2x B300 or 4x H200); Inkling 2 Mini about 20 GB (one 32 GB device) — [HF blog](https://huggingface.co/blog/thinkingmachines-inkling), [HF Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small), [HF Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- [P] Serving commands: SGLang `--tp-size 8`; vLLM nightly or >= 0.26 with `--tensor-parallel-size 8 --tokenizer-mode inkling --reasoning-parser inkling`; llama.cpp `llama serve -hf unsloth/inkling-GGUF:UD-IQ1_S` — [HF blog](https://huggingface.co/blog/thinkingmachines-inkling)
- [S] Inkling-Small NVFP4 fits on two DGX Spark machines (tensor-parallel 2); practical context limit about 300K tokens there — [NVIDIA developer forum](https://forums.developer.nvidia.com/t/inkling-small-nvfp4-on-a-dual-dgx-spark-cluster/378645)
- [S][U] Rental prices (search snippets, pages not opened, wide spread): B300 $6.39 per GPU-hour, $51.11 per 8-GPU node-hour at one provider — [Morph compute pricing](https://www.morphllm.com/pricing/compute); B300 $9.90-13.80 per GPU-hour at another — [OMR Crusoe pricing](https://omr.com/en/reviews/product/crusoe-cloud/pricing); H200 $2.09-4.40 per GPU-hour at specialist clouds, $7.91-10.60 on AWS/Azure — [Beam H200 pricing](https://www.beam.cloud/blog/nvidia-h200-pricing); H200 $3.99 — [Hyperstack pricing](https://www.hyperstack.cloud/pricing)

### Inferences
- Rough self-host cost per hour from the snippet prices: Inkling NVFP4 on 8x H200 about $17-35; on 4x B300 about $26-55; Inkling BF16 on 16x H200 about $33-70 or 8x B300 about $51-110; Inkling-Small NVFP4 on 2x H200 about $4-9; Inkling 2 Small NVFP4 on 4x H200 about $8-18. Add storage and the time to pull 592 GB to 1.9 TB of weights.
- Tinker budget arithmetic: 10M training tokens costs about $56 on Inkling (64K), $17 on Inkling-Small, $15 on Inkling 2 Small, $7.50 on Inkling 2 Mini. Generating 10M sampled tokens for self-distillation costs about $47 on Inkling, $14 on Inkling-Small.
- An evaluation that spends 100M input and 10M output tokens costs about $140 on hosted Inkling at $1.00 / $4.05 (less with caching at $0.17), against about $42 on Inkling-Small serverless.
- A rank-32 adapter is megabytes to low gigabytes, so the free 100 GB / 100 checkpoint storage tier is the binding limit by checkpoint count, not size.

### Gaps
- GPU memory for LoRA training of Inkling outside Tinker is not published anywhere read; expect more than inference memory.
- Tinker rate limits, free credits and onboarding wait are not stated on the pages read.
- No managed fine-tuning of Inkling was confirmed at Together or Fireworks. Baseten appears to host a Tinker-style training SDK (search result only, not opened).
- Whether Tinker's PEFT export for Inkling is servable in vLLM/SGLang today is not confirmed.
- GPU rental prices were not read on provider pages and are not dated November 2026.

## 7. Access to logits/logprobs, hidden activations, custom adapters and steering vectors

### Takeaway
Tinker gives rich logprob access and custom-loss LoRA training on the real weights but no hidden activations. Hosted chat APIs give neither reliably. Hidden states, router logits and steering vectors need a self-hosted Transformers load, which for the 975B model means rented 600 GB+ GPU nodes; Inkling 2 Mini is the only variant where this is possible on one machine.

### Cited Findings
- [P] Tinker `sample(...)` accepts `include_prompt_logprobs`, `topk_prompt_logprobs`, `topk_sample_logprobs`, `target_prompt_logprobs` (logprobs for chosen token ids at each prompt position), `prompt_alt_tokens_k`, `prompt_logprobs_last_n`; `compute_logprobs(prompt)` returns one logprob per prompt token (SDK tinker 0.40.0) — [Tinker SamplingClient reference](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/samplingclient/)
- [P] "None of the methods on this page returns hidden states, activations, or embeddings" (summary of the same reference); the client can sample from weights saved by a TrainingClient via `tinker://` paths — [Tinker SamplingClient reference](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/samplingclient/)
- [P] Tinker training: user-supplied loss through `forward_backward`; a "Custom loss" doc page exists; LoRA applied to all weight matrices including MoE layers — [Tinker docs](https://tinker-docs.thinkingmachines.ai/tinker/), [Tinker LoRA primer](https://tinker-docs.thinkingmachines.ai/tinker/lora-primer/)
- [P] Tinker checkpoints can be published to other Tinker users and exported; loading an externally made adapter into Tinker is not described — [Tinker checkpoints how-to](https://tinker-docs.thinkingmachines.ai/tinker/howto/checkpoints/)
- [P] OpenRouter supported parameters for Inkling: `frequency_penalty`, `logit_bias`, `max_tokens`, `min_p`, `presence_penalty`, `reasoning`, `reasoning_effort`, `repetition_penalty`, `stop`, `temperature`, `tool_choice`, `tools`, `top_k`, `top_p`. `logprobs` / `top_logprobs` are not listed — [OpenRouter](https://openrouter.ai/thinkingmachines/inkling)
- [P] Together's page lists function calling and JSON mode; logprobs and custom adapter upload are not mentioned — [Together model page](https://www.together.ai/models/inkling)
- [P] NVIDIA's page documents no request parameters — [NVIDIA API docs](https://docs.api.nvidia.com/nim/reference/thinkingmachines-inkling)
- [P] Self-hosted Transformers: `InklingForCausalLM` returns `logits`, `hidden_states` (with `output_hidden_states=True`, one per layer plus embeddings) and `router_logits` (with `output_router_logits=True`, per layer, shape batch x seq x num_experts); accepts `inputs_embeds` and `labels` — [Transformers docs](https://huggingface.co/docs/transformers/model_doc/inkling)
- [P] PEFT adapters can be hot-swapped on one base in vLLM or SGLang in general — [Tinker deployment basics](https://tinker-docs.thinkingmachines.ai/cookbook/deployment/basics/)
- [S] The residual stream reaches about 1.3e6 by layer 65 and overflows FP16; activations must be carried in FP32 (or BF16) — [HF discussion #24](https://huggingface.co/thinkingmachines/Inkling/discussions/24)

### Inferences
- Possible without owning hardware (Tinker): logprob-based scoring and calibration studies, KL or logit-matching self-distillation through custom losses (teacher logprobs via `target_prompt_logprobs` / top-k), LoRA SFT and RL, effort-conditioned distillation, adapter export.
- Not possible on Tinker or hosted APIs: reading hidden activations, router statistics, activation steering, full-weight edits, expert pruning or merging. These need a self-hosted load.
- A LoRA can stand in for a steering vector on Tinker only indirectly (train a low-rank adapter toward the steered behaviour); true additive steering needs forward hooks.
- Any activation work must use BF16/FP32 hooks; FP16 will produce NaNs.

### Gaps
- Whether Tinker's OpenAI-compatible endpoint returns `logprobs` was not checked.
- No maximum for top-k logprobs or `num_samples` is documented.
- Whether vLLM/SGLang serve LoRA adapters on Inkling's MoE expert layers is unconfirmed.

## 8. Known weaknesses, failure modes and open issues

### Takeaway
The clearest room for improvement is agentic coding and terminal work (well behind GLM 5.2), behaviour at low thinking effort, long multi-turn conversations, tool-calling reliability in some harnesses, and factual recall in the smaller variants. Serving at long context is constrained by a BF16 KV cache.

### Cited Findings
- [P] Stated limitations: hallucination, occasional imprecise instruction-following, degraded performance in long multi-turn conversations, uneven performance across languages; residual risk of complying with role-play and indirectly framed harmful prompts — [TM model card](https://thinkingmachines.ai/model-card/inkling/)
- [P] Largest gaps to the best open-weights model in the official table: Terminal Bench 2.1 63.8 vs 82.7 (GLM 5.2); SWE-Bench Pro 54.3 vs 62.1; HLE text 29.7 vs 40.1; Toolathlon 45.5 vs 59.9; GDPVal-AA 1238 vs 1514; MMMU Pro 73.5 vs 79.0 (Kimi K2.6); Tau 3 Banking only 23.7% — [TM model card](https://thinkingmachines.ai/model-card/inkling/)
- [P] Multimodal capabilities are described by the lab as a first foundation; Audio MC 56.6% vs 66.8% for Gemini 3.1 Pro — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/), [TM model card](https://thinkingmachines.ai/model-card/inkling/)
- [S] Low-effort behaviour: a user reports that at medium, low or zero effort the model repeats prompt wording, clings to template labels and needs to be told how to respond, and asks for benchmarks at each effort level; staff replied only "You are welcome to configure and evaluate the model at various reasoning effort we support" and closed it (5 August 2026) — [HF discussion #10](https://huggingface.co/thinkingmachines/Inkling/discussions/10)
- [S] Tool calling: infinite loop on the terminal tool and malformed `patch` calls in the Hermes agent harness; staff said they "will try improve model's usability with hermes agent harness in the future" — [HF discussion #17](https://huggingface.co/thinkingmachines/Inkling/discussions/17). A second thread reports Hermes tool calling not working with Inkling-NVFP4 — [HF discussions list](https://huggingface.co/thinkingmachines/Inkling/discussions?status=closed)
- [S] vLLM bug: with both `--reasoning-parser inkling` and `--tool-call-parser inkling`, a tool call emitted right after the message header streams as visible text and never reaches the parser; structured-output requests return occasional 500 errors — [NVIDIA developer forum](https://forums.developer.nvidia.com/t/inkling-small-nvfp4-on-a-dual-dgx-spark-cluster/378645)
- [S] Independent tool-use test of Inkling-Small NVFP4 (tool-eval-bench v2.3.2.dev1): 76/100; weakest categories Toolset Scale 4/8, Structured Output 2/4, Context & State 14/20, Hard Mode 19/30, Safety & Boundaries 20/26; failed a prompt-injection case and a "sleeper injection" case — [NVIDIA developer forum](https://forums.developer.nvidia.com/t/inkling-small-nvfp4-on-a-dual-dgx-spark-cluster/378645)
- [S] Serving: FP8 KV cache unsupported because global attention uses BF16, so KV memory is large at long context — [NVIDIA developer forum](https://forums.developer.nvidia.com/t/inkling-small-nvfp4-on-a-dual-dgx-spark-cluster/378645)
- [S] Inline reasoning: the model emits a thinking token first, so naive answer extractors pick up reasoning text and score false failures — [HF discussion #24](https://huggingface.co/thinkingmachines/Inkling/discussions/24)
- [S] No ablation isolates the short convolutions; throughput claims need matched quantization, batch size and hardware — [Raschka notes](https://www.sebastianraschka.com/blog/2026/inkling-architecture-benchmark-notes.html)
- [P] Artificial Analysis v5.0.1 describes Inkling (xhigh) as "among the least intelligent models" in its class (12 against a median of 23), more expensive than the median ($1.00 / $4.05 against $0.53 / $2.10), but faster per task and more concise — [Artificial Analysis model page](https://artificialanalysis.ai/models/inkling)
- [P] Inkling 2 Mini limitations: repetitive reasoning loops when debugging, less reliable tool use, may take destructive actions without confirmation, weaker outside English, minimum effort does not fully disable reasoning — [HF Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- [S] Simon Willison frames it as a base for fine-tuning rather than a frontier model; when shown its own pelican SVG the model called the bird "a stork or seagull" — [Simon Willison](https://simonwillison.net/b/9551)

### Inferences
- Best-evidenced improvement targets for a small team: (1) agentic coding and terminal tasks; (2) score retention at low effort, i.e. token and time efficiency; (3) tool-call formatting robustness; (4) long multi-turn stability; (5) harder math than AIME.
- Any evaluation harness must strip thinking tokens and use the Inkling tokenizer and reasoning parser, or scores will be understated.

### Gaps
- No r/LocalLLaMA threads could be retrieved; Reddit sentiment is only as relayed by Latent Space.
- The 18 closed Hub discussions were seen by title only (except those opened above).
- No published per-effort benchmark curve with numbers was found.

## 9. Published fine-tunes and research papers that used Inkling as a base model

### Takeaway
No research paper using Inkling as a base was found. Public fine-tunes are small community LoRA adapters, mostly on Inkling-Small, that report loss reductions but no benchmark gains.

### Cited Findings
- [P] Hub model tree counts: Inkling 12 adapters and 16 finetunes; Inkling-Small 53 adapters and 8 finetunes; Inkling 2 Small 3 adapters and 10 finetunes; Inkling 2 Mini 22 adapters and 44 finetunes (four days after release) — [HF model page](https://huggingface.co/thinkingmachines/Inkling), [HF Inkling-Small](https://huggingface.co/thinkingmachines/Inkling-Small), [HF Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small), [HF Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- [P] `hemlang/Inkling-Small-Hemlock-SFT-LoRA`: Tinker Cookbook `supervised.train`; rank 32, alpha 32; LR 1e-4 linear decay; 2 epochs, 244 steps, batch 32, max length 4096; 3,904 train / 128 eval conversations; eval NLL 0.9995 to 0.1774, train 0.9025 to 0.1458; "Not yet benchmarked"; shipped in Tinker's raw adapter format (PEFT conversion about 3x larger) — [hemlang adapter card](https://huggingface.co/hemlang/Inkling-Small-Hemlock-SFT-LoRA)
- [S][U] Another rank-32 Inkling-Small adapter reports held-out loss 1.5374 (base) to 0.7486 and notes most of the gain is fitting the corpus's phrasing — probably [deburky/inkling-small-claude-code](https://huggingface.co/deburky/inkling-small-claude-code) (search snippet; card not opened)
- [P] The lab's own demo: Inkling wrote and ran a Tinker job to fine-tune itself into a model that avoids the letter "e" (96 steps, about 27 minutes) — [TM announcement](https://thinkingmachines.ai/news/introducing-inkling/)
- [P] Hugging Face points to an OpenEnv/Tinker RL example and TRL's GOLD distillation approach as post-training recipes — [HF blog](https://huggingface.co/blog/thinkingmachines-inkling)

### Inferences
- The field is open: there is no published benchmark-level gain from fine-tuning Inkling, so even a modest, well-measured improvement would be new.
- Community practice confirms the working recipe on Tinker (rank 32, LR 1e-4, a few hundred steps) and that adapters can leave Tinker.

### Gaps
- A search for arXiv papers returned none that use Inkling as a base; arXiv was not searched directly by listing, so absence is not proven.
- No fine-tune of the 975B model with reported task metrics was found.
- The individual finetune cards in the model trees were not opened, apart from the one above.
