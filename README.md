<div align="center">

# 🐟 NemoChonk-3090

### A 95B MoE on one RTX 3090. 100+ tok/s. 256K context. 32 GB of RAM.

**Mistral 5 Nano (95B total · 6.7B active) running locally at ~120 tok/s on a single consumer GPU, with a quality-first 3-bit quant measured against the full-precision reference.**

`1× RTX 3090 (24 GB)` · `24 GiB RAM limit, swap off` · `zero expert reads from disk` · `MTP speculative decoding` · `KV FP8`

[**🤗 GGUF on Hugging Face**](https://huggingface.co/OrtariaCore/NemoChonk-Nano-95B-Q3K-GPTQ-GGUF) · [**Benchmarks**](#-speed) · [**Quality**](#-quality-measured-not-vibes) · [**Quick start**](#-quick-start) · [**How it works**](#-how-it-fits)

*Part of [**OrtariaCore**](https://github.com/OrtariaCore): big models, tuned to the bone for one 24 GB GPU + 32 GB of RAM.*

</div>

---

## ⚡ TL;DR

| | |
|---|---|
| 🚀 **Generation** | **124 tok/s** short prompts · **100+ tok/s up to 128K** · **89 tok/s at 256K** |
| 📥 **Prefill** | up to **~2,800 tok/s** · a 242K-token prompt ingested in **~3 min 45 s** |
| 🎯 **Quality** | exact KL divergence **0.036** vs the BF16 reference · **94 % top-1** token agreement · **59/60** on a 60-task functional bench (official API: 60/60) |
| 🧠 **Memory** | fits a **24 GB GPU + 32 GB RAM** PC (tested under a hard 24 GiB RAM cgroup, swap off) |
| 📦 **File** | one 45.7 GB GGUF: dense layers Q8_0, routed experts Q3_K (GPTQ) |

> No “lossless” claims, no cherry-picked tokens/s. Every number below comes from a logged run on the hardware described, with the exact command in this repo.

---

## 🚀 Speed

RTX 3090 24 GB · Ryzen 9 5900X · `MemoryMax=24G`, `MemorySwapMax=0` · greedy decoding · MTP depth 2 · 256K-capable profile (6,500 experts resident in VRAM, the rest pinned in RAM).

| Context filled | Generation | Prefill | Needle recall |
|---|---:|---:|:---:|
| Short prompt | **124.6 tok/s** | – | – |
| 8K | **112–116 tok/s** | 2,040–2,500 tok/s | ✅ |
| 32K | **96–106 tok/s** | 2,790 tok/s | ✅ |
| 64K | **99.5 tok/s** | 2,607 tok/s | – |
| 128K | **106.2 tok/s** | 2,150 tok/s | ✅ |
| **256K** (242,519 tokens) | **89.1 tok/s** | 1,077 tok/s | ✅ |

- MTP (the model's own multi-token-prediction head) is **bit-exact**: same output with and without it, just faster. At 256K: 89 tok/s with MTP vs 68 without.
- The 256K figure is measured on a natural answer (~110 tokens, short reasoning + answer). Very short answers (< 10 tokens) are dominated by the first-token expert loads and look slower.
- Ranges = spread across runs and chunk settings, not best-of-N.

---

## 🎯 Quality: measured, not vibes

3 bits per weight is not free. So we measured it properly, against the **unquantized reference** (BF16 dense layers + the native MXFP4 experts Mistral ships), with an **exact FP64 KL divergence over the full 262,144-token vocabulary** (no top-k approximation), on 31 held-out prompts / 4,960 positions (French, code, reasoning, long context).

| Quant (same size, same format) | Exact KLD ↓ | Median | p99 | Top-1 agreement ↑ | Top-1 in top-5 |
|---|---:|---:|---:|---:|---:|
| Q3_K + imatrix (standard recipe) | 0.0510 | – | – | 92.8 % | – |
| **NemoChonk Q3_K GPTQ (this release)** | **0.0362** | **0.0029** | **0.42** | **93.95 %** | **99.86 %** |

**−29 % KL divergence for exactly the same bytes and the same runtime speed** (it's even slightly faster: better-matching tokens get accepted more often by MTP).

How: full-Hessian GPTQ on every routed expert, two coordinate-descent passes on the Q3_K scales, asymmetric GPTAQ correction, calibrated on 350K tokens of chat-formatted data, with **zero overlap** with the evaluation prompts (checked).

### Functional bench: 60 tasks vs the official API

60 self-written tasks, all auto-graded (unit tests, exact answers, JSON schemas, format constraints): none copied from public benchmarks, to avoid contamination.

| Category | Official API (`mistralai/mistral-5-nano`) | NemoChonk local |
|---|:---:|:---:|
| Python (hidden unit tests) | 20/20 | 20/20 |
| Math & reasoning | 15/15 | 15/15 |
| French (verifiable constraints) | 10/10 | 9/10 |
| JSON extraction | 10/10 | 10/10 |
| Long context (6–8K, multi-hop) | 5/5 | 5/5 |
| **Total** | **60/60** | **59/60** |

This table records the original run, before the server sent Tekken v15 reasoning settings. The local model repeated a phrase on the French acrostic task F06 until the 16K token limit. With the corrected template and the same client settings, F06 passed in 586 tokens and all ten retested controls still passed. The other 49 tasks have not been rerun.

The original tasks, graders, raw answers and comparison script are in [`eval/`](eval/) (`python3 eval/compare.py ref_openrouter nano_fix16k`).

### 🎨 Visual one-shot test vs the official API

Five creative coding prompts ([`eval/visual/prompts.json`](eval/visual/prompts.json)), **one attempt each, identical settings on both sides**: `reasoning_effort=low`, temperature 1.0, top_p 1.0, min_p 0.005 (Mistral defaults), seed 191226, 32K output cap. Screenshots taken in Chromium.

| Prompt | Official API | NemoChonk local (RTX 3090) | Better result |
|---|---|---|:---:|
| Three.js isometric bakery at night | failed 3× at 32K tokens; succeeded uncapped in 39,650 tok · 104 s | 11,455 tok · 102 s | **local** |
| Animated solar system (canvas) | 8,597 tok · 27 s | 8,994 tok · 82 s | **local** |
| Skeuomorphic OP-1 synth (HTML/CSS) | 26,442 tok · 78 s | 7,962 tok · 67 s | API |
| Three.js voxel island | 13,612 tok · 48 s | 9,727 tok · 90 s | API |
| Landing page | 11,675 tok · 27 s | 9,707 tok · 80 s | API |

**API 3 · local 2.** The 3-bit build holds its own and often needs far fewer tokens. The API is 2–3× faster in wall-clock time. One seed per prompt and a subjective visual judgement: treat this as a sample, not a benchmark.

**Side-by-side screenshots** (left: official API · right: NemoChonk local):

![Bakery](assets/visual-comparison/bakery.png)
![Solar system](assets/visual-comparison/solar.png)
![Synth](assets/visual-comparison/synth.png)
![Voxel island](assets/visual-comparison/voxel.png)
![Landing page](assets/visual-comparison/landing.png)

---

## 🧩 How it fits

A 95B MoE is ~38 GB even at ~3.4 bits. The trick is to never touch the disk and keep the GPU fed:

- **Experts split VRAM / pinned RAM.** ~6,500 routed experts live on the GPU; the rest sit in pinned host RAM and are streamed over PCIe on demand, with an LRU + prompt-aware hotlist so the next token's experts are usually already there.
- **Async expert pipeline.** H2D expert copies overlap compute; prefill streams experts layer by layer, so a 256K prompt runs at ~1,000+ tok/s instead of crawling.
- **FP8 KV + FP8 sparse-attention indexer.** ~5.1 KiB per token: 256K of context costs ~1.3 GB.
- **Custom CUDA kernels for the 3090.** High-occupancy Q3_K MoE mat-vecs, Tensor-Core attention for prefill and decode, warp-level router, fused small ops, CUDA graphs.
- **Bit-exact MTP.** The draft/verify path was rewritten so speculative decoding never changes the output.
- **Tokenizer fix.** Numbers are now split exactly like Mistral's Tekken tokenizer (`4729` → `4` · `729`). The old digit-by-digit split silently broke exact recall of numbers at very long context.

---

## 🏁 Quick start

```bash
# 1. Build (Linux, CUDA toolkit, sm_86)
git clone https://github.com/OrtariaCore/NemoChonk-3090
cd NemoChonk-3090
make -j8 cuda CUDA_ARCH=sm_86

# 2. Get the model (45.7 GB)
hf download OrtariaCore/NemoChonk-Nano-95B-Q3K-GPTQ-GGUF nano-q8d-q3k-opt.gguf --local-dir models/

# 3. Serve: OpenAI-compatible API on :8080, 256K-capable profile
./scripts/serve-256k.sh models/nano-q8d-q3k-opt.gguf
```

Then point any OpenAI-compatible client (Open WebUI, Continue, your agent…) at `http://127.0.0.1:8080/v1`.

### Reasoning and long answers

For a well-defined task, start with `"reasoning_effort": "low"` on `/v1/chat/completions`. The server defaults to `high` when you omit the effort. Use `max` for harder tasks. For compatibility, `none`, `minimal` and `"thinking": false` select `low`, and `medium` selects `high`.

The server already uses [Mistral’s recommended sampling settings](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview#usage-guidelines). Clients that override the defaults can send these fields in the request.

```json
{
  "reasoning_effort": "low",
  "temperature": 1.0,
  "top_p": 1.0,
  "min_p": 0.005
}
```

`max_tokens` covers both reasoning and the final answer. For long HTML tasks we used 32,768 output tokens with a 36,864-token context. Check `finish_reason` and use the final `message.content`. A `length` result can leave only a draft in `reasoning_content`.

On five single-page HTML prompts at temperature zero, sending the correct `low` setting raised the number of complete pages rendering in Chromium from 2/5 to 5/5. Total output fell from 148,386 to 88,325 tokens. With the sampling settings above, all five also rendered in one run with seed 191226, using 47,845 tokens. These are small-sample completion checks. Visual quality varies.

### 👁️ Vision (images)

NemoChonk sees images too. The Mistral 5 vision encoder runs on the GPU next to the text model, with all 6,500 expert slots kept, so text speed doesn't change.

```bash
# Vision encoder (1.7 GB, Q8_0)
hf download OrtariaCore/NemoChonk-Nano-95B-Q3K-GPTQ-GGUF mistral5-nano-vision-q8_0.gguf --local-dir models/

# Add to the server command (32K context profile)
DS4_M5_PREFILL_CHUNK=2048 DS4_M5_LONG_CHUNK=2048 DS4_M5_VISION_PIN=1 \
  ... --vision models/mistral5-nano-vision-q8_0.gguf
```

Send a PNG or JPEG as a base64 data URL in an `image_url` content item next to your text in `/v1/chat/completions`.

| Image | Encode time on the 3090 |
|---|---:|
| 448 px | 0.13 s |
| 1200 × 630 | 1.1 s |
| 1024 × 1024 | 1.7 s |
| 1540 × 1540 (max) | 7.8 s |

Measured with the text model loaded, 24 GiB VRAM + 24 GiB RAM cap. GPU encoder output matches the CPU reference encoder (min cosine 0.99997 over 2,598 vision tokens). Text with vision loaded: 123.5 tok/s generation, 2,564 tok/s prefill. `DS4_M5_VISION_PIN=1` uses ~1.06 GiB of extra host RAM.

Images larger than 1540 px on the longest side are scaled down (Mistral's limit). For very tall screenshots, split the page into columns first, or small text gets lost.

### 🤖 Lazy mode: let your agent do it

Paste this into Claude Code, Codex, Cursor, OpenCode, Aider or any coding agent:

> *Read https://github.com/OrtariaCore/NemoChonk-3090/blob/main/AGENT_SETUP.md and set it up on this machine. Follow it exactly, stop and ask me before anything that needs sudo.*

It checks your GPU/RAM/disk, builds for your card, downloads and verifies the model, picks the right VRAM cache size, starts the server, measures your real tok/s and wires it into your tools.

<details>
<summary><b>Full server command (256K profile)</b></summary>

```bash
LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
DS4_CUDA_NO_Q8_F16_CACHE=1 \
DS4_CUDA_END_STREAM_SYNC=1 \
DS4_CUDA_MODEL_COPY_CHUNK_MB=16 \
DS4_M5_RAM_TIER=1 \
DS4_M5_HOTLIST=assets/hotlist.txt \
DS4_M5_SHADOW_SLOTS=0 \
DS4_M5_SEG_GRAPH=1 \
DS4_M5_PREFILL_CHUNK=512 \
DS4_M5_LONG_CHUNK=512 \
DS4_M5_ADAPT_TOTAL=1200 \
DS4_M5_MTP_DRAFT_VOCAB=98304 \
./ds4-server --cuda -m models/nano-q8d-q3k-opt.gguf -c 262144 \
  --ssd-streaming --ssd-streaming-cache-experts 6500 \
  --mtp --mtp-draft 2 --host 127.0.0.1 --port 8080
```

- GPU also drives your display? Use `--ssd-streaming-cache-experts 6150`.
- Only need ≤ 32K? `-c 36864 --ssd-streaming-cache-experts 6800 DS4_M5_PREFILL_CHUNK=2048` gives a few extra tok/s.
- Don't set `DS4_M5_GDP_WY_TF32=1`: faster, but it measurably hurts long-context recall.

</details>

---

## 🖥️ Requirements

| | Minimum tested |
|---|---|
| GPU | NVIDIA RTX 3090 24 GB (sm_86) |
| RAM | 32 GB (the server process stays under 24 GiB; leave the rest to the OS) |
| Disk | 46 GB for the GGUF (read once at load, then never again) |
| OS | Linux (or WSL2), NVIDIA driver + CUDA toolkit 12+ (measured with CUDA 13.3, driver 610.43) |

Other 24 GB Ampere/Ada cards should work; only the 3090 has been measured.

---

## ⚠️ Honest limits

- **It's a 3-bit quant.** KLD 0.036 is good for Q3, but it is not the full-precision model. If you have 80 GB of VRAM, run the original.
- **Single user.** Tuned for one request at a time on one GPU; no batching.
- **The 24 GiB RAM limit was enforced with a cgroup on a bigger machine**, not on a physical 32 GB PC. Close your browser tabs.
- **Reasoning can still consume the output budget.** The model supports low, high and max effort. Even low can take thousands of tokens.
- Long-context speed depends on answer length: the first tokens after a huge prompt pay for expert loads.
- **Vision is tested at 32K context.** With a 256K context there is less VRAM headroom for the largest images. Very tall screenshots lose small details.

---

## 🙏 Credits

- The original upstream README is kept as [`README-ds4-upstream.md`](README-ds4-upstream.md).
- **[antirez/ds4](https://github.com/antirez/ds4)** (DwarfStar) by Salvatore Sanfilippo and contributors: the engine this is built on (MIT).
- **Diego Carlino**: original Mistral 5 (Nano & Flash) support in ds4.
- **Mistral AI**: Mistral 5 Nano weights. Attribution notice: **2026 - Mistral**.
- GPTQ (Frantar et al.), GPTAQ, llama.cpp k-quants & imatrix: the methods behind the quant.

## 📜 License

- Code: **MIT** (same as upstream ds4).
- Model weights (GGUF): **Mistral 5 Ecosystem Open-Weight License**. The copyright notice, the permission notice and the attribution “2026 - Mistral” must be kept in all copies; see the [model card](https://huggingface.co/OrtariaCore/NemoChonk-Nano-95B-Q3K-GPTQ-GGUF) for the full text and the conditions for large companies and Model-as-a-Service use.

<div align="center">

**If this made a 95B model run on your gaming PC, drop a ⭐: it helps more people find it.**

*Next on the OrtariaCore bench: Muse Glimmer 1.5 30B, Qwen 4… same rules: one 3090, 32 GB, measured quality.*

</div>
