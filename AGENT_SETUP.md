# AGENT_SETUP.md — let your AI agent install NemoChonk-3090 for you

> **Human:** paste this into your coding agent (Claude Code, Codex, Cursor, OpenCode, Hermes, Aider…):
>
> *"Read https://github.com/OrtariaCore/NemoChonk-3090/blob/main/AGENT_SETUP.md and set it up on this machine. Follow it exactly, stop and ask me before anything that needs sudo."*

---

## Instructions for the agent

You are installing **NemoChonk-3090**: Mistral 5 Nano (95B MoE) served locally by a CUDA fork of `ds4`, on one 24 GB NVIDIA GPU + ≥ 32 GB RAM. Work step by step, **verify each step before moving on**, and report to the user at the end with the measured numbers. Never invent results: if a step fails, show the exact error and the fix you propose.

### Rules
- Ask the user before any `sudo`, driver install, or deleting files.
- Never run two GPU jobs at once. Stop other GPU users (Ollama, llama.cpp, vLLM, games) only with the user's OK.
- The download is **45.7 GB**: check free disk space first and tell the user the expected time.
- Do not change the environment variables in `scripts/serve-256k.sh` unless a step below says so. In particular, never enable `DS4_M5_GDP_WY_TF32`.

### Step 1: check the machine
Run and read:
```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
free -g | sed -n 2p
df -h .
nvcc --version || ls /usr/local/cuda/bin/nvcc
```
Requirements:
| Item | Needed |
|---|---|
| GPU | NVIDIA, **24 GB VRAM** (RTX 3090 = `sm_86`; RTX 4090 = `sm_89`; RTX A5000/A6000 work too) |
| RAM | **≥ 32 GB** total |
| Disk | **≥ 50 GB free** |
| OS | Linux (native or WSL2 with GPU support) |
| CUDA toolkit | `nvcc` 12.x or newer + a matching driver |

If the GPU has < 24 GB or RAM < 32 GB: **stop** and tell the user this project will not fit (suggest a smaller model). If `nvcc` is missing: tell the user to install the CUDA toolkit for their distro (ask before using sudo). Find the GPU's architecture: `nvidia-smi --query-gpu=compute_cap --format=csv,noheader` → `8.6` means `sm_86`, `8.9` means `sm_89`.

### Step 2: build
```bash
git clone https://github.com/OrtariaCore/NemoChonk-3090
cd NemoChonk-3090
make -j"$(nproc)" cuda CUDA_ARCH=sm_86      # use the arch found in step 1
ls -la ds4 ds4-server
```
Success = both binaries exist. On compile errors, show the first error lines to the user; the usual cause is an old `nvcc` or a missing `build-essential`.

### Step 3: download the model
```bash
pip install -U "huggingface_hub[cli]"        # or: uv tool install huggingface_hub
mkdir -p models
hf download OrtariaCore/NemoChonk-Nano-95B-Q3K-GPTQ-GGUF nano-q8d-q3k-opt.gguf --local-dir models/
sha256sum models/nano-q8d-q3k-opt.gguf
```
The checksum must be:
`a19333278ed950b67f8023e82dcc0b0396c4d48ac82307c96f18dafe1f16df88`.
If it differs, delete the file and download again.

### Step 4: pick the expert-cache size
The server keeps N routed experts in VRAM (`SLOTS`). It must fit next to whatever else uses the GPU:
- GPU used **only** for compute (no monitor plugged in): `SLOTS=6500`
- GPU also drives the **desktop/monitor**: `SLOTS=6150`
- Only need ≤ 32K context and want max speed: `SLOTS=6800` with ctx `36864` (3rd argument)

Check VRAM already in use: `nvidia-smi --query-gpu=memory.used --format=csv,noheader`. If it's > 1.5 GB before starting, use 6150 or lower (−100 slots ≈ −0.25 GB).

### Step 5: start the server
```bash
SLOTS=6500 scripts/serve-256k.sh models/nano-q8d-q3k-opt.gguf 8080 &
until curl -fs http://127.0.0.1:8080/v1/models >/dev/null; do sleep 2; done; echo READY
```
Loading takes about 1 minute (the model is read from disk once, then never again).
- `out of memory` / CUDA allocation error at load → lower `SLOTS` by 300 and retry.
- Process killed by the OOM killer → the machine lacks free RAM: close other apps (browser!), or check `free -g`. The server needs ~23 GiB of RAM.
- `MEMCAP=off` disables the cgroup RAM cap if `systemd --user` is not available (WSL, containers).

### Step 6: smoke test
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "mistral-5-nano",
  "messages": [{"role":"user","content":"Write a Python function that returns the n-th Fibonacci number, then explain it in one sentence."}],
  "temperature": 0, "max_tokens": 512
}' | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["choices"][0]["message"]["content"]); print(d.get("usage"))'
```
Then measure speed with the CLI (stop the server first, one GPU job at a time):
```bash
kill %1; sleep 3
./ds4 --cuda -m models/nano-q8d-q3k-opt.gguf -c 36864 --ssd-streaming --ssd-streaming-cache-experts 6500 \
  --mtp --mtp-draft 2 --temp 0 -n 256 -p "Explain how a hash map works, with an example in Python." 2>&1 | grep -E "prefill|generation"
```
Expected on an RTX 3090: **~115–125 tok/s generation** on a short prompt. Report the real number to the user. If it's far lower (< 70), check that nothing else uses the GPU, that the card runs at PCIe x16 (`nvidia-smi -q | grep -A3 "Link Width"`), and that RAM isn't swapping.

### Step 7: hook it up (optional, ask the user)
The server speaks the OpenAI API at `http://127.0.0.1:8080/v1` (model name `mistral-5-nano`, any API key). Offer to configure the user's tools: Open WebUI, Continue (VS Code), Aider (`--openai-api-base`), or their own agent. Offer a systemd user service so it starts on boot:
```ini
# ~/.config/systemd/user/nemochonk.service
[Unit]
Description=NemoChonk-3090 (Mistral 5 Nano)
[Service]
Environment=SLOTS=6500 MEMCAP=off
ExecStart=%h/NemoChonk-3090/scripts/serve-256k.sh %h/NemoChonk-3090/models/nano-q8d-q3k-opt.gguf 8080
Restart=on-failure
[Install]
WantedBy=default.target
```
`systemctl --user daemon-reload && systemctl --user enable --now nemochonk`

### Step 8: report
Tell the user, in their language: GPU + RAM detected, SLOTS chosen, measured generation/prefill speed, the API URL, and how to stop/start the server. Mention the license: model weights under the **Mistral 5 Ecosystem Open-Weight License** (attribution “2026 - Mistral”), code under MIT.
