# M3 — Measure context scaling on your GPU

Run from the companion repository with a CUDA-enabled Python environment containing
PyTorch, Transformers, Accelerate and bitsandbytes. The validated versions are
recorded in the saved JSON; install dependencies in your own virtual environment.

Validated setup (Linux/WSL, Python 3.12, NVIDIA driver supporting CUDA 12.8):

```bash
python3 -m venv .venv-gpu
source .venv-gpu/bin/activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r m3/requirements.txt
```

```bash
python m3/benchmark.py --output m3/results/bf16.json
python m3/sizing.py
```

This uses Qwen3-0.6B at a pinned revision. Each exact-length synthetic prompt receives
one warm-up and three measured runs. A manual greedy loop measures prefill separately
from the following 63 decode steps (64 output tokens in total). EOS does not stop this
fixed-workload experiment. Outputs are evidence of execution, not quality examples.
Timings include Python dispatch and per-token CPU synchronization; they measure this
implementation, not the maximum throughput achievable by a serving engine.

Peak allocated and reserved memory are PyTorch allocator measurements, not total
device VRAM. Each run saves raw timings, generated text, model revision, GPU and
library versions. Do not run another GPU workload concurrently.

For M4's weight-memory/performance comparison, run the same script in separate
processes with `--precision int8` and `--precision nf4`. These are bitsandbytes
quantizations, not GGUF variants. Quality evaluation is a separate required step
before drawing conclusions about a useful quantization choice.

`sizing.py` completes the original sizing worksheet: actual SM count and free VRAM,
two candidate model configs and parameter counts (Qwen3-0.6B and Qwen3-8B), two
weight precisions, and BF16 KV for 8 users at 8192 tokens each. It downloads metadata
only, saves resolved revisions and distinguishes guaranteed capacity failures from
lower bounds that still need runtime headroom and bandwidth measurements.

## Lab 2 · Run the original BF16 model locally

Use the CUDA Python environment above and the Ollama and llama.cpp setup
from [M2](../m2/README.md). Work from the repository root. Start a local
Ollama server with Flash Attention enabled (`OLLAMA_FLASH_ATTENTION=1`)
and no loaded models. Point `LLAMA_CPP` to the llama.cpp checkout used to
build your CUDA server.

```bash
LLAMA_CPP="$HOME/src/llama.cpp"
pip install -r "$LLAMA_CPP/requirements/requirements-convert_hf_to_gguf.txt"
SNAPSHOT="$(hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca)"
GGUF=".models/qwen3-0.6b/Qwen3-0.6B-BF16.gguf"
mkdir -p "$(dirname "$GGUF")"
python "$LLAMA_CPP/convert_hf_to_gguf.py" "$SNAPSHOT" --outtype bf16 --outfile "$GGUF"
python m3/ticket_routing_all.py --gguf "$GGUF" \
  --llama-server "$(command -v llama-server)" \
  --output-dir m3/results/ticket-routing-bf16
```

BF16 is the original weight precision of this checkpoint. The conversion
packages the weights in GGUF for both runtimes. The script starts its own
llama.cpp server on port 18083. Use `--llama-port` if that port is in use.
Pass `--ollama-host` if Ollama uses a different local address.

The script runs the two measurements one at a time. Both use the same rendered
prompts for all 120 M15 tickets, a 2,048-token context and greedy generation.
It prints progress and saves `ollama-bf16.json` and `llama-bf16.json` in the
output directory. Each report includes exact accuracy, hard-ticket accuracy,
speed, sampled device VRAM and every ticket prediction. Check that
`gguf_sha256` and `prompt_sha256` match in the reports before using them as
the original-model baseline in M4. Choose a new output directory for another run.

- `visible_output_tokens_s` is the sum of visible output tokens divided by
  total warm request time. It covers prefill, decode and the local HTTP
  call, including each complete response.
- `median_label_latency_ms` is the median time per warm request.
- `additional_peak_mib` subtracts idle device VRAM from the sampled peak
  during loading and routing.

The saved BF16 reports are in the selected output directory. The checked-in
[reference reports](../m4/results/routing-memory/) are used in the
[M4 comparison](../m4/README.md).
