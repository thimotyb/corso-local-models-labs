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
python m3/benchmark.py --output m3/results/qwen3.5-context-scaling.json
python m3/sizing.py
```

This uses Qwen3.5-0.8B at a pinned revision. Its hybrid stack has linear-attention
and full-attention layers. Each exact-length synthetic prompt receives one warm-up
and three measured runs. A manual greedy loop measures prefill separately from the
following 63 decode steps (64 output tokens in total). The linear-attention layers
keep recurrent state, so allocated-memory measurements are more informative than
a KV-only estimate for this model. EOS does not stop this fixed-workload experiment.
Outputs are evidence of execution, not quality examples.
Timings include Python dispatch and per-token CPU synchronization; they measure this
implementation, not the maximum throughput achievable by a serving engine.
This checkpoint uses hybrid linear attention. In the recorded environment,
Transformers did not have compatible `causal-conv1d` and `flash-linear-attention`
kernels, so it used its reference PyTorch implementation; treat those timings
as measurements of this fallback path, not as the best possible Qwen3.5 speed.

Peak allocated and reserved memory are PyTorch allocator measurements, not total
device VRAM. Each run saves raw timings, generated text, model revision, GPU and
library versions. Do not run another GPU workload concurrently.

For M4's weight-memory/performance comparison, run the same script in separate
processes with `--precision int8` and `--precision nf4`. These are bitsandbytes
quantizations, not GGUF variants. Quality evaluation is a separate required step
before drawing conclusions about a useful quantization choice.

`sizing.py` compares Qwen3.5-0.8B with Qwen3-8B using actual SM count and free
VRAM, two weight precisions and the BF16 full-attention KV component for 8 users
at 8192 tokens each. Qwen3.5 also keeps recurrent state in its linear-attention
layers, so that row is explicitly a cache lower bound. The script downloads
configuration metadata only, saves resolved revisions and distinguishes guaranteed
capacity failures from estimates that need runtime headroom and bandwidth measurements.

## Lab 2 · Run Qwen3.5-0.8B in original BF16 locally

Use the CUDA Python environment above and the CUDA-enabled llama.cpp build
from [M2](../m2/README.md). Work from the repository root. Point `LLAMA_CPP`
to the llama.cpp checkout used to build your CUDA server. This lab uses
llama.cpp as its single GGUF serving runtime and records an original-precision
baseline; M2 already established why we chose it for the remaining GGUF labs.

```bash
LLAMA_CPP="$HOME/src/llama.cpp"
pip install -r "$LLAMA_CPP/requirements/requirements-convert_hf_to_gguf.txt"
SNAPSHOT="$(hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17)"
GGUF=".models/qwen3.5-0.8b/Qwen3.5-0.8B-BF16.gguf"
mkdir -p "$(dirname "$GGUF")"
python "$LLAMA_CPP/convert_hf_to_gguf.py" "$SNAPSHOT" --outtype bf16 --outfile "$GGUF"
python m3/ticket_routing_all.py --gguf "$GGUF" \
  --llama-server "$(command -v llama-server)" \
  --output m3/results/qwen3.5-0.8b-serving/my-llama-bf16.json
```

BF16 is the original weight precision of this checkpoint. The conversion
packages the text model in GGUF for llama.cpp. The ticket workload is
text-only; it does not use Qwen3.5 vision inputs. The evaluator starts its own
llama.cpp server on port 18083. Use `--llama-port` if that port is in use.

The evaluator uses the same rendered prompts for all 120 use case tickets, a
2,048-token context and greedy generation. It prints progress and saves one
report containing exact accuracy, hard-ticket accuracy, speed, sampled device
VRAM and every ticket prediction. This is the original BF16 reference for the
ticket workload. Choose a new output filename for another run.

- `visible_output_tokens_s` is the sum of visible output tokens divided by
  total warm request time. It covers prefill, decode and the local HTTP
  call, including each complete response.
- `median_label_latency_ms` is the median time per warm request.
- `additional_peak_mib` subtracts idle device VRAM from the sampled peak
  during loading and routing.

Use this report as the original BF16 serving baseline. M4's precision
comparison uses one fixed Hugging Face Transformers setup for BF16, INT8 and
NF4, so it can attribute differences to the weight format. The M3 llama.cpp
serving timing is a separate measurement and should not be compared directly
with the Transformers timings.

## Optional extension · Repeat the serving lab on a rented GPU Pod

Use a temporary [RunPod GPU Pod](https://docs.runpod.io/pods/overview) when the local GPU is busy, unavailable or too small. This is a second location for the same experiment: keep the pinned model revision, GGUF checksum, ticket dataset, prompts, context length, runtime versions and measurement procedure unchanged. Record the GPU model, driver, VRAM and any software setup that differs.

1. Follow RunPod's current Pod quickstart and choose a GPU with enough VRAM for the BF16 model and runtime headroom. Connect to the machine using the provider's documented method.
2. Set up the Python environment and CUDA-enabled llama.cpp as in M2/M3. Transfer the BF16 GGUF or download and convert the pinned checkpoint on the Pod; record transfer and conversion time separately from inference.
3. Run the same command above with a new output directory. Compare `prompt_sha256` and `gguf_sha256` before comparing speeds or memory.
4. Save the JSON reports outside ephemeral storage if they need to survive Pod deletion. Check the current compute and storage pricing, then stop or terminate the Pod when finished.

This extension is useful for comparing hardware and for trying a larger GPU without buying one. Include setup time and idle billed time when comparing the rental with the local workstation. RunPod pricing and storage behavior can change; consult its current [Pod pricing](https://docs.runpod.io/pods/pricing) and [storage guidance](https://docs.runpod.io/pods/storage).
