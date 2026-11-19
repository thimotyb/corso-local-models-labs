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
