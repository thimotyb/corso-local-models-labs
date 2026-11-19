# M10 — Serving and concurrency

Use an isolated vLLM environment and save the entire startup log. A small BF16
checkpoint leaves room to observe KV allocation on a 16 GB GPU:

The validated environment uses Python 3.12, vLLM 0.17.1 and PyTorch 2.10.0+cu128.
Install `m10/requirements.txt` in a separate virtual environment; the saved
`environment.txt` records the resolved packages from the actual GPU run. See the
[official installation guide](https://docs.vllm.ai/en/v0.17.1/getting_started/installation/gpu/)
for compatible CUDA wheels. Do not install vLLM into the fine-tuning environment.

```bash
vllm serve Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 4096 --gpu-memory-utilization 0.80 \
  --no-enable-prefix-caching --max-num-seqs 8 --max-num-batched-tokens 2048 \
  --enforce-eager
python m10/benchmark.py --output m10/results/concurrency.json
```

The standard-library client sends 16 requests per repeat, three repeats at each
concurrency 1/2/4/8. Each response generates exactly 64 tokens (`ignore_eos`), with
greedy decoding and thinking disabled. Save prompt/output token counts, responses,
client-observed first content latency, end-to-end latency and aggregate output
tokens per wall-clock second. TTFT here includes local HTTP overhead and measures
the first nonempty content chunk, not the first internal engine token. p95 uses
the nearest rank within each 16-request repeat; this is a demo, not a load test SLA.
Device VRAM/utilization/power are sampled every 0.5 s, so short peaks may be missed.
Prometheus metrics are captured before and after. No hosted API is used.

Stop the server before the other GPU labs. Save vLLM, PyTorch and CUDA versions
alongside results; installation and kernel compatibility depend on the GPU.

Alternatively, use `python m10/run.py --output m10/results/run-01 --enforce-eager` **from the vLLM
environment**. It records the startup command, installed packages and server log,
waits for health, runs the sweep and terminates its own server and workers. It uses
the cached pinned model and refuses to reuse an existing server on port 8000.

The validated WSL demonstration uses eager mode: the initial CUDA-graph capture
did not complete promptly and its logs are retained separately. Eager measurements
must not be presented as CUDA-graph performance. `python m10/sweep.py` then runs
the original one-factor-at-a-time exercise: max-num-seqs 1/4/8 with batch-token
limit 2048, then batch-token limits 512/1024/2048 with max-num-seqs 8. It reuses the
baseline's concurrency-4 measurements and restarts vLLM for every other configuration.
The predeclared demonstration target is a median repeat p95 latency ≤ 2000 ms.
