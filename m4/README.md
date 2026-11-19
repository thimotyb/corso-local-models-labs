# M4 — Quantization on the same checkpoint

Compare BF16, bitsandbytes INT8 and NF4 on the same pinned Qwen3-0.6B revision.
This implements the worksheet with Transformers rather than GGUF/llama.cpp;
formats and kernels must be named when presenting the results.

Run each command sequentially, in separate processes:

```bash
python m3/benchmark.py --precision bf16 --output m4/results/bf16-performance.json
python m3/benchmark.py --precision int8 --output m4/results/int8-performance.json
python m3/benchmark.py --precision nf4 --output m4/results/nf4-performance.json
python m4/quality.py --precision bf16 --output m4/results/bf16-quality.json
python m4/quality.py --precision int8 --output m4/results/int8-quality.json
python m4/quality.py --precision nf4 --output m4/results/nf4-quality.json
```

The quality set has 12 author-written diagnostic cases: arithmetic, ticket routing,
JSON extraction and grounding, including Italian prompts. No external dataset or
API is used. Greedy decoding disables Qwen3 thinking. Scoring is deliberately strict:
extra prose or Markdown fails the requested format. Save every answer and review
failures; this tiny set cannot establish general accuracy or statistical equivalence.
Do not infer quality from the synthetic context-scaling prompts in M3.

Select the smallest representation meeting a **predeclared** task threshold. For
this demonstration, require at least 10/12 and no more than one additional failure
versus BF16; otherwise report that none meets the target. This is a teaching target,
not a production acceptance criterion.
