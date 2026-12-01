# M4 — Quantization on the same checkpoint

Compare BF16, bitsandbytes INT8 and NF4 on the same pinned Qwen3-0.6B revision.
This implements the worksheet with Transformers rather than GGUF/llama.cpp;
formats and kernels must be named when presenting the results.

## Measure memory, speed and perplexity on the same text

Run from the lab repository root with the CUDA Python environment from
[M3](../m3/README.md) active. Install PyArrow and cache the pinned checkpoint.

```bash
python -m pip install pyarrow==19.0.1
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
RUN="$(mktemp -d)"
printf 'Results directory: %s\n' "$RUN"

for precision in bf16 int8 nf4; do
  python m4/perplexity.py --matched-decode --precision "$precision" \
    --output "$RUN/$precision.json" || break
done
```

The script takes the first 576 tokens of the pinned raw WikiText-2 test split.
It uses the first 512 as a prompt and scores the following 64. Prefill scores
the first target. At each subsequent step, the model receives the preceding
reference token and predicts the next one using the KV cache. This is called
*teacher forcing*: all three precisions process the same sequence even if
their predictions differ. [WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext)

Read these fields from each JSON file after one warm-up and three measured runs.

| Field | What it measures |
| --- | --- |
| `peak_allocated_mib` | Highest PyTorch allocation across measured prefill and decode, including the resident weights, KV cache, and scoring. |
| `median_decode_tokens_s` | Median speed of the 63 cached scoring steps after prefill. The timer includes computing the score for each step. |
| `perplexity` | Median of `exp(mean negative log probability)` over the 64 reference tokens. Lower is better on this passage. |

Check that `token_sample_sha256` matches in all three files. The reported rate
is for teacher-forced scoring. The free-generation benchmark in M3 times
generation with a different token-selection step. This single passage gives a
controlled comparison, and broader quality evaluation needs more text and tasks.

The [saved results](results/matched-decode/) contain the three JSON files.
Run `m4/perplexity.py` without `--matched-decode` for the separate 8,191-token
sliding-window perplexity measurement.

## How the task cases are scored

To test application outputs separately, run this command. Repeat with INT8
and NF4 and choose a different output filename for each.

```bash
python m4/quality.py --precision bf16 --output "$RUN/bf16-quality.json"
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
