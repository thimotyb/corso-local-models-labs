# M4 — Quantization on the same checkpoint

Compare BF16, bitsandbytes INT8 and NF4 on the same pinned Qwen3-0.6B revision.
This implements the worksheet with Transformers rather than GGUF/llama.cpp;
formats and kernels must be named when presenting the results.

## Repeat the comparison with perplexity

Run these commands from the root of the lab repository with the CUDA Python
environment from [M3](../m3/README.md) active. Install PyArrow to read the
WikiText dataset's Parquet file.

```bash
python -m pip install pyarrow==19.0.1
RUN="$(mktemp -d)"
printf 'Results directory: %s\n' "$RUN"

for precision in bf16 int8 nf4; do
  python m3/benchmark.py --contexts 512 --tokens 64 --repeats 3 \
    --precision "$precision" --output "$RUN/$precision-performance.json" || break
  python m4/quality.py --precision "$precision" \
    --output "$RUN/$precision-quality.json" || break
  python m4/perplexity.py --precision "$precision" \
    --output "$RUN/$precision-perplexity.json" || break
done
```

Each command runs in a separate process. The performance script downloads or
reuses the pinned model snapshot, and the next two scripts use that cached
snapshot. Read the three result files for each precision as follows.

1. **Speed and memory** (`*-performance.json`). The script builds a synthetic
   prompt of exactly 512 tokens and generates 64 tokens. It counts the first
   output token in prefill and times the other 63 as decode. Ignore the warm-up
   in `runs` and take `median_decode_tokens_s` and `peak_allocated_mib`
   from the 512-token entry in `summary`.
2. **Task quality** (`*-quality.json`). Read `correct` and `total`, then open
   `cases` to see the prompt, expected value, answer and score for each example.
3. **Perplexity** (`*-perplexity.json`). Use the first 8,192 tokens of
   the raw WikiText-2 test split at a pinned revision. The script joins the
   dataset rows with two newlines and tokenizes the text without special tokens.
   It feeds overlapping windows of up to 512 tokens with a stride of 256.
   Previously scored tokens provide context only, so each of the 8,191
   target tokens contributes once. The model predicts each next token given
   the preceding reference tokens. Perplexity is `exp(mean_negative_log_likelihood)`.
   Compare `perplexity` across precisions and verify that
   `token_sample_sha256` matches. Lower is better on this fixed text sample.
   [WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext)

The [saved rerun](results/run-2026-12-01/) contains all nine JSON files.

## How the task cases are scored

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
