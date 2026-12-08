# M4 — Quantization on the same checkpoint

Compare BF16, bitsandbytes INT8 and NF4 on the pinned Qwen3.5-0.8B text
model with Transformers. The model revision is
`2fc06364715b967f1860aea9cf38778875588b17`; the M3 BF16 GGUF and this
Transformers checkpoint come from that same revision.

## Lab · Route the case-study tickets at three precisions

Use the CUDA Python environment from [M3](../m3/README.md). From the repository
root, cache the checkpoint and run one precision at a time.

```bash
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17
RESULTS="m4/results/qwen3.5-0.8b/ticket-routing"
mkdir -p "$RESULTS"

for precision in bf16 int8 nf4; do
  python m4/ticket_routing.py --precision "$precision" \
    --output "$RESULTS/$precision.json" || break
done
```

To see how a precision shares probability among all three teams for a few
tickets, run `m4/label_distribution.py`. It uses the same prompt and
checkpoint, loads BF16, INT8 and NF4 in turn, and records the generated reply
and the probability of `billing`, `engineering` and `sales` (the module's
example uses tickets 31 and 7):

```bash
python m4/label_distribution.py --tickets 31 7 \
  --output m4/results/qwen3.5-0.8b/label-distribution.json
```

The script reads all 120 English tickets in the [original case-study dataset](../m15/data/tickets.jsonl).
It uses the original team labels, `billing`, `engineering` and `sales`.
The dataset contains 100 templated tickets and 20 hand-written hard tickets.
The same ticket IDs, instructions, checkpoint and tokenizer are used for each precision.

1. **Generate the label.** Send the routing instructions, two fixed examples
   and the ticket text, matching M2's full-dataset prompt.
   With greedy decoding and thinking disabled, compare the generated reply
   with the reference team. Trim surrounding whitespace, then require an
   exact match. An allowed but wrong label and an invalid reply both count
   as errors. Keep the model revision, examples and ticket text fixed across
   the three precision runs.
2. **Score the reference label.** Use the same prompt and score the tokens
   of the correct team name. For ticket 102, score `engineering` even if
   the model generated `sales`. If a label has multiple tokens, supply each
   reference token as context when scoring the next. Sum negative log
   probabilities across all target tokens, divide by the number of target
   tokens, then exponentiate once.
3. **Compare the results.** Read the overall row and the templated and hard
   subsets. Inspect individual ticket IDs in the saved JSON files under
   `m4/results/qwen3.5-0.8b/ticket-routing/`.
   Check that the dataset fingerprint, model revision and prompt settings
   match across precisions.

| Field in `overall` | How to read it |
| --- | --- |
| `correct` and `accuracy` | Exact team matches and their share of all tickets. |
| `wrong_label` and `invalid_output` | Valid labels for the wrong team and replies that break the output format. |
| `label_perplexity` | How much probability the model gives the correct label tokens under the same instruction. Lower means higher probability on the reference tokens on average. |
| `median_label_latency_ms` | Median model-side time per warm request, from prefill to the final generated token. |
| `peak_allocated_mib` | Highest PyTorch allocation during a classification request, including resident weights. |

Accuracy measures the decision a caller receives. Label perplexity measures
the probability assigned to the reference even when that decision is wrong.
It scores the answer tokens only. Compare its values across precisions using
the same prompts and labels.

To turn model uncertainty into a human-review policy, use the separate M16
course module on human review and sampling. It builds on the per-ticket
probabilities and cascade replay in M15: confidence
must be checked against labeled examples, low-confidence or high-impact tickets
can be escalated, and a stratified random audit must still include some
high-confidence automatic decisions.

### Compare precision, memory and correctness under one setup

This experiment holds the checkpoint, Hugging Face Transformers runtime,
formatted prompts and all 120 tickets fixed. It compares only BF16, INT8 and
NF4 weight formats, using bitsandbytes for the quantized weights. M3's
llama.cpp result is a separate original-precision serving baseline; its
latency is not compared with these Transformers timings. Run the three
precision variants sequentially on GPU 0 with no other active GPU workload.

```bash
for setup in bf16 int8 nf4; do
  python m4/routing_memory.py --setup "$setup" \
    --output "m4/results/qwen3.5-0.8b/routing-memory/$setup.json" || break
done
```

Check that `prompt_sha256`, `dataset_sha256`, model revision, GPU and
sampling interval match in the saved BF16, INT8 and NF4 reports under
`m4/results/qwen3.5-0.8b/routing-memory/`. Compare INT8 or NF4 against BF16
within this fixed Transformers setup.

The comparison uses **additional peak device VRAM**. It subtracts the
median of five pre-run readings from the highest `nvidia-smi` reading
during model loading and routing, with samples every 50 ms. This includes
runtime allocations and the cache. Use BF16 as the baseline and find the
smallest peak among the quantized configurations with at least as many
correct replies.

The scatter plot also sizes points by the inverse of **median label
latency**. The timer starts with the formatted prompt ready and stops when
the complete answer is available to the caller. It includes prefill,
decode and Python inference overhead. The first request warms up each
configuration and the median uses the next 120 sequential requests.
Visible output tokens per second divides the total visible output token
count by the total time spent in those measured requests.

## Optional lab · Perplexity on WikiText

Use [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) with the same
Qwen3.5-0.8B checkpoint to see how
perplexity works on a natural-language continuation with many different
target tokens. With the same CUDA environment and checkpoint as above, install
PyArrow and choose a new output directory.

```bash
python -m pip install pyarrow==19.0.1
RUN="$(mktemp -d)"
printf 'Results directory: %s\n' "$RUN"

for precision in bf16 int8 nf4; do
  python m4/perplexity.py --matched-decode --precision "$precision" \
    --output "m4/results/qwen3.5-0.8b/wikitext-$precision.json" || break
done
```

The script takes the first 576 tokens of the pinned raw test split. It uses
512 as the prompt and scores the following 64. Prefill scores the first
target. At each subsequent step, the model receives the preceding reference
token and predicts the next one using the KV cache. This is called
*teacher forcing*. All three precisions process the same continuation.

| Field | What it measures |
| --- | --- |
| `peak_allocated_mib` | Highest PyTorch allocation across measured prefill and decode, including the resident weights, KV cache and scoring. |
| `median_decode_tokens_s` | Median rate of the 63 cached scoring steps after prefill, including the loss calculation. |
| `perplexity` | Median of `exp(mean negative log probability)` over the 64 reference tokens. Lower is better on this passage. |

Check that `token_sample_sha256` matches in all three files. The saved results in
`m4/results/qwen3.5-0.8b/` contain the one warm-up and three
measured runs per precision. Run `m4/perplexity.py` without `--matched-decode`
to score 8,191 target tokens using overlapping windows. Use WikiText to
compare general text prediction on a common sample and the ticket lab
to compare routing behaviour.
