"""Compare how well BF16, INT8 and NF4 predict the same reference text.

Use --matched-decode for the M4 chart. It measures perplexity, decode speed
and peak GPU allocation during one fixed continuation. Without that flag,
the script measures perplexity over a longer sample using sliding windows.

Both modes feed the original text to the model. For each target token, its
loss is -log(probability of the reference token). Perplexity is exp(mean
loss), so assigning higher probabilities to the reference lowers the score.
"""
import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import pyarrow.parquet as parquet
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from quality import MODEL, REVISION

DATASET = 'Salesforce/wikitext'
DATASET_REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'
DATASET_FILE = 'wikitext-2-raw-v1/test-00000-of-00001.parquet'
# Settings for the longer perplexity-only run. The overlapping windows
# provide context for new targets near each window boundary.
SAMPLE_TOKENS = 8192
WINDOW = 512
STRIDE = 256
# Settings for the M4 comparison. Take these 576 tokens from the same
# beginning of the dataset and split them into a prompt and a continuation.
PREFIX = 512
CONTINUATION = 64


def matched_decode(model, tokens):
    """Score and time the same fixed continuation with a growing KV cache."""
    runs = []
    # Disable gradient tracking. Cross-entropy is used only to score the
    # model's predictions, with no backpropagation or weight updates.
    with torch.inference_mode():
        # Each repeat rebuilds the KV cache from the same prompt. The model
        # weights stay loaded, and repeat 0 lets the CUDA kernels warm up.
        for repeat in range(4):
            # Wait for prior GPU work and reset the peak counter for this
            # repeat. Peak memory includes the resident weights, prefill,
            # the growing cache and the tensors used to compute the score.
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            # Prefill reads positions 0–511 and builds their KV cache.
            # Keep logits only for the last prompt position because that
            # distribution predicts the first continuation token at 512.
            result = model(input_ids=tokens[:, :PREFIX], use_cache=True, logits_to_keep=1)
            cache = result.past_key_values
            # Cross-entropy converts raw logits into the negative natural
            # log probability of the target. Compute it in FP32 even when
            # the model uses low-bit weights or BF16 logits.
            nll = F.cross_entropy(result.logits[:, -1].float(), tokens[:, PREFIX])
            del result
            # CUDA launches are asynchronous. Finish prefill and scoring
            # of the first target before starting the decode timer.
            torch.cuda.synchronize()
            start = time.perf_counter()
            # To score position 513, feed the reference token at 512 and
            # reuse the cache for positions 0–511. Repeat through position
            # 575. Feeding reference tokens (teacher forcing) keeps inputs
            # identical even when the models' preferred predictions differ.
            for position in range(PREFIX + 1, PREFIX + CONTINUATION):
                result = model(input_ids=tokens[:, position - 1:position],
                               past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = result.past_key_values
                # Accumulate loss on the GPU. Reading it back at each step
                # would add a CPU/GPU synchronization to the timed loop.
                nll += F.cross_entropy(result.logits[:, -1].float(), tokens[:, position])
                del result
            # Wait for the final kernels before reading the wall clock.
            # Time covers 63 cached steps plus their loss calculations.
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            # Perplexity includes all 64 targets, including the first one
            # scored during prefill. Keep that target out of decode tokens/s.
            mean_nll = nll.item() / CONTINUATION
            runs.append(dict(repeat=repeat, warmup=repeat == 0, decode_seconds=seconds,
                             decode_tokens_per_second=(CONTINUATION - 1) / seconds,
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             mean_negative_log_likelihood=mean_nll,
                             perplexity=math.exp(mean_nll)))
            del cache, nll
    # Drop the warm-up from the summary. Use medians for rates and scores,
    # and keep the highest allocated-memory peak across the measured runs.
    measured = runs[1:]
    return dict(prefix_tokens=PREFIX, scored_tokens=CONTINUATION, timed_decode_steps=CONTINUATION - 1,
                runs=runs, median_decode_tokens_s=statistics.median(
                    run['decode_tokens_per_second'] for run in measured),
                peak_allocated_mib=max(run['peak_allocated_bytes'] for run in measured) / 2**20,
                perplexity=statistics.median(run['perplexity'] for run in measured))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precision', choices=['bf16', 'int8', 'nf4'], required=True)
    parser.add_argument('--matched-decode', action='store_true',
                        help='measure speed, memory and perplexity on one fixed continuation')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')

    # Reuse the pinned checkpoint from the Hugging Face cache. Both modes
    # use its tokenizer. Only the dataset download may require a network
    # request if the data is missing from the cache.
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    dataset_path = hf_hub_download(DATASET, DATASET_FILE, repo_type='dataset',
                                   revision=DATASET_REVISION)
    texts = parquet.read_table(dataset_path, columns=['text'])['text'].to_pylist()
    text = '\n\n'.join(texts)
    # Tokenize plain reference text without applying a chat template or
    # inserting special tokens. Select a deterministic prefix of the test
    # split. Only the prompt and decode inputs or individual sliding windows
    # are passed to the model.
    sample_size = PREFIX + CONTINUATION if args.matched_decode else SAMPLE_TOKENS
    token_ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)[:sample_size]
    if len(token_ids) != sample_size:
        raise ValueError(f'Expected {sample_size} evaluation tokens')
    # Add a batch dimension of size 1. Slices such as tokens[:, :PREFIX]
    # keep the two dimensions expected by the model: batch and position.
    tokens = torch.tensor([token_ids], device='cuda')

    # Match the model placement, attention implementation and weight settings
    # used by the companion performance and task-quality runs.
    kwargs = dict(torch_dtype=torch.bfloat16, device_map={'': 0},
                  local_files_only=True, attn_implementation='sdpa')
    if args.precision != 'bf16':
        # Quantize the pinned checkpoint at load time. In the NF4 case,
        # weights use the 4-bit format, the matmul compute dtype is BF16,
        # and double quantization compresses the quantization constants.
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_8bit=args.precision == 'int8', load_in_4bit=args.precision == 'nf4',
            bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, **kwargs).eval()

    # Hash the actual token IDs used. A matching hash across result files
    # lets readers check that each precision was evaluated on the same input.
    report = dict(model=MODEL, revision=REVISION, precision=args.precision,
                  dataset=DATASET, dataset_revision=DATASET_REVISION,
                  dataset_file=DATASET_FILE, token_sample_sha256=hashlib.sha256(
                      json.dumps(token_ids).encode()).hexdigest(),
                  sample_tokens=len(token_ids), gpu=torch.cuda.get_device_name(0))
    if args.matched_decode:
        report.update(matched_decode(model, tokens))
    else:
        report.update(windowed_perplexity(model, tokens, len(token_ids)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


def windowed_perplexity(model, tokens, token_count):
    """Score a longer sample while counting each target token exactly once."""
    nll_sum = 0.0
    scored = 0
    # The first window contributes positions 1 through WINDOW - 1. Later
    # windows reuse earlier tokens as context and score only new positions.
    end = WINDOW
    next_target = 1
    with torch.inference_mode():
        while next_target < token_count:
            start = max(0, end - WINDOW)
            # Score a whole window in one forward pass. Causal attention
            # lets the logit at a position see only that position and its
            # predecessors. The next window processes its own context.
            logits = model(input_ids=tokens[:, start:end], use_cache=False).logits
            # Convert global target indices to window-local logit indices
            # and shift by one. In the second window, which starts at 256,
            # target 512 is predicted by the logit at local index 255.
            # The previously scored overlap provides context only.
            predictions = logits[0, next_target - start - 1:end - start - 1].float()
            targets = tokens[0, next_target:end]
            # Sum losses, then divide by the total number of targets at the
            # end. Averaging the window means would give a short window
            # the same weight as a window with more scored tokens.
            nll_sum += F.cross_entropy(predictions, targets, reduction='sum').item()
            scored += targets.numel()
            next_target = end
            end = min(end + STRIDE, token_count)
    if scored != token_count - 1:
        raise RuntimeError('Expected to score every token after the first exactly once')
    mean_nll = nll_sum / scored
    return dict(scored_tokens=scored, window_tokens=WINDOW, stride_tokens=STRIDE,
                mean_negative_log_likelihood=mean_nll, perplexity=math.exp(mean_nll))


if __name__ == '__main__':
    main()
