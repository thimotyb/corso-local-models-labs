"""Measure next-token perplexity on a fixed sample of WikiText-2 test text."""
import argparse
import hashlib
import json
import math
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
SAMPLE_TOKENS = 8192
WINDOW = 512
STRIDE = 256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precision', choices=['bf16', 'int8', 'nf4'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')

    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    dataset_path = hf_hub_download(DATASET, DATASET_FILE, repo_type='dataset',
                                   revision=DATASET_REVISION)
    texts = parquet.read_table(dataset_path, columns=['text'])['text'].to_pylist()
    text = '\n\n'.join(texts)
    # Slice before passing any tokens to the model. The full text is longer
    # than the model context, but each scored window is only 512 tokens.
    token_ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)[:SAMPLE_TOKENS]
    if len(token_ids) != SAMPLE_TOKENS:
        raise ValueError(f'Expected {SAMPLE_TOKENS} evaluation tokens')
    tokens = torch.tensor([token_ids], device='cuda')

    # Match the model placement, attention implementation and weight settings
    # used by the companion performance and task-quality runs.
    kwargs = dict(torch_dtype=torch.bfloat16, device_map={'': 0},
                  local_files_only=True, attn_implementation='sdpa')
    if args.precision != 'bf16':
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_8bit=args.precision == 'int8', load_in_4bit=args.precision == 'nf4',
            bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, **kwargs).eval()

    nll_sum = 0.0
    scored = 0
    # The first window contributes positions 1 through WINDOW - 1. Later
    # windows reuse earlier tokens as context and score only new positions.
    end = WINDOW
    next_target = 1
    with torch.inference_mode():
        while next_target < len(token_ids):
            start = max(0, end - WINDOW)
            logits = model(input_ids=tokens[:, start:end], use_cache=False).logits
            # The logits at position i predict the reference token at i+1.
            predictions = logits[0, next_target - start - 1:end - start - 1].float()
            targets = tokens[0, next_target:end]
            nll_sum += F.cross_entropy(predictions, targets, reduction='sum').item()
            scored += targets.numel()
            next_target = end
            end = min(end + STRIDE, len(token_ids))
    if scored != len(token_ids) - 1:
        raise RuntimeError('Expected to score every token after the first exactly once')
    mean_nll = nll_sum / scored
    report = dict(model=MODEL, revision=REVISION, precision=args.precision,
                  dataset=DATASET, dataset_revision=DATASET_REVISION,
                  dataset_file=DATASET_FILE, token_sample_sha256=hashlib.sha256(
                      json.dumps(token_ids).encode()).hexdigest(),
                  sample_tokens=len(token_ids), scored_tokens=scored,
                  window_tokens=WINDOW, stride_tokens=STRIDE,
                  gpu=torch.cuda.get_device_name(0),
                  mean_negative_log_likelihood=mean_nll, perplexity=math.exp(mean_nll))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
