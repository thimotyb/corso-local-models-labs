"""Measure model loading, prompt prefill and token decoding on CUDA.

Run one request at a time at several prompt lengths and save both the raw
runs and the warm-run summaries. Use the same model revision and settings
when comparing BF16, INT8 and NF4.
"""
import argparse
import importlib.metadata
import json
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForCausalLM

MODEL = 'Qwen/Qwen3.5-0.8B'
REVISION = '2fc06364715b967f1860aea9cf38778875588b17'


def main():
    # This lab pins Qwen3.5-0.8B and varies only prompt length. Contexts are
    # token counts; output budget and repeat count stay fixed across lengths.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precision', choices=['bf16', 'int8', 'nf4'], default='bf16')
    parser.add_argument('--contexts', type=int, nargs='+', default=[128, 512, 2048])
    parser.add_argument('--tokens', type=int, default=64)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # A zero-length prompt has no final position for predicting the first token.
    # Every context also needs at least one measured repeat and one output token.
    if min(args.contexts + [args.tokens, args.repeats]) < 1:
        parser.error('contexts, tokens and repeats must be positive')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; CPU fallback would invalidate this lab')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Keep the hardware, library versions and settings with every timing series.
    report = {'model': MODEL, 'revision': REVISION,
              'started_utc': datetime.now(timezone.utc).isoformat(),
              'settings': {**vars(args), 'output': str(args.output)},
              'platform': platform.platform(),
              'versions': {p: importlib.metadata.version(p) for p in
                           ['torch', 'transformers', 'accelerate', 'bitsandbytes']},
              'gpu': torch.cuda.get_device_name(0),
              'nvidia_smi': subprocess.check_output(['nvidia-smi'], text=True),
              'runs': [], 'status': 'running'}

    def save():
        args.output.write_text(json.dumps(report, indent=2) + '\n')

    save()
    try:
        torch.manual_seed(42)
        # Resolve the checkpoint before starting the timer so download and
        # tokenizer setup are excluded from the model load measurement.
        snapshot = snapshot_download(MODEL, revision=REVISION,
                                     local_files_only=args.local_files_only)
        tokenizer = AutoTokenizer.from_pretrained(snapshot)
        # Place the entire model on GPU 0. Use PyTorch's scaled dot-product
        # attention (SDPA) and a BF16 default dtype across all load paths.
        kwargs = dict(torch_dtype=torch.bfloat16,
                      device_map={'': 0}, attn_implementation='sdpa',
                      # Use Transformers' reference PyTorch path consistently.
                      # Optional Hub kernels are a separate deployment choice.
                      use_kernels=False)
        if args.precision != 'bf16':
            # Quantize the weights during loading. NF4 uses BF16 for compute
            # and double quantization compresses the quantization constants.
            kwargs['quantization_config'] = BitsAndBytesConfig(
                load_in_8bit=args.precision == 'int8', load_in_4bit=args.precision == 'nf4',
                bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True)
        # Start with the checkpoint already resolved. Synchronizing CUDA before
        # reading the elapsed time includes the device work during model loading.
        start = time.perf_counter()
        # Use the text-only decoder from Qwen3.5's multimodal checkpoint.
        # The synthetic prompt has no image/video inputs, matching the M15 task.
        model = Qwen3_5ForCausalLM.from_pretrained(snapshot, **kwargs).eval()
        torch.cuda.synchronize()
        report['load_seconds'] = time.perf_counter() - start
        report['resolved_revision'] = Path(snapshot).name
        # This model footprint describes stored parameters and buffers.
        # The per-run peak below also captures inference-time allocations.
        report['model_footprint_bytes'] = model.get_memory_footprint()
        # Qwen3.5's text-only class in this Transformers version does not expose
        # `hf_device_map`. Read the parameter device directly, which also works
        # for ordinary single-device models and records the actual placement.
        report['device_map'] = {'': str(next(model.parameters()).device)}
        # Repeat and trim a tokenized phrase to control the input length
        # exactly. The synthetic prompt is for timing and memory measurements.
        seed = tokenizer.encode('Local models keep weights and key value caches in GPU memory. ',
                                add_special_tokens=False)
        # Inference mode avoids gradient bookkeeping. Each prompt tensor has
        # shape [1, context] because we measure one sequence at a time.
        with torch.inference_mode():
            for context in args.contexts:
                ids = torch.tensor([(seed * (context // len(seed) + 1))[:context]], device='cuda')
                for repeat in range(-1, args.repeats):
                    # Repeat -1 warms up this prompt length. Reset tracked
                    # peaks for the run while leaving model weights resident.
                    torch.cuda.reset_peak_memory_stats()
                    # CUDA work can outlive the Python call. Synchronize at
                    # timing boundaries so wall time includes GPU execution.
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    # Prefill processes the prompt, builds the model's
                    # attention/recurrent inference state and selects the
                    # first output token greedily. Qwen3.5 uses hybrid layers.
                    # The last prompt position predicts the token after the prompt.
                    result = model(input_ids=ids, use_cache=True)
                    token = result.logits[:, -1:].argmax(-1)
                    cache = result.past_key_values
                    del result
                    torch.cuda.synchronize()
                    prefill = time.perf_counter() - start
                    generated = [token.item()]
                    start = time.perf_counter()
                    # Decode feeds one token at a time and reuses the cache.
                    # This loop times only the remaining output tokens and
                    # includes the Python loop and token readback overhead.
                    # The fixed loop count keeps the amount of work comparable
                    # even if a model emits an end-of-sequence token early.
                    for _ in range(args.tokens - 1):
                        result = model(input_ids=token, past_key_values=cache, use_cache=True)
                        token = result.logits[:, -1:].argmax(-1)
                        cache = result.past_key_values
                        generated.append(token.item())
                        del result
                    torch.cuda.synchronize()
                    decode = time.perf_counter() - start
                    # The first token was counted in prefill, so decode speed
                    # divides only the remaining token count by decode seconds.
                    row = dict(context_tokens=context, repeat=repeat, warmup=repeat == -1,
                               prefill_seconds=prefill, decode_seconds=decode,
                               output_tokens=args.tokens,
                               decode_tokens_per_second=(args.tokens - 1) / decode,
                               # Allocated tracks live tensors. Reserved also
                               # includes unused memory held by the allocator.
                               peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                               peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                               output=tokenizer.decode(generated))
                    report['runs'].append(row)
                    # Discard this request's cache before the next independent repeat.
                    del cache, token
                    # Persist each result so completed repeats survive a
                    # later failure such as running out of GPU memory.
                    save()
                    print(json.dumps({k: v for k, v in row.items() if k != 'output'}), flush=True)
        report['summary'] = []
        for context in args.contexts:
            # Use warm medians for timing and the largest measured peak
            # among those same runs for allocated GPU memory.
            rows = [r for r in report['runs'] if r['context_tokens'] == context and not r['warmup']]
            report['summary'].append(dict(context_tokens=context,
                median_prefill_ms=statistics.median(r['prefill_seconds'] for r in rows) * 1000,
                median_decode_tokens_s=statistics.median(r['decode_tokens_per_second'] for r in rows),
                peak_allocated_mib=max(r['peak_allocated_bytes'] for r in rows) / 2**20))
        report['status'] = 'complete'
    except Exception as exc:
        # Save an explicit failure status and still propagate the original error.
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
