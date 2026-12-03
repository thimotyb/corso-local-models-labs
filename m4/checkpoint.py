"""Load the pinned Qwen3 checkpoint used by both M4 labs."""

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'


def load_model(precision):
    """Return the tokenizer and a CUDA model with the selected weight precision."""
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')

    # Resolve the cached snapshot. Keep the revision, tokenizer, attention
    # implementation and device placement fixed when comparing precisions.
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    kwargs = dict(torch_dtype=torch.bfloat16, device_map={'': 0},
                  local_files_only=True, attn_implementation='sdpa')

    if precision != 'bf16':
        # Apply bitsandbytes quantization while loading the same checkpoint.
        # For NF4, compute in BF16 and compress the quantization constants.
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_8bit=precision == 'int8', load_in_4bit=precision == 'nf4',
            bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)

    # Evaluation mode disables training behavior such as dropout.
    model = AutoModelForCausalLM.from_pretrained(snapshot, **kwargs).eval()
    return tokenizer, model
