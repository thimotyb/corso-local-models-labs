"""Load the pinned Qwen3.5 checkpoint used by the M3 and M4 labs."""

import torch
from huggingface_hub import snapshot_download
from transformers import Qwen3_5ForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = 'Qwen/Qwen3.5-0.8B'
REVISION = '2fc06364715b967f1860aea9cf38778875588b17'


def load_model(precision):
    """Return the tokenizer and a CUDA model with the selected weight precision."""
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')

    # Resolve the cached snapshot. Pinning the revision, tokenizer, attention
    # implementation and device placement keeps each precision comparable.
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    kwargs = dict(torch_dtype=torch.bfloat16, device_map={'': 0},
                  local_files_only=True, attn_implementation='sdpa',
                  # Keep the lab's backend explicit. Optional Hub kernels add
                  # a separate dependency stack and would change the comparison.
                  use_kernels=False)

    if precision != 'bf16':
        # Apply bitsandbytes quantization while loading the same checkpoint.
        # For NF4, compute in BF16 and compress the quantization constants.
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_8bit=precision == 'int8', load_in_4bit=precision == 'nf4',
            bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)

    # Evaluation mode disables training behavior such as dropout. The Hub
    # checkpoint is multimodal, but this course run evaluates its text model.
    # Load the text-only causal decoder from the multimodal Hub checkpoint.
    # This matches the text-only GGUF used by Ollama and llama.cpp in M3.
    model = Qwen3_5ForCausalLM.from_pretrained(snapshot, **kwargs).eval()
    return tokenizer, model
