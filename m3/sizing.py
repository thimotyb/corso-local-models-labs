"""Estimate weight memory and attention KV for the M3 candidate models.

This is metadata-only sizing. It does not load checkpoint tensors or claim
that the estimates include runtime buffers, linear-attention state or every
allocation made by a serving engine.
"""

import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoConfig, AutoModelForCausalLM

MODEL = 'Qwen/Qwen3.5-0.8B'
REVISION = '2fc06364715b967f1860aea9cf38778875588b17'


def model_parameter_count(model_id, config):
    """Count unique text-model parameters using meta tensors, not GPU RAM."""
    # Qwen3.5's Hub checkpoint wraps a text decoder and a vision tower. This
    # ticket-routing lab evaluates only the text decoder, matching its GGUF.
    if model_id == MODEL:
        from transformers import Qwen3_5ForCausalLM

        with init_empty_weights():
            empty_model = Qwen3_5ForCausalLM(config.text_config)
    else:
        # Keep the existing Qwen3 8B comparison on its normal causal-LM class.
        with init_empty_weights():
            empty_model = AutoModelForCausalLM.from_config(config)
    empty_model.tie_weights()
    return sum(parameter.numel() for parameter in empty_model.parameters())


def cache_description(config, users, tokens_per_user):
    """Estimate full-attention KV; identify any cache state left uncounted."""
    # Qwen3.5 has a hybrid decoder. Only its full-attention layers keep the
    # conventional per-token key/value cache; linear-attention layers keep a
    # separate recurrent state that is intentionally left to runtime readings.
    layer_types = getattr(config, 'layer_types', None)
    if layer_types:
        full_attention_layers = sum(layer == 'full_attention' for layer in layer_types)
        linear_attention_layers = len(layer_types) - full_attention_layers
    else:
        # A standard decoder uses full attention in every Transformer layer.
        full_attention_layers = config.num_hidden_layers
        linear_attention_layers = 0

    head_dim = getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads)
    kv_bytes = (2 * full_attention_layers * config.num_key_value_heads * head_dim * 2
                * users * tokens_per_user)
    return kv_bytes, full_attention_layers, linear_attention_layers


if __name__ == '__main__':
    # Inspect the first CUDA device so the lower-bound estimates can be
    # compared with the memory that is actually free on this machine.
    gpu = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    users, tokens_per_user = 8, 8192
    report = dict(gpu=gpu.name, sm_count=gpu.multi_processor_count,
                  compute_capability=[gpu.major, gpu.minor], total_bytes=total,
                  free_bytes=free, users=users, tokens_per_user=tokens_per_user, rows=[])

    candidates = [
        (MODEL, REVISION),
        ('Qwen/Qwen3-8B', None),
    ]
    for model_id, pinned_revision in candidates:
        # Fetch model metadata and config only. No weight file is loaded here.
        info = HfApi().model_info(model_id, revision=pinned_revision)
        config_path = hf_hub_download(model_id, 'config.json', revision=info.sha,
                                      local_dir=Path('.models/configs') / model_id.split('/')[-1])
        config = AutoConfig.from_pretrained(Path(config_path).parent)

        # Size the text decoder for Qwen3.5, since its vision tower is not used
        # by this lab. For Qwen3 the top-level config is already the text model.
        text_config = getattr(config, 'text_config', config)
        parameters = model_parameter_count(model_id, config)
        attention_kv_bytes, full_layers, linear_layers = cache_description(
            text_config, users, tokens_per_user,
        )

        # Four-bit packing uses half a byte per parameter as an ideal floor.
        # Real formats add scales/metadata and may keep some tensors in BF16.
        for precision, bytes_per_parameter in [('bf16', 2), ('ideal_4bit', 0.5)]:
            weight_bytes = parameters * bytes_per_parameter
            minimum_bytes = weight_bytes + attention_kv_bytes
            report['rows'].append(dict(
                model=model_id, revision=info.sha, parameters=parameters,
                precision=precision, ideal_weight_bytes=weight_bytes,
                full_attention_layers=full_layers,
                linear_attention_layers=linear_layers,
                attention_kv_bytes=attention_kv_bytes,
                cache_estimate='attention KV only; recurrent state and runtime overhead excluded'
                if linear_layers else 'full attention KV only; runtime overhead excluded',
                minimum_bytes=minimum_bytes,
                conclusion='capacity failure even before overhead' if minimum_bytes > free else
                           'lower bound fits; runtime overhead and throughput still need measurement',
            ))

    # Save the assumptions and intermediate byte counts beside the lab files.
    output = Path('m3/results/qwen3.5-sizing.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
