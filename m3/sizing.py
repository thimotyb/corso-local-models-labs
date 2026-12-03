"""Estimate the VRAM needed for model weights and a BF16 KV cache.

Download model configurations and use them to count parameters without
allocating the weights. Compare the estimate with current free GPU memory.
"""
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM
import torch


if __name__ == '__main__':
    # Inspect the first CUDA device. Streaming multiprocessor count and
    # compute capability identify what GPU the estimate is being compared with.
    gpu = torch.cuda.get_device_properties(0)
    # Free memory is a snapshot of available capacity with other workloads
    # already accounted for. The worksheet assumes eight full contexts.
    free, total = torch.cuda.mem_get_info()
    report = dict(gpu=gpu.name, sm_count=gpu.multi_processor_count,
                  compute_capability=[gpu.major, gpu.minor], total_bytes=total,
                  free_bytes=free, users=8, tokens_per_user=8192, rows=[])
    for model in ['Qwen/Qwen3-0.6B', 'Qwen/Qwen3-8B']:
        # Fetch Hub metadata and configuration only. No checkpoint is loaded here.
        info = HfApi().model_info(model)
        # Pin the config to the revision that supplied the Hub metadata.
        config_path = hf_hub_download(model, 'config.json', revision=info.sha,
                                      local_dir=Path('.models/configs') / model.split('/')[-1])
        config = json.loads(Path(config_path).read_text())
        # Meta tensors retain shapes without allocating their data. Tie
        # shared weights explicitly before counting unique parameters.
        # Hub metadata can count a separately stored copy of a tied tensor.
        with init_empty_weights():
            empty = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(Path(config_path).parent))
        empty.tie_weights()
        # numel counts scalar elements from each tensor's shape. parameters()
        # visits a shared parameter only once after the model ties its weights.
        params = sum(p.numel() for p in empty.parameters())
        # KV bytes = keys and values (2) × layers × KV heads × head width
        # × bytes per BF16 value (2) × users × cached tokens per user.
        # Grouped-query attention shares KV heads across query heads, so use
        # num_key_value_heads for the cache calculation.
        kv = (2 * config['num_hidden_layers'] * config['num_key_value_heads'] *
              config['head_dim'] * 2 * report['users'] * report['tokens_per_user'])
        # Ideal 4-bit packing uses half a byte per weight. The KV cache
        # stays BF16 in both estimates. Scales, runtime buffers and other
        # overheads can raise the actual memory needed above this minimum.
        for precision, bytes_per_param in [('bf16', 2), ('ideal_4bit', 0.5)]:
            # Compare the same eight contexts for each weight format. The total
            # must fit in free memory before any framework overhead is added.
            minimum = params * bytes_per_param + kv
            report['rows'].append(dict(model=model, revision=info.sha, parameters=params,
                stored_tensor_elements=info.safetensors.total,
                precision=precision, ideal_weight_bytes=params * bytes_per_param,
                bf16_kv_bytes=kv, minimum_bytes=minimum,
                conclusion='capacity failure even before overhead' if minimum > free else
                           'lower bound fits; runtime overhead and throughput still need measurement',
                config={k: config[k] for k in
                        ['num_hidden_layers', 'num_key_value_heads', 'head_dim']}))
    # Save the assumptions, intermediate byte counts and conclusion for each
    # model/precision pair. Printing the same JSON makes it easy to inspect from a shell.
    output = Path('m3/results/sizing.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
