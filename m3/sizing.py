"""Complete the M3 sizing worksheet using model metadata, not downloaded weights."""
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM
import torch


if __name__ == '__main__':
    gpu = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    report = dict(gpu=gpu.name, sm_count=gpu.multi_processor_count,
                  compute_capability=[gpu.major, gpu.minor], total_bytes=total,
                  free_bytes=free, users=8, tokens_per_user=8192, rows=[])
    for model in ['Qwen/Qwen3-0.6B', 'Qwen/Qwen3-8B']:
        info = HfApi().model_info(model)
        config_path = hf_hub_download(model, 'config.json', revision=info.sha,
                                      local_dir=Path('.models/configs') / model.split('/')[-1])
        config = json.loads(Path(config_path).read_text())
        # Hub storage metadata may count a separately saved but tied output head.
        # Instantiate on meta and tie explicitly to count unique runtime parameters.
        with init_empty_weights():
            empty = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(Path(config_path).parent))
        empty.tie_weights()
        params = sum(p.numel() for p in empty.parameters())
        kv = (2 * config['num_hidden_layers'] * config['num_key_value_heads'] *
              config['head_dim'] * 2 * report['users'] * report['tokens_per_user'])
        for precision, bytes_per_param in [('bf16', 2), ('ideal_4bit', 0.5)]:
            minimum = params * bytes_per_param + kv
            report['rows'].append(dict(model=model, revision=info.sha, parameters=params,
                stored_tensor_elements=info.safetensors.total,
                precision=precision, ideal_weight_bytes=params * bytes_per_param,
                bf16_kv_bytes=kv, minimum_bytes=minimum,
                conclusion='capacity failure even before overhead' if minimum > free else
                           'lower bound fits; runtime overhead and throughput still need measurement',
                config={k: config[k] for k in
                        ['num_hidden_layers', 'num_key_value_heads', 'head_dim']}))
    output = Path('m3/results/sizing.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
