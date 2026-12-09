"""Compare the untrained base given an explicit queue mapping on the saved test set."""
import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from queue_codes_qlora import MODEL, REVISION, SYSTEM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('m7/results/run-01'))
    args = parser.parse_args()
    splits = json.loads((args.run / 'splits.json').read_text())
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    model = AutoModelForCausalLM.from_pretrained(snapshot, device_map={'': 0},
        torch_dtype=torch.bfloat16, quantization_config=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)).eval()
    system = SYSTEM + ' A17 handles billing. B42 handles technical support. C93 handles sales.'
    report = dict(model=MODEL, revision=REVISION, system=system, cases=[])
    with torch.inference_mode():
        for row in splits['test']:
            text = tokenizer.apply_chat_template([{'role': 'system', 'content': system},
                {'role': 'user', 'content': row['text']}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            inputs = tokenizer(text, return_tensors='pt').to('cuda')
            output = model.generate(**inputs, max_new_tokens=12, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
            answer = tokenizer.decode(output[0, inputs.input_ids.shape[1]:],
                                      skip_special_tokens=True).strip()
            report['cases'].append(dict(**row, answer=answer, correct=answer == row['label']))
    report.update(correct=sum(r['correct'] for r in report['cases']), total=len(report['cases']))
    (args.run / 'prompt-baseline.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
