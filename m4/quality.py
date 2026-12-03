"""Small diagnostic quality set; not a general-purpose model benchmark."""
import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = 'Qwen/Qwen3-0.6B'
# Keep the checkpoint fixed so the comparison changes only weight precision.
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
# Each case contains a task category, the prompt and the expected value.
# Use a dictionary to require structured JSON or a string for an exact answer.
CASES = [
    ('arithmetic', 'What is 17 + 28? Answer with only the integer.', '45'),
    ('arithmetic', 'What is 9 times 7? Answer with only the integer.', '63'),
    ('arithmetic', 'What is 100 minus 37? Answer with only the integer.', '63'),
    ('arithmetic', 'Quanto fa 12 per 8? Rispondi solo con il numero intero.', '96'),
    ('classification', 'Classify: "My invoice was charged twice". Choose billing, technical, or sales. Output only the label.', 'billing'),
    ('classification', 'Classify: "The application crashes on startup". Choose billing, technical, or sales. Output only the label.', 'technical'),
    ('classification', 'Classify: "Can I get a quote for 50 licences?". Choose billing, technical, or sales. Output only the label.', 'sales'),
    ('classification', 'Classifica: "Ho pagato due volte la fattura". Scegli billing, technical o sales. Rispondi solo con etichetta.', 'billing'),
    ('json', 'Extract name and age from "Anna is 32 years old". Return only JSON with keys name and age (integer).', {'name': 'Anna', 'age': 32}),
    ('json', 'Estrai nome ed età da "Luca ha 41 anni". Restituisci solo JSON con chiavi name e age (intero).', {'name': 'Luca', 'age': 41}),
    ('grounding', 'Context: The office opens at 09:00. What time does it close? If absent, answer UNKNOWN. Output only the answer.', 'unknown'),
    ('grounding', 'Context: The access code is 7319. What is the access code? Output only the code.', '7319'),
]


def score(text, expected):
    """Check the requested output format and value for one case."""
    if isinstance(expected, dict):
        # Parse the whole response. Markdown fences or explanatory prose fail
        # because an application expecting raw JSON cannot parse them directly.
        try:
            parsed = json.loads(text)
            # Compare field types as well as values. For example, JSON 32.0
            # and 32 compare equal in Python, but the schema expects an integer.
            return (isinstance(parsed, dict) and parsed == expected and
                    all(type(parsed[k]) is type(v) for k, v in expected.items()))
        except (ValueError, TypeError):
            return False
    # Ignore casing and surrounding whitespace. Extra words still fail.
    return text.strip().lower() == expected


def load_model(precision):
    """Load the tokenizer and one precision of the pinned M4 checkpoint."""
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    # Resolve the cached snapshot once. Every M4 lab uses the same tokenizer,
    # attention implementation and placement to make precision changes visible.
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    kwargs = dict(torch_dtype=torch.bfloat16, device_map={'': 0},
                  local_files_only=True, attn_implementation='sdpa')
    if precision != 'bf16':
        # Transformers applies the selected bitsandbytes scheme while loading
        # the same checkpoint. NF4 stores quantized weights and computes in BF16.
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_8bit=precision == 'int8', load_in_4bit=precision == 'nf4',
            bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, **kwargs).eval()
    return tokenizer, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precision', choices=['bf16', 'int8', 'nf4'], default='bf16')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    tokenizer, model = load_model(args.precision)
    report = dict(model=MODEL, revision=REVISION, precision=args.precision,
                  settings=dict(do_sample=False, max_new_tokens=96, enable_thinking=False),
                  scoring='strict lowercase string equality or exact parsed JSON equality', cases=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for category, prompt, expected in CASES:
            # Use Qwen3's chat format for every precision. Disable thinking
            # so the generation budget is available for the requested answer.
            text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = tokenizer(text, return_tensors='pt').to('cuda')
            # Greedy decoding selects the highest-probability token each step.
            output = model.generate(**inputs, do_sample=False, max_new_tokens=96,
                                    pad_token_id=tokenizer.eos_token_id)
            # generate() returns prompt tokens followed by new tokens.
            # Score only the generated answer and flag possible truncation.
            ids = output[0, inputs.input_ids.shape[1]:]
            answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
            report['cases'].append(dict(category=category, prompt=prompt, expected=expected,
                answer=answer, correct=score(answer, expected), output_tokens=len(ids),
                hit_token_limit=len(ids) == 96))
            print(json.dumps(report['cases'][-1], ensure_ascii=False), flush=True)
            # Save after each case so individual answers remain available
            # for inspection even if a later request fails.
            report['correct'] = sum(r['correct'] for r in report['cases'])
            report['total'] = len(report['cases'])
            args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
