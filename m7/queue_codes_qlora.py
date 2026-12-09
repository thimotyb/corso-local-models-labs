"""Small QLoRA routing exercise with fixed splits, baseline and adapter reload."""
import argparse
import gc
import importlib.metadata
import json
import random
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
SYSTEM = ('Route each support ticket to its internal queue. '
          'Return exactly one queue code: A17, B42, or C93. No explanation.')
# Author-written synthetic examples. First 8 train, next 2 validation, final 3 test.
# Codes deliberately require company-specific knowledge learned from demonstrations.
EXAMPLES = {
 'A17': ['I was charged twice', 'Please refund my payment', 'The invoice amount is wrong',
         'My card was debited again', 'I need a copy of my receipt', 'Cancel this charge',
         'There is an error in my bill', 'Why did the subscription price increase?',
         'I cannot find the invoice', 'Return the money to my card',
         'The monthly fee appears twice on my statement', 'Ho ricevuto un addebito duplicato',
         'Our accounting team needs a corrected tax invoice'],
 'B42': ['The app crashes on startup', 'I cannot log in', 'The screen is blank',
         'The upload fails with an error', 'Reset my password please', 'The server is down',
         'The software freezes every minute', 'The API returns error 500',
         'My login token is rejected', 'The application will not open',
         'After the update the dashboard stops responding', 'Non riesco ad accedere al sistema',
         'All requests to the service are timing out'],
 'C93': ['Send a quote for twenty licences', 'I want to buy your product',
         'Can we schedule a product demo?', 'What plans do you offer?',
         'Our team needs a pricing proposal', 'Do you sell enterprise subscriptions?',
         'We are interested in purchasing seats', 'Can a representative call about a new contract?',
         'Please show us the product before we buy', 'How much is a team subscription?',
         'We are evaluating vendors and would like a commercial offer',
         'Vorremmo acquistare cinquanta licenze',
         'Arrange a demonstration for our procurement department'],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=60)
    parser.add_argument('--output', type=Path, default=Path('m7/results/run'))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    random.seed(42)
    torch.manual_seed(42)
    splits = {name: [{'text': t, 'label': label} for label, texts in EXAMPLES.items()
                     for t in texts[lo:hi]]
              for name, lo, hi in [('train', 0, 8), ('validation', 8, 10), ('test', 10, 13)]}
    (args.output / 'splits.json').write_text(json.dumps(splits, indent=2, ensure_ascii=False))
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)

    def load_base():
        return AutoModelForCausalLM.from_pretrained(snapshot, quantization_config=quant,
            torch_dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')

    def prefix(text):
        return tokenizer.apply_chat_template([
            {'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def evaluate(model):
        model.eval()
        rows = []
        with torch.inference_mode():
            for row in splits['test']:
                inputs = tokenizer(prefix(row['text']), return_tensors='pt').to('cuda')
                output = model.generate(**inputs, do_sample=False, max_new_tokens=12,
                    pad_token_id=tokenizer.eos_token_id)
                answer = tokenizer.decode(output[0, inputs.input_ids.shape[1]:],
                                          skip_special_tokens=True).strip()
                rows.append(dict(**row, answer=answer, correct=answer == row['label']))
        return {'correct': sum(r['correct'] for r in rows), 'total': len(rows), 'cases': rows}

    report = dict(model=MODEL, revision=REVISION, seed=42, steps=args.steps,
                  method='PEFT QLoRA (not Unsloth)', gpu=torch.cuda.get_device_name(0),
                  versions={p: importlib.metadata.version(p) for p in
                            ['torch', 'transformers', 'peft', 'bitsandbytes']},
                  hyperparameters=dict(rank=16, alpha=32, learning_rate=0.0002,
                    batch_size=1, gradient_accumulation=4, max_length=256), losses=[])

    def save():
        (args.output / 'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))

    base = load_base()
    report['baseline'] = evaluate(base)
    save()
    model = prepare_model_for_kbit_training(base)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0,
        target_modules='all-linear', task_type='CAUSAL_LM'))
    report['trainable_parameters'], report['total_parameters'] = model.get_nb_trainable_parameters()
    model.config.use_cache = False

    def encoded(row):
        prompt_ids = tokenizer.encode(prefix(row['text']), add_special_tokens=False)
        answer_ids = tokenizer.encode(row['label'] + tokenizer.eos_token, add_special_tokens=False)
        ids = prompt_ids + answer_ids
        if len(ids) > 256:
            raise ValueError('Example exceeds recorded sequence limit')
        return {'input_ids': torch.tensor([ids], device='cuda'),
                'labels': torch.tensor([[-100] * len(prompt_ids) + answer_ids], device='cuda')}

    train = [encoded(row) for row in splits['train']]
    valid = [encoded(row) for row in splits['validation']]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0002)
    rng = random.Random(42)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(args.steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(4):
            loss = model(**rng.choice(train)).loss
            loss_sum += loss.item()
            (loss / 4).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        row = {'step': step + 1, 'train_loss': loss_sum / 4}
        if (step + 1) % 10 == 0 or step == 0:
            model.eval()
            with torch.no_grad():
                row['validation_loss'] = sum(model(**v).loss.item() for v in valid) / len(valid)
        report['losses'].append(row)
        save()
        print(json.dumps(row), flush=True)
    torch.cuda.synchronize()
    report['train_seconds'] = time.perf_counter() - start
    report['peak_training_allocated_bytes'] = torch.cuda.max_memory_allocated()
    model.save_pretrained(args.output / 'adapter')
    tokenizer.save_pretrained(args.output / 'adapter')
    # Free optimizer references too, then prove the saved artifact reloads.
    del optimizer, model, base, train, valid, loss
    gc.collect()
    torch.cuda.empty_cache()
    model = PeftModel.from_pretrained(load_base(), args.output / 'adapter')
    model.config.use_cache = True
    report['reloaded_adapter'] = evaluate(model)
    report['status'] = 'complete'
    save()
    print(json.dumps({k: report[k] for k in ['train_seconds', 'peak_training_allocated_bytes']}))


if __name__ == '__main__':
    main()
