"""Compare routing accuracy and reference-label perplexity on the use case tickets."""

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import GenerationConfig

from checkpoint import MODEL, REVISION, load_model

DATASET = Path('m15/data/tickets.jsonl')
LABELS = {'billing', 'engineering', 'sales'}
INSTRUCTIONS = (
    'Route customer support tickets. Return exactly one lowercase label and nothing else. '
    'Use billing for invoices, charges or refunds; engineering for bugs, outages or login '
    'problems; sales for demos, quotes or buying licenses. '
    'Classify by what the customer needs help with. Apply the same rules in English and Italian.'
)
EXAMPLES = [
    ('Where can I download the invoice for my subscription?', 'billing'),
    ('Vorrei prenotare una demo del prodotto.', 'sales'),
]
MAX_NEW_TOKENS = 16


def format_ticket(tokenizer, ticket):
    """Render the fixed M2 few-shot prompt for Transformers and GGUF runs."""
    # Use the same instructions, examples and ticket order as M2's full-dataset
    # comparison so the Qwen3.5 Q8_0 row is a meaningful quality reference.
    messages = [{'role': 'system', 'content': INSTRUCTIONS}]
    for example, label in EXAMPLES:
        messages.extend([{'role': 'user', 'content': example},
                         {'role': 'assistant', 'content': label}])
    messages.append({'role': 'user', 'content': ticket['text']})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def encode_ticket(tokenizer, ticket):
    """Return one prompt and the tokens of its reference answer."""
    prompt = format_ticket(tokenizer, ticket)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt + ticket['team'], add_special_tokens=False)
    # Encode the answer in context. Verify that joining it to the prompt did
    # not merge any tokens across the boundary, so both passes see the same prefix.
    if full_ids[:len(prompt_ids)] != prompt_ids or len(full_ids) == len(prompt_ids):
        raise ValueError(f'Ticket {ticket["id"]} has an ambiguous token boundary')
    return prompt_ids, full_ids[len(prompt_ids):]


def label_generation(model, tokenizer):
    # Keep the checkpoint's EOS configuration, using greedy decoding and the
    # same short limit in each precision. Leave replies unconstrained for scoring.
    return GenerationConfig(
        do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=model.generation_config.eos_token_id, pad_token_id=tokenizer.eos_token_id,
    )


def generate_label(model, tokenizer, prompt, generation):
    """Time one warm request from GPU prefill to the final generated token."""
    # Synchronize before timing because CUDA launches work asynchronously.
    # The peak includes resident weights and all allocations during this request.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    # Keep the explicit greedy settings even when the checkpoint recommends sampling.
    output = model.generate(
        input_ids=prompt, attention_mask=torch.ones_like(prompt), generation_config=generation,
    )
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000
    peak_bytes = torch.cuda.max_memory_allocated()

    # generate() returns the prompt followed by its continuation. Decode just
    # the new tokens. Remove surrounding whitespace so only the exact label is scored.
    generated = output[0, prompt.shape[1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return answer, generated.numel(), elapsed_ms, peak_bytes


def reference_loss(model, prompt, target):
    """Sum the negative log probabilities of just the reference label tokens."""
    # In a causal model each position predicts the token that follows it.
    # Append all reference tokens except the last. The final prompt position
    # predicts the first label token, then each reference token predicts the next.
    label_length = target.shape[1]
    inputs = torch.cat((prompt, target[:, :-1]), dim=1)
    logits = model(input_ids=inputs, use_cache=False, logits_to_keep=label_length).logits
    # Score the same reference even when free generation picked the wrong team.
    # Calculate in FP32 and return the sum so every target token has equal weight.
    return F.cross_entropy(logits[0].float(), target[0], reduction='sum').item()


def summarize(cases):
    """Aggregate exact matches and reference-label loss for a group of tickets."""
    # A valid wrong label sends the ticket to the wrong queue. An invalid
    # answer violates the required output format, so it also counts as a failure.
    correct = sum(case['answer'] == case['team'] for case in cases)
    invalid = sum(case['answer'] not in LABELS for case in cases)
    scored_tokens = sum(case['reference_tokens'] for case in cases)
    # Divide the sum of token losses by the number of scored label tokens,
    # then exponentiate once. Each token contributes equally, including
    # tokens from labels that split into more than one piece.
    mean_nll = math.fsum(case['reference_nll'] for case in cases) / scored_tokens
    return {
        'tickets': len(cases),
        'correct': correct,
        'wrong_label': len(cases) - correct - invalid,
        'invalid_output': invalid,
        'accuracy': correct / len(cases),
        'reference_tokens': scored_tokens,
        'label_perplexity': math.exp(mean_nll),
        'median_label_latency_ms': statistics.median(case['label_latency_ms'] for case in cases),
        'peak_allocated_mib': max(case['peak_allocated_bytes'] for case in cases) / 2**20,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precision', choices=['bf16', 'int8', 'nf4'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    # Read the original case-study file and preserve its order and IDs.
    # The digest makes it possible to verify that all three runs used the same data.
    source = (Path(__file__).resolve().parents[1] / DATASET).read_bytes()
    tickets = [json.loads(line) for line in source.splitlines() if line.strip()]
    if not tickets or any(ticket['team'] not in LABELS for ticket in tickets):
        raise ValueError(f'Expected labelled routing tickets in {DATASET}')
    tokenizer, model = load_model(args.precision)

    generation = label_generation(model, tokenizer)
    cases = []
    with torch.inference_mode():
        # Warm up both paths on the first input. Discard these results so
        # neither cold GPU setup nor an extra ticket enters the summary.
        first_prompt, first_target = encode_ticket(tokenizer, tickets[0])
        prompt = torch.tensor([first_prompt], device='cuda')
        target = torch.tensor([first_target], device='cuda')
        generate_label(model, tokenizer, prompt, generation)
        reference_loss(model, prompt, target)
        for ticket in tickets:
            prompt_ids, label_ids = encode_ticket(tokenizer, ticket)
            prompt = torch.tensor([prompt_ids], device='cuda')
            # Keep the gold label outside generate(). Attach it only after
            # measuring free generation, when we score the reference answer.
            answer, generated_tokens, elapsed_ms, peak_bytes = generate_label(
                model, tokenizer, prompt, generation,
            )
            target = torch.tensor([label_ids], device='cuda')
            cases.append({
                'id': ticket['id'],
                'team': ticket['team'],
                'hard': ticket.get('hard', False),
                'answer': answer,
                'prompt_tokens': len(prompt_ids),
                'generated_tokens': generated_tokens,
                'reference_tokens': len(label_ids),
                'reference_nll': reference_loss(model, prompt, target),
                'label_latency_ms': elapsed_ms,
                'peak_allocated_bytes': peak_bytes,
            })

    # Preserve the dataset's existing distinction between templated and hard
    # tickets. The overall row uses every ticket exactly once.
    report = {
        'dataset': DATASET.as_posix(),
        'dataset_sha256': hashlib.sha256(source).hexdigest(),
        'model': MODEL,
        'revision': REVISION,
        'precision': args.precision,
        'gpu': torch.cuda.get_device_name(0),
        'instruction': INSTRUCTIONS,
        'generation': {'do_sample': False, 'enable_thinking': False,
                       'max_new_tokens': MAX_NEW_TOKENS},
        'overall': summarize(cases),
        'templated': summarize([case for case in cases if not case['hard']]),
        'hard': summarize([case for case in cases if case['hard']]),
        'cases': cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    # Keep the terminal view concise. The JSON file retains per-ticket results.
    print(json.dumps({key: report[key] for key in ('overall', 'templated', 'hard')}, indent=2))


if __name__ == '__main__':
    main()
