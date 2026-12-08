"""Show how a precision shares probability among the three team labels for a few tickets.

ticket_routing.py records, for each ticket, the generated reply and the
probability of the correct team only. This script uses the same prompt and
checkpoint and also reads the probabilities of the two wrong teams, so a
wrong reply can be compared with the alternatives the model considered.

    python m4/label_distribution.py --tickets 31 7 --output m4/results/qwen3.5-0.8b/label-distribution.json
"""

import argparse
import gc
import json
from pathlib import Path

import torch

from checkpoint import MODEL, REVISION, load_model
from ticket_routing import DATASET, format_ticket, generate_label, label_generation

TEAMS = ['billing', 'engineering', 'sales']
PRECISIONS = ['bf16', 'int8', 'nf4']


def label_token(tokenizer, prompt_ids, prompt, team):
    # Encode each team in context, as ticket_routing.py does, and require a
    # single token: then the probability of that token is the probability of
    # the whole label, and the three values can be compared directly.
    full_ids = tokenizer.encode(prompt + team, add_special_tokens=False)
    label_ids = full_ids[len(prompt_ids):]
    if full_ids[:len(prompt_ids)] != prompt_ids or len(label_ids) != 1:
        raise ValueError(f'{team!r} is not a single token after this prompt')
    return label_ids[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tickets', type=int, nargs='+', required=True, help='ticket ids to inspect')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    # Read the same case-study file as ticket_routing.py and keep the chosen tickets.
    source = (Path(__file__).resolve().parents[1] / DATASET).read_bytes()
    tickets = {t['id']: t for t in map(json.loads, filter(None, source.splitlines()))}
    chosen = [tickets[i] for i in args.tickets]

    results = []
    for precision in PRECISIONS:
        # Load one precision at a time and release it before the next one,
        # so the three models never share the GPU.
        tokenizer, model = load_model(precision)
        generation = label_generation(model, tokenizer)
        with torch.inference_mode():
            for ticket in chosen:
                prompt = format_ticket(tokenizer, ticket)
                prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
                inputs = torch.tensor([prompt_ids], device='cuda')
                # Step 1 of the lab: the reply generated with greedy decoding.
                answer = generate_label(model, tokenizer, inputs, generation)[0]
                # Step 2, for every team: one forward pass over the prompt; the
                # last position holds the distribution of the next token.
                # Softmax in FP32 over the whole vocabulary gives probabilities.
                logits = model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
                probs = torch.softmax(logits.float(), dim=-1)
                team_probs = {team: probs[label_token(tokenizer, prompt_ids, prompt, team)].item()
                              for team in TEAMS}
                # Whatever is left goes to other tokens, such as "refunds" or "no".
                results.append(dict(id=ticket['id'], text=ticket['text'], team=ticket['team'],
                                    precision=precision, answer=answer, probabilities=team_probs,
                                    other=1 - sum(team_probs.values())))
                print(precision, ticket['id'], answer,
                      ' '.join(f'{t}={p:.1%}' for t, p in team_probs.items()))
        del model
        gc.collect()
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        model=MODEL, revision=REVISION, dataset=DATASET.as_posix(),
        gpu=torch.cuda.get_device_name(0), cases=results), indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
