"""Loop the middle layers of Qwen3.5-0.8B with a small adapter and route the case-study tickets.

A looped adapter keeps every base weight frozen and runs a block of middle
layers ("core") more than once per token. Between passes, a learned gate
decides how much of the new pass to keep, and each extra pass has its own
low-rank (LoRA) update on the core layers. With one pass the model is exactly
the base model. This is the design of the community "Looped Qwen" adapters,
scaled down to the 0.8B model of the course.

The script compares four arms on the same 120 tickets, measured with the same
code path so that latency and VRAM are comparable with each other:

    base     the original model, one pass
    lora     the supervised LoRA of M7 (rank 8 on q_proj and v_proj), one pass
    loop2    looped adapter trained and served with 2 passes over the core
    loop3    looped adapter trained and served with 3 passes over the core

    python m7/loop_routing.py train   --arm loop3 --run m7/results/loop/loop3
    python m7/loop_routing.py measure --arm loop3 --run m7/results/loop/loop3

Every arm generates without a KV cache: an extra pass over the core needs the
whole sequence again, and the same greedy loop is used for all arms. The
latencies are therefore higher than the cached ones in the M7 table and are
only compared with each other.
"""

import argparse
import hashlib
import importlib.metadata
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryFile

import torch

LAB = Path(__file__).resolve().parent
ROOT = LAB.parent
sys.path.insert(0, str(ROOT / 'm4'))

from checkpoint import MODEL, REVISION, load_model  # noqa: E402
from routing_memory import GPU_MEMORY, SAMPLE_MS, run_tickets  # noqa: E402
from ticket_routing import LABELS, MAX_NEW_TOKENS, format_ticket  # noqa: E402

SOURCE = LAB / 'routing_supervised.jsonl'
SEED = 42
STEPS = 24            # optimizer steps, as in the M7 LoRA lab
ACCUMULATION = 4      # tickets per step, batch size one
LR = 1e-4             # LoRA learning rate, as in the M7 LoRA lab
GATE_LR = 1e-2        # the gates are one number per pass and need a larger step
RANK = 8
ALPHA = 16
CORE = range(8, 16)   # layers 8-15: two groups of three linear-attention layers and one full-attention layer
PASSES = {'base': 1, 'lora': 1, 'loop2': 2, 'loop3': 3}


class PassLoRA(torch.nn.Module):
    """A frozen linear layer with one LoRA update per extra pass.

    Pass 1 uses the base weight only. Passes 2..T add their own update
    B_t A_t x, scaled by alpha / rank; B starts at zero, so a new adapter
    changes nothing until it is trained.
    """

    def __init__(self, base, passes, state):
        super().__init__()
        self.base, self.state = base, state
        self.scale = ALPHA / RANK
        self.A = torch.nn.ParameterList()
        self.B = torch.nn.ParameterList()
        for _ in range(passes - 1):
            a = torch.empty(RANK, base.in_features, device=base.weight.device)
            torch.nn.init.kaiming_uniform_(a, a=5 ** .5)
            self.A.append(torch.nn.Parameter(a))
            self.B.append(torch.nn.Parameter(torch.zeros(base.out_features, RANK, device=base.weight.device)))

    def forward(self, x):
        y = self.base(x)
        t = self.state['pass']
        if t > 1:
            # Compute the update in FP32 and add it in the model's BF16.
            update = (x.float() @ self.A[t - 2].T) @ self.B[t - 2].T
            y = y + (self.scale * update).to(y.dtype)
        return y


class LoopEnd(torch.nn.Module):
    """Replace the last core layer: run it, then run the whole core again T - 1 times.

    After each extra pass the hidden state moves towards the new result by
    tanh(g_t): h <- h + tanh(g_t) (core(h) - h). The gates start at 0, so an
    untrained adapter returns exactly the one-pass result.
    """

    def __init__(self, layers, passes, state, captured):
        super().__init__()
        self.last = layers[CORE[-1]]
        self.core = [layers[i] for i in CORE]
        self.state, self.captured = state, captured
        self.gates = torch.nn.Parameter(torch.zeros(passes - 1, device=self.last.input_layernorm.weight.device))

    def forward(self, hidden_states, **kwargs):
        captured = self.captured
        h = self.last(hidden_states, **kwargs)
        for t in range(2, len(self.gates) + 2):
            self.state['pass'] = t
            x = h
            for index, layer in zip(CORE, self.core):
                # Reuse each layer's own mask and positions from pass 1. The
                # extra passes see the whole sequence again, without a cache.
                layer_kwargs = dict(captured[index], cache=None, use_cache=False)
                x = layer(x, **layer_kwargs)
            h = h + torch.tanh(self.gates[t - 2]).to(h.dtype) * (x - h)
        self.state['pass'] = 1
        return h


def add_loop(model, passes):
    # Freeze every base weight. Put a PassLoRA on the MLP down projection of
    # each core layer (all 24 layers have one, whatever their attention type),
    # and wrap the last core layer so that it repeats the core.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    layers = model.model.layers
    state, captured = {'pass': 1}, {}
    for index in CORE:
        mlp = layers[index].mlp
        mlp.down_proj = PassLoRA(mlp.down_proj, passes, state)

        def remember(module, args, kwargs, index=index):
            # Keep the keyword arguments of pass 1 (masks, positions), which
            # depend on the layer's attention type.
            if state['pass'] == 1:
                captured[index] = kwargs
        layers[index].register_forward_pre_hook(remember, with_kwargs=True)
    layers[CORE[-1]] = LoopEnd(layers, passes, state, captured)
    return model


def build(arm, adapter=None):
    # Load the pinned BF16 checkpoint and attach the arm's adapter.
    _, model = load_model('bf16')
    model.config.use_cache = False
    if arm == 'lora':
        from peft import LoraConfig, PeftModel, get_peft_model
        if adapter:
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        else:
            model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=RANK, lora_alpha=ALPHA,
                                                     target_modules=['q_proj', 'v_proj'],
                                                     lora_dropout=0, bias='none'))
    elif arm.startswith('loop'):
        add_loop(model, PASSES[arm])
        if adapter:
            state = torch.load(adapter, map_location='cuda')
            missing = model.load_state_dict(state, strict=False)
            if missing.unexpected_keys or any(k in state for k in missing.missing_keys):
                raise ValueError('The loop adapter does not match the model')
    return model


def trainable_state(model):
    return {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}


def train(args):
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download

    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    model = build(args.arm)
    rows = [json.loads(line) for line in SOURCE.read_text().splitlines()]

    def encode(row):
        # The M4 routing prompt, then the human label and the stop marker; as
        # in M7, only the answer tokens are targets.
        prompt = format_ticket(tokenizer, row)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        full = tokenizer.encode(prompt + row['team'] + tokenizer.eos_token, add_special_tokens=False)
        return torch.tensor([full[:-1]], device='cuda'), torch.tensor(full[len(prompt_ids):], device='cuda')

    def loss_of(example):
        inputs, labels = example
        logits = model(input_ids=inputs, use_cache=False, logits_to_keep=len(labels)).logits
        return torch.nn.functional.cross_entropy(logits[0].float(), labels)

    training = [encode(r) for r in rows if r['split'] == 'train']
    validation = [encode(r) for r in rows if r['split'] == 'validation']
    gates = [p for n, p in model.named_parameters() if p.requires_grad and n.endswith('gates')]
    others = [p for n, p in model.named_parameters() if p.requires_grad and not n.endswith('gates')]
    groups = [dict(params=others, lr=LR)] + ([dict(params=gates, lr=GATE_LR)] if gates else [])
    optimizer = torch.optim.AdamW(groups)
    rng = random.Random(SEED)
    log = []
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for step in range(1, STEPS + 1):
        # Same schedule as M7: four tickets drawn in a fixed order per step.
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(ACCUMULATION):
            (loss_of(rng.choice(training)) / ACCUMULATION).backward()
        torch.nn.utils.clip_grad_norm_(others + gates, 1.)
        optimizer.step()
        if step == 1 or step % 6 == 0 or step == STEPS:
            model.eval()
            with torch.no_grad():
                val = statistics.mean(loss_of(r).item() for r in validation)
            entry = dict(step=step, validation_loss=val)
            if gates:
                entry['gates_tanh'] = [round(float(torch.tanh(g.detach())), 4) for g in gates[0]]
            log.append(entry)
            print(args.arm, entry, flush=True)
    seconds = time.perf_counter() - started
    args.run.mkdir(parents=True, exist_ok=True)
    if args.arm == 'lora':
        model.save_pretrained(args.run / 'adapter')
    else:
        torch.save(trainable_state(model), args.run / 'adapter.pt')
    report = dict(arm=args.arm, model=MODEL, revision=REVISION, passes=PASSES[args.arm],
                  core_layers=[CORE[0], CORE[-1]] if args.arm.startswith('loop') else None,
                  trainable_parameters=sum(p.numel() for p in others + gates),
                  steps=STEPS, gradient_accumulation=ACCUMULATION, learning_rate=LR,
                  gate_learning_rate=GATE_LR if gates else None, rank=RANK, alpha=ALPHA, seed=SEED,
                  training_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  seconds=seconds, peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  losses=log, versions={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'peft')})
    (args.run / 'training.json').write_text(json.dumps(report, indent=2) + '\n')


def measure(args):
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download

    tokenizer = AutoTokenizer.from_pretrained(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    source = (ROOT / 'm15/data/tickets.jsonl').read_bytes()
    tickets = [json.loads(line) for line in source.splitlines() if line.strip()]
    adapter = None
    if args.arm == 'lora':
        adapter = args.run / 'adapter'
    elif args.arm.startswith('loop'):
        adapter = args.run / 'adapter.pt'
    # Device VRAM as in M4: median of five idle readings, then the peak sampled
    # every 50 ms while the model loads and routes the tickets.
    idle = []
    for _ in range(5):
        idle.append(int(subprocess.check_output(GPU_MEMORY, text=True).strip()))
        time.sleep(SAMPLE_MS / 1000)
    with TemporaryFile(mode='w+') as log:
        sampler = subprocess.Popen([*GPU_MEMORY, f'--loop-ms={SAMPLE_MS}'], stdout=log)
        try:
            model = build(args.arm, adapter).eval()
            eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
                      else [model.generation_config.eos_token_id])

            @torch.inference_mode()
            def answer(prompt):
                # Greedy decoding without a cache, at most 16 new tokens, for
                # every arm. Synchronize so the timing includes all GPU work.
                ids = tokenizer.encode(prompt, add_special_tokens=False)
                inputs = torch.tensor([ids], device='cuda')
                new = []
                for _ in range(MAX_NEW_TOKENS):
                    logits = model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits
                    token = int(logits[0, -1].argmax())
                    if token in eos:
                        break
                    new.append(token)
                    inputs = torch.cat([inputs, torch.tensor([[token]], device='cuda')], dim=1)
                torch.cuda.synchronize()
                return tokenizer.decode(new, skip_special_tokens=True)

            rows, prompt_hash = run_tickets(tickets, tokenizer, answer)
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
        log.seek(0)
        peak = max(int(line) for line in log if line.strip().isdigit())
    report = dict(arm=args.arm, model=MODEL, revision=REVISION, passes=PASSES[args.arm],
                  dataset_sha256=hashlib.sha256(source).hexdigest(), prompt_sha256=prompt_hash,
                  gpu=torch.cuda.get_device_name(), sample_interval_ms=SAMPLE_MS, cache='none',
                  tickets=len(rows), idle_samples_mib=idle, peak_device_mib=peak,
                  additional_peak_mib=peak - statistics.median(idle),
                  median_label_latency_ms=statistics.median(r['latency_ms'] for r in rows),
                  correct=sum(r['answer'] == r['team'] for r in rows),
                  hard_correct=sum(r['hard'] and r['answer'] == r['team'] for r in rows),
                  invalid=sum(r['answer'] not in LABELS for r in rows), cases=rows)
    if args.arm.startswith('loop'):
        gates = torch.load(adapter, map_location='cpu')
        report['gates_tanh'] = [round(float(torch.tanh(v)), 4)
                                for k, t in gates.items() if k.endswith('gates') for v in t]
    args.run.mkdir(parents=True, exist_ok=True)
    (args.run / 'serving.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"{args.arm}: {report['correct']}/120 · hard {report['hard_correct']}/20 · "
          f"{report['additional_peak_mib']:.0f} MiB · {report['median_label_latency_ms']:.1f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['train', 'measure'])
    parser.add_argument('--arm', choices=list(PASSES), required=True)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'train':
        if args.arm == 'base':
            parser.error('the base arm has nothing to train')
        train(args)
    else:
        measure(args)


if __name__ == '__main__':
    main()
