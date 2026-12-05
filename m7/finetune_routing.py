"""Train BF16 LoRA on Qwen3.5 and measure the merged model on the use case tickets."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
import time

LAB = Path(__file__).resolve().parent
ROOT = LAB.parent
SOURCE = LAB / 'routing_supervised.jsonl'
SEED = 42
RANK = 8
ALPHA = 16
LR = 1e-4
ACCUMULATION = 4
TARGETS = ['q_proj', 'v_proj']


def datasets():
    # The supervised examples are hand-labeled messages from M6's transfer
    # pool. Read evaluation labels solely for scoring, never for optimization.
    from ticket_routing import DATASET

    transfer = [json.loads(line) for line in SOURCE.read_text().splitlines()]
    source = (ROOT / DATASET).read_bytes()
    evaluation = [json.loads(line) for line in source.splitlines() if line.strip()]
    evaluation_texts = {' '.join(row['text'].casefold().split()) for row in evaluation}
    if any(' '.join(row['text'].casefold().split()) in evaluation_texts for row in transfer):
        raise ValueError('A supervised example overlaps an use case evaluation ticket')
    return transfer, evaluation, hashlib.sha256(source).hexdigest()


def load_distilled_student(checkpoint):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # M6 exports the merged student, including the weights learned from the
    # teacher. Load that artifact directly before adding the new LoRA adapter.
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, device_map={'': 0},
        local_files_only=True, attn_implementation='sdpa', use_kernels=False,
    ).eval()
    return tokenizer, model


def distilled_provenance(checkpoint):
    # Keep a portable fingerprint rather than a machine-specific file path.
    # This small checkpoint has one safetensors shard.
    meta = json.loads((checkpoint / 'training.json').read_text())
    if meta['setup'] != 'qwen-soft' or meta['precision'] != 'BF16':
        raise ValueError('Expected the M6 qwen-soft BF16 student (point 6)')
    with (checkpoint / 'model.safetensors').open('rb') as weights:
        fingerprint = hashlib.file_digest(weights, 'sha256').hexdigest()
    return dict(model=meta['model'], revision=meta['revision'], setup=meta['setup'],
                teacher=meta['teacher']['model'], teacher_revision=meta['teacher']['revision'],
                seed=meta['seed'], epochs=meta['epochs'], transfer_sha256=meta['transfer_sha256'],
                checkpoint_sha256=fingerprint)


def train(args, fast_model):
    import torch
    from checkpoint import MODEL, REVISION, load_model
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from ticket_routing import format_ticket
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

    transfer, _, _ = datasets()
    torch.manual_seed(SEED)
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    # Always render the M4 prompt with its original tokenizer. The served
    # model's own tokenizer encodes that exact string and the supervised reply.
    prompt_tokenizer = AutoTokenizer.from_pretrained(snapshot)
    distilled = distilled_provenance(args.distilled_base) if args.distilled_base else None
    tokenizer = prompt_tokenizer
    if fast_model:
        # Keep the original Hub weights, BF16 and text decoder. The explicit
        # model class lets the saved adapter target the same text-only modules
        # as the direct PEFT adapter and the M4 serving benchmark.
        model, _ = fast_model.from_pretrained(
            model_name=MODEL, revision=REVISION, use_exact_model_name=True,
            auto_model=Qwen3_5ForCausalLM,
            config=AutoConfig.from_pretrained(snapshot).get_text_config(),
            load_in_4bit=False, load_in_16bit=True,
            dtype=torch.bfloat16, max_seq_length=256, local_files_only=True,
            return_logits=True,
        )
        model = fast_model.get_peft_model(
            model, r=RANK, lora_alpha=ALPHA, target_modules=TARGETS,
            lora_dropout=0, bias='none', random_state=SEED,
            use_gradient_checkpointing=False,
        )
        fast_model.for_training(model)
    else:
        if distilled:
            tokenizer, base = load_distilled_student(args.distilled_base)
        else:
            _, base = load_model('bf16')
        model = get_peft_model(base, LoraConfig(
            task_type='CAUSAL_LM', r=RANK, lora_alpha=ALPHA, target_modules=TARGETS,
            lora_dropout=0, bias='none',
        ))
    model.config.use_cache = False

    def encode(row):
        # This is the exact M4 routing prompt followed by the human label and
        # the chat stop marker. The input excludes the final target token,
        # since the last input position already predicts it.
        prompt = format_ticket(prompt_tokenizer, row)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        full = tokenizer.encode(prompt + row['team'] + tokenizer.eos_token, add_special_tokens=False)
        labels = full[len(prompt_ids):]
        if full[:len(prompt_ids)] != prompt_ids or len(labels) < 2:
            raise ValueError(f'Unexpected answer token boundary for {row["team"]}')
        return (torch.tensor([full[:-1]], device='cuda'),
                torch.tensor(labels, device='cuda'))

    def response_loss(example):
        # Project only the positions that predict the answer. The prompt
        # conditions the answer but contributes no targets to cross-entropy.
        inputs, labels = example
        logits = model(input_ids=inputs, use_cache=False, logits_to_keep=len(labels)).logits
        return torch.nn.functional.cross_entropy(logits[0].float(), labels)

    training = [encode(row) for row in transfer if row['split'] == 'train']
    validation = [encode(row) for row in transfer if row['split'] == 'validation']
    trainable, total = model.get_nb_trainable_parameters()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    rng = random.Random(SEED)
    losses = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(ACCUMULATION):
            # Batch size one with four accumulated gradients. Both backends
            # draw examples in the same order and update only LoRA weights.
            loss = response_loss(rng.choice(training)) / ACCUMULATION
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % 6 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                validation_loss = statistics.mean(response_loss(row).item() for row in validation)
            losses.append(dict(step=step, validation_loss=validation_loss))
            print(f'{args.backend} · step {step}/{args.steps} · validation loss {validation_loss:.4f}', flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() / 2**20

    # Store only the new adapter. Its training report identifies the exact
    # starting checkpoint that must be used at merge time.
    model_id = distilled['model'] if distilled else MODEL
    revision = distilled['revision'] if distilled else REVISION
    model.peft_config['default'].base_model_name_or_path = model_id
    model.peft_config['default'].revision = revision
    model.save_pretrained(args.run / 'adapter')
    versions = {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'peft')}
    if fast_model:
        versions['unsloth'] = importlib.metadata.version('unsloth')
    report = dict(backend=args.backend, model=model_id, revision=revision,
                  weight_format='BF16', steps=args.steps, trainable_parameters=trainable,
                  total_parameters=total, seconds=seconds, peak_allocated_mib=peak,
                  training_tickets=len(training), validation_tickets=len(validation),
                  training_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  target_modules=TARGETS, rank=RANK, alpha=ALPHA, seed=SEED,
                  gradient_accumulation=ACCUMULATION, learning_rate=LR,
                  losses=losses, versions=versions)
    if distilled:
        report['distillation_parent'] = distilled
    (args.run / 'training.json').write_text(json.dumps(report, indent=2) + '\n')


def merge_adapter(run, destination, distilled_base):
    from checkpoint import load_model
    from peft import PeftModel

    # Merge in an exit-bound process. Its temporary allocations disappear
    # before measurement starts. The benchmark loads the finished artifact.
    expected = json.loads((run / 'training.json').read_text()).get('distillation_parent')
    if distilled_base:
        if distilled_provenance(distilled_base) != expected:
            raise ValueError('The student checkpoint does not match the adapter training report')
        _, base = load_distilled_student(distilled_base)
    else:
        if expected:
            raise ValueError('Pass --distilled-base with the same M6 checkpoint used for training')
        _, base = load_model('bf16')
    merged = PeftModel.from_pretrained(base, run / 'adapter').merge_and_unload().eval()
    merged.save_pretrained(destination)


def measure(args, merged):
    import torch
    from checkpoint import MODEL, REVISION
    from huggingface_hub import snapshot_download
    from routing_memory import GPU_MEMORY, SAMPLE_MS, run_tickets
    from ticket_routing import LABELS, label_generation
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3_5ForCausalLM

    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    prompt_tokenizer = AutoTokenizer.from_pretrained(snapshot)
    training = json.loads((args.run / 'training.json').read_text())
    distilled = training.get('distillation_parent')
    tokenizer = (AutoTokenizer.from_pretrained(args.distilled_base)
                 if distilled else prompt_tokenizer)
    model_class = AutoModelForCausalLM if distilled else Qwen3_5ForCausalLM
    _, evaluation, dataset_hash = datasets()
    idle = []
    for _ in range(5):
        idle.append(int(subprocess.check_output(GPU_MEMORY, text=True).strip()))
        time.sleep(SAMPLE_MS / 1000)
    with TemporaryFile(mode='w+') as log:
        sampler = subprocess.Popen([*GPU_MEMORY, f'--loop-ms={SAMPLE_MS}'], stdout=log)
        try:
            # Load the already merged BF16 text model with the M4 loader
            # settings. The sampler follows model loading and warm requests.
            model = model_class.from_pretrained(
                merged, dtype=torch.bfloat16, device_map={'': 0},
                local_files_only=True, attn_implementation='sdpa', use_kernels=False,
            ).eval()
            generation = label_generation(model, tokenizer)

            @torch.inference_mode()
            def answer(prompt):
                # Match the M4 memory comparison: time tokenization, greedy generation and decoding
                # of the full reply, with the same 16-token limit.
                ids = tokenizer.encode(prompt, add_special_tokens=False)
                inputs = torch.tensor([ids], device='cuda')
                output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                        generation_config=generation)
                return tokenizer.decode(output[0, len(ids):], skip_special_tokens=True)

            rows, prompt_hash = run_tickets(evaluation, prompt_tokenizer, answer)
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
        log.seek(0)
        peak = max(int(line) for line in log if line.strip().isdigit())
    # Count exact labels and report the device VRAM delta above the idle
    # median. This is inference with the merged artifact, separate from VRAM
    # used by gradients, optimizer state and activations during training.
    report = dict(setup='distilled-peft' if distilled else args.backend,
                  model=training['model'], revision=training['revision'], weight_format='BF16',
                  parameters=sum(p.numel() for p in model.parameters()),
                  dataset_sha256=dataset_hash, prompt_sha256=prompt_hash,
                  gpu=torch.cuda.get_device_name(), sample_interval_ms=SAMPLE_MS,
                  transformers=importlib.metadata.version('transformers'), tickets=len(rows),
                  idle_samples_mib=idle, peak_device_mib=peak,
                  additional_peak_mib=peak - statistics.median(idle),
                  median_label_latency_ms=statistics.median(r['latency_ms'] for r in rows),
                  correct=sum(r['answer'] == r['team'] for r in rows),
                  hard_correct=sum(r['hard'] and r['answer'] == r['team'] for r in rows),
                  invalid=sum(r['answer'] not in LABELS for r in rows), cases=rows)
    if distilled:
        report['distillation_parent'] = distilled
    (args.run / 'serving.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"{report['correct']}/{report['tickets']} · {report['additional_peak_mib']:.0f} MiB · "
          f"{report['median_label_latency_ms']:.1f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['train', 'measure', 'merge'])
    parser.add_argument('--backend', required=True, choices=['peft', 'unsloth'])
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--distilled-base', type=Path,
                        help='start direct PEFT from the exported M6 qwen-soft student')
    parser.add_argument('--merged', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--steps', type=int, default=24)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    if args.distilled_base and args.backend != 'peft':
        parser.error('--distilled-base uses the direct PEFT training path')
    sys.path.insert(0, str(ROOT / 'm4'))

    if args.stage == 'train':
        args.run.mkdir(parents=True, exist_ok=False)
        # Import Unsloth before Transformers or PEFT, and only in its training
        # process. The measure stage never imports Unsloth.
        fast_model = None
        if args.backend == 'unsloth':
            from unsloth import FastModel
            fast_model = FastModel
        train(args, fast_model)
    elif args.stage == 'merge':
        if args.merged is None:
            parser.error('--merged is required in the internal merge stage')
        merge_adapter(args.run, args.merged, args.distilled_base)
    else:
        with TemporaryDirectory(prefix='m7-merged-') as merged:
            # The train process has already exited. Run the merge separately
            # too so the serving memory includes only load and inference.
            command = [sys.executable, __file__, 'merge', '--backend', args.backend,
                       '--run', str(args.run), '--merged', merged]
            if args.distilled_base:
                command.extend(['--distilled-base', str(args.distilled_base)])
            subprocess.run(command, check=True)
            measure(args, Path(merged))


if __name__ == '__main__':
    main()
