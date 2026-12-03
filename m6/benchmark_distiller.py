"""Distil two teachers into the same Qwen student and benchmark M15 routing."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
import time

import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
# Use the actual M4 prompt, generation settings and timing loop.
sys.path.insert(0, str(ROOT / 'm4'))
from checkpoint import MODEL, REVISION, load_model
from routing_memory import GPU_MEMORY, SAMPLE_MS, run_tickets
from ticket_routing import DATASET, LABELS, format_ticket, label_generation

STUDENT = 'Qwen/Qwen3-0.6B'
STUDENT_REV = 'c1899de289a04d12100db370d81485cdf75e47ca'
GEMMA = 'google/gemma-4-E2B-it'
GEMMA_REV = '4742fe843cc01b9aed62122f6e0ddd13ea48b3d3'
CLASSES = sorted(LABELS)
SEED = 42
TEMPERATURE = 2.
ALPHA = 0.5
BATCH = 6
LEARNING_RATE = 0.0002
TRAINING = ROOT / 'm6/distillation_transfer.json'


def load_text_model(name, revision):
    # Load BF16 weights and send text inputs. Gemma ships an audio encoder
    # that does not support SDPA in this Transformers version. Use eager
    # attention for that teacher. Serving measurements use the student's SDPA.
    snapshot = snapshot_download(name, revision=revision, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, dtype=torch.bfloat16, device_map={'': 0},
        attn_implementation='eager' if name == GEMMA else 'sdpa',
        use_kernels=False, local_files_only=True,
    ).eval()
    return tokenizer, model


def release_unused_memory():
    # The next stage should not inherit the previous model's cached allocations.
    gc.collect()
    torch.cuda.empty_cache()


def continuation(tokenizer, prompt, label):
    # Check token boundaries in context. Label token IDs belong to this tokenizer
    # only. Never reuse Qwen token IDs to index Gemma's logits.
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    full = tokenizer.encode(prompt + label, add_special_tokens=False)
    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError(f'Token boundary changed when appending {label!r}')
    return prefix, full[len(prefix):]


@torch.inference_mode()
def teacher_scores(tokenizer, model, tickets):
    results = []
    for ticket in tickets:
        prompt = format_ticket(tokenizer, ticket)
        candidates = [continuation(tokenizer, prompt, label) for label in CLASSES]
        prefix = candidates[0][0]
        if all(len(target) == 1 for _, target in candidates):
            # One forward pass suffices when every label is one token. The
            # log-softmax uses the full vocabulary before selecting the labels.
            inputs = torch.tensor([prefix], device='cuda')
            logits = model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits
            label_ids = [target[0] for _, target in candidates]
            scores = logits[0, 0].float().log_softmax(-1)[label_ids].tolist()
        else:
            scores = []
            for prefix, target in candidates:
                # The last prompt position predicts the first label token.
                # Teacher forcing supplies the preceding label tokens for
                # later positions. Sum log probabilities for the entire label.
                inputs = torch.tensor([prefix + target[:-1]], device='cuda')
                logits = model(input_ids=inputs, use_cache=False, logits_to_keep=len(target)).logits
                indices = torch.tensor(target, device='cuda').view(1, -1, 1)
                score = logits.float().log_softmax(-1).gather(-1, indices).sum()
                scores.append(score.item())
        results.append(scores)
    # Each row has three scores in the common class order. Only these scores
    # are transferred. The original vocabulary distributions can differ in size.
    return results


def train_student(tokenizer, model, prompts, scores, mode, epochs):
    # Freeze base weights and learn small low rank updates on attention projections.
    adapter = get_peft_model(model, LoraConfig(
        task_type='CAUSAL_LM', r=8, lora_alpha=16, target_modules=['q_proj', 'v_proj'],
    )).train()
    trainable = [p for p in adapter.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
    rng = random.Random(SEED)
    examples = []
    for prompt, teacher in zip(prompts, scores, strict=True):
        candidates = [continuation(tokenizer, prompt, label) for label in CLASSES]
        # Qwen3's labels are single tokens in the shared M4 prompt. This lets
        # one student forward pass score all three classes and supervise the stop.
        if any(len(ids) != 1 for _, ids in candidates):
            raise ValueError('This student training loop requires single-token routing labels')
        label_ids = [ids[0] for _, ids in candidates]
        winner = max(range(len(CLASSES)), key=teacher.__getitem__)
        examples.append((candidates[winner][0] + [label_ids[winner]], label_ids, teacher))

    eos_id = tokenizer.convert_tokens_to_ids('<|im_end|>')
    for epoch in range(epochs):
        rng.shuffle(examples)
        losses = []
        for start in range(0, len(examples), BATCH):
            batch = examples[start:start + BATCH]
            width = max(len(ids) for ids, _, _ in batch)
            # Pad on the left so the final two positions always predict label
            # and stop. The mask and position IDs keep padding out of attention.
            inputs = torch.tensor([[eos_id] * (width - len(ids)) + ids
                                   for ids, _, _ in batch], device='cuda')
            mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids)
                                 for ids, _, _ in batch], device='cuda')
            positions = (mask.cumsum(-1) - 1).clamp_min(0)
            label_ids = torch.tensor([ids for _, ids, _ in batch], device='cuda')
            teacher = torch.tensor([s for _, _, s in batch], device='cuda')
            logits = adapter(input_ids=inputs, attention_mask=mask, position_ids=positions,
                             use_cache=False, logits_to_keep=2).logits.float()
            # Supervise the teacher's top class in the full vocabulary, and
            # teach the student to stop after it. In soft mode, also minimize
            # KL(teacher || student) over the three allowed class scores.
            hard = F.cross_entropy(logits[:, 0], inputs[:, -1])
            stop = F.cross_entropy(logits[:, 1], torch.full_like(inputs[:, -1], eos_id))
            loss = hard + stop
            if mode != 'qwen-hard':
                student_log_probs = (logits[:, 0].gather(1, label_ids) / TEMPERATURE).log_softmax(-1)
                teacher_probs = (teacher / TEMPERATURE).softmax(-1)
                soft = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean')
                loss = (1 - ALPHA) * hard + ALPHA * TEMPERATURE ** 2 * soft + stop
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f'{mode} epoch {epoch + 1}/{epochs}: loss {statistics.mean(losses):.3f}', flush=True)

    # Merge the adapter for inference so requests use an ordinary BF16 model,
    # with the original student parameter count and no additional adapter pass.
    merged = adapter.merge_and_unload(safe_merge=True).eval()
    return merged, sum(p.numel() for p in trainable)


def measure(model, tokenizer, prompt_tokenizer, tickets, idle_mib, sampler_output):
    generation = label_generation(model, tokenizer)

    def answer(prompt):
        # Same request boundary as M4: tokenize, generate greedily with at
        # most 16 new tokens, then decode the entire reply. No class constraint.
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        inputs = torch.tensor([ids], device='cuda')
        result = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                generation_config=generation)
        return tokenizer.decode(result[0, len(ids):], skip_special_tokens=True)

    # run_tickets renders the original M4 prompt with the teacher tokenizer.
    # Encode that exact string with the student and time 120 sequential replies.
    with torch.inference_mode():
        rows, prompt_hash = run_tickets(tickets, prompt_tokenizer, answer)
        torch.cuda.synchronize()
    sampler_output.seek(0)
    samples = [int(line) for line in sampler_output if line.strip().isdigit()]
    peak = max(samples)
    if peak <= idle_mib:
        raise RuntimeError('No positive device VRAM delta was captured')
    return dict(
        prompt_sha256=prompt_hash, tickets=len(rows), additional_peak_mib=peak - idle_mib,
        peak_device_mib=peak, sampled_points=len(samples),
        median_label_latency_ms=statistics.median(r['latency_ms'] for r in rows),
        correct=sum(r['answer'] == r['team'] for r in rows),
        hard_correct=sum(r['hard'] and r['answer'] == r['team'] for r in rows),
        invalid=sum(r['answer'] not in LABELS for r in rows), cases=rows,
    )


def run_serving_process(checkpoint, output):
    # Collect five idle readings before creating any tensors in this process.
    idle = []
    for _ in range(5):
        idle.append(int(subprocess.check_output(GPU_MEMORY, text=True).strip()))
        time.sleep(SAMPLE_MS / 1000)
    test = [json.loads(line) for line in (ROOT / DATASET).read_bytes().splitlines() if line.strip()]
    prompt_tokenizer = AutoTokenizer.from_pretrained(
        snapshot_download(MODEL, revision=REVISION, local_files_only=True),
    )
    with TemporaryFile(mode='w+') as log:
        sampler = subprocess.Popen([*GPU_MEMORY, f'--loop-ms={SAMPLE_MS}'], stdout=log)
        try:
            tokenizer = AutoTokenizer.from_pretrained(checkpoint)
            student = AutoModelForCausalLM.from_pretrained(
                checkpoint, dtype=torch.bfloat16, device_map={'': 0},
                attn_implementation='sdpa', use_kernels=False, local_files_only=True,
            ).eval()
            report = measure(student, tokenizer, prompt_tokenizer, test, statistics.median(idle), log)
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
    report['idle_samples_mib'] = idle
    output.write_text(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--setup', choices=['student-base', 'qwen-hard', 'qwen-soft', 'gemma-soft'])
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.setup is None:
        parser.error('--setup is required')
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    if not torch.cuda.is_available():
        parser.error('CUDA is required')

    if args.prepare:
        prepare_student(args)
        return

    # Train in a child process. Its CUDA context fully exits before the
    # serving baseline is captured, so leftover teacher and optimizer memory
    # cannot affect the benchmark. The temporary checkpoint is cleaned up.
    with TemporaryDirectory(prefix='m6-student-') as directory:
        checkpoint = Path(directory)
        metadata = checkpoint / 'training.json'
        subprocess.run(
            [sys.executable, __file__, '--setup', args.setup, '--epochs', str(args.epochs),
             '--prepare', str(checkpoint), '--output', str(metadata)], check=True,
        )
        measurement = checkpoint / 'serving.json'
        run_serving_process(checkpoint, measurement)
        report = json.loads(measurement.read_text())
        report.update(json.loads(metadata.read_text()))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(f"{report['correct']}/{report['tickets']} correct · "
          f"{report['additional_peak_mib']:,.0f} MiB · {report['median_label_latency_ms']:.1f} ms")


def prepare_student(args):
    # Collect teacher scores, train the student, then hand the merged weights
    # and training provenance back to the process that measures serving.
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # Read the independent transfer inputs and keep the original M15 labels
    # exclusively for evaluation. Reject exact overlaps with the transfer set.
    test_raw = (ROOT / DATASET).read_bytes()
    transfer_raw = TRAINING.read_bytes()
    test = [json.loads(line) for line in test_raw.splitlines() if line.strip()]
    transfer = [{'text': text} for text in json.loads(transfer_raw)]
    test_texts = {' '.join(t['text'].casefold().split()) for t in test}
    transfer_texts = {' '.join(t['text'].casefold().split()) for t in transfer}
    if test_texts & transfer_texts:
        raise ValueError('Transfer and evaluation texts overlap')
    prompt_tokenizer = AutoTokenizer.from_pretrained(
        snapshot_download(MODEL, revision=REVISION, local_files_only=True),
    )
    teacher = None
    trainable = 0
    if args.setup != 'student-base':
        is_gemma = args.setup == 'gemma-soft'
        name, revision = (GEMMA, GEMMA_REV) if is_gemma else (MODEL, REVISION)
        teacher_tokenizer, teacher_model = load_text_model(name, revision) if is_gemma else load_model('bf16')
        teacher = dict(model=name, revision=revision, precision='BF16',
                       parameters=sum(p.numel() for p in teacher_model.parameters()))
        print(f'Scoring {len(transfer)} transfer tickets with {name}', flush=True)
        scores = teacher_scores(teacher_tokenizer, teacher_model, transfer)
        del teacher_model
        release_unused_memory()
    student_tokenizer, student = load_text_model(STUDENT, STUDENT_REV)
    if teacher is not None:
        prompts = [format_ticket(prompt_tokenizer, t) for t in transfer]
        student, trainable = train_student(student_tokenizer, student, prompts, scores, args.setup, args.epochs)
        teacher['class_order'] = CLASSES
        teacher['transfer_scores'] = scores

    metadata = dict(
        setup=args.setup, model=STUDENT, revision=STUDENT_REV, precision='BF16',
        parameters=sum(p.numel() for p in student.parameters()), trainable_parameters=trainable,
        dataset=str(DATASET), dataset_sha256=hashlib.sha256(test_raw).hexdigest(),
        transfer_sha256=hashlib.sha256(transfer_raw).hexdigest(), transfer_count=len(transfer),
        teacher=teacher, seed=SEED, epochs=args.epochs if teacher else 0,
        temperature=TEMPERATURE, alpha=ALPHA, batch_size=BATCH, learning_rate=LEARNING_RATE,
        gpu=torch.cuda.get_device_name(), sample_interval_ms=SAMPLE_MS,
        transformers=transformers.__version__, torch=torch.__version__,
    )
    student.save_pretrained(args.prepare)
    student_tokenizer.save_pretrained(args.prepare)
    args.output.write_text(json.dumps(metadata))


if __name__ == '__main__':
    main()
