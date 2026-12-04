"""Benchmark BF16, Q8_0 and Q6_K GGUF exports of the M6 student, with optional merged LoRA."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryFile
import time

ROOT = Path(__file__).resolve().parents[1]
# This is the same llama.cpp harness and prompt renderer used in M3/M4.
sys.path.insert(0, str(ROOT / 'm4'))
from routing_memory import CONTEXT_TOKENS, GPU_MEMORY, SAMPLE_MS, run_llama
from ticket_routing import DATASET, LABELS

FORMATS = ('BF16', 'Q8_0', 'Q6_K')


def measure(args, gguf, precision, tickets, reference, model_metadata):
    # Read the baseline before starting the server. Sample the whole GPU
    # every 50 ms during model load and inference, in MiB.
    idle = []
    for _ in range(5):
        idle.append(int(subprocess.check_output(GPU_MEMORY, text=True).strip()))
        time.sleep(SAMPLE_MS / 1000)
    with TemporaryFile(mode='w+') as log:
        sampler = subprocess.Popen([*GPU_MEMORY, f'--loop-ms={SAMPLE_MS}'], stdout=log)
        try:
            # One warm-up followed by the same ordered ticket requests for
            # every format. run_llama verifies full layer offload before
            # returning the per-ticket answers and build metadata.
            rows, prompt_hash, extra = run_llama(args.llama_server.resolve(),
                                               args.port, gguf.resolve(), tickets)
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
        log.seek(0)
        samples = [int(line) for line in log if line.strip().isdigit()]
    peak = max(samples)
    additional = peak - statistics.median(idle)
    if additional <= 0 or prompt_hash != reference['prompt_sha256']:
        raise RuntimeError('Expected positive extra VRAM and the original routing prompts')
    return dict(
        **model_metadata,
        weight_format=precision, runtime='llama.cpp', gguf_size_bytes=gguf.stat().st_size,
        context_tokens=CONTEXT_TOKENS,
        dataset_sha256=reference['dataset_sha256'], prompt_sha256=prompt_hash,
        gpu=args.gpu, sample_interval_ms=SAMPLE_MS, idle_samples_mib=idle,
        peak_device_mib=peak, additional_peak_mib=additional, sampled_points=len(samples),
        tickets=len(rows), correct=sum(row['answer'] == row['team'] for row in rows),
        hard_correct=sum(row['hard'] and row['answer'] == row['team'] for row in rows),
        invalid=sum(row['answer'] not in LABELS for row in rows),
        median_label_latency_ms=statistics.median(row['latency_ms'] for row in rows),
        cases=rows, **extra,
    )


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--gguf-dir', required=True, type=Path,
                        help='directory containing student-BF16, student-Q8_0 and student-Q6_K GGUF files')
    parser.add_argument('--lora-run', type=Path, help='point 10 run containing training.json and adapter/')
    parser.add_argument('--merged-checkpoint', type=Path,
                        help='merged BF16 Hugging Face checkpoint used for the LoRA GGUF export')
    parser.add_argument('--llama-server', required=True, type=Path)
    parser.add_argument('--port', type=int, default=18097)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if (args.lora_run is None) != (args.merged_checkpoint is None):
        parser.error('--lora-run and --merged-checkpoint must be supplied together')
    files = {precision: args.gguf_dir / f'student-{precision}.gguf' for precision in FORMATS}
    for path in [args.llama_server, *files.values()]:
        if not path.is_file():
            parser.error(f'Missing file: {path}')

    # Verify both the exported BF16 student's provenance and the input dataset.
    # Record the HF source hash alongside each generated GGUF hash.
    provenance = json.loads((args.checkpoint / 'training.json').read_text())
    if (provenance['setup'], provenance['precision']) != ('qwen-soft', 'BF16'):
        parser.error('Expected the BF16 student trained on Qwen soft targets')
    parent_hash = sha256(args.checkpoint / 'model.safetensors')
    model_metadata = dict(experiment=1, model=provenance['model'], revision=provenance['revision'],
                          setup=provenance['setup'], teacher=provenance['teacher']['model'],
                          hf_weights_sha256=parent_hash)
    if args.lora_run:
        # Point 10 uses the LoRA adapter trained on this exact distilled
        # checkpoint. Record both artifacts and the merged BF16 source so
        # the Q8_0 and Q6_K results can be traced back to the same merge.
        lora = json.loads((args.lora_run / 'training.json').read_text())
        parent = lora.get('distillation_parent', {})
        if lora['backend'] != 'peft' or parent.get('checkpoint_sha256') != parent_hash:
            parser.error('Expected direct PEFT trained on the supplied distilled BF16 checkpoint')
        model_metadata.update(
            experiment=2, setup='distilled-peft', distillation_parent=parent,
            adapter_sha256=sha256(args.lora_run / 'adapter/adapter_model.safetensors'),
            lora_training_sha256=sha256(args.lora_run / 'training.json'),
            hf_weights_sha256=sha256(args.merged_checkpoint / 'model.safetensors'),
        )
    source = (ROOT / DATASET).read_bytes()
    tickets = [json.loads(line) for line in source.splitlines() if line.strip()]
    reference = json.loads((ROOT / 'm6/results/distillation/qwen-soft.json').read_text())
    if hashlib.sha256(source).hexdigest() != reference['dataset_sha256']:
        parser.error('Expected the same tickets as in the distillation benchmark')
    args.gpu = subprocess.check_output(
        ['nvidia-smi', '-i', '0', '--query-gpu=name', '--format=csv,noheader'],
        text=True,
    ).strip()
    # Run sequentially. Idle VRAM for each point is measured after the
    # previous server process has exited so its weights are out of memory.
    args.output.mkdir(parents=True, exist_ok=False)
    for precision, gguf in files.items():
        report = measure(args, gguf, precision, tickets, reference, model_metadata)
        (args.output / f'{precision.lower()}.json').write_text(json.dumps(report, indent=2) + '\n')
        print(f"{precision}: {report['correct']}/{report['tickets']} · "
              f"{report['hard_correct']}/20 hard · {report['additional_peak_mib']:,.0f} MiB · "
              f"{report['median_label_latency_ms']:.1f} ms", flush=True)


if __name__ == '__main__':
    main()
