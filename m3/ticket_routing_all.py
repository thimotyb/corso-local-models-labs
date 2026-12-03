"""Run the M3 BF16 serving baseline on every labelled M15 ticket."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    # Keep the original BF16 reference in M3 distinct from M2's Q8_0 model.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gguf', type=Path, required=True, help='original BF16 GGUF conversion')
    parser.add_argument('--llama-server', type=Path, required=True,
                        help='CUDA-enabled llama-server executable')
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='directory where both complete JSON reports will be saved')
    parser.add_argument('--ollama-host', default='127.0.0.1:11434')
    parser.add_argument('--llama-port', type=int, default=18083)
    args = parser.parse_args()

    # Resolve paths before launching child processes, so the command works from
    # the labs repository root or another current directory.
    root = Path(__file__).resolve().parents[1]
    harness = root / 'm4/routing_memory.py'
    gguf = args.gguf.expanduser().resolve()
    llama_server = args.llama_server.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not gguf.is_file():
        parser.error(f'BF16 GGUF not found: {gguf}')
    if not llama_server.is_file():
        parser.error(f'llama-server not found: {llama_server}')
    if not harness.is_file():
        parser.error(f'shared all-ticket evaluator is missing: {harness}')
    output_dir.mkdir(parents=True, exist_ok=True)

    # The shared evaluator renders the M15 prompts once and records exact
    # correctness, hard-ticket correctness, speed and sampled device VRAM.
    # Running sequentially keeps the two model allocations from overlapping.
    measurements = [
        ('ollama-bf16', output_dir / 'ollama-bf16.json', []),
        ('llama-bf16', output_dir / 'llama-bf16.json', [
            '--llama-server', str(llama_server), '--llama-port', str(args.llama_port),
        ]),
    ]
    for setup, report, extra_args in measurements:
        if report.exists():
            parser.error(f'Report already exists; choose an empty output directory: {report}')
        # Show the selected runtime and let the existing evaluator stream its
        # progress and final counts directly to this terminal.
        command = [sys.executable, str(harness), '--setup', setup, '--gguf', str(gguf),
                   '--ollama-host', args.ollama_host, '--output', str(report), *extra_args]
        print(f'\nRunning {setup} on all M15 tickets', flush=True)
        subprocess.run(command, cwd=root, check=True)

    # The reports are the same format used by M4's precision comparison, so
    # their accuracy and memory fields can be read without copying values by hand.
    print(f'\nBoth complete reports are saved under: {output_dir}')


if __name__ == '__main__':
    main()
