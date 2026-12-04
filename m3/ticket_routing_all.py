"""Measure Qwen3.5 BF16 GGUF serving on every labelled use case ticket in M3."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gguf', type=Path, required=True, help='original BF16 GGUF for llama.cpp')
    parser.add_argument('--llama-server', type=Path, required=True,
                        help='CUDA-enabled llama-server executable')
    parser.add_argument('--output', type=Path, required=True,
                        help='path where the complete JSON report will be saved')
    parser.add_argument('--llama-port', type=int, default=18083)
    args = parser.parse_args()

    # Resolve paths before launching child processes, so the command works from
    # the labs repository root or another current directory.
    root = Path(__file__).resolve().parents[1]
    harness = root / 'm4/routing_memory.py'
    gguf = args.gguf.expanduser().resolve()
    llama_server = args.llama_server.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not gguf.is_file():
        parser.error(f'BF16 GGUF not found: {gguf}')
    if not llama_server.is_file():
        parser.error(f'llama-server not found: {llama_server}')
    if not harness.is_file():
        parser.error(f'shared all-ticket evaluator is missing: {harness}')
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists():
        parser.error(f'Report already exists; choose a new output path: {output}')

    # The shared evaluator renders the M15 prompts and records exact
    # correctness, hard-ticket correctness, speed and sampled device VRAM.
    # This one BF16 GGUF run is the original-precision serving baseline.
    command = [sys.executable, str(harness), '--setup', 'llama-bf16',
               '--gguf', str(gguf), '--llama-server', str(llama_server),
               '--llama-port', str(args.llama_port), '--output', str(output)]
    print('\nRunning llama.cpp BF16 on all use case tickets', flush=True)
    subprocess.run(command, cwd=root, check=True)
    print(f'\nComplete report saved to: {output}')


if __name__ == '__main__':
    main()
