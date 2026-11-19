"""Start an isolated loopback vLLM server, collect evidence, and stop only this server."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('m10/results/run-01'))
    parser.add_argument('--max-num-seqs', type=int, default=8)
    parser.add_argument('--max-num-batched-tokens', type=int, default=2048)
    parser.add_argument('--concurrency', type=int, nargs='+', default=[1, 2, 4, 8])
    parser.add_argument('--enforce-eager', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model = 'Qwen/Qwen3-0.6B'
    revision = 'c1899de289a04d12100db370d81485cdf75e47ca'
    snapshot = snapshot_download(model, revision=revision, local_files_only=True)
    command = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server', '--model', snapshot,
               '--served-model-name', model, '--host', '127.0.0.1', '--port', '8000',
               '--dtype', 'bfloat16', '--max-model-len', '4096',
               '--gpu-memory-utilization', '0.80', '--no-enable-prefix-caching',
               '--max-num-seqs', str(args.max_num_seqs),
               '--max-num-batched-tokens', str(args.max_num_batched_tokens)]
    if args.enforce_eager:
        command.append('--enforce-eager')
    # Never reuse a server that happens to be on this port.
    try:
        with urlopen('http://127.0.0.1:8000/health', timeout=2):
            raise RuntimeError('Port 8000 already has a server; choose an unused port')
    except OSError:
        pass
    (args.output / 'command.json').write_text(json.dumps(command, indent=2))
    versions = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
    (args.output / 'environment.txt').write_text(versions)
    with (args.output / 'startup.log').open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'vLLM exited {process.returncode}; inspect startup.log')
                try:
                    with urlopen('http://127.0.0.1:8000/health', timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError('vLLM did not become healthy within 600 seconds')
            subprocess.run([sys.executable, str(Path(__file__).with_name('benchmark.py')),
                            '--output', str(args.output / 'concurrency.json'), '--concurrency',
                            *map(str, args.concurrency)], check=True)
        finally:
            # The process group was created by this script and includes worker children.
            import signal
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            except ProcessLookupError:
                pass


if __name__ == '__main__':
    main()
