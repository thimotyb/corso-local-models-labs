"""Benchmark the exact same raw Qwen GGUF prompt on Ollama and llama.cpp."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time
from urllib.request import Request, urlopen


def api(url, data=None):
    # urllib uses GET without a body and POST when we supply encoded JSON.
    # The caller receives the decoded response, including native timing fields.
    request = Request(url, data=None if data is None else json.dumps(data).encode(),
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def main():
    # Use a fresh results directory so runs and logs from different experiments
    # cannot get mixed. Resolve the GGUF path for use by both servers.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gguf', type=Path, required=True)
    parser.add_argument('--llama-server', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    gguf = args.gguf.resolve()
    name = 'course-m2-qwen3-q8'
    # Format the prompt once with Qwen's chat markers. Both native completion
    # calls get this same string. The closed thinking block starts the visible reply.
    prompt = ('<|im_start|>user\nExplain why a local inference runtime needs model weights '
              'in memory.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    # Record the exact file fingerprint, run settings and environment alongside the outputs.
    report = dict(gguf=str(gguf), bytes=gguf.stat().st_size,
        sha256=hashlib.file_digest(gguf.open('rb'), 'sha256').hexdigest(),
        model_repo='Qwen/Qwen3-0.6B-GGUF',
        revision='23749fefcc72300e3a2ad315e1317431b06b590a', quantization='Q8_0',
        context=8192, max_output_tokens=128, prompt=prompt, runs=[], gpu_samples=[],
        nvidia_smi=subprocess.check_output(['nvidia-smi'], text=True),
        ollama_version=subprocess.run(['ollama', '--version'], capture_output=True, text=True).stdout,
        llama_version=subprocess.run([str(args.llama_server), '--version'], capture_output=True,
                                     text=True).stderr)

    def save():
        # Save intermediate results so completed runs can still be inspected after an error.
        (args.output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')

    def run_server(command, health, log_name, work):
        # A responding server belongs to an existing session. Leave it alone.
        try:
            api(health)
        except OSError:
            pass
        else:
            raise RuntimeError(f'Server already running: {health}; will not interfere with it')
        with (args.output / log_name).open('w') as log:
            # Capture startup/backend messages and request Flash Attention for Ollama.
            env = dict(os.environ, OLLAMA_HOST='127.0.0.1:11434', OLLAMA_FLASH_ATTENTION='1')
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            stop = threading.Event()

            def sample():
                # Sample the device-wide memory in MiB and utilization in percent,
                # including any activity outside the benchmark, about five times a second.
                while not stop.is_set():
                    raw = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True)
                    report['gpu_samples'].append(dict(runtime=log_name, time=time.time(),
                                                       raw=raw.stdout.strip()))
                    stop.wait(0.2)
            sampler = None
            try:
                # Wait until this runtime answers its readiness endpoint before sending requests.
                for _ in range(180):
                    if process.poll() is not None:
                        raise RuntimeError(f'Server exited; inspect {log_name}')
                    try:
                        api(health)
                        break
                    except OSError:
                        time.sleep(1)
                else:
                    raise TimeoutError(f'Server did not start: {health}')
                sampler = threading.Thread(target=sample, daemon=True)
                sampler.start()
                work()
            finally:
                # Stop the sampler before terminating the child process this script started.
                stop.set()
                if sampler:
                    sampler.join(timeout=5)
                process.terminate()
                process.wait(timeout=30)

    def ollama():
        report['ollama_runtime_version'] = api('http://127.0.0.1:11434/api/version')
        # Check names with or without a tag before importing the temporary alias.
        if any(m['name'].split(':')[0] == name for m in
               api('http://127.0.0.1:11434/api/tags')['models']):
            raise RuntimeError('Benchmark alias already exists; will not overwrite it')
        modelfile = args.output / 'Modelfile'
        # Point the alias at the shared GGUF and give it the same context as llama.cpp.
        modelfile.write_text(f'FROM {gguf}\nPARAMETER num_ctx 8192\n')
        with (args.output / 'import.log').open('w') as log:
            subprocess.run(['ollama', 'create', name, '-f', str(modelfile)], check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        for repeat in range(-1, 3):
            # Run -1 warms up the load and generation path. raw=True sends our
            # formatted prompt as-is, and keep_alive keeps the model resident between calls.
            # Use greedy decoding, cap the output at 128 tokens and request GPU offload.
            start = time.perf_counter()
            raw = api('http://127.0.0.1:11434/api/generate',
                dict(model=name, prompt=prompt, raw=True, stream=False, keep_alive='5m',
                    options=dict(temperature=0, seed=42, num_ctx=8192, num_predict=128, num_gpu=99)))
            # Wall time includes the whole request. For decode throughput, divide
            # generated tokens by eval_duration converted from nanoseconds into seconds.
            row = dict(runtime='ollama', repeat=repeat, warmup=repeat == -1,
                       wall_seconds=time.perf_counter() - start, raw=raw,
                       tokens_s=raw['eval_count'] / raw['eval_duration'] * 1e9)
            report['runs'].append(row)
            save()
        # Inspect placement while the model is loaded, then ask Ollama to unload it.
        report['ollama_placement'] = api('http://127.0.0.1:11434/api/ps')
        api('http://127.0.0.1:11434/api/generate', dict(model=name, keep_alive=0))
        # This script created the model alias; remove it, keeping the downloaded GGUF.
        request = Request('http://127.0.0.1:11434/api/delete',
            data=json.dumps({'model': name}).encode(), method='DELETE',
            headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=30):
            pass
        save()

    def llama():
        # Record the loaded model and server configuration. Call native completion
        # so the prompt string reaches the model without a second chat template.
        report['llama_props'] = api('http://127.0.0.1:8080/props')
        for repeat in range(-1, 3):
            start = time.perf_counter()
            # Reuse the cached prompt prefix on repeated inputs. The warm
            # measurements reflect that reuse and the model already being loaded.
            raw = api('http://127.0.0.1:8080/completion',
                dict(prompt=prompt, n_predict=128, temperature=0, seed=42,
                     cache_prompt=True, stream=False))
            # The native timing already reports generated tokens per second.
            report['runs'].append(dict(runtime='llama.cpp', repeat=repeat, warmup=repeat == -1,
                wall_seconds=time.perf_counter() - start, raw=raw,
                tokens_s=raw['timings']['predicted_per_second']))
            save()

    # Run the two servers sequentially so their model allocations and GPU work
    # do not overlap. For llama.cpp use one slot, full layer offload and Flash Attention.
    save()
    run_server(['ollama', 'serve'], 'http://127.0.0.1:11434/api/version', 'ollama.log', ollama)
    command = [str(args.llama_server.resolve()), '-m', str(gguf), '-c', '8192', '-np', '1',
               '-ngl', 'all', '-fa', 'on', '--host', '127.0.0.1', '--port', '8080']
    report['llama_command'] = command
    run_server(command, 'http://127.0.0.1:8080/health', 'llama.log', llama)
    # Compare medians from the three measured repeats per runtime, excluding warm-up.
    report['medians'] = {name: statistics.median(r['tokens_s'] for r in report['runs']
        if r['runtime'] == name and not r['warmup']) for name in ['ollama', 'llama.cpp']}
    report['status'] = 'complete'
    save()
    print(json.dumps(report['medians']))


if __name__ == '__main__':
    main()
