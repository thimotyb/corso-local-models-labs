"""Measure routing correctness, device VRAM and latency per configuration."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
import time
from urllib.request import Request, urlopen
from urllib.error import URLError
from uuid import uuid4

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from checkpoint import MODEL, REVISION, load_model
from ticket_routing import DATASET, LABELS, MAX_NEW_TOKENS, format_ticket, label_generation

SAMPLE_MS = 50
CONTEXT_TOKENS = 2048
GPU_MEMORY = ['nvidia-smi', '-i', '0', '--query-gpu=memory.used',
              '--format=csv,noheader,nounits']


def api(url, path, payload=None):
    # A JSON body turns the request into a POST. Use a single complete
    # response so only the final visible answer is checked.
    body = json.dumps(payload).encode() if payload is not None else None
    headers = {'Content-Type': 'application/json'}
    with urlopen(Request(url + path, data=body, headers=headers), timeout=120) as response:
        return json.load(response)


def gguf_tokenizer(model_id, revision):
    # Resolve only lightweight tokenizer/config files online. A partial GGUF
    # tokenizer snapshot is intentional; downloading the source checkpoint
    # weights would duplicate them without helping the GGUF runtimes.
    snapshot = snapshot_download(
        model_id, revision=revision,
        allow_patterns=['*.json', '*.model', '*.tiktoken', '*.txt'],
    )
    return AutoTokenizer.from_pretrained(snapshot)


@contextmanager
def ollama_model(host, gguf):
    # Import the same GGUF file that llama.cpp loads through a temporary
    # Modelfile, so the weights are byte-identical in both runtimes.
    # Require an unloaded server so another model does not affect the VRAM peak.
    url = f'http://{host}'
    if api(url, '/api/ps')['models']:
        raise RuntimeError('Use an Ollama server with no loaded models')
    alias = f'm4-routing-{uuid4().hex[:8]}'
    env = dict(os.environ, OLLAMA_HOST=host)

    def cli(*args):
        subprocess.run(['ollama', *args], env=env, check=True, capture_output=True, timeout=300)

    with TemporaryDirectory(prefix='m4-routing-') as folder:
        modelfile = Path(folder) / 'Modelfile'
        modelfile.write_text(f'FROM "{gguf}"\nPARAMETER num_ctx {CONTEXT_TOKENS}\n',
                             encoding='utf-8')
        cli('create', alias, '-f', str(modelfile))
        try:
            yield url, alias
        finally:
            # Release VRAM and delete the lab alias after sampling its requests.
            try:
                cli('stop', alias)
            finally:
                cli('rm', alias)


def run_ollama(host, gguf, tickets, model_id=MODEL, revision=REVISION):
    # Same prompts, context, greedy settings and output limit as llama.cpp.
    tokenizer = gguf_tokenizer(model_id, revision)
    with ollama_model(host, gguf) as (url, alias):

        def answer(prompt):
            # raw=True sends the already formatted chat prompt unchanged,
            # without applying Ollama's own template a second time.
            response = api(url, '/api/generate', {
                'model': alias, 'prompt': prompt, 'raw': True, 'stream': False,
                'keep_alive': '5m',
                'options': {'temperature': 0, 'seed': 42, 'num_ctx': CONTEXT_TOKENS,
                            'num_predict': MAX_NEW_TOKENS, 'num_gpu': 99},
            })
            return response['response']

        def check_placement():
            # After the warm-up has loaded the model, require full GPU placement.
            models = api(url, '/api/ps')['models']
            item = next(model for model in models if model['name'].split(':')[0] == alias)
            if item['size_vram'] != item['size']:
                raise RuntimeError('Expected full GPU placement for the GGUF model')

        rows, prompt_sha256 = run_tickets(tickets, tokenizer, answer, check_placement)
        version = api(url, '/api/version')['version']
    with gguf.open('rb') as file:
        gguf_sha256 = hashlib.file_digest(file, 'sha256').hexdigest()
    return rows, prompt_sha256, dict(ollama_version=version, gguf_sha256=gguf_sha256)


def run_tickets(tickets, tokenizer, answer, after_warmup=None):
    # Render each prompt once. The same bytes must reach both runners,
    # including the role markers and the Qwen3 prefix that disables thinking.
    prompts = [format_ticket(tokenizer, ticket) for ticket in tickets]
    answer(prompts[0])
    if after_warmup is not None:
        after_warmup()
    rows = []
    for ticket, prompt in zip(tickets, prompts, strict=True):
        # Time the whole warm request, including prefill and any client
        # overhead. The Transformers reply is decoded before answer() returns.
        started = time.perf_counter()
        reply = answer(prompt).strip()
        request_seconds = time.perf_counter() - started
        # Count visible output tokens with the shared tokenizer after timing
        # the request. This excludes chat markers and end-of-sequence tokens.
        output_tokens = len(tokenizer.encode(reply, add_special_tokens=False))
        rows.append(dict(id=ticket['id'], team=ticket['team'],
                         hard=ticket.get('hard', False), answer=reply,
                         latency_ms=request_seconds * 1000, output_tokens=output_tokens))
    prompt_sha256 = hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest()
    return rows, prompt_sha256


def run_llama(executable, port, gguf, tickets, model_id=MODEL, revision=REVISION,
              require_full_offload=True):
    # Render prompts with the selected model's tokenizer and start a dedicated
    # one-slot server. The caller chooses whether partial GPU offload is valid.
    tokenizer = gguf_tokenizer(model_id, revision)
    url = f'http://127.0.0.1:{port}'
    try:
        api(url, '/health')
    except URLError as error:
        # A refused connection is expected. An HTTP response means this port
        # belongs to another service, even if its health check failed.
        if not isinstance(error.reason, ConnectionRefusedError):
            raise
    else:
        raise RuntimeError(f'Another server already responds at {url}')
    command = [str(executable), '-m', str(gguf), '-c', str(CONTEXT_TOKENS),
               '-np', '1', '-ngl', 'all', '-fa', 'on', '-lv', '4',
               '--host', '127.0.0.1', '--port', str(port)]

    def answer(prompt):
        response = api(url, '/completion', {
            'prompt': prompt, 'temperature': 0, 'seed': 42, 'n_predict': MAX_NEW_TOKENS,
            'cache_prompt': True, 'stream': False,
        })
        return response['content']

    with TemporaryFile(mode='w+') as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            # Wait for the model to load before issuing the warm-up request.
            deadline = time.monotonic() + 90
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    if api(url, '/health').get('status') == 'ok':
                        break
                except URLError:
                    time.sleep(0.25)
            else:
                log.seek(0)
                raise RuntimeError('llama-server did not become ready:\n' + '\n'.join(log.readlines()[-20:]))
            rows, prompt_sha256 = run_tickets(tickets, tokenizer, answer)
        finally:
            server.terminate()
            server.wait(timeout=15)
        log.seek(0)
        startup_log = log.read()
        offload = re.search(r'offloaded (\d+)/(\d+) layers to GPU', startup_log)
    # Confirm full offload when requested; local low-VRAM comparisons may
    # intentionally keep some layers in system RAM and report that fact.
    if not offload or (require_full_offload and offload.group(1) != offload.group(2)):
        details = '\n'.join(line for line in startup_log.splitlines()
                            if any(term in line.lower() for term in ('offload', 'cuda', 'gpu')))
        raise RuntimeError('Expected full GPU layer offload in llama.cpp:\n' + details[:4000])
    with gguf.open('rb') as file:
        gguf_sha256 = hashlib.file_digest(file, 'sha256').hexdigest()
    build = subprocess.run([str(executable), '--version'], check=True, capture_output=True, text=True)
    return rows, prompt_sha256, dict(llama_version=(build.stdout or build.stderr).strip(),
                                     llama_gpu_offload=offload.group(0), gguf_sha256=gguf_sha256)


def run_transformers(precision, tickets):
    # BF16 uses the same checkpoint and Transformers SDPA path as M3.
    # The two bit widths apply the same bitsandbytes options as M4.
    tokenizer, model = load_model(precision)
    generation = label_generation(model, tokenizer)

    def answer(prompt):
        # Pass only the prompt to generate and cut it off before decoding.
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        inputs = torch.tensor([ids], device='cuda')
        result = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                generation_config=generation)
        return tokenizer.decode(result[0, len(ids):], skip_special_tokens=True)

    with torch.inference_mode():
        rows, prompt_sha256 = run_tickets(tickets, tokenizer, answer)
        torch.cuda.synchronize()
    return rows, prompt_sha256, {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setup', choices=['bf16', 'int8', 'nf4', 'llama-bf16', 'llama-gguf', 'ollama-bf16'],
                        required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gguf', type=Path)
    parser.add_argument('--ollama-host', default='127.0.0.1:11434',
                        help='host:port of the local Ollama server')
    parser.add_argument('--llama-server', type=Path, help='path to the CUDA llama-server executable')
    parser.add_argument('--llama-port', type=int, default=18083)
    parser.add_argument('--model-id', default=MODEL,
                        help='Hugging Face model used to render and count tokens for a GGUF run')
    parser.add_argument('--model-revision', default=REVISION,
                        help='exact Hugging Face commit for the GGUF model tokenizer')
    parser.add_argument('--dataset', type=Path, default=DATASET,
                        help='labelled tickets relative to the repository root, e.g. the Italian '
                             'translation m15/data/tickets_it.jsonl; the prompt stays the same')
    parser.add_argument('--allow-partial-gpu-offload', action='store_true',
                        help='allow local comparison runs to keep model layers in system RAM')
    args = parser.parse_args()
    use_llama = args.setup in ('llama-bf16', 'llama-gguf')
    use_ollama = args.setup == 'ollama-bf16'
    if (use_llama or use_ollama) and (not args.gguf or not args.gguf.is_file()):
        parser.error('--gguf must point to the GGUF file for the selected runtime')
    if use_llama and (not args.llama_server or not args.llama_server.is_file()):
        parser.error('--llama-server must point to the server executable')

    # Use the same tickets, expected labels and order for all configurations.
    source = (Path(__file__).resolve().parents[1] / args.dataset).read_bytes()
    tickets = [json.loads(line) for line in source.splitlines() if line.strip()]

    # Sample the same physical GPU in every run. Take the median of five
    # idle readings before measuring and sample the GPU during load and requests.
    idle_samples = []
    for _ in range(5):
        idle_samples.append(int(subprocess.check_output(GPU_MEMORY, text=True).strip()))
        time.sleep(SAMPLE_MS / 1000)
    idle_mib = statistics.median(idle_samples)
    with TemporaryFile(mode='w+') as log:
        sampler = subprocess.Popen([*GPU_MEMORY, f'--loop-ms={SAMPLE_MS}'], stdout=log)
        try:
            if use_ollama:
                rows, prompt_sha256, extra = run_ollama(args.ollama_host, args.gguf.resolve(), tickets,
                                                        model_id=args.model_id, revision=args.model_revision)
            elif use_llama:
                rows, prompt_sha256, extra = run_llama(args.llama_server.resolve(), args.llama_port,
                                                      args.gguf.resolve(), tickets,
                                                      model_id=args.model_id, revision=args.model_revision,
                                                      require_full_offload=not args.allow_partial_gpu_offload)
            else:
                rows, prompt_sha256, extra = run_transformers(args.setup, tickets)
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
        log.seek(0)
        samples = [int(line) for line in log if line.strip().isdigit()]
    peak_mib = max(samples)
    if peak_mib <= idle_mib:
        raise RuntimeError('GPU sampling did not capture a positive workload allocation')

    # Keep both the absolute device peak and the extra MiB above idle.
    # The median covers all 120 warm requests, including incorrect replies.
    # Divide total visible tokens by total request seconds for end-to-end speed.
    output_tokens = sum(row['output_tokens'] for row in rows)
    request_seconds = sum(row['latency_ms'] for row in rows) / 1000
    report = dict(
        setup=args.setup,
        model=args.model_id if use_llama or use_ollama else MODEL,
        revision=args.model_revision if use_llama or use_ollama else REVISION,
        dataset=args.dataset.as_posix(),
        dataset_sha256=hashlib.sha256(source).hexdigest(), prompt_sha256=prompt_sha256,
        gpu=subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=name',
                                     '--format=csv,noheader'], text=True).strip(),
        sample_interval_ms=SAMPLE_MS, idle_samples_mib=idle_samples,
        peak_device_mib=peak_mib, additional_peak_mib=peak_mib - idle_mib,
        sampled_points=len(samples), tickets=len(rows),
        median_label_latency_ms=statistics.median(row['latency_ms'] for row in rows),
        output_tokens=output_tokens, visible_output_tokens_s=output_tokens / request_seconds,
        correct=sum(row['answer'] == row['team'] for row in rows),
        invalid=sum(row['answer'] not in LABELS for row in rows),
        hard_correct=sum(row['hard'] and row['answer'] == row['team'] for row in rows),
        **extra, cases=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'cases'}, indent=2))


if __name__ == '__main__':
    main()
