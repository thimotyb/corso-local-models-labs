"""Score all use case tickets through M2 runtime paths or an Ollama model-size sweep."""

import argparse
from contextlib import contextmanager
import hashlib
from html import escape
import json
import os
import platform
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen
from urllib.error import URLError
from uuid import uuid4


# Keep the evaluation contract in sync with M2 notebook 03. The notebook
# intentionally uses six readable examples; this script reads all M15 rows.
LABELS = {'billing', 'engineering', 'sales'}
INSTRUCTIONS = (
    'Route customer support tickets. Return exactly one lowercase label and nothing else. '
    'Use billing for invoices, charges or refunds; engineering for bugs, outages or login '
    'problems; sales for demos, quotes or buying licenses. '
    'Classify by what the customer needs help with. Apply the same rules in English and Italian.'
)
EXAMPLES = [
    ('Where can I download the invoice for my subscription?', 'billing'),
    ('Vorrei prenotare una demo del prodotto.', 'sales'),
]
CONTEXT_TOKENS = 2048
MAX_OUTPUT_TOKENS = 16
SEED = 42
DEFAULT_OLLAMA_MODELS = [
    # This Qwen3.5 series samples a range of parameter counts from one family.
    'qwen3.5:0.8b', 'qwen3.5:2b-q4_K_M', 'qwen3.5:4b-q4_K_M', 'qwen3.5:9b',
    # Gemma 4 adds a separate family near the top of the requested size range.
    'gemma4:12b',
]


def request_json(url, payload=None, method=None):
    """Send one JSON request and return the decoded JSON response."""
    body = None if payload is None else json.dumps(payload).encode('utf-8')
    headers = {'Content-Type': 'application/json'}
    request = Request(url, data=body, headers=headers, method=method)
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def load_tickets(path):
    """Read and validate the labelled use case dataset without changing row order."""
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows or any(row.get('team') not in LABELS for row in rows):
        raise ValueError(f'Expected labelled tickets with one of {sorted(LABELS)} in {path}')
    return rows


def chat_messages(ticket_text):
    """Build the same instruction, two examples and ticket used by notebook 03."""
    messages = [{'role': 'system', 'content': INSTRUCTIONS}]
    # Each example is a complete user/assistant exchange, in the same order as the notebook.
    for example, label in EXAMPLES:
        messages.extend([{'role': 'user', 'content': example},
                         {'role': 'assistant', 'content': label}])
    messages.append({'role': 'user', 'content': ticket_text})
    return messages


def score_path(name, tickets, predict):
    """Run each distinct ticket once and retain its prediction for later review."""
    cases = []
    latencies = []
    for index, ticket in enumerate(tickets, start=1):
        # Keep the original text and reference beside the exact model answer.
        prediction = predict(ticket['text'])
        # The regular M2 runtime comparison returns text only. The optional
        # model-size run also returns measured request fields for the table.
        metrics = prediction if isinstance(prediction, dict) else {}
        answer = (metrics.get('answer') if metrics else prediction).strip()
        case = {
            'id': ticket['id'], 'team': ticket['team'], 'hard': ticket.get('hard', False),
            'answer': answer, 'correct': answer == ticket['team'],
            'invalid': answer not in LABELS,
        }
        if 'latency_ms' in metrics:
            case['latency_ms'] = metrics['latency_ms']
            latencies.append(metrics['latency_ms'])
        cases.append(case)
        # A short progress line makes the long run visible without dumping every prompt.
        if index % 20 == 0 or index == len(tickets):
            print(f'{name}: {index}/{len(tickets)} tickets', flush=True)

    correct = sum(case['correct'] for case in cases)
    invalid = sum(case['invalid'] for case in cases)
    hard_cases = [case for case in cases if case['hard']]
    summary = {
        'tickets': len(cases), 'correct': correct, 'wrong_label': len(cases) - correct - invalid,
        'invalid_output': invalid, 'accuracy': correct / len(cases),
        'hard_tickets': len(hard_cases),
        'hard_correct': sum(case['correct'] for case in hard_cases),
        'cases': cases,
    }
    if latencies:
        # Median request latency summarizes one response per ticket and ignores
        # the separate warm-up request made before this scoring loop.
        summary['median_label_latency_ms'] = statistics.median(latencies)
    return summary


@contextmanager
def prepared_ollama(host, gguf):
    """Create temporary Ollama aliases that import the shared GGUF, then remove them."""
    base_url = f'http://{host}'
    env = dict(os.environ, OLLAMA_HOST=host)
    alias_base = f'm2-all-base-{uuid4().hex[:8]}'
    alias_router = f'm2-all-router-{uuid4().hex[:8]}'

    def cli(*args):
        # Capture CLI diagnostics so a failed import reports the useful stderr text.
        return subprocess.run(['ollama', *args], env=env, capture_output=True,
                              text=True, timeout=240, check=True)

    if request_json(base_url + '/api/ps').get('models'):
        raise RuntimeError('Unload existing Ollama models before this all-ticket run')

    # The first alias imports the GGUF. The routing alias stores the same instructions
    # and two examples, just as the corresponding Modelfile exercise does.
    parameters = (f'PARAMETER temperature 0\nPARAMETER seed {SEED}\n'
                  f'PARAMETER num_ctx {CONTEXT_TOKENS}\nPARAMETER num_predict {MAX_OUTPUT_TOKENS}\n')
    messages = '\n'.join(f'MESSAGE user {text}\nMESSAGE assistant {label}'
                         for text, label in EXAMPLES)
    with tempfile.TemporaryDirectory(prefix='m2-all-ticket-') as directory:
        base_file = Path(directory) / 'Modelfile.base'
        router_file = Path(directory) / 'Modelfile.router'
        base_file.write_text(f'FROM "{gguf}"\n', encoding='utf-8')
        router_file.write_text(
            f'FROM {alias_base}\n{parameters}SYSTEM """{INSTRUCTIONS}"""\n{messages}\n',
            encoding='utf-8',
        )
        created = []
        try:
            cli('create', alias_base, '-f', str(base_file))
            created.append(alias_base)
            cli('create', alias_router, '-f', str(router_file))
            created.append(alias_router)
            yield base_url, alias_base, alias_router
        finally:
            # Remove only the uniquely named aliases created by this invocation.
            for alias in reversed(created):
                subprocess.run(['ollama', 'stop', alias], env=env, capture_output=True,
                               text=True, timeout=120)
                subprocess.run(['ollama', 'rm', alias], env=env, capture_output=True,
                               text=True, timeout=120)


def ollama_answer(base_url, alias, messages):
    """Send chat messages to Ollama and return only the assistant text."""
    response = request_json(base_url + '/api/chat', {
        'model': alias, 'messages': messages, 'stream': False, 'think': False,
        'options': {'temperature': 0, 'seed': SEED, 'num_ctx': CONTEXT_TOKENS,
                    'num_predict': MAX_OUTPUT_TOKENS},
    })
    return response['message']['content']


def run_ollama_model_sweep(models, tickets, host, output):
    """Score a model list through Ollama using one shared prompt and settings."""
    base_url = f'http://{host}'
    env = dict(os.environ, OLLAMA_HOST=host)
    version = request_json(base_url + '/api/version')['version']

    # Do not silently unload or compete with a model another user has running.
    if request_json(base_url + '/api/ps').get('models'):
        raise RuntimeError('Stop loaded Ollama models before starting the model-size comparison')

    # Resolve installed model tags once. Each model must be downloaded explicitly
    # before the run, so a long pull never starts unexpectedly in the middle.
    installed = request_json(base_url + '/api/tags').get('models', [])
    by_name = {item['name']: item for item in installed}
    missing = [name for name in models if name not in by_name]
    if missing:
        commands = '\n'.join(f'ollama pull {name}' for name in missing)
        raise RuntimeError('Pull the selected models first, then rerun:\n' + commands)

    # Keep the exact prompt bytes fixed across models and save their identity
    # before inference starts so the output can be audited or resumed manually.
    rendered = [chat_messages(ticket['text']) for ticket in tickets]
    prompt_hash = hashlib.sha256(
        json.dumps(rendered, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    ).hexdigest()
    dataset_path = Path(__file__).resolve().parents[1] / 'm15/data/tickets.jsonl'
    source = dataset_path.read_bytes()
    report = {
        'experiment': 'M2 Ollama model-size and family comparison',
        'runtime': 'Ollama', 'ollama_version': version,
        'platform': platform.platform(),
        'gpu': subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
            capture_output=True, text=True,
        ).stdout.strip() or 'not reported by nvidia-smi',
        'dataset': 'm15/data/tickets.jsonl',
        'dataset_sha256': hashlib.sha256(source).hexdigest(),
        'prompt_sha256': prompt_hash, 'tickets_in_dataset': len(tickets),
        'prompt_method': 'M2 notebook 03: same system instructions and two examples for every model',
        'settings': {'context_tokens': CONTEXT_TOKENS, 'max_output_tokens': MAX_OUTPUT_TOKENS,
                     'temperature': 0, 'seed': SEED, 'thinking': False},
        'models': [], 'status': 'running',
    }

    def save():
        # Preserve finished model rows if a later model fails or cannot fit in VRAM.
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n',
                          encoding='utf-8')

    save()
    for model_name in models:
        print(f'\nModel: {model_name}', flush=True)
        # Keep each model resident for its warm-up and all ticket requests.
        # The same API-level messages and deterministic decoding options go to each one.
        def predict(messages):
            # Start timing immediately before the HTTP request. This includes
            # local request/response overhead and complete-answer delivery.
            started = time.perf_counter()
            response = request_json(base_url + '/api/chat', {
                'model': model_name, 'messages': messages, 'stream': False,
                'think': False, 'keep_alive': '5m',
                'options': {'temperature': 0, 'seed': SEED,
                            'num_ctx': CONTEXT_TOKENS, 'num_predict': MAX_OUTPUT_TOKENS},
            })
            return {
                'answer': response['message']['content'],
                'latency_ms': (time.perf_counter() - started) * 1000,
            }

        try:
            # Warm the model once before counting accuracy; exclude this duplicate ticket.
            predict(rendered[0])
            placement_rows = request_json(base_url + '/api/ps').get('models', [])
            loaded = next((item for item in placement_rows
                           if item['name'] == model_name or
                           item['name'].split(':')[0] == model_name.split(':')[0]), {})
            scored = score_path(model_name, tickets,
                                lambda text: predict(chat_messages(text)))
            metadata = request_json(base_url + '/api/show', {'model': model_name})
            catalog = by_name[model_name]
            detail = metadata.get('details', {})
            row = {
                'name': model_name, 'digest': catalog.get('digest'),
                'download_size_bytes': catalog.get('size'),
                'parameter_size': detail.get('parameter_size'),
                'quantization': detail.get('quantization_level'),
                'family': detail.get('family'),
                'loaded_size_bytes': loaded.get('size'),
                'loaded_vram_bytes': loaded.get('size_vram'),
                **scored,
            }
            report['models'].append(row)
            save()
        finally:
            # Stop only the candidate we just requested; let the Ollama service
            # itself keep running. This also frees VRAM if one ticket errors.
            subprocess.run(['ollama', 'stop', model_name], env=env, capture_output=True,
                           text=True, timeout=180)
        print(f"{model_name}: {row['correct']}/{row['tickets']} correct "
              f"({row['accuracy']:.1%}); hard tickets "
              f"{row['hard_correct']}/{row['hard_tickets']}; "
              f"median latency {row['median_label_latency_ms']:.1f} ms; "
              f"quantization {row['quantization']}; downloaded "
              f"{row['download_size_bytes'] / 2**30:.2f} GiB", flush=True)

    # Save the complete table as a dependency-free SVG chart for quick comparison.
    chart = output.with_suffix('.svg')
    write_accuracy_chart(report, chart)
    report['chart'] = str(chart)
    report['status'] = 'complete'
    save()
    print(f'Accuracy chart: {chart}')


def write_accuracy_chart(report, chart):
    """Draw one labelled accuracy bar per model using only Python's standard library."""
    rows = report['models']
    width = 1250
    left = 330
    plot_width = 610
    top = 98
    row_height = 58
    height = top + row_height * len(rows) + 60
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#253044}.small{font-size:13px}'
        '.label{font-size:15px}.title{font-size:22px;font-weight:700}</style>',
        '<text x="24" y="34" class="title">Ticket-routing accuracy · '
        f'{report["tickets_in_dataset"]} use case tickets · Ollama</text>',
        '<text x="24" y="60" class="small">Exact label match; hard tickets are included in the total</text>',
    ]

    # Draw a common 0–100% horizontal scale behind every model's bar.
    for percent in (0, 25, 50, 75, 100):
        x = left + plot_width * percent / 100
        svg.append(f'<line x1="{x:.1f}" y1="{top - 12}" x2="{x:.1f}" '
                   f'y2="{height - 46}" stroke="#d7dee8"/>')
        svg.append(f'<text x="{x:.1f}" y="{height - 24}" text-anchor="middle" '
                   f'class="small">{percent}%</text>')

    # Write model tag, accuracy and measured median latency on each row.
    for index, row in enumerate(rows):
        y = top + index * row_height
        color = '#3769a5' if row['name'].startswith('qwen3.5:') else '#d79a2b'
        bar_width = plot_width * row['accuracy']
        svg.append(f'<text x="24" y="{y + 6}" class="label">{escape(row["name"])}</text>')
        svg.append(f'<rect x="{left}" y="{y - 12}" width="{bar_width:.1f}" height="26" '
                   f'rx="4" fill="{color}"/>')
        svg.append(f'<text x="{left + bar_width + 10:.1f}" y="{y + 6}" '
                   f'class="small">{row["correct"]}/{row["tickets"]} · '
                   f'{row["accuracy"]:.1%} · hard {row["hard_correct"]}/{row["hard_tickets"]} · '
                   f'median {row["median_label_latency_ms"]:.1f} ms</text>')

    svg.append('</svg>')
    chart.write_text('\n'.join(svg) + '\n', encoding='utf-8')


@contextmanager
def running_llama(executable, gguf, port, gpu_layers):
    """Start a dedicated llama-server and stop only the process this script starts."""
    # Refuse to use a port already occupied by another server; never terminate user processes.
    with socket.socket() as check:
        try:
            check.bind(('127.0.0.1', port))
        except OSError as error:
            raise RuntimeError(f'Port {port} is already in use; choose --llama-port') from error

    url = f'http://127.0.0.1:{port}'
    command = [str(executable), '-m', str(gguf), '-c', str(CONTEXT_TOKENS), '-np', '1',
               '-ngl', gpu_layers, '--alias', 'm2-all-ticket-lab', '--host', '127.0.0.1',
               '--port', str(port)]
    with tempfile.TemporaryFile() as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            # Poll readiness while loading; include startup output if the server exits or times out.
            deadline = time.monotonic() + 180
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    if request_json(url + '/health').get('status') == 'ok':
                        break
                except (OSError, URLError):
                    time.sleep(0.5)
            else:
                log.seek(0)
                tail = log.read().decode(errors='replace').splitlines()[-30:]
                raise RuntimeError('llama-server did not become ready:\n' + '\n'.join(tail))
            yield url
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def main():
    """Evaluate the complete dataset through Ollama API, Modelfile and llama.cpp."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gguf', type=Path, help='shared Q8_0 GGUF for the three-path M2 run')
    parser.add_argument('--llama-server', type=Path, default=shutil.which('llama-server'))
    parser.add_argument('--ollama-host', default=os.environ.get('OLLAMA_HOST', '127.0.0.1:11434'))
    parser.add_argument('--llama-port', type=int, default=18082)
    parser.add_argument('--gpu-layers', default=os.environ.get('M2_GPU_LAYERS', '0'),
                        help='llama.cpp GPU offload: 0 for CPU, all for full GPU')
    parser.add_argument('--output', type=Path, required=True, help='new JSON report path')
    parser.add_argument('--ollama-models', nargs='*', metavar='MODEL',
                        help='score the default Qwen/Gemma size sweep (or the supplied installed model tags)')
    args = parser.parse_args()
    if args.ollama_models is not None:
        if args.output.exists():
            parser.error(f'Output already exists; choose a new path: {args.output}')
        repo = Path(__file__).resolve().parents[1]
        tickets = load_tickets(repo / 'm15/data/tickets.jsonl')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # An empty option value selects the documented default Qwen/Gemma sweep.
        models = args.ollama_models or DEFAULT_OLLAMA_MODELS
        run_ollama_model_sweep(models, tickets, args.ollama_host, args.output)
        return

    if not args.gguf:
        parser.error('pass --gguf for the M2 runtime comparison or --ollama-models for model scaling')
    gguf = args.gguf.expanduser().resolve()
    executable = Path(args.llama_server).expanduser().resolve() if args.llama_server else None
    if not gguf.is_file():
        parser.error(f'GGUF not found: {gguf}')
    if executable is None or not executable.is_file():
        parser.error('llama-server was not found; pass --llama-server /path/to/llama-server')
    if args.output.exists():
        parser.error(f'Output already exists; choose a new path: {args.output}')

    # Find the use case dataset relative to the repository, independent of the current directory.
    repo = Path(__file__).resolve().parents[1]
    dataset = repo / 'm15/data/tickets.jsonl'
    source = dataset.read_bytes()
    tickets = load_tickets(dataset)
    results = {}

    # Run both Ollama paths under one imported GGUF, matching notebook order and settings.
    with prepared_ollama(args.ollama_host, gguf) as (url, base, router):
        results['ollama_api'] = score_path(
            'Ollama API', tickets,
            lambda text: ollama_answer(url, base, chat_messages(text)),
        )
        results['ollama_modelfile'] = score_path(
            'Ollama Modelfile', tickets,
            lambda text: ollama_answer(url, router, [{'role': 'user', 'content': text}]),
        )

    # Use one isolated server for the third path. The message order and budgets match direct Ollama.
    with running_llama(executable, gguf, args.llama_port, args.gpu_layers) as url:
        def llama_answer(text):
            response = request_json(url + '/v1/chat/completions', {
                'model': 'm2-all-ticket-lab', 'messages': chat_messages(text),
                'temperature': 0, 'seed': SEED, 'max_tokens': MAX_OUTPUT_TOKENS,
                'stream': False, 'chat_template_kwargs': {'enable_thinking': False},
            })
            return response['choices'][0]['message']['content']
        results['llama_cpp_api'] = score_path('llama.cpp API', tickets, llama_answer)

    # Save the source identity and each prediction so M4 can reuse measured accuracy
    # without inferring it from only the six illustrative notebook examples.
    with gguf.open('rb') as model_file:
        gguf_sha256 = hashlib.file_digest(model_file, 'sha256').hexdigest()
    ollama_version = request_json(f'http://{args.ollama_host}/api/version')['version']
    llama_version = subprocess.run([str(executable), '--version'], check=True,
                                   capture_output=True, text=True)
    report = {
        'model': 'Qwen3-0.6B-GGUF', 'quantization': 'Q8_0', 'gguf': str(gguf),
        'gguf_bytes': gguf.stat().st_size, 'gguf_sha256': gguf_sha256,
        'ollama_version': ollama_version,
        'llama_server_version': (llama_version.stdout or llama_version.stderr).strip(),
        'dataset': 'm15/data/tickets.jsonl',
        'dataset_sha256': hashlib.sha256(source).hexdigest(),
        'tickets_in_dataset': len(tickets), 'context_tokens': CONTEXT_TOKENS,
        'max_output_tokens': MAX_OUTPUT_TOKENS, 'temperature': 0, 'seed': SEED,
        'prompt_method': 'M2 notebook 03: instruction plus two examples; Modelfile stores them for that path',
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    # Print the numbers intended for comparison and point to the full per-ticket report.
    for name, result in results.items():
        print(f"{name}: {result['correct']}/{result['tickets']} correct "
              f"({result['accuracy']:.1%}); hard tickets "
              f"{result['hard_correct']}/{result['hard_tickets']}; "
              f"wrong labels {result['wrong_label']}; invalid {result['invalid_output']}")
    print(f'Report: {args.output}')


if __name__ == '__main__':
    main()
