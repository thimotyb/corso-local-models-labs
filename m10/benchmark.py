"""Stream requests to a running OpenAI-compatible local server at fixed concurrency."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import statistics
import subprocess
import threading
import time
from urllib.request import Request, urlopen


def percentile(values, fraction):
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--model', default='Qwen/Qwen3-0.6B')
    parser.add_argument('--concurrency', type=int, nargs='+', default=[1, 2, 4, 8])
    parser.add_argument('--requests', type=int, default=16)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {'settings': {**vars(args), 'output': str(args.output)}, 'runs': [], 'gpu_samples': []}

    def request(index):
        prompt = (f'Request {index}. Explain how local model weights and KV caches use memory. '
                  'Provide a detailed explanation.')
        body = dict(model=args.model, messages=[dict(role='user', content=prompt)],
                    temperature=0, max_tokens=64, ignore_eos=True, stream=True,
                    stream_options={'include_usage': True},
                    chat_template_kwargs={'enable_thinking': False})
        start = time.perf_counter()
        first = None
        output = ''
        usage = None
        with urlopen(Request(args.url + '/v1/chat/completions',
                    data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'}),
                    timeout=180) as response:
            for line in response:
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    break
                event = json.loads(data)
                if event.get('usage'):
                    usage = event['usage']
                for choice in event.get('choices', []):
                    content = choice.get('delta', {}).get('content', '') or ''
                    if content:
                        if first is None:
                            first = time.perf_counter() - start
                        output += content
        if first is None or usage is None:
            raise RuntimeError('Missing streamed content or token usage; cannot score this response')
        return dict(index=index, ttft_seconds=first, latency_seconds=time.perf_counter() - start,
                    usage=usage, output=output)

    stop = threading.Event()

    def sample():
        while not stop.is_set():
            result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu,power.draw',
                                     '--format=csv,noheader,nounits'], capture_output=True, text=True)
            report['gpu_samples'].append(dict(time=time.time(), raw=result.stdout.strip(),
                                               error=result.stderr.strip()))
            stop.wait(0.5)

    def metrics():
        with urlopen(args.url + '/metrics', timeout=10) as response:
            return response.read().decode()

    report['metrics_before'] = metrics()
    report['warmup'] = request(-1)
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        for concurrency in args.concurrency:
            for repeat in range(args.repeats):
                start = time.perf_counter()
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    # Unique prompts across repeats avoid warmed prefix-cache reuse.
                    rows = list(pool.map(request, [10000 * concurrency + 100 * repeat + i
                                                   for i in range(args.requests)]))
                wall = time.perf_counter() - start
                row = dict(concurrency=concurrency, repeat=repeat, wall_seconds=wall, requests=rows,
                    throughput_tokens_s=sum(r['usage']['completion_tokens'] for r in rows) / wall,
                    median_ttft_ms=statistics.median(r['ttft_seconds'] for r in rows) * 1000,
                    p95_ttft_ms=percentile([r['ttft_seconds'] for r in rows], .95) * 1000,
                    p95_latency_ms=percentile([r['latency_seconds'] for r in rows], .95) * 1000)
                report['runs'].append(row)
                args.output.write_text(json.dumps(report, indent=2) + '\n')
                print(json.dumps({k: v for k, v in row.items() if k != 'requests'}), flush=True)
        report['metrics_after'] = metrics()
        report['status'] = 'complete'
    finally:
        stop.set()
        sampler.join(timeout=5)
        args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
