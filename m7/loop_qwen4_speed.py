"""Measure whether looping Qwen4-35B-A3B recovers the speed it loses per token.

Each extra pass over the core layers (12-27 of 40) makes every token slower.
The looped adapter claims to think with fewer tokens on structured tasks such
as bug fixing, so the whole task can still finish sooner. This script runs the
same bug-fixing tasks at 1, 2 and 3 passes and records, for each task:

    the thinking tokens and the answer tokens the model generates
    the decode speed (tokens per second) reported by llama-server
    the wall-clock time of the whole request
    whether the fixed function passes the dataset's tests

Tasks: the first problems of HumanEvalFix (bigcode/humanevalpack, Python):
a function with a planted bug, its failing tests, and "Fix bugs in <name>".

    python m7/loop_qwen4_speed.py --passes 1 --tasks 30 --output m7/results/loop-qwen4/t1.json
    python m7/loop_qwen4_speed.py --passes 3 --tasks 30 --output m7/results/loop-qwen4/t3.json

The server is the llama.cpp build with the qwen4exp loop patch
(internet-projects/looped-qwen4); with --passes 1 it runs the plain model.
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

LAB = Path(__file__).resolve().parent
MODELS = LAB.parent / '.models'
SERVER = MODELS / 'looped-qwen4-src/llama.cpp-master/build/bin/llama-server'
GGUF = MODELS / 'qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_XL.gguf'
LOOP = MODELS / 'looped-qwen4-src/looped-qwen4-loop.gguf'
TASKS = LAB / 'data/humanevalpack-python-test.parquet'
PORT = 8093


def post(path, body, timeout=1800):
    request = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def start_server(passes, extra):
    # One slot, a fixed context, the experts of the MoE layers in system memory
    # (they do not fit in 16 GB together with the rest), everything else on the GPU.
    # The loop file is loaded only for 2 or 3 passes; 1 pass is the stock model.
    command = [str(SERVER), '-m', str(GGUF), '--port', str(PORT), '--jinja', '-ngl', '99',
               '--parallel', '1', '-c', '16384', '--reasoning-format', 'deepseek', *extra]
    if passes > 1:
        command += ['--loop-file', str(LOOP), '--loop', str(passes), '--loop-cd', '0']
    log = open(Path(tempfile.gettempdir()) / f'qwen4-loop-t{passes}.log', 'w')
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, 'LD_LIBRARY_PATH': str(SERVER.parent)})
    for _ in range(900):
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2) as r:
                if r.status == 200:
                    return process, log.name
        except OSError:
            pass
        if process.poll() is not None:
            raise RuntimeError(f'llama-server exited, see {log.name}')
        time.sleep(1)
    raise RuntimeError('llama-server did not become ready')


def prompt_of(task):
    # HumanEvalFix with tests: the buggy function, the failing tests and the
    # instruction. The model must answer with the whole fixed function.
    code = task['import'] + task['declaration'] + task['buggy_solution']
    return (f"```python\n{code}\n```\n\nTests:\n```python\n{task['test']}\n```\n\n"
            f"{task['instruction']} Reply with the complete fixed function in one ```python block.")


def passes_tests(task, answer):
    # Take the last python block, append the dataset's tests and run them in a
    # separate process with a time limit. Return True if every assert holds.
    blocks = re.findall(r'```(?:python)?\n(.*?)```', answer, re.S)
    if not blocks:
        return False
    program = task['import'] + '\n' + blocks[-1] + '\n' + task['test'] + f"\ncheck({task['entry_point']})\n"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'check.py'
        path.write_text(program)
        try:
            run = subprocess.run([sys.executable, '-I', str(path)], cwd=folder, capture_output=True, timeout=20)
        except subprocess.TimeoutExpired:
            return False
    return run.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--passes', type=int, choices=[1, 2, 3], required=True)
    parser.add_argument('--tasks', type=int, default=30, help='first N HumanEvalFix problems')
    parser.add_argument('--effort', default='high', help='Qwen4 reasoning_effort')
    parser.add_argument('--max-tokens', type=int, default=12288)
    parser.add_argument('--server-args', default='--n-cpu-moe 40',
                        help='extra llama-server arguments, for example the expert offload')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    import pyarrow.parquet as pq
    tasks = pq.read_table(TASKS).to_pylist()[:args.tasks]
    server, log_path = start_server(args.passes, args.server_args.split())
    rows = []
    try:
        # Warm-up, not timed: the first request pages the memory-mapped
        # experts in from disk, which would inflate the first task.
        post('/v1/chat/completions', dict(messages=[{'role': 'user', 'content': prompt_of(tasks[-1])}],
                                          temperature=0, max_tokens=256,
                                          chat_template_kwargs={'reasoning_effort': args.effort}))
        for task in tasks:
            # Greedy decoding keeps the runs comparable; the effort level is
            # passed to the chat template.
            body = dict(messages=[{'role': 'user', 'content': prompt_of(task)}], temperature=0,
                        max_tokens=args.max_tokens, chat_template_kwargs={'reasoning_effort': args.effort})
            started = time.perf_counter()
            reply = post('/v1/chat/completions', body)
            seconds = time.perf_counter() - started
            message = reply['choices'][0]['message']
            thinking = message.get('reasoning_content') or ''
            content = message.get('content') or ''
            # Count thinking tokens with the server's own tokenizer.
            think_tokens = len(post('/tokenize', {'content': thinking})['tokens']) if thinking else 0
            timings = reply.get('timings', {})
            rows.append(dict(task_id=task['task_id'], seconds=seconds,
                             completion_tokens=reply['usage']['completion_tokens'],
                             thinking_tokens=think_tokens, finish=reply['choices'][0]['finish_reason'],
                             decode_tok_s=timings.get('predicted_per_second'),
                             prompt_tok_s=timings.get('prompt_per_second'),
                             passed=passes_tests(task, content)))
            print(json.dumps(rows[-1]), flush=True)
    finally:
        server.terminate()
        server.wait(timeout=60)
    loop_line = [line for line in Path(log_path).read_text().splitlines() if 'qwen4exp loop' in line]
    report = dict(model=GGUF.name, passes=args.passes, effort=args.effort, max_tokens=args.max_tokens,
                  server_args=args.server_args, loop_log=loop_line[:1], tasks=len(rows),
                  passed=sum(r['passed'] for r in rows),
                  median_seconds=statistics.median(r['seconds'] for r in rows),
                  total_seconds=sum(r['seconds'] for r in rows),
                  mean_thinking_tokens=statistics.mean(r['thinking_tokens'] for r in rows),
                  median_thinking_tokens=statistics.median(r['thinking_tokens'] for r in rows),
                  mean_completion_tokens=statistics.mean(r['completion_tokens'] for r in rows),
                  median_decode_tok_s=statistics.median(r['decode_tok_s'] for r in rows),
                  gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                                              text=True).strip(), cases=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print({k: v for k, v in report.items() if k != 'cases'})


if __name__ == '__main__':
    main()
