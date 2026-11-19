"""One-factor-at-a-time serving sweep, restarting vLLM between configurations."""
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
P95_TARGET_MS = 2000  # Declared before running; fixed 64-token local demonstration.
configs = [(1, 2048), (4, 2048), (8, 512), (8, 1024)]
rows = []


def collect(path, seqs, batch):
    data = json.loads((path / 'concurrency.json').read_text())
    runs = [r for r in data['runs'] if r['concurrency'] == 4]
    return dict(max_num_seqs=seqs, max_num_batched_tokens=batch,
                throughput_tokens_s=statistics.median(r['throughput_tokens_s'] for r in runs),
                median_p95_latency_ms=statistics.median(r['p95_latency_ms'] for r in runs))


if __name__ == '__main__':
    baseline_command = json.loads((ROOT / 'm10/results/run-01/command.json').read_text())
    if '--enforce-eager' not in baseline_command:
        raise RuntimeError('Baseline must use --enforce-eager to match the configuration sweep')
    rows.append(collect(ROOT / 'm10/results/run-01', 8, 2048))
    for seqs, batch in configs:
        output = ROOT / f'm10/results/seqs-{seqs}-batch-{batch}'
        subprocess.run([sys.executable, str(ROOT / 'm10/run.py'), '--output', str(output),
            '--max-num-seqs', str(seqs), '--max-num-batched-tokens', str(batch),
            '--concurrency', '4', '--enforce-eager'], cwd=ROOT, check=True)
        rows.append(collect(output, seqs, batch))
    passing = [r for r in rows if r['median_p95_latency_ms'] <= P95_TARGET_MS]
    report = dict(p95_target_ms=P95_TARGET_MS, rows=rows,
        fastest=max(rows, key=lambda r: r['throughput_tokens_s']),
        fastest_meeting_target=max(passing, key=lambda r: r['throughput_tokens_s']) if passing else None)
    (ROOT / 'm10/results/sweep.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
