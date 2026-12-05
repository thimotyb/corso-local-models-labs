"""Measure M2 ticket routing with llama.cpp's CPU MoE placement and GPU expert cache."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

# Make the companion repository modules importable when this file runs directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from m2.ticket_routing_all import (
    CONTEXT_TOKENS,
    MAX_OUTPUT_TOKENS,
    SEED,
    chat_messages,
    load_tickets,
)


def request_json(url, payload=None):
    """Send one JSON request to llama-server and return its decoded response."""
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    request = Request(url, data=body, headers=headers)
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def device_snapshot():
    """Read total used and available VRAM from the first NVIDIA GPU."""
    output = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip().splitlines()[0]
    name, total, used, utilization = [part.strip() for part in output.split(",")]
    return {
        "name": name,
        "total_mib": int(total),
        "used_mib": int(used),
        "utilization_percent": int(utilization),
    }


def server_command(executable, gguf, port, cache_mib):
    """Build the exact single-slot command for the requested expert-cache size."""
    command = [
        str(executable),
        "-m",
        str(gguf),
        "-ngl",
        "99",
        "-cmoe",
        "-c",
        str(CONTEXT_TOKENS),
        "-np",
        "1",
        "--alias",
        "m2-qwen35-moe-cache",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if cache_mib:
        command.extend(["--moe-cache-mib", str(cache_mib)])
    return command


def run(cache_mib, gguf, executable, tickets, dataset_bytes, output, port):
    """Run one warm-up and all 120 measured requests, then save an auditable report."""
    if output.exists():
        raise FileExistsError(f"Choose a new report path; refusing to overwrite {output}")

    # Hash exact input bytes so this report can be paired with another cache run.
    with gguf.open("rb") as model_file:
        model_sha256 = hashlib.file_digest(model_file, "sha256").hexdigest()
    prompt_payload = json.dumps(
        [chat_messages(ticket["text"]) for ticket in tickets],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    version = subprocess.run(
        [str(executable), "--version"], check=True, capture_output=True, text=True
    )
    devices = subprocess.run(
        [str(executable), "--list-devices"], check=True, capture_output=True, text=True
    )

    # Establish a five-sample idle baseline before the server allocates model memory.
    idle = [device_snapshot() for _ in range(5)]
    idle_median_mib = round(statistics.median(item["used_mib"] for item in idle))
    baseline = idle[-1]
    url = f"http://127.0.0.1:{port}"
    try:
        request_json(url + "/health")
    except URLError:
        pass
    else:
        raise RuntimeError(f"Port {port} is already occupied by another service")

    report = {
        "experiment": "M2 optional lab: CUDA expert cache",
        "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "Qwen/Qwen3.5-35B-A3B",
        "model_revision": "2508b2437e382c605eb0fc52b83f5545960f6b4a",
        "gguf": str(gguf),
        "gguf_bytes": gguf.stat().st_size,
        "gguf_sha256": model_sha256,
        "gguf_repository": "bartowski/Qwen_Qwen3.5-35B-A3B-GGUF",
        "gguf_revision": "3d2a22d4eb631b9c8fd2be94599dc2fd84b4a595",
        "runtime": "llama.cpp llama-server",
        "llama_version": (version.stdout or version.stderr).strip(),
        "llama_devices": (devices.stdout or devices.stderr).strip(),
        "dataset": "m15/data/tickets.jsonl",
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "prompt_sha256": hashlib.sha256(prompt_payload).hexdigest(),
        "tickets": len(tickets),
        "settings": {
            "cpu_moe": True,
            "moe_cache_mib": cache_mib,
            "gpu_layers": 99,
            "context_tokens": CONTEXT_TOKENS,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "temperature": 0,
            "seed": SEED,
            "thinking": False,
            "warmup_requests": 1,
        },
        "gpu": baseline["name"],
        "gpu_total_mib": baseline["total_mib"],
        "idle_samples": idle,
        "idle_median_mib": idle_median_mib,
        "memory_samples": [],
        "memory_sample_interval_ms": 500,
        "cases": [],
    }

    # Sample total device memory during loading and evaluation at 0.5-second intervals.
    stop_sampler = threading.Event()

    def sample_device():
        while not stop_sampler.is_set():
            try:
                report["memory_samples"].append(device_snapshot())
            except (OSError, subprocess.SubprocessError, IndexError, ValueError):
                pass
            stop_sampler.wait(0.5)

    sampler = threading.Thread(target=sample_device, daemon=True)
    sampler.start()
    command = server_command(executable, gguf, port, cache_mib)
    report["server_command"] = command
    log_path = output.with_suffix(".startup.log")
    started_server = time.monotonic()
    with log_path.open("w", encoding="utf-8") as server_log:
        server = subprocess.Popen(command, stdout=server_log, stderr=subprocess.STDOUT)
        try:
            # Wait for the model loader and CUDA MoE cache to become ready.
            deadline = time.monotonic() + 300
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    if request_json(url + "/health").get("status") == "ok":
                        break
                except (OSError, URLError):
                    time.sleep(1)
            else:
                server_log.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-50:]
                raise RuntimeError("llama-server did not become ready:\n" + "\n".join(tail))
            report["server_startup_seconds"] = round(time.monotonic() - started_server, 3)

            def answer(ticket):
                # Match the M2 notebook's instruction, two examples and greedy settings.
                payload = {
                    "model": "m2-qwen35-moe-cache",
                    "messages": chat_messages(ticket["text"]),
                    "temperature": 0,
                    "seed": SEED,
                    "max_tokens": MAX_OUTPUT_TOKENS,
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                request_started = time.perf_counter()
                response = request_json(url + "/v1/chat/completions", payload)
                latency_ms = (time.perf_counter() - request_started) * 1000
                choice = response["choices"][0]
                return {
                    "answer": choice["message"]["content"].strip(),
                    "latency_ms": latency_ms,
                    "completion_tokens": response.get("usage", {}).get("completion_tokens"),
                    "finish_reason": choice.get("finish_reason"),
                }

            # Exclude one warm request from the 120-ticket score, matching the prior local run.
            warmup = answer(tickets[0])
            report["warmup"] = warmup
            latencies = []
            for index, ticket in enumerate(tickets, start=1):
                result = answer(ticket)
                case = {
                    "id": ticket["id"],
                    "team": ticket["team"],
                    "hard": ticket.get("hard", False),
                    "answer": result["answer"],
                    "correct": result["answer"] == ticket["team"],
                    "invalid": result["answer"] not in {"billing", "engineering", "sales"},
                    "latency_ms": result["latency_ms"],
                    "completion_tokens": result["completion_tokens"],
                    "finish_reason": result["finish_reason"],
                }
                report["cases"].append(case)
                latencies.append(result["latency_ms"])
                if index % 20 == 0 or index == len(tickets):
                    print(f"[benchmark] {index}/{len(tickets)} tickets", flush=True)
                    report["partial_correct"] = sum(item["correct"] for item in report["cases"])
                    output.with_suffix(".partial.json").write_text(
                        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
            stop_sampler.set()
            sampler.join(timeout=3)

    if not report["cases"]:
        raise RuntimeError("No tickets were scored; see the startup log")

    # Aggregate exact-label accuracy and complete HTTP request latency after the server exits.
    cases = report["cases"]
    hard_cases = [case for case in cases if case["hard"]]
    memory = report["memory_samples"]
    report.update(
        status="complete",
        correct=sum(case["correct"] for case in cases),
        accuracy=sum(case["correct"] for case in cases) / len(cases),
        hard_tickets=len(hard_cases),
        hard_correct=sum(case["correct"] for case in hard_cases),
        invalid=sum(case["invalid"] for case in cases),
        median_latency_ms=statistics.median(latencies),
        mean_latency_ms=statistics.mean(latencies),
        visible_output_tokens_s=sum(case["completion_tokens"] or 0 for case in cases)
        / (sum(latencies) / 1000),
        peak_device_mib=max((sample["used_mib"] for sample in memory), default=idle_median_mib),
        peak_additional_device_mib=max((sample["used_mib"] for sample in memory), default=idle_median_mib)
        - idle_median_mib,
        gpu_peak_utilization_percent=max((sample["utilization_percent"] for sample in memory), default=0),
        report_path=str(output),
    )
    report.pop("partial_correct", None)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    output.with_suffix(".partial.json").unlink(missing_ok=True)
    print(
        f"[benchmark] {report['correct']}/{report['tickets']} correct "
        f"({report['accuracy']:.1%}); hard {report['hard_correct']}/{report['hard_tickets']}; "
        f"median {report['median_latency_ms']:.1f} ms; "
        f"mean {report['mean_latency_ms']:.1f} ms; "
        f"peak +{report['peak_additional_device_mib']} MiB",
        flush=True,
    )
    print(f"[benchmark] Saved {output}", flush=True)


def main():
    """Parse inputs and run the selected GPU expert-cache configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True, help="Qwen3.5-35B-A3B quantized GGUF")
    parser.add_argument("--llama-server", type=Path, required=True, help="CUDA-enabled llama-server")
    parser.add_argument("--cache-mib", type=int, default=4096, help="GPU expert-cache capacity; 0 disables it")
    parser.add_argument("--port", type=int, default=18085, help="local llama-server HTTP port")
    parser.add_argument("--output", type=Path, required=True, help="new JSON report path")
    args = parser.parse_args()

    # Resolve repository data paths independently from the caller's working directory.
    root = Path(__file__).resolve().parents[1]
    gguf = args.gguf.expanduser().resolve()
    executable = args.llama_server.expanduser().resolve()
    dataset_path = root / "m15/data/tickets.jsonl"
    if not gguf.is_file():
        parser.error(f"GGUF not found: {gguf}")
    if not executable.is_file():
        parser.error(f"llama-server not found: {executable}")
    if args.cache_mib < 0:
        parser.error("--cache-mib must be zero or a positive number")
    tickets = load_tickets(dataset_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args.cache_mib, gguf, executable, tickets, dataset_path.read_bytes(), args.output.resolve(), args.port)


if __name__ == "__main__":
    main()
