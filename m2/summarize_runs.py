"""Summarize the three warm runs from the manual M2 lab."""

import argparse
import json
import statistics
from pathlib import Path


def main():
    # Accept the directory that holds the JSON responses from the manual requests.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="results directory from step 1")
    folder = parser.parse_args().folder
    for runtime in ("ollama", "llama-cpp"):
        print(runtime)
        speeds = []
        # Read the three warm requests. Run 0 loaded and warmed up the model.
        for run in (1, 2, 3):
            path = folder / f"{runtime}-{run}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            if runtime == "ollama":
                # prompt_eval_count is the number of prompt tokens evaluated.
                # eval_count is the number of output tokens generated.
                prompt_tokens = data["prompt_eval_count"]
                output_tokens = data["eval_count"]
                # Convert Ollama's nanosecond durations to milliseconds for display.
                prompt_ms = data.get("prompt_eval_duration", 0) / 1_000_000
                decode_ms = data["eval_duration"] / 1_000_000
                # Multiply tokens per millisecond by 1,000 to get tokens per second.
                speed = output_tokens * 1_000 / decode_ms if decode_ms > 0 else None
            else:
                # The compatible chat response reports token counts in usage.
                # Native llama.cpp timing already uses milliseconds and tokens per second.
                usage = data["usage"]
                prompt_tokens = usage["prompt_tokens"]
                output_tokens = usage["completion_tokens"]
                timings = data.get("timings") or {}
                prompt_ms = timings.get("prompt_ms")
                decode_ms = timings.get("predicted_ms")
                speed = timings.get("predicted_per_second")

            print(f"  Run {run}: {prompt_tokens} prompt tokens, {output_tokens} output tokens")
            # Some chat responses omit native timing. Keep token counts visible
            # and leave that run out of the list of measured speeds.
            if speed is None:
                print("    Decode timing unavailable")
                continue
            speeds.append(speed)
            prompt_time = f"{prompt_ms:.2f} ms" if prompt_ms is not None else "unavailable"
            decode_time = f"{decode_ms:.2f} ms" if decode_ms is not None else "unavailable"
            print(f"    Prompt: {prompt_time} | Decode: {decode_time} | {speed:.1f} tokens/s")

        # Report the median only when all three warm runs have recorded decode speeds.
        if len(speeds) == 3:
            print(f"  Median decode speed: {statistics.median(speeds):.1f} tokens/s")
        else:
            print("  Use the automated GPU run for a complete timing comparison.")


if __name__ == "__main__":
    main()
