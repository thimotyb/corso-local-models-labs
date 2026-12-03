"""Send the same prompt to several Ollama models and compare the answers.

Examples:
    python m2/modelfiles/compare_variants.py
    python m2/modelfiles/compare_variants.py --models gemma4:e2b m2-italian \
        --prompt "What is a Modelfile?"
    python m2/modelfiles/compare_variants.py --models m2-deterministic --repeat 3

Only the Python standard library is needed. OLLAMA_BASE_URL selects the server
(default http://localhost:11434).
"""
import argparse
import json
import os
from urllib.request import Request, urlopen

# Build all endpoint URLs from the same server address.
BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
DEFAULT_MODELS = ["gemma4:e2b", "m2-italian", "m2-deterministic", "m2-creative"]
DEFAULT_PROMPT = "Explain in two sentences what a context window is."


def chat(model, prompt):
    # Pass one user message and request one complete JSON response. Generation
    # options such as temperature are inherited from the chosen model alias.
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        # Thinking models (gemma4, qwen3) would otherwise reason before answering.
        "think": False,
    }
    # Encode the body as JSON. Allow time for cold loads on a local CPU.
    request = Request(f"{BASE_URL}/api/chat", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=600) as response:
        return json.load(response)


def main():
    # Accept one or more aliases and a prompt, or use the examples above.
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--repeat", type=int, default=1,
                        help="runs per model, to see whether the output changes")
    args = parser.parse_args()

    print(f"Prompt: {args.prompt}\n")
    # Make independent requests with exactly the same user text. Repeats let
    # you inspect how successive samples vary for a given alias.
    for model in args.models:
        for run in range(1, args.repeat + 1):
            result = chat(model, args.prompt)
            # eval_duration covers decode and is in nanoseconds. Divide by
            # 1e9 to get seconds, then divide generated tokens by that duration.
            tokens = result.get("eval_count", 0)
            seconds = result.get("eval_duration", 0) / 1e9
            speed = f"{tokens / seconds:.1f} tok/s" if seconds else "n/a"
            label = model if args.repeat == 1 else f"{model} (run {run})"
            # Display both the generated text and its native decode throughput.
            print(f"=== {label}  [{tokens} tokens, {speed}]")
            print(result["message"]["content"].strip(), "\n")


if __name__ == "__main__":
    main()
