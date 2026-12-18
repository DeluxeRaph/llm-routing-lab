"""Optional paid run via OpenRouter Decisions. Writes a new, resumable file."""

import argparse
import json
import os
import random
import time
from pathlib import Path
from urllib.request import Request, urlopen

from protocol import MODELS, POOLS, make_examples, request


def classify(row, examples, key):
    payload = request(row["prompt"], examples)
    req = Request(
        "https://openrouter.ai/api/v1/decisions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    with urlopen(req, timeout=60) as response:
        result = json.load(response)
    usage = result["usage"]
    output = {
        "id": row["id"],
        "model": result["model"],
        "usd": usage["cost"],
        "tokens": usage["input_tokens"],
    }
    for name, n in POOLS.items():
        answer = result["answers"][name]
        choice = MODELS[:n].index(answer["choice"])
        output[name] = {
            "choice": choice,
            "p": [answer["probabilities"][m] for m in MODELS[:n]],
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--limit", type=int, default=1, help="Maximum new calls in this run"
    )
    parser.add_argument(
        "--spend",
        type=float,
        required=True,
        help="Stop after this many cumulative reported USD",
    )
    args = parser.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.error("Set OPENROUTER_API_KEY in your environment")
    rows = list(map(json.loads, args.data.read_text().splitlines()))
    examples = make_examples([r for r in rows if r["split"] == "train"])
    previous = (
        list(map(json.loads, args.out.read_text().splitlines()))
        if args.out.exists()
        else []
    )
    done = {r["id"] for r in previous}
    total = sum(r["usd"] for r in previous)
    queue = [r for r in rows if r["split"] != "train" and r["id"] not in done]
    random.Random(42).shuffle(queue)
    with args.out.open("a") as f:
        for _ in range(min(args.limit, len(queue))):
            if total >= args.spend:
                break
            decision = classify(queue.pop(), examples, key)
            print(json.dumps(decision), file=f, flush=True)
            total += decision["usd"]
            time.sleep(0.25)
    print(f"Reported fees so far: ${total:.6f}")


if __name__ == "__main__":
    main()
