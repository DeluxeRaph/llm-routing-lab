"""Fit the repository's Rust router and return its full preference order."""

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from protocol import MODELS, POOLS, winner

BINARY = Path(__file__).resolve().parents[2] / "router/target/release/ir3de-router"
TOKEN = re.compile(r"[a-z]+|\d+|[=+*/]")


def fit(rows):
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] != "train"]
    # The Rust router materializes a dense vocabulary-squared matrix.
    # Bound it by selecting features on training data alone.
    features = [set(TOKEN.findall(r["prompt"].lower())) for r in train]
    freq = Counter(t for doc in features for t in doc)
    vocab = set(sorted(freq, key=lambda t: (-freq[t], t))[:1024])
    prompts = [" ".join(sorted(doc & vocab)) for doc in features]
    result = {r["id"]: {} for r in test}
    for name, n in POOLS.items():
        training = [[m, []] for m in MODELS[:n]]
        for row, text in zip(train, prompts, strict=True):
            training[winner(row, n)][1].append(text)
        request = {
            "training": training,
            "ridge": 0.01,
            "ranked": True,
            "prompts": [r["prompt"] for r in test],
        }
        command = [BINARY]
        if "--profile" in sys.argv:
            command = [
                "/usr/bin/time",
                "-l" if sys.platform == "darwin" else "-v",
                BINARY,
            ]
            print("Profiling", name, file=sys.stderr, flush=True)
        run = subprocess.run(
            command,
            input=json.dumps(request),
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
        for row, answer in zip(test, json.loads(run.stdout), strict=True):
            order = [MODELS.index(m) for m in answer["ranking"]]
            assert (
                sorted(order) == list(range(n)) and answer["route"] == MODELS[order[0]]
            )
            result[row["id"]][name] = {"rank": order, "ms": answer["routing_ms"]}
        print(name, "train label counts:", [len(r[1]) for r in training])
    return result


if __name__ == "__main__":
    rows = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    Path(sys.argv[2]).write_text(json.dumps(fit(rows)))
