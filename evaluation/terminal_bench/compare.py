"""Replay Terminal-Bench 2.0 routing on published results. No paid API calls."""

import argparse
import csv
import hashlib
import json
import random
import statistics
import tarfile
from pathlib import Path
from urllib.request import urlopen

from rust_batch import route_prompts

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

REV = "2fd12b88aafdd04a52c298e3940bcb189f9766d6"
URL = f"https://codeload.github.com/harbor-framework/terminal-bench-2/tar.gz/{REV}"


def instructions(path):
    # Only read task statements, never extract or run benchmark files.
    with (
        path.open("rb") if path else urlopen(URL, timeout=60) as stream,
        tarfile.open(fileobj=stream, mode="r|gz") as archive,
    ):
        return {
            Path(m.name).parent.name: archive.extractfile(m).read()
            for m in archive
            if m.isfile() and m.name.endswith("/instruction.md")
        }


def cross_validate(prompts, labels, seed):
    ids = sorted(prompts)
    random.Random(seed).shuffle(ids)
    predictions = {}
    for fold in range(5):
        test = ids[fold::5]
        training = {r: [] for r in ["deepseek", "opus"]}
        for key in ids:
            if key not in test:
                training[labels[key]].append(prompts[key])
        results = route_prompts(
            ROOT / "router/target/release/ir3de-router",
            training,
            0.01,
            [{"prompt": prompts[k]} for k in test],
        )
        for k, result in zip(test, results, strict=True):
            predictions[k] = (result["route"], fold, result["routing_ms"])
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="local copy of pinned task tarball"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "evaluation/results/terminal_bench.csv"
    )
    args = parser.parse_args()
    raw = instructions(args.archive)
    records = [
        json.loads(line)
        for line in (HERE / "observations.jsonl").read_text().splitlines()
    ]
    rows = {r["id"]: r for r in records}
    if len(records) != 89 or len(rows) != 89 or rows.keys() != raw.keys():
        raise ValueError("Expected 89 unique matched tasks")
    for k, r in rows.items():
        if hashlib.sha256(raw[k]).hexdigest() != r["sha256"]:
            raise ValueError(f"Task changed: {k}")
    truth = {
        k: "opus" if r["opus"] > r["deepseek"] else "deepseek" for k, r in rows.items()
    }
    pred = cross_validate({k: v.decode() for k, v in raw.items()}, truth, args.seed)
    rust = {k for k, p in pred.items() if p[0] == "opus"}
    n = len(rows)
    winners = {k for k in rows if truth[k] == "opus"}
    print("Router                    Opus   Label matches    Passes / trials")

    def report(name, chosen):
        passes = sum(r["opus" if k in chosen else "deepseek"] for k, r in rows.items())
        correct = n - len(chosen ^ winners)
        print(
            f"{name:24} {len(chosen):3}     {correct:2}/{n}          {passes}/{5 * n} ({passes / (5 * n):.1%})"
        )

    report("Always DeepSeek", set())
    report("Always Opus", set(rows))
    report("Rust ridge", rust)
    variants = ["jev", "reverse"]
    # The eight-shot calls were made against seed 42's training folds only.
    if args.seed == 42:
        variants.append("examples")
        for line in (HERE / "examples.jsonl").read_text().splitlines():
            call = json.loads(line)
            k = call["id"]
            ids = call["examples"]
            if (
                len(set(ids)) != 8
                or any(pred[i][1] == pred[k][1] for i in ids)
                or len(set(ids) & winners) != 4
            ):
                raise ValueError(f"Invalid example set for {k}")
            rows[k]["examples"] = call
    for order in variants:
        report(
            order + " direct",
            {k for k, r in rows.items() if r[order]["choice"] == "opus"},
        )
        # Break rounded probability ties independently of observed rewards.
        ranked = sorted(
            rows, key=lambda k: (-rows[k][order]["opus"], rows[k]["sha256"])
        )
        chosen = set(ranked[: len(rust)])
        report(order + " matched", chosen)
        # Resample tasks, keeping the five trials and the two decisions together.
        deltas = [
            (int(k in rust) - int(k in chosen)) * (r["opus"] - r["deepseek"])
            for k, r in sorted(rows.items())
        ]
        rng = random.Random(42)
        samples = sorted(
            100 * sum(rng.choices(deltas, k=n)) / (5 * n) for _ in range(10000)
        )
        print(
            f"  Rust minus {order}, fixed predictions, 95% task bootstrap: "
            f"{samples[250]:+.1f} to {samples[9749]:+.1f} pp"
        )
        for k, r in rows.items():
            r[order + "_matched"] = "opus" if k in chosen else "deepseek"
    report("Best observed per task", winners)
    random_passes = sum(
        r["deepseek"] + len(rust) / n * (r["opus"] - r["deepseek"])
        for r in rows.values()
    )
    print(f"Random at same budget (expectation): {random_passes / (5 * n):.2%}")
    print(
        f"Median Rust scoring: {statistics.median(p[2] for p in pred.values()):.3f} ms"
    )
    for order in variants:
        calls = [r[order] for r in rows.values()]
        print(
            order,
            "USD",
            round(sum(c["usd"] for c in calls), 9),
            "median round trip ms",
            statistics.median(c["ms"] for c in calls if c["ms"] is not None),
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["task", "deepseek_passes", "opus_passes", "label", "fold", "rust"]
            + [v + suffix for v in variants for suffix in ("", "_p_opus", "_matched")]
        )
        for k, r in sorted(rows.items()):
            writer.writerow(
                [k, r["deepseek"], r["opus"], truth[k], pred[k][1], pred[k][0]]
                + [
                    x
                    for v in variants
                    for x in (r[v]["choice"], r[v]["opus"], r[v + "_matched"])
                ]
            )


if __name__ == "__main__":
    main()
