"""Paired LLMRouterBench replay with no live API calls."""

import csv
import gzip
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from protocol import MODELS, POOLS, winner


def read_text(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return stream.read()
    return path.read_text()


def evaluate(data_path, rust_path, jev_path, out_dir):
    rows = list(map(json.loads, read_text(data_path).splitlines()))
    rust = json.loads(read_text(rust_path))
    calls = list(map(json.loads, read_text(jev_path).splitlines()))
    jev = {r["id"]: r for r in calls}
    train = [r for r in rows if r["split"] == "train"]
    ids = set(rust)
    assert ids == {r["id"] for r in rows if r["split"] != "train"}
    if len(jev) != len(calls) or set(jev) != ids or len(ids) != 3181:
        raise ValueError(
            f"Need exactly one Jev and Rust result per held-out row. Got {len(jev)} Jev and {len(ids)} Rust IDs."
        )
    assert len({r["id"] for r in rows}) == len(rows)
    test = [r for r in rows if r["id"] in jev]
    assert test and not set(jev).intersection(r["id"] for r in train)
    out_dir.mkdir(exist_ok=True, parents=True)
    n = len(test)
    idx = np.arange(n)
    scores = np.array([r["scores"] for r in test])
    prices = np.array([r["costs"] for r in test])
    fees = np.array([jev[r["id"]]["usd"] for r in test])
    print("coverage", n, "/", len(ids), Counter(r["dataset"] for r in test))
    print("Jev USD", fees.sum())
    summary = []
    intervals = []
    detail = [{k: r[k] for k in ("id", "dataset", "split")} for r in test]

    def measure(pool, scenario, name, s, c, fee=0):
        summary.append(
            {
                "pool": pool,
                "scenario": scenario,
                "policy": name,
                "n": len(s),
                "mean_score": round(float(s.mean()), 6),
                "solver_usd": round(float(c.sum()), 6),
                "router_usd": round(float(np.sum(fee)), 8),
            }
        )

    def write(name, records):
        with (out_dir / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(records)

    for key, size in POOLS.items():
        available = range(size)
        cheap = min(available, key=lambda m: sum(r["costs"][m] for r in train))
        strong = max(available, key=lambda m: sum(r["scores"][m] for r in train))
        ranks = {"Ridge": [], "Jev": []}
        for j, r in enumerate(test):
            k = r["id"]
            a = jev[k][key]
            order = sorted(available, key=lambda m: (m != a["choice"], -a["p"][m], m))
            ranks["Ridge"].append(rust[k][key]["rank"])
            ranks["Jev"].append(order)
            for name in ranks:
                m = ranks[name][-1][0]
                detail[j].update(
                    {
                        key + "_" + name: MODELS[m],
                        key + "_" + name + "_score": r["scores"][m],
                        key + "_" + name + "_usd": r["costs"][m],
                    }
                )
        ranks = {k: np.array(v) for k, v in ranks.items()}
        policies = {name: ranks[name][:, 0] for name in ranks}
        policies.update(
            cheapest=np.full(n, cheap),
            strongest=np.full(n, strong),
            oracle=np.array([winner(r, size) for r in test]),
        )
        print(
            key,
            "median Ridge ms",
            statistics.median(rust[r["id"]][key]["ms"] for r in test),
        )
        for name in ranks:
            # An input-blind lottery between training-set extremes, matched to
            # the observed spend in expectation. This is a retrospective check.
            cost = prices[idx, policies[name]].sum() + (
                fees.sum() if name == "Jev" else 0
            )
            low, high = prices[:, cheap].sum(), prices[:, strong].sum()
            share = (cost - low) / (high - low)
            if 0 <= share <= 1:
                mix = (1 - share) * scores[:, cheap] + share * scores[:, strong]
                measure(
                    key,
                    "same spend",
                    name + " lottery",
                    mix,
                    (1 - share) * prices[:, cheap] + share * prices[:, strong],
                )
                print(key, name, "lottery", round(share, 4), round(mix.mean(), 4))
        for scope in ["all", "test", "ood"] + sorted({r["dataset"] for r in test}):
            mask = np.array([scope in ("all", r["split"], r["dataset"]) for r in test])
            if not mask.any():
                continue
            for name, pick in policies.items():
                measure(
                    key,
                    scope,
                    name,
                    scores[idx, pick][mask],
                    prices[idx, pick][mask],
                    fees[mask] if name == "Jev" else 0,
                )
            measure(
                key,
                scope,
                "random expectation",
                scores[mask, :size].mean(1),
                prices[mask, :size].mean(1),
            )
        # Paired resampling of held-out tasks; fixed policies, not refits.
        delta = scores[idx, policies["Ridge"]] - scores[idx, policies["Jev"]]
        rng = np.random.default_rng(42)
        draws = np.concatenate([rng.choice(delta, (100, n)).mean(1) for _ in range(50)])
        print(
            key,
            "Rust minus Jev, points",
            100 * delta.mean(),
            "95% interval",
            100 * np.quantile(draws, [0.025, 0.975]),
        )
        lo, hi = np.quantile(draws, [0.025, 0.975])
        intervals.append(
            {
                "pool": key,
                "ridge_minus_jev_pp": round(100 * delta.mean(), 3),
                "lower_pp": round(100 * lo, 3),
                "upper_pp": round(100 * hi, 3),
            }
        )
        if key == "multi":
            # Enumerate each possible single-model outage.
            for missing in available:
                for name, order in ranks.items():
                    pick = np.where(order[:, 0] == missing, order[:, 1], order[:, 0])
                    assert not np.any(pick == missing)
                    measure(
                        key,
                        "offline " + MODELS[missing],
                        name,
                        scores[idx, pick],
                        prices[idx, pick],
                        fees if name == "Jev" else 0,
                    )
            budget(test, train, scores, prices, fees, policies, write)
    write("summary.csv", summary)
    write("intervals.csv", intervals)
    write("decisions.csv", detail)
    for r in summary:
        if r["scenario"] in ("all", "ood") or r["scenario"].startswith("offline"):
            print(
                r["pool"],
                r["scenario"],
                r["policy"],
                round(100 * r["mean_score"], 2),
                r["solver_usd"],
            )


def budget(test, train, scores, prices, fees, policies, write):
    # Reserve training-average cheap coverage for the remaining queue. Each
    # router can spend surplus on its preferred model. Never peek at test
    # prices to choose a model. Stop if the next completion would cross the cap.
    avg = np.mean([r["costs"] for r in train], axis=0)
    cheap = int(avg.argmin())
    n = len(test)
    rng = np.random.default_rng(2026)
    orders = [rng.permutation(n).tolist() for _ in range(100)]
    results = []
    for cap in [1, 5, 10, 50]:
        for name in ["Ridge", "Jev", "cheapest", "strongest"]:
            runs = []
            picks = policies[name].tolist()
            extra = fees.tolist() if name == "Jev" else [0] * n
            for order in orders:
                spent = points = completed = 0
                for j, i in enumerate(order):
                    m = picks[i]
                    if cap - spent < (n - j - 1) * avg[cheap] + avg[m] + extra[i]:
                        m = cheap
                    cost = prices[i, m] + extra[i]
                    if spent + cost > cap:
                        break
                    spent += cost
                    completed += 1
                    points += scores[i, m]
                assert spent <= cap
                runs.append([spent, completed, points])
            usd, count, pts = np.mean(runs, axis=0)
            results.append(
                {
                    "cap": cap,
                    "policy": name,
                    "mean_usd": round(usd, 5),
                    "mean_completed": round(count, 2),
                    "mean_points": round(pts, 2),
                }
            )
            print(cap, name, round(count, 1), round(pts, 1), round(usd, 4))
    write("budgets.csv", results)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        cache = Path(__file__).resolve().parent / "cache"
        evaluate(
            cache / "outcomes.jsonl.gz",
            cache / "rust.json.gz",
            cache / "jev.jsonl.gz",
            Path("work/replay"),
        )
    elif len(sys.argv) == 5:
        evaluate(*map(Path, sys.argv[1:]))
    else:
        sys.exit("Usage: evaluate.py [data.jsonl rust.json jev.jsonl output_directory]")
