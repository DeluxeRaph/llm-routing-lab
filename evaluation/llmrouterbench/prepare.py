"""Read the public LLMRouterBench archive without extracting or running any tasks."""

import hashlib
import json
import math
import sys
import tarfile
from collections import Counter, defaultdict

MODELS = [
    "deepseek-v3-0324",
    "gpt-5",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "claude-sonnet-4",
]
DATA = {
    "livecodebench",
    "swe-bench",
    "aime",
    "livemathbench",
    "simpleqa",
    "gpqa",
    "hle",
    "mmlupro",
    "arenahard",
    "tau2",
}
OOD = {"gpqa", "tau2"}
DIGEST = "b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1"


def read_archive(path):
    with open(path, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("Expected the pinned archive, check SHA256")
    with tarfile.open(path) as archive:
        for entry in archive:
            parts = entry.name.split("/")
            if (
                not entry.isfile()
                or not entry.name.endswith(".json")
                or parts[-2] not in MODELS
            ):
                continue
            dataset = parts[1]
            if dataset not in DATA:
                continue
            job = json.load(archive.extractfile(entry))
            if job.get("demo") or job["split"] not in {
                "test",
                "hybrid",
                "v1",
                "test_3000",
                "verified",
            }:
                continue
            model = parts[-2]
            print(dataset, model, job["split"], len(job["records"]), flush=True)
            yield dataset, model, job["records"]


def prepare(path, target):
    groups = defaultdict(dict)
    skipped = Counter()
    for ds, model, batch in read_archive(path):
        for r in batch:
            prompt = r.get("origin_query") or r.get("prompt")
            score, cost = r.get("score"), r.get("cost")
            if (
                not isinstance(prompt, str)
                or not prompt.strip()
                or not isinstance(cost, (int, float))
                or not (0 < cost < math.inf)
                or not isinstance(score, (int, float))
                or not 0 <= score <= 1
            ):
                skipped[ds] += 1
                continue
            digest = hashlib.sha256(prompt.strip()[:4000].encode()).hexdigest()
            group = groups[ds, digest]
            if model not in group:
                group[model] = (score, cost, prompt.strip()[:4000])
    seen = set()
    rows = []
    for ds, digest in sorted(groups, key=lambda pair: (pair[0] not in OOD, pair)):
        group = groups[ds, digest]
        if digest in seen or len(group) != len(MODELS):
            continue
        seen.add(digest)
        split = (
            "ood" if ds in OOD else "test" if int(digest[:8], 16) % 4 == 0 else "train"
        )
        rows.append(
            {
                "id": digest,
                "dataset": ds,
                "split": split,
                "prompt": group[MODELS[0]][2],
                "scores": [group[m][0] for m in MODELS],
                "costs": [group[m][1] for m in MODELS],
            }
        )
    print("invalid records", skipped, "unique inputs", len(groups))
    print(
        "matched",
        len(rows),
        Counter(r["dataset"] for r in rows),
        Counter(r["split"] for r in rows),
    )
    with open(target, "w") as out:
        for r in rows:
            print(json.dumps(r), file=out)


if __name__ == "__main__":
    prepare(*sys.argv[1:])
