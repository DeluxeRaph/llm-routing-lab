"""Rust batch interface for replaying the Terminal-Bench experiment."""

import json
import subprocess


def route_prompts(binary, training, ridge, cases):
    request = {
        "training": list(training.items()),
        "ridge": ridge,
        "prompts": [case["prompt"] for case in cases],
    }
    result = subprocess.run(
        [str(binary.resolve())],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        check=True,
    )
    decisions = json.loads(result.stdout)
    if len(decisions) != len(cases):
        raise ValueError("Rust router returned the wrong number of decisions")
    return decisions
