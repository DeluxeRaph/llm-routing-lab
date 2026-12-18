# Reproduce the routing tests

These commands assume a shell on macOS or Linux, Python 3.12 and a checkout of this repository. Skip the first two commands if you are already in the repository root. [Rust with Cargo](https://rustup.rs/) is needed only for fitting. The recorded build used rustc 1.94.1 on Apple silicon. GitHub's renderer can show the checked-in [results](evaluation/results) without installing anything.

## 1. Score the recorded decisions locally

```sh
git clone https://github.com/DeluxeRaph/llm-routing-lab.git
cd llm-routing-lab
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluation/llmrouterbench/evaluate.py
python evaluation/llmrouterbench/plot.py work/replay
diff -u evaluation/results/summary.csv work/replay/summary.csv
diff -u evaluation/results/budgets.csv work/replay/budgets.csv
```

The [cache](evaluation/llmrouterbench/cache) contains numerical outcomes, timings, model selections and hashes. No prompt text or API key is needed. Identical CSVs produce no diff output. The plot is at `work/replay/routing.png`. A score of 0.61 means 61% of available points. Some tests give half credit. All budgets are simulated in US dollars.

## 2. Rebuild and train the Rust router

Download [LLMRouterBench](https://huggingface.co/datasets/NPULH/LLMRouterBench) once. The archive is about 1.28 GB. The preparation script checks its SHA-256, reads JSON directly and never runs code from the tasks. Have several GB of free disk space and RAM for downloading, compiling and parsing. The Python data preparation step can require substantially more RAM than the Rust router itself.

```sh
mkdir -p work
cargo test --release --locked --manifest-path router/Cargo.toml
cargo build --release --locked --manifest-path router/Cargo.toml
curl -fL --retry 3 -o work/bench.tar.gz https://huggingface.co/datasets/NPULH/LLMRouterBench/resolve/b95870f9e60c589e82f7972c91ffa8de9ca89f85/bench-release.tar.gz
python evaluation/llmrouterbench/prepare.py work/bench.tar.gz work/data.jsonl
python evaluation/llmrouterbench/local.py work/data.jsonl work/rust.json
python evaluation/llmrouterbench/evaluate.py work/data.jsonl work/rust.json evaluation/llmrouterbench/cache/jev.jsonl.gz work/refit
diff -u evaluation/results/decisions.csv work/refit/decisions.csv
```

To measure each Rust process, append `--profile` to the local.py command. It invokes `/usr/bin/time -l` on macOS or GNU time with `-v` on Linux. Timings depend on the host. Training, input parsing and output are included in the process measurements. The per-request Rust timing measures prediction and ranking only. The dense training matrix grows quickly with vocabulary size. The 1,024-token limit is specific to this experiment.

The [Rust program](router/src/main.rs) takes JSON on standard input. A minimal example independent of the datasets follows.

```sh
echo '{"training":[["math",["calculate sum","solve equation"]],["writing",["rewrite paragraph","edit essay"]]],"ridge":0.01,"prompts":["solve equation"],"ranked":true}' | router/target/release/ir3de-router
```

It returns a route, timing and optional preference order. This interface fits once per invocation. Send batches to amortize fitting.

## 3. Replay the Harbor experiment

After building the Rust executable, run the following command. It downloads the pinned Terminal-Bench 2.0 archive (about 40 MB), checks each task hash, fits five times, and scores cached Jev choices against the published trials. It does not start containers or pay for new completions.

```sh
python evaluation/terminal_bench/compare.py --out work/terminal_bench.csv
diff -u evaluation/results/terminal_bench.csv work/terminal_bench.csv
```

See [the original protocol, question text and trial files](evaluation/terminal_bench/README.md) for details. The exact eight-example variant applies to seed 42. Change the seed with `--seed 0` to check split sensitivity for the zero-example variant. Cached Jev calls cover the earlier experiment, including its reversed order control.

## 4. Optional paid Jev run

You can replace the LLMRouterBench cached decisions using the [OpenRouter Decisions API](https://openrouter.ai/docs/guides/features/decisions). The original experiment used OpenRouter MCP's send-decision tool. This client sends the same [state and questions](evaluation/llmrouterbench/protocol.py) over HTTPS. It submits a target prompt and five training examples. Configure a dedicated, limited OpenRouter key in the environment as `OPENROUTER_API_KEY`. Keep credentials and generated data outside version control.

```sh
python evaluation/llmrouterbench/collect.py work/data.jsonl work/live.jsonl --limit 1 --spend 0.01
```

Inspect the fee after the single-call check. To complete the run, use the same output file and a limit you are willing to spend. Here is an example with a 50-cent stopping threshold.

```sh
python evaluation/llmrouterbench/collect.py work/data.jsonl work/live.jsonl --limit 3181 --spend 0.50
python evaluation/llmrouterbench/evaluate.py work/data.jsonl work/rust.json work/live.jsonl work/live
```

The threshold checks cumulative reported fees before starting the next call. A final call or lost response can exceed it. A provider-side key cap is the billing control. The client resumes by skipping saved task hashes. Use a new output path if the prompt template, data or model changes. Scores require complete coverage. A fresh run may differ due to provider updates, rounding or sampling.

## Interpreting the files

- [Summary](evaluation/results/summary.csv) breaks down solver cost and router cost for each policy. The same combined Jev call answered both the two-model and five-model questions. Each standalone comparison includes the full fee. Do not add these two fees.
- [Decisions](evaluation/results/decisions.csv) gives model selections and recorded solver outcomes by prompt hash. The two-model pool uses the first two positions in [MODELS](evaluation/llmrouterbench/prepare.py). All five-model arrays follow the same list. The gzip cache stores probabilities under `p` and zero-based indices under `choice` or `rank`.
- [Budgets](evaluation/results/budgets.csv) shows mean completed requests, earned points and simulated spend. [Intervals](evaluation/results/intervals.csv) uses paired prompt resampling with fixed decisions, seed 42 and 5,000 replicates. A positive difference favors Ridge. These intervals exclude uncertainty from fitting, future pricing and new solver runs.
