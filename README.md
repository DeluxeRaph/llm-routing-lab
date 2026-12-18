# Choosing an LLM for each request

A router decides which language model will answer a request. Imagine an assistant that handles both trivia and code repairs. If a small model can answer a question for a fraction of a cent, sending it to an expensive model buys little. If that same small model breaks a build, the saving may disappear on the first retry.

**Can a local linear classifier compete with a hosted decision model at choosing where to spend?** We compared a Rust implementation of ridge regression inspired by [Gensyn's IR3DE](https://github.com/gensyn-ai/IR3DE) with [TypeSafe's Jev 1.13](https://openrouter.ai/typesafe/jev-1.13). We measured both the quality of the answers they selected and the cost of obtaining those answers.

[Reproduce the study](REPRODUCE.md) · [Sources](SOURCES.md) · [Results](#results) · [Per-task decisions](evaluation/results/decisions.csv) · [Harbor experiment](evaluation/terminal_bench/README.md)

## How the routers work

**Ridge** learns from examples where we already know how several models performed. It turns each prompt into a list of tokens that are present or absent. Each token adds a learned weight to each model's score. The model with the highest score gets the request. A penalty discourages excessively large weights. For instance, seeing “compile” might increase the score for a coding model, but this representation loses word order and ignores unfamiliar tokens.

Our [Rust implementation](router/src/lib.rs) borrows the linear routing idea from [Fanì and Ersoy's IR3DE paper](https://arxiv.org/abs/2606.06098). Gensyn uses representations from a language model to route among domain experts. We use token indicators and route whole prompts to independent models. All Ridge results below refer to this adaptation. They do not measure the original IR3DE checkpoints.

**Jev** is a hosted [structured decision model](https://docs.typesafe.ai/concepts/system-one). We supply a prompt, a list of candidates, examples and a rule for choosing. Jev returns a choice and a probability for each option. A high probability expresses its preference for that option. It does not tell us how likely the chosen model is to pass the task. We called Jev through [OpenRouter](https://openrouter.ai/docs/guides/features/decisions).

### What we asked them to predict

In LLMRouterBench, pick the model with the highest benchmark score. When scores tie, prefer the lower recorded cost. Our separate Terminal-Bench test breaks ties in favor of DeepSeek by convention. A simple example shows why this matters.

| Illustrative task | Model A | Model B | Training label |
|---|---|---|---|
| Both answer correctly | 1 point, $0.001 | 1 point, $0.020 | A |
| Only B passes | 0 points, $0.001 | 1 point, $0.020 | B |
| Neither passes | 0 points, $0.001 | 0 points, $0.020 | A |

The last row matters. Choosing A saves money but earns zero points. Our primary metric is the score of the **answer selected**.

## Two experiments

### LLMRouterBench

We used the [performance and cost data](https://huggingface.co/datasets/NPULH/LLMRouterBench) from [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench). The dataset records answers, scores and historical charges for different models on the same inputs. For each test prompt, both routers made their decisions before our scorer looked up the selected model's result. We paid for Jev decisions. All solver costs below are simulations using those historical charges.

| Test | What changes |
|---|---|
| Two models | Choose between DeepSeek V3-0324 and GPT-5. |
| Five models | Add Gemini 2.5 Flash, Gemini 2.5 Pro and Claude Sonnet 4. |
| Budget | Limit the five-model queue to $1, $5, $10 or $50. Count earned points, including partial credit. |
| Unseen datasets | Reserve GPQA science questions and τ²-Bench tool-use tasks entirely for testing. |
| Unavailable model | Remove one model at a time. If selected, take the router's next available choice. |

**Data split.** The ten datasets contain 12,446 source positions per model. We retained 11,571 distinct prompts with valid scores and positive recorded costs for all five candidates. We matched on the first 4,000 characters of each trimmed input, kept the first valid occurrence per model and removed repeated input hashes. For example, 278 τ²-Bench records reduced to 167 distinct inputs. The character cap affected 137 evaluation prompts. This can omit useful context, especially on repository tasks. Missing prices and duplicate removal can also change the mix of difficulty.

We reserved 365 prompts from the two unseen datasets. “Unseen” refers to this experiment. We cannot rule out prior exposure during model training or related science questions in other datasets. For the other eight, a deterministic hash split assigned 8,390 prompts to training and 2,816 to testing. The main tables combine all 3,181 held-out prompts and weight each equally. SimpleQA and MMLU-Pro account for 1,868 of them. See [scores by dataset](evaluation/results/summary.csv) before applying the average to a different workload.

**Information available.** Both routers saw the same target text, without the target's answers, prices, scores or dataset name. Ridge fitted all 8,390 training labels, using the 1,024 most frequent training tokens and a ridge penalty of 0.01. Jev saw five short training examples, one per five-model winner, shared by both questions in one call. We used [the same instructions](evaluation/llmrouterbench/protocol.py) throughout. This compares two practical configurations with different supervision. Neither the prompt nor the classifier was exhaustively tuned.

### Terminal-Bench through Harbor

We also replayed [89 Terminal-Bench 2.0 tasks](https://github.com/harbor-framework/terminal-bench-2/tree/2fd12b88aafdd04a52c298e3940bcb189f9766d6) using [Harbor's published leaderboard trials](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard). The same Terminus 2 agent had five attempts per task with DeepSeek V3.2 and five with Claude Opus 4.6. We used all 890 recorded outcomes, including errors. Each policy selects 445 of them. We reran routing, not the terminal agents.

This smaller study used five-fold cross-validation and the full training-fold vocabulary. We asked where to spend 42 Opus assignments, matching the count chosen by Ridge. Jev's matched policy ranked its Opus probabilities across the batch. Equal assignment counts do not guarantee equal dollar costs. The [Harbor protocol](evaluation/terminal_bench/README.md) links all three source jobs, the exact question, and order controls.

## What it takes to run

| Resource | Local Rust ridge | Jev via OpenRouter |
|---|---|---|
| Compute | Single CPU process, no GPU or embedding service | HTTPS client and network access. TypeSafe serves the model. |
| Memory | About 175 MiB peak for a batch including fitting and scoring | No local model weights. Provider CPU, GPU and RAM requirements are unknown. |
| Training | Labeled examples and a local fit | Five examples in our request. No local training. |
| Cost | No per-call API fee. Account for machine time, hosting and data collection. | [Listed at $0.042 per million input tokens](https://openrouter.ai/typesafe/jev-1.13) when tested. That is $0.000042 for 1,000 billable input tokens. Examples and instructions count. |
| Data path | Local classification | Target text and examples sent to the service |

We measured the release binary with [macOS process timing](REPRODUCE.md) on an Apple M4 Pro with 12 CPU cores and 48 GiB of RAM. The five-model run took 0.63 seconds of CPU time for fitting and scoring the batch. Peak resident memory was 183,926,784 bytes. The median in-process ranking took about 0.015 ms per prompt. The dense weight matrix itself is only 41,000 bytes (1,025 rows × 5 outputs × 8 bytes). The vocabulary, fitting matrices and batch buffers add memory. Preparation of the 1.28 GB archive runs separately in Python.

For an already-running server, the incremental cost depends on spare capacity. For a dedicated server, divide its monthly price by monthly requests. For example, a hypothetical $5 server handling 100,000 requests costs $0.00005 per routing decision before maintenance. We did not measure VPS throughput or electricity. The downstream solver still costs money in either case.

## Run it yourself

To check the recorded numbers using Python 3.12 without paying for any API calls, start in the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluation/llmrouterbench/evaluate.py
```

Open `work/replay/summary.csv`. The [reproduction guide](REPRODUCE.md) covers refitting, checking the original data, running the Rust CLI, plotting, replaying the Harbor tasks and optionally querying Jev again.

## Results

### Which answers did the routers select?

With five available models, **Jev selected answers scoring 11.18 percentage points higher than Ridge at 7.9 times the simulated total cost**. Jev sent 2,451 of 3,181 requests to GPT-5. Ridge sent 3,077 to DeepSeek or Gemini Flash. This difference in model use explains why the price of a decision tells us so little about the final bill.

![Two cost versus score plots. Jev scores higher in both pools. Ridge sits near the cheapest fixed model.](evaluation/results/routing.png)

| Policy | Two models, score | Total USD | Five models, score | Total USD |
|---|---:|---:|---:|---:|
| Rust Ridge | 44.00% | $10.71 | 44.44% | $12.82 |
| Jev | 58.08% | $108.27 | 55.61% | $101.74 |
| Always cheapest | 43.15% | $4.05 | 43.15% | $4.05 |
| Always strongest | 60.31% | $113.64 | 62.20% | $189.67 |
| Uniform random, expected | 51.73% | $58.84 | 50.61% | $81.74 |
| Best choice in hindsight | 65.11% | $37.68 | 76.19% | $38.66 |

Scores are the share of available points earned across all 3,181 prompts. We picked the cheapest and strongest fixed models on training data. DeepSeek was cheapest in both pools. GPT-5 was strongest in the pair and Gemini Pro in the larger pool. Hindsight uses each prompt's known results, which a live router cannot see.

Totals combine historical solver charges and recorded decision fees, excluding local compute. The 3,181 successful Jev requests reported **$0.16847** in fees, about $0.000053 each. Each request answered both questions. We include the full fee in each standalone comparison and count it once for the study. Retries after timeouts are outside these figures.

The [paired 95% intervals](evaluation/results/intervals.csv) for Jev's score advantage were 12.51 to 15.62 percentage points with two models and 9.59 to 12.73 with five. These estimate variation across prompts for the recorded choices. They do not adjust for cost or training variation.

**Does reading the prompt help at the same spend?** The dashed line mixes the cheapest and strongest fixed models at random. We set the mixing probability after the experiment to match each router's spend in expectation. In the five-model pool, Jev scored 55.61% against 53.17% for its mix. Ridge scored 44.44% against 44.05%. In the two-model pool, both fell below their mixes (59.47% for Jev's and 44.19% for Ridge's). This comparison depends on which fixed models we mix.

### What if the money runs out?

We shuffled the five-model queue 100 times. Each cell shows **mean points earned / mean requests completed**, rounded to whole numbers. Unfinished requests earn zero. A policy that completes more requests can win even if its answers score lower on average.

| Cap | Rust Ridge | Jev | Always DeepSeek | Prefer Gemini Pro |
|---|---:|---:|---:|---:|
| $1 | 343 / 793 | 330 / 761 | 343 / 793 | 343 / 793 |
| $5 | 939 / 2,146 | 785 / 1,785 | 1,373 / 3,181 | 812 / 1,852 |
| $10 | 1,231 / 2,783 | 832 / 1,849 | 1,373 / 3,181 | 842 / 1,884 |
| $50 | 1,414 / 3,181 | 1,229 / 2,408 | 1,373 / 3,181 | 1,090 / 2,166 |

All policies use the same rule. Reserve the training-average DeepSeek cost for each remaining request. If the current fee plus the preferred model's average cost would consume that reserve, use DeepSeek. The simulation charges Jev even when its choice is overridden. It stops before the next recorded charge would exceed the cap. Future decision fees are outside the reserve, and actual prices vary. This is a simulation of one rule, with no guarantee a live queue will stay within budget.

**Always using DeepSeek earned the most points at $5 and $10.** It finished the queue for $4.05. Ridge earned the most at $50 and spent only $12.82. Under this rule Ridge earned more total points than Jev at all four caps. See [unrounded results and spending](evaluation/results/budgets.csv).

### What changed on unfamiliar tasks or during an outage?

On the 365 withheld GPQA and τ²-Bench prompts, the five-model score was **66.30% for Jev and 38.90% for Ridge**. Always using Gemini Pro earned 67.67%. In the two-model test Jev scored 69.04% and Ridge 37.53%.

For each simulated outage we removed one candidate and used the next available model from each saved ranking. Jev's explicit choice comes first, followed by alternatives in descending probability, with ties broken by list order. We made no new calls.

| Unavailable model | Ridge score | Jev score |
|---|---:|---:|
| DeepSeek V3-0324 | 51.23% | 60.58% |
| GPT-5 | 43.93% | 44.07% |
| Gemini 2.5 Flash | 45.30% | 55.61% |
| Gemini 2.5 Pro | 44.23% | 55.45% |
| Claude Sonnet 4 | 44.39% | 55.60% |

Losing GPT-5 reduced Jev's advantage to 0.14 percentage points. Removing DeepSeek increased both scores and raised spending. The [full breakdown](evaluation/results/summary.csv) includes costs for each outage and scores by dataset.

### What happened on Harbor's Terminal-Bench tasks?

| Policy with 42 Opus assignments | Passes from 445 trials | Pass rate |
|---|---:|---:|
| Rust Ridge | 240 | 53.9% |
| Jev with eight examples | 231 | 51.9% |
| Jev without examples | 205 | 46.1% |

The nine-pass difference between Ridge and eight-example Jev is **inconclusive**. The 95% interval for Ridge's lead spans −3.6 to +7.6 percentage points across 89 tasks. Jev's three variants, including a choice-order check, reported $0.01432 in decision fees. See [Harbor jobs and controls](evaluation/terminal_bench/README.md) and [task-level results](evaluation/results/terminal_bench.csv).

For a new workload, start with the cheapest fixed model, measure how often a stronger model fixes its errors, and test a router under the actual spending limit. In this replay, answering every request well and earning the most points on a limited budget led to different choices.
