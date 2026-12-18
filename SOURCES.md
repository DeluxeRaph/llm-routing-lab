# Sources and scope

## Routing methods

- Eros Fanì and Oğuzhan Ersoy, [IR3DE: A Linear Router for Large Language Models](https://arxiv.org/abs/2606.06098), 2026. [Upstream implementation and license](https://github.com/gensyn-ai/IR3DE). The Rust code here fits a new classifier on token indicators. No upstream model weights, benchmark numbers or training code are used as our predictions.
- [TypeSafe System One](https://docs.typesafe.ai/concepts/system-one), [Jev 1.13 model and price](https://openrouter.ai/typesafe/jev-1.13), [OpenRouter Decisions](https://openrouter.ai/docs/guides/features/decisions). The main run requested `typesafe/jev-1.13`. The responses identified `typesafe/jev-1.13-20260917`. The pinned observations preserve the reported USD fee on each returned decision request.

## LLMRouterBench

[Paper](https://arxiv.org/abs/2601.07206) · [Benchmark repository](https://github.com/ynulihao/LLMRouterBench) · [Archive and license](https://huggingface.co/datasets/NPULH/LLMRouterBench/tree/b95870f9e60c589e82f7972c91ffa8de9ca89f85)

The public numeric cache contains derived selections and the historical score and cost fields needed for the comparison. We omit the task texts, reference answers and solver outputs. Data from third-party benchmarks remains subject to its original terms. The following license applies to the original LLMRouterBench contributions.

```text
MIT License

Copyright (c) 2025-2026 LLMRouterBench contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Scope: This license applies to the original code and benchmark data
contributions of LLMRouterBench, to the extent of the contributors' rights.
Third-party datasets, code, and other incorporated materials retain their
original licenses.
```

## Harbor and Terminal-Bench

[Terminal-Bench 2.0](https://www.tbench.ai/leaderboard/terminal-bench/2.0) · [Harbor framework](https://github.com/harbor-framework/harbor) · [Leaderboard data](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard) · [Apache 2.0 license](https://www.apache.org/licenses/LICENSE-2.0)

We derived per-task pass counts from the Terminus 2 jobs linked in the [experiment notes](evaluation/terminal_bench/README.md). Each five-attempt result is summarized here. The published agent runs are the work of the respective submitting teams.
