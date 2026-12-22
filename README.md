<a href="https://singhpratech.github.io/pankhllm/"><img src="site/readme/wing.svg" alt="pankhllm: the LLM gateway that learns to skip the LLM" width="100%"></a>

*Pankh* is Hindi for wing. This one has 2,000 marks, one for each question in a benchmark pankhllm
had never seen. For the 1,219 bright ones it picked the right operation with no LLM call, every time.

[![ci](https://github.com/singhpratech/pankhllm/actions/workflows/ci.yml/badge.svg)](https://github.com/singhpratech/pankhllm/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/pankhllm?color=1c2fc2)](https://crates.io/crates/pankhllm)
[![PyPI](https://img.shields.io/pypi/v/pankhllm-server?color=1c2fc2)](https://pypi.org/project/pankhllm-server/)
[![npm](https://img.shields.io/npm/v/pankhllm?color=1c2fc2)](https://www.npmjs.com/package/pankhllm)
[![NuGet](https://img.shields.io/nuget/v/Pankhllm.Server?color=1c2fc2)](https://www.nuget.org/packages/Pankhllm.Server)
[![License: MIT](https://img.shields.io/badge/license-MIT-1c2fc2)](LICENSE)

Agents pay a large model, seconds at a time, to make the same small decisions: which tool, which
report, which parameters. pankhllm sits where your app calls its LLM and learns those decisions from
the traffic. Once it has seen a decision enough to prove it, it makes that decision itself on a CPU.
Everything else goes to the LLM you already use.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="site/readme/race-dark.svg">
  <img src="site/readme/race-light.svg" alt="Bars drawn to scale: an LLM decides in 1,743 ms, pankhllm in 4 ms" width="100%">
</picture>

<sub>Drawn to scale. Median time to answer the same 14 held-out questions, all correct both ways. The LLM is a local 12B model.</sub>

[Try the real model in your browser](https://singhpratech.github.io/pankhllm/#try) &nbsp; [Launch article](https://theaivibe.org/blog/pankhllm-llm-gateway-learns-to-skip-the-llm) &nbsp; [Reference](docs/REFERENCE.md) &nbsp; [Train it in Colab](https://colab.research.google.com/github/singhpratech/pankhllm/blob/main/notebooks/train_pankhllm.ipynb)

## Start in two minutes

**1. Save this as `pankhllm.yaml`.** It uses OpenAI; [other providers](docs/REFERENCE.md#routing-the-calls-that-remain) take the same shape.

```yaml
providers:
  openai: { kind: openai, api_key_env: OPENAI_API_KEY }

models:
  - { name: gpt-5, provider: openai, model: gpt-5, tier: balanced, context_window: 400000 }

store: { path: ./state/pankhllm.db }

routing:
  learned_routes: { enabled: true, persist_path: ./state/routes.json }

server: { api_keys_env: PANKH_API_KEYS }
```

**2. Run it.**

```sh
export OPENAI_API_KEY=...            # your LLM provider's key
export PANKH_API_KEYS=pick-a-secret  # the key your app will send to pankhllm
npx pankhllm serve
```

**3. Change two things in your app:** the base URL and the model name.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:4000/v1", api_key="pick-a-secret")
client.chat.completions.create(model="auto", messages=messages, tools=tools)
```

`model="auto"` is what lets pankhllm answer. If you name a model, the call always goes to that model.

After two clean tool calls for the same kind of question, it answers the next one itself, with the
new order number, date or region filled in. The `pankhllm.model` field in each response says who
answered: `learned-route`, or the name of your model.

## See what you would save first

Point it at logs you already have. It calls no model, sends nothing and needs no config.

```sh
pankhllm savings app.jsonl --html report.html
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="site/readme/report-dark.png">
  <img src="site/readme/report-light.png" alt="Sample savings report showing calls not needed, cost, tokens and waiting time saved, and a learning curve" width="100%">
</picture>

<sub>A sample report. The shop and its log are invented, so read the layout, not the numbers.</sub>

A call counts as saved only when pankhllm's decision is identical to what your LLM returned. The
report also lists which tools are safe to switch on, and the config to do it. It reads
request/response JSONL, LiteLLM's log format and CSV: [docs/SAVINGS.md](docs/SAVINGS.md).

> [!NOTE]
> `savings` needs 0.1.2 or newer, which is on npm and PyPI. With cargo, install it with
> `cargo install --git https://github.com/singhpratech/pankhllm`.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="site/readme/flow-dark.svg">
  <img src="site/readme/flow-light.svg" alt="Requests from your app reach pankhllm. In the benchmark 61% were answered with no LLM and 39% went to the LLM, whose clean decisions teach pankhllm" width="100%">
</picture>

<sub>Stream widths are the same 2,000-question benchmark. Your share depends on how often your questions repeat.</sub>

Each request takes the first of these that can prove its answer. When one is unsure, it steps aside
and the request carries on untouched.

| In order | Answers when | LLM calls |
|---|---|---|
| **Rule** | you pinned the pattern yourself | 0 |
| **Learned route** | it has seen this kind of question before, with other names, codes or dates | 0 |
| **Decision model** | its own small model is confident about the operation, tool or skill | 0 |
| **Cache** | the same question was asked, for the same tenant and data version | 0 |
| **Planner** | the question fits an operation in your catalog | 1, small |
| **Your LLM** | the question needs explanation, judgement or writing | as needed |

`pankhllm mine --apply`, run nightly, retrains the decision model from the day's clean decisions in
about a second and drops any route that started failing.

It is not an LLM and does not replace yours. For the calls that remain it adds
[routing, hedging, budgets and fallbacks](docs/REFERENCE.md#routing-the-calls-that-remain).

## Fits what you already run

**Already on LiteLLM or another gateway?** Keep it, and put pankhllm in front. Your keys, providers
and spend tracking stay where they are.

```yaml
providers:
  gateway: { kind: openai, base_url: "http://localhost:4001/v1", api_key_env: GATEWAY_KEY }
```

**Agent frameworks.** LangChain, Semantic Kernel, Microsoft Agent Framework, the Vercel AI SDK and
anything else that speaks OpenAI's Chat Completions or Responses API.

**Models.** OpenAI, Anthropic, Azure OpenAI, and any OpenAI-compatible server such as Ollama or vLLM.

It suits agents that hear the same kinds of questions all day: order and ticket lookups, KPI
reporting, account questions, operations bots. It does little for open-ended chat or creative
writing, where few questions repeat.

## Install

| | Router | Client library |
|---|---|---|
| **npm** | `npx pankhllm serve` | `npm install @pankhllm/client` |
| **pip** | `pip install pankhllm-server` | `pip install pankhllm` |
| **Cargo** | `cargo install pankhllm` | [`sdks/rust`](sdks/rust) |
| **.NET** | `dotnet add package Pankhllm.Server` | `dotnet add package Pankhllm` |
| **Go** | | `go get github.com/singhpratech/pankhllm/sdks/go` |
| **Docker** | `docker build -t pankhllm .` | |

The client libraries are optional; your language's OpenAI client works as it is. There are also thin
clients for [Java](sdks/java), [Ruby](sdks/ruby), [PHP](sdks/php), [C](sdks/c), [C++](sdks/cpp) and
[the shell](sdks/curl).

## Teach it your domain

Learned routes build up from live traffic with no work from you. To start ahead, hand over your skill files,
prompts and logs, and pick a teacher: Claude, OpenAI, Azure OpenAI or a local Ollama model.

```sh
python3 notebooks/run_trainer.py --skills ./skills --prompts agent.yaml --logs app.jsonl --teacher ollama
```

You get a ready-to-run bundle. In Claude Code or Codex, say "train pankhllm on these files" and the
bundled skill does it. Details: [docs/TRAINING.md](docs/TRAINING.md).

## What we measured

| | Decided with no LLM | Of those, right operation |
|---|---|---|
| 2,000 questions from held-out templates | 61.0% | 100% |
| 82 questions written by another model | 67.1% | 100% |
| 184 more, from a second run of that model | 60.3% | 96.4% |

Plan around the last row: phrasing it has never met costs some accuracy. All
three use a fictional pharma reporting catalog. We have no production numbers to publish yet, so
[measure it on yours](docs/REFERENCE.md#measuring-it-on-your-own-traffic).

| Speed and size | |
|---|---|
| One decision, on a CPU | 0.2 ms |
| All decision models together | 262 KB |
| Training on 20,000 questions | about 1 second, one CPU core |
| Server | 11 MB binary, 17 MB of memory idle, 1,753 requests a second on a laptop |

How each number was measured: [docs/BENCHMARK-DECISIONS.md](docs/BENCHMARK-DECISIONS.md),
[docs/TRAINING.md](docs/TRAINING.md#resource-needs).

## Before production

- **Set `PANKH_API_KEYS`.** Without `server.api_keys_env`, the server accepts anyone who can reach it, and it listens on all interfaces by default.
- **Serving several customers?** Send a `cache_key` per tenant and data version, so nothing learned or cached crosses between them.
- **Keep actions with the LLM.** List the read-only tools in `learned_routes.allow_tools`, so that cancelling or paying is never answered from memory.
- **Try Anthropic and Azure for real first.** Those two adapters are tested against mocks, not yet against the live services.
- **Running several instances?** Each one learns on its own for now.

More in [docs/PRODUCTION.md](docs/PRODUCTION.md) and [docs/DEPLOY.md](docs/DEPLOY.md).

## Documentation

| Read | For |
|---|---|
| [Reference](docs/REFERENCE.md) | every lane, option and endpoint |
| [Savings report](docs/SAVINGS.md) | log formats, what counts, how to read it |
| [Agent recipe](docs/RECIPE-AGENTS.md) | a tool-using agent behind pankhllm, step by step |
| [Training](docs/TRAINING.md) | skills, prompts, logs and teachers |
| [Benchmarks](docs/BENCHMARK-DECISIONS.md) | every number, and where it is weaker |
| [Production](docs/PRODUCTION.md), [Deployment](docs/DEPLOY.md) | latency, known gaps, Linux, Windows, Docker |
| [Evaluation](docs/EVALUATION.md), [Datasets](docs/DATASETS.md) | what the tests check, and public data you can train on |
| [Journal](docs/JOURNAL.md) | each step taken and what it changed |

## Contributing

```sh
cargo test                                   # 128 tests, no network, no API keys
cargo clippy --all-targets -- -D warnings
```

Next on the list: learning shared across instances, a review page for what the nightly run
proposes, and racing the planner against the LLM on borderline questions.

## Credits

The decision models, the slot filler that limits what they may choose, learned routes and the
nightly miner are pankhllm's own. It builds on ideas from others:

- Typed "System 1" decisions come from [Jev](https://www.langchain.com/blog/building-a-harness-with-jev)
  by TypeSafe AI and [Laya](https://github.com/NandhaKishorM/laya) by Convai Innovations (Apache 2.0).
  Either can replace pankhllm's own model with `decisions.engine: external`.
- [LiteLLM](https://github.com/BerriAI/litellm) defined routing across providers. The wire format is OpenAI's.

Product and company names in the examples are fictional.

[Prateek Singh](https://theaivibe.org/about), [pankhllm](https://github.com/singhpratech/pankhllm). [MIT License](LICENSE).
