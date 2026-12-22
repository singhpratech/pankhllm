# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

## Commands

```bash
cargo test                                             # everything; no network, no API keys
cargo test --test adversarial                          # end-to-end suite only
cargo test --test adversarial planner_fails_open       # one test, by name substring
cargo test --lib slots::                               # unit tests of one module
cargo clippy --all-targets -- -D warnings              # what CI enforces (warnings fail)

# Router-overhead benchmark (ignored by default)
cargo test --release --test adversarial bench_ -- --ignored --nocapture
```

Offline CLI checks that call no model (`--config` defaults to `pankhllm.yaml`):

```bash
cargo run -- check                                     # validate config, list models and prompts
cargo run -- route "Why did the migration fail?"       # explain a routing decision
cargo run -- --config evals/pharma.yaml eval evals/pharma-10k.jsonl              # intent/tier accuracy
cargo run -- --config evals/pharma-kpi/router.yaml decide-eval <labelled.jsonl>  # decision-model precision
cargo run -- savings <log.jsonl> --html report.html                              # replay a log: calls the LLM was not needed for
```

## Architecture

One binary: an OpenAI-compatible gateway that tries to answer each request by the cheapest "lane"
that can prove its answer, and falls through to an LLM cascade otherwise. **Every lane fails open**:
a lane returns `None` when unsure, and the request continues untouched. Preserve this when changing
a lane; an executor error, bad plan or slow decision engine must never fail a request.

### Request path

`server.rs` converts both surfaces (`/v1/chat/completions` and `/v1/responses`) into one
`RouteRequest` (`types.rs`). Routing hints arrive in the `pankhllm` body field or `X-Pankh-*` headers.
`Router` in `router.rs` does the rest:

1. `apply_prompt_meta` merges skill front matter into the request (request values win).
2. `decide` is pure: signals and config in, ordered candidate models and reasons out. No network.
   It backs `/v1/route`, `route` and `eval`.
3. Lanes, in order: rule tool call / rule after-result / speculative template, learned route
   (`learn.rs`), decision model for tool selection, cache (`cache.rs`), planner (`planner.rs`).
4. `complete_uncached` / `stream_uncached`: the model cascade with hedging, timeouts and cooldowns.

The lane sequence is written out **twice**, in `complete_traced` and `stream_traced`. A lane change
must be made in both. They already differ: single-flight and answer-quality escalation exist only on
the non-streaming path, and streaming can only fall back before the first token.

### Decisions: structure first, then the model

Inside the planner lane: learned plan for the shape, then the native model, then one LLM planner call.
The native model (`native.rs`, hashed-feature logistic regression) never sees raw entities. It works on
the question's *shape* (`learn::abstract_question` replaces codes, dates, numbers and quoted text with
placeholders). It also never chooses freely: `slots.rs` first computes which operations the question
fills exactly, and the model picks only among those plus `UNSUPPORTED`. Low confidence or unfamiliar
wording goes to the LLM planner. Two candidates for a slot is a fallback, never a guess, and so is a
phrase the operation has no parameter for (`slots::unused_phrase`).

The router never builds queries. Validated plans are POSTed to a caller-owned HTTP executor, with
reference helpers in `sdks/{python,typescript,csharp,go}`.

### Learning loop

LLM planner decisions, clean tool calls and explicit skill choices are recorded as label rows in the
SQLite trace store (`store.rs`, non-blocking; traces are dropped when the queue is full). `pankhllm mine
--apply` (`miner.rs`) retrains the plan, tool and skill models, learns and quarantines routes, and
writes tuning. A running server reloads models every 5 minutes or on `POST /v1/decisions/reload`;
miner tuning is applied only at startup, with `heal.autotune`.

At load, a model comes from the store or `decisions.models_file`, whichever was trained later. With
neither, plan and skill models are seeded from catalog and skill `examples:`.

### Savings report

`savings.rs` replays a log through `Router::replay_decision`, which calls the live lane functions, and
compares each decision with the logged reply. It must stay faithful to production: teach the router only
from calls it passed on, never offer only the tool that was called (that leaks the answer), and count a
call as saved only on an identical outcome. A new lane belongs in `replay_decision` too.

### Safety properties the code relies on

- Learned routes are scoped by prompt, `cache_key`, tags and offered tool set (`route_scope`), and a
  route is learned only after a clean tool result. Code, SQL and query strings are never learned, nor is a
  date the question does not state ("last month" would go stale).
- Answer templates containing a literal code, date, number or known entity are rejected, since they
  would replay one user's data to another (`template_is_clean`).
- With `cache.scope: question_only` and `require_cache_key`, requests without a `cache_key` skip the
  cache (`cache_allowed`).
- Label rows store only the question's shape, never its text.

## Tests

`tests/adversarial.rs` drives the real axum app against a mock upstream whose behaviour is selected by
the **upstream model name** (`"slow"`, `"error500"`, `"hedge"`, `"planner-model"`, ...). To simulate a
new failure, add an arm to `mock_reply`, then build a config with the `config(...)` or `planner_cfg(...)`
helper. Mock executor and decision-engine servers are in the same file.

## Gotchas

- Config structs do not reject unknown YAML keys, so a misspelled option is silently ignored.
- `.claude/skills/pankhllm-train/SKILL.md` and `.agents/skills/pankhllm-train/SKILL.md` must stay
  byte-identical; a test enforces it.
- Releases are triggered by a `v*` tag, which must equal the version in `Cargo.toml`. Every package
  shares that version, so bump them together: `sdks/{rust,python,typescript,ruby,csharp}` and
  `packaging/{npm,nuget,python-server}`, including the `@pankhllm/*` dependency pins in
  `packaging/npm/pankhllm/package.json`.
- `demo/` compiles `native.rs`, `slots.rs` and `learn.rs` to WebAssembly for the website and repeats the
  steps of `Router::engine_plan`. After changing any of them, run `demo/build.sh`; it fails if they disagree.
- README artwork in `site/readme/` is generated by `build.py` from benchmark numbers at the top of that
  file; the full lane, option and endpoint reference lives in `docs/REFERENCE.md`.
- Measured numbers in the README come from recorded runs in `docs/BENCHMARK-DECISIONS.md` and
  `docs/JOURNAL.md`; do not change one without a run behind it.
