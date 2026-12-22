# Reference

Every lane, option and endpoint. New here? Start with the [README](../README.md).

## The lanes

Every agent turns one question into several model hops: load instructions, choose a tool,
write its arguments, read the result, write the answer. pankhllm answers each hop by the
cheapest lane that can prove its answer, and every lane fails open to the next:

| Lane | What answers | Latency | LLM calls |
|---|---|---|---|
| Cache | an identical question, same tenant and data version | ~1 ms | 0 |
| Learned route | a question shape seen before, with new entities or phrasing | ~1 ms + your tool | 0 |
| Rule | a pattern you pinned | ~1 ms + your tool | 0 |
| Decision | pankhllm's own model picks the operation, tool or skill and fills the parameters | 0.2 ms + your tool | 0 |
| Planner | a new question that maps to an operation in your catalog | one small-model call + your executor | 1 |
| Agent | explanation, judgement, open-ended work | the best eligible model, hedged and streamed | as needed |

**It learns from its own traffic.**

1. **Observe.** Every plan the planner makes that executes cleanly, every clean tool call
   and every explicit skill choice is recorded as a label. Only the question's shape is
   kept: codes, dates, numbers and quoted text become placeholders.
2. **Train.** `pankhllm mine --apply` retrains the decision models from those labels, holds
   out a fifth of the shapes, and picks the confidence threshold that meets your target
   precision. It takes about a second on a CPU.
3. **Decide.** At request time the model chooses only among operations the question fills
   exactly, and acts only when it is confident and the wording is familiar. Otherwise the
   question goes to the planner or the agent, exactly as before, and becomes the next label.

## API

pankhllm speaks the OpenAI chat-completions and Responses wire formats. Set `model` to `auto`
(or `auto/fast`, `auto/reasoning`). A configured model name forces that model and skips every lane
that answers without one; any other name is rejected.

```bash
curl localhost:4000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "auto",
  "messages": [{"role": "user", "content": "What is the refund window?"}],
  "pankhllm": {
    "context": [{"text": "Refunds within 30 days ...", "score": 0.91, "source": "policy.md"}],
    "tags": ["private"],
    "max_latency_ms": 8000,
    "prompt": "support-agent"
  }
}'
```

Clients that cannot add body fields send the same hints as headers: `X-Pankh-Tags`,
`X-Pankh-Prompt`, `X-Pankh-Tier`, `X-Pankh-Intent`, `X-Pankh-Max-Cost-Usd`,
`X-Pankh-Max-Latency-Ms`, `X-Pankh-Cache: bypass | refresh`.

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | answer; `"stream": true` for SSE |
| `POST /v1/responses` | the OpenAI Responses API shape, stateless |
| `POST /v1/route` | the routing decision only, no model call |
| `GET /v1/models`, `GET /v1/stats`, `GET /v1/routes`, `GET /v1/traces`, `GET /health` | introspection |
| `POST /v1/decisions/reload`, `POST /v1/learn`, `/v1/routes/export`, `/v1/routes/import` | operations |

Every response carries `pankhllm.model` (the lane and operation that answered), the
decision, its reasons and every attempt, so you can always see why a call went where it went.

## Decisions: pankhllm's own model

```yaml
decisions:
  engine: native              # pankhllm's own model (default); or external for a /v1/systemone service
  models_file: models.json    # optional: models exported with `pankhllm export-models`
  mode: act                   # or shadow: compare against the planner without acting
  planner: true               # decide catalog operations
  tools: false                # opt in: decide agent tool-selection turns too
  min_confidence: 0.85        # to say "nothing fits" and skip the planner
  consensus_confidence: 0.55  # floor when the structure already agrees; the miner may raise it
  min_known_words: 0.7        # unfamiliar wording goes to the planner
```

The model is a hashed word-and-bigram logistic regression over the question's shape:
12,545 weights for a seven-operation catalog, 262 KB for every model together, no GPU.
Precision comes from what surrounds it. The slot filler first works out which operations
the question fills exactly, using every code, date and number it contains; the model chooses
only among those plus "unsupported"; a vote for an operation the question does not fit, or
for "unsupported" when something does fit, is sent to the planner instead; so is unfamiliar
wording. Parameters are then filled deterministically: enum values the question names,
patterned codes and dates, numbers in range, the one remaining entity. Two candidates for a
slot, or none, is a planner question, never a guess. So is a question that names something the
operation has no parameter for, such as "last quarter" for one that takes no window.

Measured on a pharma KPI catalog with seven operations, held-out questions, release build:

| Test set | Decided without an LLM | Precision |
|---|---|---|
| 2,000 template questions | 61% | 100% |
| 82 questions written by a model | 67% | 100% |
| 184 more, from a second model run | 60% | 96.4% |

Everything not decided went to the planner. Steps and full tables:
[docs/BENCHMARK-DECISIONS.md](BENCHMARK-DECISIONS.md), [docs/JOURNAL.md](JOURNAL.md).
Training on your own skills, prompts and logs, with any teacher: [docs/TRAINING.md](TRAINING.md).
Public datasets that are legal to train on: [docs/DATASETS.md](DATASETS.md).

## The planner lane

The model reads, your executor runs, the router checks. Declare a catalog of operations
with typed parameters:

```yaml
planner:
  enabled: true
  model: small                      # a fast model, routable: false
  executor: { url: "http://127.0.0.1:7000/execute", timeout_ms: 2000 }
  operations:
    - name: metric_by_period
      description: One metric for one entity in one month.
      examples: [calls for T-112 in 2025-07]
      params:
        metric: { type: enum, values: [calls, revenue, tickets], aliases: { calls: [call activity, visits] } }
        entity: { type: string, pattern: '[TDR]-\d{1,3}', description: territory like T-123 }
        period: { type: string, pattern: '\d{4}-\d{2}', description: month as YYYY-MM }
      answer_template: "{{params.entity}} {{params.metric}} in {{params.period}}: {{value|N0}}"
```

One structured-output call returns a plan or `UNSUPPORTED`. The router rejects any plan
with an unknown operation or parameter, a wrong type, a value outside an enum, pattern or
range, or control syntax in a string. A valid plan is POSTed to your executor with the
user's identity for row-level scope; the executor returns data and the router renders the
answer. The executor is one HTTP endpoint in any language, with helpers for Python,
TypeScript, C# and Go. The router never builds a query itself.

## Skills that route themselves

Put skill markdown and agent YAML in `prompts/`. A `pankhllm:` block in the front matter
declares tier, tags, budgets or a pinned model, plus how the skill is chosen:

```markdown
---
pankhllm:
  tier: fast
  tags: [private]
  triggers: [call activity, trx, nrx]
  examples:
    - how is my territory doing against my peers this quarter
    - which doctors in D-12 stopped writing last month
---
# Field KPI skill
Answer from the retrieved KPI extracts only ...
```

With `prompts.auto_select`, each request gets the `always` skills plus the skills whose
triggers match. When no trigger matches, the skill-routing model picks one; it is seeded by
`examples:` and learns from every request that names a skill. Fifty skill files cost the
same per request as three, the stable block is byte-identical across calls so provider-side
prompt caching hits, and turns served without a model send no prompt at all.

Agent loops have phases: tool selection is routed to `agent_loop.tool_select` (default
fast), the turn after tool results to `agent_loop.after_tool_result` (default balanced). A
cheap model that answers a hard question directly instead of calling a tool is penalised, so
it escalates rather than bluffs.

## Zero-model paths for everything else

- **Learned routes.** The router watches the planning model's tool calls, abstracts the
  question's entities into typed slots, and stores the shape with the argument template.
  The next question of that shape gets its tool call filled by the router. Only flat typed
  arguments are ever learned, never code, SQL or query strings, and only from turns that
  ended with one tool call and a clean result, twice. `pankhllm warm log.jsonl` trains this
  from your history before go-live.
- **Speculative answer templates.** On the tool-selection hop the model also writes a
  template for the final answer; when the result comes back the router renders it. With a
  learned route, a whole two-hop turn completes with zero model calls.
- **Response cache.** Exact hits in about a millisecond; with an embedding model,
  paraphrases too. Partition by `cache_key` (data version, tenant, scope) and bump it to
  invalidate. Identical concurrent requests cost one model call.
- **Rules.** A pattern with `respond_with_tool` answers a tool-selection turn with the tool
  call itself, arguments filled from named captures.

```yaml
cache: { enabled: true, ttl_secs: 604800, scope: question_only, semantic: { embedding_model: embed, threshold: 0.95 } }
routing:
  learned_routes: { enabled: true, min_similarity: 0.93 }
  speculative_answer: { enabled: true }
  rules:
    - { name: alerts, any: ["alert", "anomal"], tier: reasoning }
    - name: kpi-direct
      pattern: '(?i)call activity for (?P<territory>T-\d{3}) for (?P<month>\d{4}-\d{2})'
      respond_with_tool: { name: get_call_activity, arguments: { territory: "{{territory}}", month: "{{month}}" } }
```

A worked setup for a tool-using agent: [docs/RECIPE-AGENTS.md](RECIPE-AGENTS.md).

## Routing the calls that remain

| Signal | Effect |
|---|---|
| Intent (lookup, extraction, summary, synthesis, reasoning, multi-hop, code) | picks a tier: `fast`, `balanced`, `reasoning`, and the grounding instruction |
| Agent-loop phase | tool selection to the fast tier, synthesis to the balanced tier |
| Retrieval quality (top chunk score) | weak retrieval escalates a tier, or abstains |
| Context size | drops models whose window is too small |
| Tags (`private`, `eu`, ...) | only models carrying every tag are eligible |
| Cost and latency budgets, per request and per user | drops, cuts or sheds before they are exceeded |
| Answer quality | refusals, empty, hedged and low-confidence answers escalate; an optional verifier model grades borderline answers |

Latency controls: `timeout_secs` and `max_concurrency` per model, `max_latency_ms` per
request, `hedge.after_ms` to race a second model, `server.max_in_flight` and
`server.request_timeout_ms` to shed load with an immediate 503. Streaming hedges until the
first token, then commits; tool calls stream token by token. A question too vague to answer
well gets one clarifying question instead of a guess (`confidence.on_ambiguous: clarify`).

| Provider `kind` | Notes |
|---|---|
| `anthropic` | Messages API; adaptive thinking, optional `effort`, stable system block cache-marked |
| `openai` | OpenAI and anything speaking its API: Ollama, vLLM, LM Studio, Groq, Together, OpenRouter |
| `azure` | Azure OpenAI and Azure AI Foundry deployments; `model` is the deployment name |

Tool calling, structured output and streaming pass through on both surfaces, translated
for Anthropic and for upstreams that only speak the Responses API.

## Logging and the miner

```yaml
store: { path: ./state/pankhllm.db, redact_questions: true, retention_days: 30 }
heal: { quarantine_after_failures: 2, autotune: true }
```

Every request is written to an embedded SQLite database off the hot path: lane, model,
shape, intent, tier, phase, tool, latency, tokens, cost, confidence and outcome. User ids
are hashed; question text can be redacted; code-like tool arguments are never stored.
`pankhllm mine --since-hours 24 --apply --report reports/nightly.md` retrains the decision
models, learns routes the live path missed, quarantines failing ones, measures every lane
and model, and proposes vocabulary and timeouts. Set `server.cors_origins` to call the API
from a browser page, and `server.api_keys_env` to require inbound keys.

## Measuring it on your own traffic

Stars and architecture don't tell you whether this works in your stack. These numbers do,
and pankhllm produces every one of them from your own traffic:

| Metric | Where it comes from |
|---|---|
| p50, p95 and p99 latency, before and after | `decisions.mode: shadow` runs the model beside the planner without acting; the miner reports both |
| Share of requests that bypassed the LLM safely | `model_free_share` and per-lane counts in the miner report and `GET /v1/stats` |
| Precision of the bypassed decisions | decision calibration in the miner report; `pankhllm decide-eval` offline |
| Model calls eliminated and cost saved | per-lane model calls and `cost_usd` in the miner report |
| Behaviour under drift and failure | quarantine events in the heal log; unfamiliar wording falls back to the LLM by design |
| How fast coverage grows | labels per night and decided share per day, run to run |

What we can show today is benchmark and recorded runs on a fictional catalog: 61% of 2,000
held-out questions decided with none wrong, 60% at 96.4% precision on phrasing written by
another model, 1,743 ms to 4 ms on the same held-out questions. Production numbers belong
to production deployments; the shadow mode and the nightly report are how you get yours.

## Source layout

```
src/router.rs       lanes, decisions, cascade, hedging, budgets, tracing
src/native.rs       pankhllm's own decision model: features, training, held-out thresholds
src/slots.rs        slot filler: enums, aliases, patterns, numbers, structural fit
src/planner.rs      planner lane: catalog, schema, validation, executor, rendering
src/learn.rs        learned routes: typed shapes, fill, feedback, quarantine
src/prompts.rs      skill registry: front matter, triggers, examples
src/cache.rs        exact and semantic response cache
src/store.rs        embedded trace database with a non-blocking writer
src/miner.rs        overnight miner and autotune
src/savings.rs      savings report: replays a log through the router offline
src/classifier.rs   intent heuristics
src/signals.rs      tokens, retrieval quality, ambiguity, agent-loop phase
src/providers/      anthropic, openai (chat or Responses; Azure; Ollama, vLLM, ...), SSE
src/server.rs       chat-completions and Responses surfaces, auth, CORS, shedding
notebooks/          the trainer notebook and its one-command runner
site/               the project page
```
