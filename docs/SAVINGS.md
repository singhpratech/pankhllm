# Savings report

How many of your LLM calls would pankhllm have answered itself? Ask your own logs:

```sh
pankhllm savings app.jsonl --html report.html
```

It needs no config and no API key. It calls no model, opens no connection and never touches the
trace store of a running server. A 60,000-call, 103 MB log took 5 seconds and 65 MB of memory on a laptop.

## Try it without a log

```sh
python3 evals/savings/gen.py 3000 > shop-log.jsonl
pankhllm savings shop-log.jsonl --price 2.5,10 --html report.html
```

The shop is invented, and so is how often its questions repeat. It shows what the report looks
like, not what you would save.

## What it reads

Several files at once are fine. Records are put in time order when all of them carry a time.

| Format | Fields |
|---|---|
| Request and response, one JSON object per line or a JSON array | `request` and `response` bodies of the Chat Completions or Responses API |
| LiteLLM logging payload | `messages`, `response`, `model_parameters.tools`, `response_cost`, `startTime`, `endTime` |
| Your own JSONL or CSV | `question` with `tool` and `arguments`, or `question` with `answer` |
| Questions only (`.txt`, or no response in the log) | read, but nothing can be checked, so there is no headline number |

Optional, and used when present: `timestamp`, `latency_ms`, token usage, `cost_usd`.
Keep `tools` in the logged request: without the schemas the decision model cannot be tried.
Streamed responses must be logged as the assembled message, not as raw events.

LiteLLM support follows its published
[logging spec](https://docs.litellm.ai/docs/proxy/logging_spec) and is tested on records built from
it, not yet on a log exported from a live LiteLLM proxy.

| Option | Effect |
|---|---|
| `--html FILE` | also write one self-contained page |
| `--json` | print every figure as JSON |
| `--price 2.5,10` | dollars per million input and output tokens, for logs without a cost |
| `--vocab FILE` | names that vary between questions (products, regions), one per line; often raises the number |
| `--hide-patterns` | leave question patterns out, for sharing outside your team |

## What counts as saved

The log is replayed in order through the router's own code, starting with nothing learned.

- pankhllm learns only from calls it would have passed to the LLM, as it does live. The decision
  model is retrained ten times along the way, standing in for the nightly `mine --apply`.
- A decision counts only when the tool and **every argument** are identical to what the LLM
  returned. Anything else is listed as a difference.
- A repeated request counts only when the whole request and the whole reply are identical, within the cache lifetime.
- Final answers written from a tool result are not counted, although pankhllm can often render
  them from a template: wording cannot be checked automatically.

So the number is cautious on purpose. A test runs the same questions through the live server and
checks that its learned routes serve exactly as many as the report says.

## Reading the verdicts

| Verdict | Meaning |
|---|---|
| Ready to switch on | the sample proves at least 95% agreement, with 95% confidence |
| Needs more data | agrees so far, but on too few calls to be sure |
| Leave to the LLM | it differed from the LLM too often; the report shows where |
| Changes data: you decide | the name suggests an action (`cancel_order`, `sendEmail`). Never put in the suggested config |
| Still learning | pankhllm has not chosen this tool yet |

The action check only looks at tool names. If a tool with a harmless name changes data, leave it out yourself.

## Privacy

The report holds tool names, argument names and question patterns, with codes, dates, numbers and
capitalised names replaced by placeholders. A name typed in lower case stays in its pattern, so
use `--hide-patterns` before sharing a report outside your team.
