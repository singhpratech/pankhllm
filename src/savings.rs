//! Savings report: how many LLM calls in an existing log pankhllm would have answered itself.
//!
//! The log is replayed in order through the router's own code, starting with nothing learned.
//! For each call the router either makes the decision or passes it on; only calls it passes on
//! teach it, as in production. Every decision is then compared with what the LLM did in the log.
//!
//! The headline counts a call only when the outcome is identical to the logged one. Nothing
//! here calls a model, opens the network or touches the configured trace store.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use serde::Serialize;
use serde_json::{json, Value};

use crate::cache::hash64;
use crate::native::Example;
use crate::router::{ObservedTurn, Router};
use crate::types::{Message, RouteRequest, ToolCall, ToolDef};
use crate::Config;

const FALLBACK_CONFIG: &str = "providers: { none: { kind: openai, base_url: 'http://127.0.0.1:9/v1' } }\nmodels: [{ name: llm, provider: none, model: llm, tier: fast, context_window: 1000000 }]\n";
/// Share of recent decisions that must agree, at 95% confidence, before a tool is called ready.
const READY: f64 = 0.95;

#[derive(Debug, Default, Clone)]
pub struct Options {
    /// Entity names (products, regions...) that vary between questions, whatever their casing.
    pub vocab: Vec<String>,
    /// Dollars per million input / output tokens, for logs that carry tokens but no cost.
    pub price: Option<(f64, f64)>,
    /// Leave question patterns out of the report, for sharing outside the team.
    pub hide_patterns: bool,
}

// ---------- reading logs ----------

#[derive(Clone, PartialEq)]
struct Reply {
    calls: Vec<(String, Value)>,
    text: String,
}

enum Truth {
    /// The log has the request only.
    Missing,
    /// The call itself failed.
    Failed,
    Known(Reply),
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    ToolChoice,
    WriteUp,
    Plain,
}

/// One LLM call from the log, reduced to what the replay needs.
struct Call {
    question: String,
    tools: Arc<Vec<ToolDef>>,
    tools_listed: bool,
    after_tool: bool,
    prior_calls: bool,
    /// The record is a full request, so an empty tool list may mean "no tools".
    full_request: bool,
    prompt: Option<String>,
    cache_key: Option<String>,
    tags: Vec<String>,
    /// Hash of the whole request: equal keys are identical requests.
    key: u64,
    truth: Truth,
    call_id: Option<String>,
    result_error: bool,
    at: Option<f64>,
    ms: Option<f64>,
    tokens: Option<(f64, f64)>,
    cost: Option<f64>,
}

#[derive(Default)]
struct Log {
    calls: Vec<Call>,
    /// Tool results seen anywhere in the log, by call id: was it an error?
    results: HashMap<String, bool>,
    toolsets: HashMap<u64, Arc<Vec<ToolDef>>>,
    unreadable: usize,
}

/// Some loggers store nested JSON as strings.
fn decoded(v: &Value) -> Value {
    match v {
        Value::String(s) if s.trim_start().starts_with(['{', '[']) => serde_json::from_str(s).unwrap_or_else(|_| v.clone()),
        _ => v.clone(),
    }
}

fn number(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_str()?.trim().parse().ok()).filter(|n| n.is_finite() && *n >= 0.0)
}

fn first_number(v: &Value, paths: &[&str]) -> Option<f64> {
    paths.iter().find_map(|p| number(v.pointer(p)?))
}

/// Epoch seconds from a number (seconds or milliseconds) or an ISO 8601 string.
fn time(v: &Value) -> Option<f64> {
    if let Some(n) = number(v) {
        return Some(if n > 1e11 { n / 1000.0 } else { n });
    }
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| regex::Regex::new(r"^(\d{4})-(\d\d)-(\d\d)[T ](\d\d):(\d\d):(\d\d(?:\.\d+)?)\s*(?:(Z)|([+-])(\d\d):?(\d\d))?").unwrap());
    let c = re.captures(v.as_str()?.trim())?;
    let n = |i: usize| c.get(i).and_then(|m| m.as_str().parse::<f64>().ok()).unwrap_or(0.0);
    // Days since 1970-01-01 (Howard Hinnant's days_from_civil).
    let (y, m, d) = (n(1) as i64 - i64::from(n(2) <= 2.0), n(2) as i64, n(3) as i64);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let days = era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468;
    let offset = (n(9) * 3600.0 + n(10) * 60.0) * if c.get(8).is_some_and(|s| s.as_str() == "-") { -1.0 } else { 1.0 };
    Some(days as f64 * 86_400.0 + n(4) * 3600.0 + n(5) * 60.0 + n(6) - offset)
}

/// Arguments as comparable JSON: an absent argument and an explicit null mean the same.
fn arguments(v: &Value) -> Value {
    let mut a = match v {
        Value::Null => json!({}),
        Value::String(s) if s.trim().is_empty() => json!({}),
        other => decoded(other),
    };
    if let Some(o) = a.as_object_mut() {
        o.retain(|_, x| !x.is_null());
    }
    a
}

/// The model's reply, from a chat-completions or Responses body.
fn reply(resp: &Value) -> (Truth, Option<String>) {
    if resp.is_null() {
        return (Truth::Missing, None);
    }
    if resp.get("error").is_some_and(|e| !e.is_null()) {
        return (Truth::Failed, None);
    }
    let (mut calls, mut text, mut id) = (Vec::new(), String::new(), None);
    if let Some(items) = resp["output"].as_array() {
        for it in items {
            match it["type"].as_str() {
                Some("function_call") => {
                    id = id.or_else(|| it["call_id"].as_str().map(str::to_string));
                    calls.push((it["name"].as_str().unwrap_or("").to_string(), arguments(&it["arguments"])));
                }
                Some("message") => it["content"].as_array().into_iter().flatten().filter_map(|c| c["text"].as_str()).for_each(|t| text.push_str(t)),
                _ => {}
            }
        }
    } else {
        let msg = resp.pointer("/choices/0/message").unwrap_or(resp);
        if !msg.is_object() {
            return (Truth::Missing, None);
        }
        for c in msg["tool_calls"].as_array().into_iter().flatten() {
            id = id.or_else(|| c["id"].as_str().map(str::to_string));
            calls.push((c["function"]["name"].as_str().unwrap_or("").to_string(), arguments(&c["function"]["arguments"])));
        }
        text = msg["content"].as_str().unwrap_or("").to_string();
    }
    if calls.is_empty() && text.trim().is_empty() {
        return (Truth::Missing, None);
    }
    (Truth::Known(Reply { calls, text: text.trim().to_string() }), id)
}

impl Log {
    fn toolset(&mut self, tools: Vec<ToolDef>) -> Arc<Vec<ToolDef>> {
        let h = hash64(&serde_json::to_string(&tools).unwrap_or_default());
        Arc::clone(self.toolsets.entry(h).or_insert_with(|| Arc::new(tools)))
    }

    fn push(&mut self, req: RouteRequest, truth: Truth, call_id: Option<String>, full_request: bool, v: &Value) {
        for m in &req.messages {
            if let Some(id) = &m.tool_call_id {
                *self.results.entry(id.clone()).or_default() |= Router::result_is_error(&m.content);
            }
        }
        let started = ["/startTime", "/start_time", "/timestamp", "/ts", "/ts_ms", "/time", "/created_at", "/response/created", "/response/created_at"].iter().find_map(|p| time(v.pointer(p)?));
        let ended = ["/endTime", "/end_time"].iter().find_map(|p| time(v.pointer(p)?));
        let usage = |k: [&str; 2]| k.iter().find_map(|k| first_number(v, &[&format!("/response/usage/{k}"), &format!("/usage/{k}"), &format!("/{k}")]));
        let tokens = match (usage(["prompt_tokens", "input_tokens"]), usage(["completion_tokens", "output_tokens"])) {
            (None, None) => None,
            (i, o) => Some((i.unwrap_or(0.0), o.unwrap_or(0.0))),
        };
        let key = hash64(&serde_json::to_string(&req).unwrap_or_default());
        let question = req.query().to_string();
        let tools_listed = !req.tools.is_empty();
        let call = Call {
            question,
            tools_listed,
            after_tool: req.messages.last().is_some_and(|m| m.tool_call_id.is_some()),
            prior_calls: req.messages.iter().any(|m| !m.tool_calls.is_empty() || m.tool_call_id.is_some()),
            full_request,
            prompt: req.prompt,
            cache_key: req.cache_key,
            tags: req.tags,
            key,
            truth,
            call_id,
            result_error: false,
            at: started.or(ended),
            ms: first_number(v, &["/latency_ms", "/duration_ms"]).or_else(|| Some((ended? - started?) * 1000.0).filter(|ms| *ms >= 0.0)),
            tokens,
            cost: first_number(v, &["/response_cost", "/cost_usd", "/cost"]),
            tools: self.toolset(req.tools),
        };
        self.calls.push(call);
    }

    /// One record. Shapes: `{request, response}`, LiteLLM's logging payload (`messages`,
    /// `response`, `model_parameters`), a bare request body, or `{question, tool, arguments, ...}`.
    fn record(&mut self, mut v: Value) -> bool {
        for k in ["request", "response", "messages", "input", "model_parameters", "usage"] {
            if v.get(k).is_some_and(Value::is_string) {
                v[k] = decoded(&v[k]);
            }
        }
        if let Some(q) = v["question"].as_str().map(str::trim).filter(|q| !q.is_empty()) {
            let req = RouteRequest {
                messages: vec![Message::text("user", q)],
                prompt: v["prompt"].as_str().map(str::to_string),
                cache_key: v["cache_key"].as_str().map(str::to_string),
                ..Default::default()
            };
            let tool = v["tool"].as_str().filter(|t| !t.is_empty());
            let answer = v["answer"].as_str().map(str::trim).filter(|a| !a.is_empty());
            let truth = match (tool, answer) {
                (Some(t), _) if v.get("arguments").is_some() => Truth::Known(Reply { calls: vec![(t.to_string(), arguments(&v["arguments"]))], text: String::new() }),
                (None, Some(a)) => Truth::Known(Reply { calls: vec![], text: a.to_string() }),
                _ => Truth::Missing,
            };
            self.push(req, truth, None, false, &v);
            if let (Some(c), Some(r)) = (self.calls.last_mut(), v["tool_result"].as_str()) {
                c.result_error = Router::result_is_error(r);
            }
            return true;
        }
        let mut body = if v["request"].is_object() { v["request"].clone() } else { v.clone() };
        if body.get("tools").is_none_or(Value::is_null) {
            if let Some(t) = v.pointer("/model_parameters/tools").filter(|t| t.is_array()) {
                body["tools"] = t.clone();
            }
        }
        if let Some(o) = body.as_object_mut() {
            // Explicit nulls mean "not set"; the typed request bodies expect the field to be absent.
            o.retain(|_, x| !x.is_null());
        }
        let Some(req) = crate::server::parse_logged_request(body) else { return false };
        let (truth, id) = if v.get("status").and_then(Value::as_str) == Some("failure") { (Truth::Failed, None) } else { reply(&v["response"]) };
        self.push(req, truth, id, true, &v);
        true
    }

    fn read(&mut self, path: &Path) -> anyhow::Result<()> {
        use anyhow::Context;
        use std::io::{BufRead, Read};
        let mut f = std::io::BufReader::new(std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?);
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        let first = f.fill_buf()?.iter().copied().find(|b| !b.is_ascii_whitespace() && !b"\xef\xbb\xbf".contains(b));
        if ext == "csv" || first == Some(b'[') {
            let mut bytes = Vec::new();
            f.read_to_end(&mut bytes)?;
            let text = String::from_utf8_lossy(&bytes);
            let text = text.trim_start_matches('\u{feff}');
            let rows = if ext == "csv" { csv_rows(text) } else { serde_json::from_str(text).with_context(|| format!("{} is not a JSON array", path.display()))? };
            for r in rows {
                if !self.record(r) {
                    self.unreadable += 1;
                }
            }
            return Ok(());
        }
        let mut buf = Vec::new();
        while f.read_until(b'\n', &mut buf)? > 0 {
            let line = String::from_utf8_lossy(&buf);
            let line = line.trim_start_matches('\u{feff}').trim();
            if !line.is_empty() {
                let ok = if ext == "txt" { self.record(json!({"question": line})) } else { serde_json::from_str::<Value>(line).is_ok_and(|v| v.is_object() && self.record(v)) };
                if !ok {
                    self.unreadable += 1;
                }
            }
            buf.clear();
        }
        Ok(())
    }

    /// Fill in what a single record cannot know: tool outcomes, and which tools were on offer.
    fn finish(&mut self) {
        let logger_keeps_tools = self.calls.iter().any(|c| c.tools_listed);
        // Without tool lists, offer every tool the log ever calls. Offering only the one that was
        // called would leak the answer into the replay.
        let mut names: Vec<String> = self.calls.iter().filter_map(|c| if let Truth::Known(r) = &c.truth { Some(r.calls.iter().map(|x| x.0.clone())) } else { None }).flatten().collect();
        names.sort();
        names.dedup();
        let every = Arc::new(names.into_iter().map(|name| ToolDef { name, description: String::new(), parameters: json!({"type": "object"}) }).collect::<Vec<_>>());
        for c in &mut self.calls {
            c.result_error |= c.call_id.as_ref().is_some_and(|id| self.results.get(id) == Some(&true));
            let called = matches!(&c.truth, Truth::Known(r) if !r.calls.is_empty());
            if !c.tools_listed && (called || !c.full_request || !logger_keeps_tools) {
                c.tools = Arc::clone(&every);
            }
        }
        // Time order when every record carries a time; otherwise the order of the files.
        if self.calls.iter().all(|c| c.at.is_some()) {
            self.calls.sort_by(|a, b| a.at.partial_cmp(&b.at).unwrap_or(std::cmp::Ordering::Equal));
        }
    }
}

/// CSV with a header row; quoted fields may hold commas, quotes and newlines.
fn csv_rows(text: &str) -> Vec<Value> {
    let (mut rows, mut row, mut cell, mut quoted) = (Vec::<Vec<String>>::new(), Vec::new(), String::new(), false);
    let mut it = text.chars().peekable();
    while let Some(ch) = it.next() {
        match ch {
            '"' if quoted && it.peek() == Some(&'"') => {
                cell.push('"');
                it.next();
            }
            '"' if quoted || cell.is_empty() => quoted = !quoted,
            ',' if !quoted => row.push(std::mem::take(&mut cell)),
            '\n' if !quoted => {
                row.push(std::mem::take(&mut cell));
                rows.push(std::mem::take(&mut row));
            }
            '\r' if !quoted => {}
            _ => cell.push(ch),
        }
    }
    if !cell.is_empty() || !row.is_empty() {
        row.push(cell);
        rows.push(row);
    }
    let mut rows = rows.into_iter().filter(|r| r.iter().any(|c| !c.trim().is_empty()));
    let mut head: Vec<String> = rows.next().unwrap_or_default().iter().map(|h| h.trim().to_lowercase()).collect();
    if !head.iter().any(|h| h == "question") {
        if let Some(h) = head.first_mut() {
            *h = "question".into();
        }
    }
    rows.map(|r| Value::Object(head.iter().cloned().zip(r).filter(|(_, c)| !c.is_empty()).map(|(k, c)| (k, Value::String(c))).collect())).collect()
}

// ---------- the report ----------

/// A total and the part of it that belongs to calls pankhllm would have answered.
#[derive(Debug, Default, Clone, Serialize)]
pub struct Saved {
    pub total: f64,
    pub saved: f64,
    /// Calls that carried this figure.
    pub calls: usize,
}

impl Saved {
    fn add(&mut self, v: Option<f64>, saved: bool) {
        if let Some(v) = v {
            self.calls += 1;
            self.total += v;
            self.saved += if saved { v } else { 0.0 };
        }
    }
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct ToolRow {
    pub tool: String,
    /// Calls to this tool the LLM made.
    pub calls: usize,
    /// Times pankhllm chose this tool itself, and how often the LLM had done the same.
    pub decided: usize,
    pub same: usize,
    /// Lower end of the 95% confidence interval on agreement.
    pub at_least: f64,
    /// ready | promising | differs | learning | acts (it changes data: a person decides)
    pub verdict: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct Difference {
    pub tool: String,
    pub reason: String,
    pub count: usize,
    pub pattern: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Pattern {
    pub pattern: String,
    pub calls: usize,
    pub same: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Point {
    pub from: usize,
    pub to: usize,
    pub share: f64,
}

#[derive(Debug, Default, Serialize)]
pub struct Report {
    /// Calls whose logged reply is known: everything below is a share of these.
    pub calls: usize,
    /// Calls pankhllm would have answered with the identical outcome, and their share.
    pub same: usize,
    pub share: f64,
    /// The same share over the last fifth of the log, once it has learned.
    pub recent_share: f64,
    /// Decisions pankhllm would have made that differ from what the LLM did.
    pub different: usize,
    /// Of the decisions it made, the share identical to the LLM's (exact repeats excluded).
    pub agreement: Option<f64>,
    pub by_lane: BTreeMap<String, usize>,
    /// Identical requests whose logged replies differed. Not counted as savings.
    pub repeats_with_new_reply: usize,
    pub tool_choices: usize,
    pub write_ups: usize,
    pub plain: usize,
    pub no_reply: usize,
    /// Of those without a reply, questions matching a pattern already seen twice.
    pub no_reply_repeats: usize,
    pub failed: usize,
    pub unreadable: usize,
    pub without_schemas: usize,
    pub tokens: Saved,
    pub model_ms: Saved,
    pub cost_usd: Saved,
    pub cost_from_price: bool,
    pub days: Option<f64>,
    pub curve: Vec<Point>,
    pub tools: Vec<ToolRow>,
    pub differences: Vec<Difference>,
    pub patterns: Vec<Pattern>,
}

/// Lower end of the 95% Wilson interval: what `same` out of `n` proves, small samples included.
fn at_least(same: usize, n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let (n, p, z) = (n as f64, same as f64 / n as f64, 1.96f64);
    ((p + z * z / (2.0 * n) - z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt()) / (1.0 + z * z / n)).max(0.0)
}

/// Does the tool's name start with a verb that changes something? Agreement with the LLM is not
/// reason enough to automate those, so the report never suggests switching them on.
fn changes_data(tool: &str) -> bool {
    const VERBS: &[&str] = &[
        "add", "approve", "assign", "book", "buy", "cancel", "change", "charge", "close", "create", "delete", "deploy", "disable", "edit", "enable", "execute",
        "grant", "insert", "issue", "make", "modify", "move", "pay", "place", "post", "publish", "purge", "reject", "remove", "rename", "reset", "revoke", "run",
        "schedule", "send", "set", "submit", "transfer", "trigger", "update", "upload", "write",
    ];
    // "cancel_order", "cancelOrder", "orders.cancel" and "crm-cancel-order" all count.
    let mut words = vec![String::new()];
    for ch in tool.chars() {
        if !ch.is_alphanumeric() || ch.is_uppercase() {
            words.push(String::new());
        }
        if ch.is_alphanumeric() {
            words.last_mut().unwrap().extend(ch.to_lowercase());
        }
    }
    words.iter().any(|w| VERBS.contains(&w.as_str()))
}

/// Why a decision is not what the LLM did. Argument names only, never their values.
fn difference(ours: &(String, Value), llm: &Reply) -> Option<String> {
    let [(tool, args)] = &llm.calls[..] else {
        return Some(if llm.calls.is_empty() { "the LLM answered without a tool".into() } else { "the LLM made several calls at once".into() });
    };
    if *tool != ours.0 {
        return Some(format!("the LLM chose {tool}"));
    }
    if *args == ours.1 {
        return None;
    }
    let keys: std::collections::BTreeSet<&String> = [args, &ours.1].iter().filter_map(|a| a.as_object()).flat_map(|o| o.keys()).collect();
    let off: Vec<&str> = keys.into_iter().filter(|k| args.get(k.as_str()) != ours.1.get(k.as_str())).map(String::as_str).collect();
    Some(format!("different {}", off.join(", ")))
}

/// The configured routing, with everything that would persist, call out or already know the answers removed.
fn replay_config(base: Option<Config>, vocab: &[String]) -> anyhow::Result<Config> {
    let mut cfg = match base {
        Some(c) => c,
        None => Config::from_yaml(FALLBACK_CONFIG)?,
    };
    cfg.store = None;
    cfg.planner = None;
    cfg.cache.semantic = None;
    cfg.heal.autotune = false;
    let lr = &mut cfg.routing.learned_routes;
    lr.enabled = true;
    lr.persist_path = None;
    lr.allow_tools.clear();
    lr.vocab.extend(vocab.iter().cloned());
    let mut d = cfg.decisions.take().map_or_else(|| serde_yaml::from_str("{}"), Ok)?;
    d.engine = crate::config::DecisionEngineKind::Native;
    d.mode = crate::config::DecisionMode::Act;
    d.models_file = None;
    d.tools = true;
    d.allow_tools.clear();
    cfg.decisions = Some(d);
    Ok(cfg)
}

pub async fn analyse<P: AsRef<Path>>(base: Option<Config>, files: &[P], opt: &Options) -> anyhow::Result<Report> {
    let mut log = Log::default();
    for f in files {
        log.read(f.as_ref())?;
    }
    anyhow::ensure!(!log.calls.is_empty(), "no LLM calls found ({} unreadable records). Expected JSONL with `request` and `response`, LiteLLM log payloads, JSONL or CSV with a `question`, or a .txt with one question per line", log.unreadable);
    log.finish();

    let cfg = replay_config(base, &opt.vocab)?;
    let target = cfg.decisions.as_ref().map_or(0.98, |d| d.target_precision);
    let ttl = cfg.cache.ttl_secs as f64;
    let router = Router::offline(cfg);
    let mut r = Report { unreadable: log.unreadable, ..Default::default() };

    let retrain_every = (log.calls.len() / 10).max(20);
    let (mut labels, mut trained_on) = (Vec::<Example>::new(), 0usize);
    let mut repeats: HashMap<u64, (Reply, Option<f64>)> = HashMap::new();
    let mut outcomes: Vec<bool> = Vec::new(); // one per checked call: saved?
    let mut decided: HashMap<String, (usize, usize)> = HashMap::new();
    let mut called: HashMap<String, usize> = HashMap::new();
    let mut diffs: HashMap<(String, String), (usize, String)> = HashMap::new();
    let mut patterns: HashMap<String, (usize, usize)> = HashMap::new();
    let mut asked: HashMap<String, usize> = HashMap::new();
    let (mut first_at, mut last_at) = (f64::INFINITY, f64::NEG_INFINITY);

    for (i, c) in log.calls.iter().enumerate() {
        if i > 0 && i % retrain_every == 0 && labels.len() > trained_on {
            // The nightly `mine --apply`, run ten times over the log.
            if let Some(m) = crate::native::train_with_holdout(&labels, target) {
                router.set_tool_model(m);
            }
            trained_on = labels.len();
        }
        let shape = crate::learn::abstract_question(&c.question, &router.routes.spans(&c.question));
        let llm = match &c.truth {
            Truth::Failed => {
                r.failed += 1;
                continue;
            }
            Truth::Missing => {
                r.no_reply += 1;
                let n = asked.entry(shape).or_default();
                r.no_reply_repeats += usize::from(*n >= 2);
                *n += 1;
                continue;
            }
            Truth::Known(l) => l,
        };
        if let Some(t) = c.at {
            (first_at, last_at) = (first_at.min(t), last_at.max(t));
        }
        let kind = if c.after_tool { Kind::WriteUp } else if c.tools.is_empty() { Kind::Plain } else { Kind::ToolChoice };
        let mut same = false;
        let mut passed_on = true;
        if kind == Kind::ToolChoice {
            r.tool_choices += 1;
            r.without_schemas += usize::from(!c.tools_listed);
            let req = RouteRequest { messages: vec![Message::text("user", c.question.clone())], tools: c.tools.to_vec(), prompt: c.prompt.clone(), cache_key: c.cache_key.clone(), tags: c.tags.clone(), ..Default::default() };
            if let Some((lane, ToolCall { name, arguments: a, .. })) = router.replay_decision(&req, c.tools_listed).await {
                passed_on = false;
                let ours = (name, arguments(&Value::String(a)));
                let d = decided.entry(ours.0.clone()).or_default();
                d.0 += 1;
                match difference(&ours, llm) {
                    None => {
                        same = true;
                        d.1 += 1;
                        *r.by_lane.entry(lane.into()).or_default() += 1;
                    }
                    Some(why) => {
                        r.different += 1;
                        diffs.entry((ours.0, why)).or_insert((0, shape.clone())).0 += 1;
                    }
                }
            }
        } else if kind == Kind::WriteUp {
            r.write_ups += 1;
        } else {
            r.plain += 1;
        }
        if passed_on {
            // An identical request, still fresh: the response cache would have answered it.
            let fresh = repeats.get(&c.key).filter(|(_, t0)| !matches!((t0, c.at), (Some(a), Some(b)) if b - a > ttl));
            match fresh {
                Some((earlier, _)) if earlier == llm => {
                    same = true;
                    *r.by_lane.entry("exact repeat".into()).or_default() += 1;
                }
                Some(_) => r.repeats_with_new_reply += 1,
                None => {
                    repeats.insert(c.key, (llm.clone(), c.at));
                }
            }
        }
        if kind == Kind::ToolChoice && passed_on && !same && !c.prior_calls && !c.result_error {
            match &llm.calls[..] {
                [(tool, args)] => {
                    labels.push(Example { shape: shape.clone(), label: tool.clone() });
                    router.ingest_turn(&ObservedTurn {
                        question: c.question.clone(),
                        tool: tool.clone(),
                        arguments: args.to_string(),
                        tool_names: c.tools.iter().map(|t| t.name.clone()).collect(),
                        cache_key: c.cache_key.clone(),
                        prompt: c.prompt.clone(),
                        tags: c.tags.clone(),
                        ..Default::default()
                    });
                }
                [] => labels.push(Example { shape: shape.clone(), label: "NO_TOOL".into() }),
                _ => {}
            }
        }
        for (t, _) in &llm.calls {
            *called.entry(t.clone()).or_default() += 1;
        }
        if kind != Kind::WriteUp {
            let p = patterns.entry(shape).or_default();
            p.0 += 1;
            p.1 += usize::from(same);
        }
        r.tokens.add(c.tokens.map(|(a, b)| a + b), same);
        r.model_ms.add(c.ms, same);
        let priced = opt.price.zip(c.tokens).map(|((pi, po), (i, o))| (i * pi + o * po) / 1e6);
        r.cost_from_price |= c.cost.is_none() && priced.is_some();
        r.cost_usd.add(c.cost.or(priced), same);
        outcomes.push(same);
    }

    let share = |s: &[bool]| s.iter().filter(|x| **x).count() as f64 / s.len().max(1) as f64;
    r.calls = outcomes.len();
    r.same = outcomes.iter().filter(|x| **x).count();
    r.share = share(&outcomes);
    r.recent_share = share(&outcomes[r.calls - r.calls.div_ceil(5)..]);
    let (d, s) = decided.values().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    r.agreement = (d > 0).then(|| s as f64 / d as f64);
    r.days = Some((last_at - first_at) / 86_400.0).filter(|d| d.is_finite() && *d > 0.0);
    if r.calls >= 50 {
        r.curve = (0..10).map(|k| (r.calls * k / 10, r.calls * (k + 1) / 10)).map(|(from, to)| Point { from: from + 1, to, share: share(&outcomes[from..to]) }).collect();
    }

    let names: HashSet<String> = called.keys().chain(decided.keys()).cloned().collect();
    r.tools = names
        .into_iter()
        .map(|tool| {
            let (decided, same) = decided.get(&tool).copied().unwrap_or_default();
            let low = at_least(same, decided);
            let verdict = match decided {
                0 => "learning",
                _ if changes_data(&tool) => "acts",
                _ if low >= READY => "ready",
                _ if same as f64 / decided as f64 >= 0.98 => "promising",
                _ => "differs",
            };
            ToolRow { calls: called.get(&tool).copied().unwrap_or(0), tool, decided, same, at_least: low, verdict }
        })
        .collect();
    r.tools.sort_by(|a, b| b.calls.cmp(&a.calls).then(a.tool.cmp(&b.tool)));
    r.differences = diffs.into_iter().map(|((tool, reason), (count, p))| Difference { tool, reason, count, pattern: (!opt.hide_patterns).then_some(p) }).collect();
    r.differences.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| (&a.tool, &a.reason).cmp(&(&b.tool, &b.reason))));
    if !opt.hide_patterns {
        r.patterns = patterns.into_iter().filter(|(_, (n, _))| *n >= 2).map(|(pattern, (calls, same))| Pattern { pattern, calls, same }).collect();
        r.patterns.sort_by(|a, b| b.calls.cmp(&a.calls).then(a.pattern.cmp(&b.pattern)));
        r.patterns.truncate(12);
    }
    Ok(r)
}

// ---------- rendering ----------

fn count(n: f64) -> String {
    let s = format!("{:.0}", n.abs());
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn pct(x: f64) -> String {
    // Never round up to a perfect score.
    let p = if x < 1.0 { (x * 1000.0).floor() / 10.0 } else { 100.0 };
    if p.fract() == 0.0 { format!("{p:.0}%") } else { format!("{p:.1}%") }
}

fn money(x: f64) -> String {
    if x >= 100.0 { format!("${}", count(x)) } else if x >= 0.1 || x == 0.0 { format!("${x:.2}") } else { format!("${x:.4}") }
}

fn duration(ms: f64) -> String {
    match ms / 1000.0 {
        s if s >= 5400.0 => format!("{:.1} h", s / 3600.0),
        s if s >= 90.0 => format!("{:.1} min", s / 60.0),
        s => format!("{s:.1} s"),
    }
}

fn plural(n: usize, one: &str, many: &str) -> String {
    format!("{} {}", count(n as f64), if n == 1 { one } else { many })
}

impl Report {
    /// What was saved: label, amount, and what it is a part of.
    fn savings(&self) -> Vec<(&'static str, String, String)> {
        let mut v = Vec::new();
        let of = |s: &Saved, total: String| if s.calls == self.calls { format!("of {total}") } else { format!("of {total}, from the {} that logged it", plural(s.calls, "call", "calls")) };
        if self.cost_usd.calls > 0 {
            v.push(("LLM cost", money(self.cost_usd.saved), of(&self.cost_usd, money(self.cost_usd.total)) + if self.cost_from_price { ", at the price you gave" } else { "" }));
        }
        if self.tokens.calls > 0 {
            v.push(("Tokens", count(self.tokens.saved), of(&self.tokens, count(self.tokens.total))));
        }
        if self.model_ms.calls > 0 {
            v.push(("LLM waiting time", duration(self.model_ms.saved), of(&self.model_ms, duration(self.model_ms.total))));
        }
        v
    }

    fn monthly(&self) -> Option<String> {
        let days = self.days.filter(|d| *d >= 1.0)?;
        let m = |x: f64| x * 30.0 / days;
        let cost = if self.cost_usd.saved > 0.0 { format!(" and {}", money(m(self.cost_usd.saved))) } else { String::new() };
        Some(format!("At this rate: about {} calls{cost} a month (the log covers {days:.1} days).", count(m(self.same as f64))))
    }

    fn notes(&self) -> Vec<String> {
        let mut n = Vec::new();
        if self.calls > 0 && self.calls < 200 {
            n.push(format!("Only {} to learn from. A few days of real traffic gives a more reliable number.", plural(self.calls, "call", "calls")));
        }
        if self.write_ups > 0 {
            n.push(format!("{} wrote the final answer from a tool result. pankhllm can often render these from a template, but wording cannot be checked automatically, so they count as savings only when repeated exactly.", plural(self.write_ups, "call", "calls")));
        }
        if self.without_schemas > 0 {
            n.push(format!("{} had no tool definitions in the log, so the decision model was not tried on them. Logging the request's `tools` usually raises the number.", plural(self.without_schemas, "call", "calls")));
        }
        if self.repeats_with_new_reply > 0 {
            n.push(format!("{} repeated an earlier request but got a different reply. Not counted.", plural(self.repeats_with_new_reply, "call", "calls")));
        }
        if self.no_reply > 0 {
            n.push(format!("{} had no reply in the log, so nothing could be checked. {} of them follow a pattern already seen twice.", plural(self.no_reply, "call", "calls"), count(self.no_reply_repeats as f64)));
        }
        if self.failed > 0 {
            n.push(format!("{} failed upstream and {} left out.", plural(self.failed, "call", "calls"), if self.failed == 1 { "is" } else { "are" }));
        }
        if self.unreadable > 0 {
            n.push(format!("{} could not be read and {} skipped.", plural(self.unreadable, "record", "records"), if self.unreadable == 1 { "was" } else { "were" }));
        }
        n
    }

    /// Config that switches on the tools whose agreement is proven. None when nothing is.
    pub fn config(&self) -> Option<String> {
        let ready: Vec<&str> = self.tools.iter().filter(|t| t.verdict == "ready").map(|t| t.tool.as_str()).collect();
        if ready.is_empty() {
            return None;
        }
        let list = serde_json::to_string(&ready).ok()?;
        Some(format!("routing:\n  learned_routes: {{ enabled: true, allow_tools: {list} }}\ndecisions: {{ tools: true, allow_tools: {list} }}\nstore: {{ path: ./state/pankhllm.db, redact_questions: true }}\n"))
    }

    fn headline(&self) -> String {
        if self.calls == 0 {
            return "This log has no LLM replies, so there is nothing to compare against.".into();
        }
        format!("{} of these LLM calls were not needed", pct(self.share))
    }

    fn verdict(t: &ToolRow) -> &'static str {
        match t.verdict {
            "ready" => "Ready to switch on",
            "promising" => "Needs more data",
            "differs" => "Leave to the LLM",
            "acts" => "Changes data: you decide",
            _ => "Still learning",
        }
    }

    pub fn text(&self) -> String {
        let mut s = format!("\n  {}\n", self.headline());
        if self.calls == 0 {
            s.push_str(&format!("\n  {} of {} questions follow a pattern already seen twice. That is a hint, not a result:\n  log each request with its response to get a checked number.\n\n", count(self.no_reply_repeats as f64), count(self.no_reply as f64)));
            return s;
        }
        s.push_str(&format!("  pankhllm would have given the identical outcome for {} of {} calls.\n\n", count(self.same as f64), count(self.calls as f64)));
        for (k, v, of) in self.savings() {
            s.push_str(&format!("  {k:<26}{v} saved {of}\n"));
        }
        if let Some(a) = self.agreement {
            s.push_str(&format!("  {:<26}{} of its own decisions match the LLM ({} differ)\n", "Agreement", pct(a), count(self.different as f64)));
        }
        if !self.curve.is_empty() {
            let bars: String = self.curve.iter().map(|p| ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'][((p.share * 8.0) as usize).min(7)]).collect();
            s.push_str(&format!("  {:<26}{bars}  {} at the start, {} over the last fifth\n", "As it learns", pct(self.curve[0].share), pct(self.recent_share)));
        }
        if let Some(m) = self.monthly() {
            s.push_str(&format!("\n  {m}\n"));
        }
        if !self.tools.is_empty() {
            let w = self.tools.iter().map(|t| t.tool.chars().count()).max().unwrap_or(4).clamp(4, 40);
            s.push_str(&format!("\n  {:<w$}  {:>8}  {:>8}  {:>9}  {:>8}\n", "Tool", "LLM made", "pankhllm", "identical", "at least"));
            for t in &self.tools {
                let (a, l) = if t.decided == 0 { ("-".into(), "-".into()) } else { (pct(t.same as f64 / t.decided as f64), pct(t.at_least)) };
                s.push_str(&format!("  {:<w$}  {:>8}  {:>8}  {a:>9}  {l:>8}  {}\n", t.tool, count(t.calls as f64), count(t.decided as f64), Self::verdict(t)));
            }
            s.push_str("  \"at least\" is what the sample proves with 95% confidence.\n");
        }
        if !self.differences.is_empty() {
            s.push_str("\n  Where pankhllm would have differed from the LLM\n");
            for d in self.differences.iter().take(8) {
                s.push_str(&format!("  {:>5}  {}: {}{}\n", count(d.count as f64), d.tool, d.reason, d.pattern.as_ref().map(|p| format!("  \"{p}\"")).unwrap_or_default()));
            }
        }
        let notes = self.notes();
        if !notes.is_empty() {
            s.push_str("\n  Good to know\n");
            for n in notes {
                s.push_str(&format!("  - {n}\n"));
            }
        }
        match self.config() {
            Some(c) => s.push_str(&format!("\n  To switch on the tools that are ready, merge this into your config and run\n  `pankhllm mine --apply` every night, which trains the decision model:\n\n{}", c.lines().map(|l| format!("    {l}\n")).collect::<String>())),
            None if self.agreement.is_some() => s.push_str("\n  No tool has enough evidence to switch on yet. Replay a longer log.\n"),
            None => {}
        }
        s.push('\n');
        s
    }

    /// One self-contained page: no scripts, fonts or images from anywhere else.
    pub fn html(&self) -> String {
        let e = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;");
        let mut b = String::new();
        if self.calls == 0 {
            b.push_str(&format!("<h1>{}</h1><p class=lede>{} of {} questions follow a pattern already seen twice. That is a hint, not a result: log each request with its response to get a checked number.</p>", self.headline(), count(self.no_reply_repeats as f64), count(self.no_reply as f64)));
        } else {
            b.push_str(&format!("<h1><span class=hero>{}</span> of these LLM calls were not needed</h1><p class=lede>pankhllm would have given the identical outcome for {} of {} calls.{}</p><div class=tiles>", pct(self.share), count(self.same as f64), count(self.calls as f64), self.monthly().map(|m| format!(" {}", e(&m))).unwrap_or_default()));
            let mut tile = |k: &str, v: String, of: String| b.push_str(&format!("<div class=tile><div class=k>{}</div><div class=v>{}</div><div class=of>{}</div></div>", e(k), e(&v), e(&of)));
            for (k, v, of) in self.savings() {
                tile(&format!("{k} saved"), v, of);
            }
            if let Some(a) = self.agreement {
                tile("Same decision as the LLM", pct(a), format!("{} differed", count(self.different as f64)));
            }
            b.push_str("</div>");
        }
        if !self.curve.is_empty() {
            b.push_str(&self.chart());
        }
        if !self.tools.is_empty() {
            b.push_str("<section><h2>Tool by tool</h2><p>\u{201c}At least\u{201d} is the agreement this sample proves with 95% confidence.</p><div class=scroll><table><thead><tr><th>Tool<th class=n>LLM made<th class=n>pankhllm made<th class=n>Identical<th class=n>At least<th>Verdict</thead><tbody>");
            for t in &self.tools {
                let (a, l) = if t.decided == 0 { ("\u{2013}".into(), "\u{2013}".into()) } else { (pct(t.same as f64 / t.decided as f64), pct(t.at_least)) };
                let icon = match t.verdict { "ready" => "\u{2713}", "promising" => "\u{25cb}", "differs" | "acts" => "!", _ => "\u{2026}" };
                b.push_str(&format!("<tr><td><code>{}</code><td class=n>{}<td class=n>{}<td class=n>{a}<td class=n>{l}<td><span class=\"mark {}\">{icon}</span> {}", e(&t.tool), count(t.calls as f64), count(t.decided as f64), t.verdict, Self::verdict(t)));
            }
            b.push_str("</tbody></table></div></section>");
        }
        if !self.differences.is_empty() {
            b.push_str("<section><h2>Where it would have differed</h2><p>Either side may be right. Check these before switching a tool on.</p><div class=scroll><table><thead><tr><th class=n>Times<th>pankhllm chose<th>But<th>Pattern</thead><tbody>");
            for d in self.differences.iter().take(12) {
                b.push_str(&format!("<tr><td class=n>{}<td><code>{}</code><td>{}<td class=q>{}", count(d.count as f64), e(&d.tool), e(&d.reason), e(d.pattern.as_deref().unwrap_or("\u{2013}"))));
            }
            b.push_str("</tbody></table></div></section>");
        }
        if !self.patterns.is_empty() {
            b.push_str("<section><h2>Most repeated questions</h2><p>Codes, dates, numbers and names are replaced with placeholders.</p><div class=scroll><table><thead><tr><th>Pattern<th class=n>Asked<th class=n>Answered by pankhllm</thead><tbody>");
            for p in &self.patterns {
                b.push_str(&format!("<tr><td class=q>{}<td class=n>{}<td class=n>{}", e(&p.pattern), count(p.calls as f64), count(p.same as f64)));
            }
            b.push_str("</tbody></table></div></section>");
        }
        if let Some(c) = self.config() {
            b.push_str(&format!("<section><h2>Switch on what is ready</h2><p>Merge this into <code>pankhllm.yaml</code> and run <code>pankhllm mine --apply</code> every night, which trains the decision model. Everything else keeps going to your LLM.</p><pre>{}</pre></section>", e(&c)));
        }
        b.push_str("<section><h2>How this was measured</h2><ul><li>The log was replayed in order through pankhllm\u{2019}s own router, starting with nothing learned. It learned only from calls it would have passed on, as it does live.<li>A call counts as saved only when the tool and every argument, or the full text of a repeated request, are identical to what the LLM returned.<li>No model was called and nothing left this machine.");
        for n in self.notes() {
            b.push_str(&format!("<li>{}", e(&n)));
        }
        b.push_str("</ul></section>");
        include_str!("savings.html").replace("{{body}}", &b)
    }

    fn chart(&self) -> String {
        let (w, h, l, t, bottom) = (720.0, 240.0, 56.0, 14.0, 30.0);
        let top = [0.25, 0.5, 0.75, 1.0].into_iter().find(|m| self.curve.iter().all(|p| p.share <= *m)).unwrap_or(1.0);
        let x = |i: usize| l + (w - l - 72.0) * i as f64 / (self.curve.len() - 1) as f64;
        let y = |v: f64| t + (h - t - bottom) * (1.0 - v / top);
        let mut s = String::from("<section><h2>As it learns</h2><p>Share of calls answered without the LLM, through the log.</p><div class=chart><svg viewBox=\"0 0 720 240\" role=img aria-label=\"Share of calls answered without the LLM in each tenth of the log\">");
        let steps = if top <= 0.5 { 5 } else { (top * 4.0) as usize };
        for k in 0..=steps {
            let v = top * k as f64 / steps as f64;
            let label = format!("{:.0}%", v * 100.0);
            s.push_str(&format!("<line class=grid x1={l} x2={} y1={y:.1} y2={y:.1} /><text x={} y={:.1} text-anchor=end>{label}</text>", w - 72.0, l - 8.0, y(v) + 4.0, y = y(v)));
        }
        let pts: Vec<String> = self.curve.iter().enumerate().map(|(i, p)| format!("{:.1},{:.1}", x(i), y(p.share))).collect();
        let last = self.curve.len() - 1;
        s.push_str(&format!("<polygon class=area points=\"{},{:.1} {} {:.1},{:.1}\" /><polyline class=line points=\"{}\" />", l, y(0.0), pts.join(" "), x(last), y(0.0), pts.join(" ")));
        s.push_str(&format!("<circle class=dot cx={:.1} cy={:.1} r=5 /><text class=end x={:.1} y={:.1}>{}</text>", x(last), y(self.curve[last].share), x(last) + 10.0, y(self.curve[last].share) + 4.0, pct(self.curve[last].share)));
        s.push_str(&format!("<text x={l} y={0}>First calls</text><text x={1:.1} y={0} text-anchor=end>Latest calls</text>", h - 8.0, x(last)));
        let half = (x(1) - x(0)) / 2.0;
        for (i, p) in self.curve.iter().enumerate() {
            let tip = format!("Calls {}\u{2013}{}: {}", count(p.from as f64), count(p.to as f64), pct(p.share));
            s.push_str(&format!("<g class=hit tabindex=0 aria-label=\"{tip}\" data-tip=\"{tip}\"><rect x={:.1} y={t} width={:.1} height={:.1} /><line x1={3:.1} x2={3:.1} y1={t} y2={4:.1} /><circle cx={3:.1} cy={5:.1} r=5 /></g>", x(i) - half, half * 2.0, h - t - bottom, x(i), y(0.0), y(p.share)));
        }
        s.push_str("</svg><div class=tip hidden></div></div><details><summary>Show as a table</summary><table><thead><tr><th>Calls<th class=n>Answered without the LLM</thead><tbody>");
        for p in &self.curve {
            s.push_str(&format!("<tr><td>{}\u{2013}{}<td class=n>{}", count(p.from as f64), count(p.to as f64), pct(p.share)));
        }
        s + "</tbody></table></details></section>"
    }
}
