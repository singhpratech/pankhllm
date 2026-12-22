//! pankhllm's decision path without the server: the same `native`, `slots` and `learn` sources the
//! router compiles, and the same steps as `Router::engine_plan`. `demo/build.sh` fails if the two
//! ever disagree on the 2,000 benchmark questions.
#![allow(dead_code)]

#[path = "../../src/learn.rs"]
mod learn;
#[path = "../../src/native.rs"]
mod native;
#[path = "../../src/slots.rs"]
mod slots;

/// The two helpers those modules borrow from the rest of the router.
mod cache {
    use std::hash::{Hash, Hasher};
    pub fn hash64(s: &str) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        s.hash(&mut h);
        h.finish()
    }
    pub fn cosine(_: &[f32], _: &[f32]) -> f64 {
        0.0
    }
}
mod store {
    pub fn now_ms() -> i64 {
        0
    }
}

use std::collections::BTreeMap;

use serde_json::{json, Map, Value};
use slots::{FillError, Slot};

const CONSENSUS: f64 = 0.55; // decisions.consensus_confidence
const MIN_CONFIDENCE: f64 = 0.85; // decisions.min_confidence
const MIN_KNOWN: f64 = 0.7; // decisions.min_known_words
const REJECT: &str = "UNSUPPORTED";

#[derive(serde::Deserialize)]
struct Param {
    #[serde(default)]
    description: String,
    #[serde(rename = "type", default = "string")]
    kind: String,
    #[serde(default)]
    values: Vec<String>,
    #[serde(default)]
    aliases: BTreeMap<String, Vec<String>>,
    pattern: Option<String>,
    min: Option<f64>,
    max: Option<f64>,
    #[serde(default)]
    optional: bool,
    default: Option<Value>,
}
fn string() -> String {
    "string".into()
}

#[derive(serde::Deserialize)]
struct Operation {
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    params: BTreeMap<String, Param>,
}

pub struct Demo {
    model: native::NativeModel,
    ops: Vec<(String, Vec<Slot>)>,
    about: BTreeMap<String, String>,
    all: Vec<Slot>,
}

type Fit = (String, Map<String, Value>, Vec<String>);

impl Demo {
    /// `{"operations": [...], "model": {...}}`: the catalog and the exported plan model.
    pub fn new(bundle: &str) -> Option<Self> {
        let mut v: Value = serde_json::from_str(bundle).ok()?;
        let operations: Vec<Operation> = serde_json::from_value(v["operations"].take()).ok()?;
        let model = serde_json::from_value(v["model"].take()).ok()?;
        let slots = |o: &Operation| -> Option<Vec<Slot>> {
            o.params
                .iter()
                .map(|(k, p)| {
                    let pattern = match &p.pattern {
                        Some(p) => Some(regex::Regex::new(&format!("^(?:{p})$")).ok()?),
                        None => None,
                    };
                    Some(Slot { name: k.clone(), kind: p.kind.clone(), values: p.values.clone(), aliases: p.aliases.clone(), pattern, min: p.min, max: p.max, optional: p.optional, default: p.default.clone() })
                })
                .collect()
        };
        let ops = operations.iter().map(|o| Some((o.name.clone(), slots(o)?))).collect::<Option<Vec<_>>>()?;
        let all = operations.iter().map(slots).collect::<Option<Vec<_>>>()?.into_iter().flatten().collect();
        // `PlanOperation::about`.
        let about = operations.iter().map(|o| (o.name.clone(), [&o.name, &o.description].into_iter().chain(o.params.values().map(|p| &p.description)).cloned().collect::<Vec<_>>().join(" "))).collect();
        Some(Self { model, ops, about, all })
    }

    /// `Router::structural_fits`.
    fn fits(&self, q: &str) -> (Vec<Fit>, Vec<(usize, usize, Vec<String>)>) {
        let evidence = slots::enum_evidence(q, &self.all);
        let complete = |p: &Map<String, Value>| slots::uses_every_typed_value_with(q, p, &[], &evidence);
        let mut out: Vec<Fit> = Vec::new();
        for (name, sl) in &self.ops {
            match slots::fill(q, sl, &[], &Map::new()) {
                Ok(params) if complete(&params) => out.push((name.clone(), params, vec![])),
                Err(FillError::NeedsChoice(names)) => {
                    let mut tmp = Map::new();
                    for n in &names {
                        if let Some(v) = sl.iter().find(|s| &s.name == n).and_then(|s| s.values.first()) {
                            tmp.insert(n.clone(), json!(v));
                        }
                    }
                    if let Ok(params) = slots::fill(q, sl, &[], &tmp) {
                        let mut check = params.clone();
                        names.iter().for_each(|n| {
                            check.remove(n);
                        });
                        if complete(&check) {
                            out.push((name.clone(), params, names));
                        }
                    }
                }
                _ => {}
            }
        }
        if out.len() > 1 {
            let used = |p: &Map<String, Value>, unnamed: &[String]| {
                let vals: Vec<String> = p.iter().filter(|(k, _)| !unnamed.contains(k)).filter_map(|(_, v)| v.as_str().map(str::to_lowercase)).collect();
                evidence.iter().filter(|(_, _, vs)| vs.iter().any(|v| vals.contains(v))).count()
            };
            let best = out.iter().map(|(_, p, u)| used(p, u)).max().unwrap_or(0);
            out.retain(|(_, p, u)| used(p, u) == best);
        }
        (out, evidence)
    }

    /// `Router::engine_plan`. `{"op", "params"}` when decided, `{"llm": reason}` when not.
    pub fn decide(&self, q: &str) -> Value {
        let shape = learn::abstract_question(q, &learn::typed_spans_with_vocab(q, &[]));
        let llm = |why: &str| json!({"llm": why, "shape": shape});
        let (fits, evidence) = self.fits(q);
        let mut names: Vec<String> = self.ops.iter().map(|(n, _)| n.clone()).filter(|n| fits.is_empty() || fits.iter().any(|(f, _, _)| f == n)).collect();
        names.push(REJECT.into());
        let Some((label, p)) = self.model.choose(&shape, &names) else { return llm("nothing fits") };
        if label == REJECT {
            return if fits.is_empty() && p >= MIN_CONFIDENCE { llm("not a lookup") } else { llm("unsure") };
        }
        if !fits.is_empty() {
            let every: Vec<String> = self.ops.iter().map(|(n, _)| n.clone()).chain([REJECT.to_string()]).collect();
            if let Some((free, _)) = self.model.choose(&shape, &every) {
                if free != label && free != REJECT && !fits.iter().any(|(n, _, _)| *n == free) {
                    return llm("unsure");
                }
            }
        }
        let Some((_, params, unnamed)) = fits.into_iter().find(|(n, _, _)| *n == label) else { return llm("nothing fits") };
        if self.model.known_ratio(&shape) < MIN_KNOWN {
            return llm("unfamiliar");
        }
        // The plan model has no labels for enum values, so an unnamed one always goes to the LLM.
        if p < CONSENSUS.max(self.model.recommended_threshold.unwrap_or(0.0)) || !unnamed.is_empty() {
            return llm("unsure");
        }
        if let Some(phrase) = slots::unused_phrase(q, &params, &evidence, &self.about[&label]) {
            return json!({"llm": "no place", "phrase": phrase, "shape": shape});
        }
        json!({"op": label, "params": params, "shape": shape})
    }
}

// The browser side: strings cross as (pointer, length) in the module's own memory.
static mut DEMO: Option<Demo> = None;
static mut OUT: Vec<u8> = Vec::new();

#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()) as *mut u8
}

/// Takes back a buffer from `alloc` that the page has filled.
unsafe fn take(ptr: *mut u8, len: usize) -> String {
    String::from_utf8_lossy(&Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len))).into_owned()
}

/// # Safety
/// `ptr` must come from `alloc(len)` and is freed here. The module is single-threaded.
#[no_mangle]
pub unsafe extern "C" fn load(ptr: *mut u8, len: usize) -> bool {
    let demo = Demo::new(&take(ptr, len));
    let ok = demo.is_some();
    *std::ptr::addr_of_mut!(DEMO) = demo;
    ok
}

/// Returns the length of the JSON answer, readable at `out()` until the next call.
/// # Safety
/// As `load`.
#[no_mangle]
pub unsafe extern "C" fn decide(ptr: *mut u8, len: usize) -> usize {
    let q = take(ptr, len);
    let out = &mut *std::ptr::addr_of_mut!(OUT);
    *out = (*std::ptr::addr_of!(DEMO)).as_ref().map(|d| d.decide(&q).to_string()).unwrap_or_default().into_bytes();
    out.len()
}

/// # Safety
/// As `load`.
#[no_mangle]
pub unsafe extern "C" fn out() -> *const u8 {
    (*std::ptr::addr_of!(OUT)).as_ptr()
}
