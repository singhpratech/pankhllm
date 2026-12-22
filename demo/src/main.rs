//! `decide bundle.json questions.jsonl`: one decision per line, to compare with the real router.
use std::io::BufRead;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let demo = pankhllm_demo::Demo::new(&std::fs::read_to_string(&a[1]).unwrap()).expect("bad bundle");
    for line in std::io::BufReader::new(std::fs::File::open(&a[2]).unwrap()).lines() {
        let v: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
        let mut d = demo.decide(v["question"].as_str().unwrap());
        d["question"] = v["question"].clone();
        d["label"] = v["label"].clone();
        println!("{d}");
    }
}
