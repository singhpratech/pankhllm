#!/bin/sh
# Rebuild the website's live demo, and fail if it ever disagrees with the real router.
#
#   demo/build.sh router.yaml models.json questions.jsonl
#
# router.yaml   evals/pharma-kpi/router.yaml, with `store.path` at the trained trace store
# models.json   pankhllm -c router.yaml export-models models.json
# questions     python3 evals/pharma-kpi/gen.py 2000 --heldout > questions.jsonl
#
# Then redraw the artwork from the decisions it prints: see site/readme/build.py.
set -eu
[ $# -eq 3 ] || { sed -n '4,10p' "$0"; exit 2; }
cd "$(dirname "$0")/.."
work=$(mktemp -d)
python3 - "$1" "$2" > "$work/demo.json" <<'PY'
import json, sys, yaml
model = json.load(open(sys.argv[2]))["models"]["plan"]
model["weights"] = [{k: round(v, 4) for k, v in w.items()} for w in model["weights"]]
print(json.dumps({"operations": yaml.safe_load(open(sys.argv[1]))["planner"]["operations"], "model": model}, separators=(",", ":")), end="")
PY
cargo build --release
cargo build --release --manifest-path demo/Cargo.toml --bin decide
# The site is public: keep this machine's home folder out of the binary.
RUSTFLAGS="--remap-path-prefix=$HOME=/build" cargo build --release --manifest-path demo/Cargo.toml --lib --target wasm32-unknown-unknown
"${CARGO_TARGET_DIR:-demo/target}/release/decide" "$work/demo.json" "$3" > "$work/decisions.jsonl"
grep '"op":' "$work/decisions.jsonl" > "$work/decided.jsonl"
grep -v '"op":' "$work/decisions.jsonl" > "$work/passed.jsonl"
router="${CARGO_TARGET_DIR:-target}/release/pankhllm"
"$router" -c "$1" decide-eval "$work/decided.jsonl" | grep 'decided without a model.*(100.0%)' || { echo "the router passes on a question the demo decides"; exit 1; }
"$router" -c "$1" decide-eval "$work/passed.jsonl" | grep 'decided without a model: 0 ' || { echo "the router decides a question the demo passes on"; exit 1; }
cp "${CARGO_TARGET_DIR:-demo/target}/wasm32-unknown-unknown/release/pankhllm_demo.wasm" site/demo.wasm
cp "$work/demo.json" site/demo.json
echo "site/demo.wasm and site/demo.json updated; decisions in $work/decisions.jsonl"
