#!/usr/bin/env python3
"""Write a synthetic online-shop agent log to try `pankhllm savings` on.

    python3 evals/savings/gen.py 3000 > shop-log.jsonl
    pankhllm savings shop-log.jsonl --html report.html

The shop, orders, prices and timings are invented, and so is how often questions repeat. The
result shows what the report looks like; it says nothing about your traffic.
"""
import json, random, sys

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
R = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 7)

def tool(name, description, **props):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": list(props)}}}

ORDER = {"type": "string", "pattern": r"ORD-\d{4}"}
TOOLS = [
    tool("order_status", "Where an order is and when it arrives", order=ORDER),
    tool("refund_status", "Whether a refund has been paid", order=ORDER),
    tool("cancel_order", "Cancel an order", order=ORDER),
    tool("stock_level", "Units in stock for a product", sku={"type": "string", "pattern": r"SKU-\d{3}"}),
    tool("top_products", "Best sellers in a month", n={"type": "integer"}, month={"type": "string", "pattern": r"\d{4}-\d{2}"}),
]
ASK = {
    "order_status": (38, ["where is order {o}?", "where is my order {o}", "track {o}", "has {o} shipped yet?", "when will {o} arrive?",
        "status of {o}", "any news on {o}?", "is {o} on its way", "delivery date for {o}?", "hi, can you check where {o} is please",
        "{o} still not here, where is it?", "my parcel {o} is late, what's happening"]),
    "refund_status": (16, ["refund status for {o}", "has the refund for {o} been paid?", "when do I get my money back for {o}?",
        "did my refund on {o} go through", "still waiting for the refund on {o}", "where is my refund for {o}?"]),
    "cancel_order": (7, ["cancel order {o}", "please cancel {o}", "I want to cancel {o}", "stop {o} before it ships"]),
    "stock_level": (14, ["is {s} in stock?", "how many {s} are left?", "stock for {s}", "do you have {s} available", "{s} availability?"]),
    "top_products": (8, ["top {n} products in {m}", "best {n} sellers for {m}", "top {n} products last month"]),
    None: (17, ["what is your returns policy?", "do you ship to Norway?", "write a short apology for a late parcel", "thanks, that's all",
        "why was I charged twice for {o}?", "which gift would suit a ten year old?", "{o} arrived broken, what now?", "can I change the address on {o}"]),
}
RESULT = {"order_status": lambda: {"status": R.choice(["in transit", "delivered", "packed"]), "eta": f"2026-12-{R.randint(10, 28)}"},
          "refund_status": lambda: {"refund": R.choice(["paid", "pending"])}, "cancel_order": lambda: {"cancelled": True},
          "stock_level": lambda: {"units": R.randint(0, 90)}, "top_products": lambda: {"items": ["mug", "lamp", "rug"]}}

def emit(at, messages, reply, tokens_in, tokens_out):
    print(json.dumps({"timestamp": round(at, 1), "latency_ms": R.randint(700, 2600), "request": {"model": "gpt", "messages": messages, "tools": TOOLS},
                      "response": {"choices": [{"message": reply}], "usage": {"prompt_tokens": tokens_in, "completion_tokens": tokens_out}}}))

system = {"role": "system", "content": "You help customers of a small online shop."}
at, made = 1762732800.0, 0  # 2025-11-10
while made < N:
    at += R.expovariate(1 / 2000)
    month = "2025-10" if at < 1764547200 else "2025-11"  # what "last month" means on that day
    name = R.choices(list(ASK), [w for w, _ in ASK.values()])[0]
    phrasings = ASK[name][1]
    text = R.choices(phrasings, [1 / (i + 1) for i in range(len(phrasings))])[0]
    o, s, n, m = f"ORD-{R.randint(1000, 9999)}", f"SKU-{R.randint(100, 140)}", R.choice([3, 5, 10]), f"2025-{R.randint(1, 11):02d}"
    q = text.format(o=o, s=s, n=n, m=m)
    q = R.choice([q, q, q, q[0].upper() + q[1:], q.rstrip("?")])
    ask = [system, {"role": "user", "content": q}]
    if name is None:
        emit(at, ask, {"role": "assistant", "content": f"Here is a helpful answer ({R.randint(1, 9)})."}, R.randint(620, 700), R.randint(60, 200))
        made += 1
        continue
    args = {"order_status": {"order": o}, "refund_status": {"order": o}, "cancel_order": {"order": o}, "stock_level": {"sku": s},
            "top_products": {"n": n, "month": month if "last month" in text else m}}[name]
    call = {"id": f"call_{made}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    emit(at, ask, {"role": "assistant", "content": None, "tool_calls": [call]}, R.randint(620, 700), R.randint(18, 40))
    result = {"error": "timeout"} if R.random() < 0.02 else RESULT[name]()
    emit(at + 3, ask + [{"role": "assistant", "content": None, "tool_calls": [call]}, {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)}],
         {"role": "assistant", "content": f"Here is what I found: {json.dumps(result)}"}, R.randint(680, 760), R.randint(30, 90))
    made += 2
