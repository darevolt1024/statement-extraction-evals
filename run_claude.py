"""Run a Claude model over a split (needs ANTHROPIC_API_KEY).

    python run_claude.py test_in claude-haiku-5-5
"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import anthropic
from common import SYSTEM, parse

split, model = sys.argv[1], sys.argv[2]
client = anthropic.Anthropic(max_retries=6)
rows = [json.loads(l) for l in open(f"data/{split}.jsonl")]


def run(x):
    t0 = time.time()
    msg = client.messages.create(model=model, max_tokens=16000, system=SYSTEM,
                                 messages=[{"role": "user", "content": x["text"]}])
    raw = "".join(b.text for b in msg.content if b.type == "text")
    return {**x, "raw": raw, "pred": parse(raw), "secs": round(time.time() - t0, 2),
            "stop": msg.stop_reason, "blocks": [b.type for b in msg.content],
            "usage": {"in": msg.usage.input_tokens, "out": msg.usage.output_tokens}}


Path("preds").mkdir(exist_ok=True)
with ThreadPoolExecutor(6) as pool, open(f"preds/{model}__{split}.jsonl", "w") as out:
    for r in pool.map(run, rows):
        out.write(json.dumps(r) + "\n")
print("done", model, split)
