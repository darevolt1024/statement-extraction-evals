"""Run a local MLX model (optionally with a LoRA adapter) over a split.

    python run_local.py test_in base
    python run_local.py test_ood lora --adapter adapters
"""
import argparse, json, time
from pathlib import Path
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
from common import messages, parse

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

ap = argparse.ArgumentParser()
ap.add_argument("split"); ap.add_argument("name")
ap.add_argument("--adapter"); ap.add_argument("--limit", type=int)
a = ap.parse_args()

model, tok = load(MODEL, adapter_path=a.adapter)
rows = [json.loads(l) for l in open(f"data/{a.split}.jsonl")][: a.limit]
Path("preds").mkdir(exist_ok=True)
out = open(f"preds/{a.name}__{a.split}.jsonl", "w")
greedy = make_sampler(temp=0.0)
for i, x in enumerate(rows):
    prompt = tok.apply_chat_template(messages(x["text"]), add_generation_prompt=True, tokenize=False)
    t0 = time.time()
    raw = generate(model, tok, prompt=prompt, max_tokens=2600, sampler=greedy)
    out.write(json.dumps({**x, "raw": raw, "pred": parse(raw), "secs": round(time.time() - t0, 2)}) + "\n")
    out.flush()
    if i % 10 == 0:
        print(i, round(time.time() - t0, 1), "s", flush=True)
