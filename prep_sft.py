"""Turn train/valid splits into chat-format files for mlx_lm.lora (data/sft/)."""
import json
from pathlib import Path
from common import messages, target

Path("data/sft").mkdir(parents=True, exist_ok=True)
for split in ["train", "valid"]:
    with open(f"data/sft/{split}.jsonl", "w") as f:
        for l in open(f"data/{split}.jsonl"):
            x = json.loads(l)
            msgs = messages(x["text"]) + [{"role": "assistant", "content": target(x["truth"])}]
            f.write(json.dumps({"messages": msgs}) + "\n")
print("ok")
