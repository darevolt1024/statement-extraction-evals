"""Prompt and output parsing shared by every model, so all systems get the same task."""
import json, re

SYSTEM = (
    "You extract bank statement transactions from text copied out of a PDF. "
    "Return only JSON with keys opening_balance, closing_balance and transactions. "
    "Each transaction has date (YYYY-MM-DD), description (as printed, one line), "
    "amount (number, negative for money out) and balance (number, negative if overdrawn). "
    "List transactions oldest first. Opening, closing, brought forward and carried forward balance rows are not transactions."
)


def messages(text):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def target(truth):
    return json.dumps(truth, separators=(",", ":"))


def parse(raw):
    """Model output to dict, or None. Tolerates code fences and text around the JSON."""
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < 0:
        return None
    try:
        out = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) and isinstance(out.get("transactions"), list) else None
