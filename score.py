"""Score prediction files against ground truth.

    python score.py preds/*.jsonl          # prints one table row per file
    python score.py preds/x.jsonl --fails 5  # also prints 5 failed examples

Metrics
- valid:      output parsed as JSON with a transactions list
- txn F1:     a transaction counts only if date, description, amount and balance are all right
- field acc:  per field, share of gold transactions where that field is right (missing = wrong)
- exact:      whole statement right (balances and every transaction, nothing extra)
- check:      label-free test usable in production: opening + amounts must walk through every
              balance to the closing balance. We report how well passing it predicts "exact".
"""
import json, sys, difflib
from collections import defaultdict

FIELDS = ["date", "description", "amount", "balance"]


def num(x):
    try:
        return round(float(x), 2)
    except (TypeError, ValueError):
        return None


def norm(t):
    return {"date": str(t.get("date", "")).strip(), "description": " ".join(str(t.get("description", "")).split()).upper(),
            "amount": num(t.get("amount")), "balance": num(t.get("balance"))}


def chain_ok(p):
    o, c = num(p.get("opening_balance")), num(p.get("closing_balance"))
    if o is None or c is None:
        return False
    bal = o
    for t in p["transactions"]:
        if not isinstance(t, dict):
            return False
        a, b = num(t.get("amount")), num(t.get("balance"))
        if a is None or b is None or abs(bal + a - b) > 0.005:
            return False
        bal = b
    return abs(bal - c) <= 0.005


def score_one(truth, pred):
    g = [norm(t) for t in truth["transactions"]]
    r = {"n_gold": len(g), "n_pred": 0, "n_ok": 0, "field": defaultdict(int), "valid": pred is not None,
         "bal_ok": 0, "exact": False, "check": False}
    if pred is None:
        return r
    p = [norm(t) for t in pred["transactions"] if isinstance(t, dict)]
    r["n_pred"] = len(p)
    key = lambda t: (t["date"], t["amount"])
    sm = difflib.SequenceMatcher(a=[key(t) for t in g], b=[key(t) for t in p], autojunk=False)
    for blk in sm.get_matching_blocks():
        for i in range(blk.size):
            gt, pt = g[blk.a + i], p[blk.b + i]
            ok = [f for f in FIELDS if gt[f] == pt[f]]
            for f in ok:
                r["field"][f] += 1
            r["n_ok"] += len(ok) == 4
    r["bal_ok"] = (num(pred.get("opening_balance")) == truth["opening_balance"]) + \
                  (num(pred.get("closing_balance")) == truth["closing_balance"])
    r["exact"] = r["n_ok"] == len(g) == len(p) and r["bal_ok"] == 2
    r["check"] = chain_ok(pred)
    return r


def summarise(rows):
    n = len(rows)
    G, P, OK = (sum(r[k] for r in rows) for k in ("n_gold", "n_pred", "n_ok"))
    prec, rec = OK / max(P, 1), OK / max(G, 1)
    passed = [r for r in rows if r["check"]]
    s = {"n": n, "valid": sum(r["valid"] for r in rows) / n,
         "txn_f1": 2 * prec * rec / max(prec + rec, 1e-9),
         **{f"acc_{f}": sum(r["field"][f] for r in rows) / max(G, 1) for f in FIELDS},
         "balances": sum(r["bal_ok"] for r in rows) / (2 * n),
         "exact": sum(r["exact"] for r in rows) / n,
         "check_pass": len(passed) / n,
         "exact_if_pass": sum(r["exact"] for r in passed) / len(passed) if passed else float("nan"),
         "exact_if_fail": sum(r["exact"] for r in rows if not r["check"]) / (n - len(passed)) if n > len(passed) else float("nan")}
    return s


def load(path):
    return [json.loads(l) for l in open(path)]


if __name__ == "__main__":
    args = sys.argv[1:]
    fails = int(args[args.index("--fails") + 1]) if "--fails" in args else 0
    files = [a for a in args if a.endswith(".jsonl")]
    cols = ["valid", "txn_f1", "acc_date", "acc_description", "acc_amount", "acc_balance", "balances", "exact",
            "check_pass", "exact_if_pass", "exact_if_fail"]
    print(f"{'file':38}{'n':>5}" + "".join(f"{c[:13]:>14}" for c in cols))
    for fpath in files:
        recs = load(fpath)
        rows = [score_one(x["truth"], x["pred"]) for x in recs]
        s = summarise(rows)
        print(f"{fpath.split('/')[-1]:38}{s['n']:>5}" + "".join(f"{s[c]:>14.3f}" for c in cols))
        shown = 0
        for x, r in zip(recs, rows):
            if shown < fails and not r["exact"]:
                shown += 1
                print("\n--- FAIL", x["id"], "layout", x["layout"], "| check passed:", r["check"])
                print(x["text"][:1500])
                print("GOLD", json.dumps(x["truth"])[:800])
                print("RAW ", x["raw"][:800])
