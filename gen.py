"""Generate synthetic bank statements as PDF-extracted text, with exact ground truth.

Every bank here is fictional. Layouts A-D are used for training; layouts E and F (hard) are held out
to test whether the model learned the task or only memorised four templates.

    python gen.py            # writes data/{train,valid,test_in,test_ood,test_hard}.jsonl
"""
import json, random
from datetime import date, timedelta
from pathlib import Path

MERCHANTS = [
    "POS PURCHASE CHOPPIES {town}", "POS PURCHASE SEFALANA {town}", "POS PURCHASE SPAR {town}",
    "ORANGE MONEY TRANSFER 7{phone}", "MYZAKA PAYMENT 7{phone}", "BPC PREPAID ELECTRICITY",
    "ATM WITHDRAWAL {mall}", "WUC WATER ACCOUNT {ref}", "MASCOM AIRTIME 7{phone}",
    "BTC FIBRE DEBIT ORDER", "TRANSFER TO SAVINGS {ref}", "ENGEN FUEL {town}",
    "PULA MEDICAL AID PREMIUM", "SCHOOL FEES {ref}", "RENT {ref} PLOT {plot}",
]
CREDITS = ["SALARY {employer}", "TRANSFER FROM 7{phone}", "REFUND {ref}", "INTEREST CREDIT", "CASH DEPOSIT {town}"]
FEES = ["MONTHLY SERVICE FEE", "SMS NOTIFICATION FEE", "CASH HANDLING FEE"]
TOWNS = ["GABORONE", "FRANCISTOWN", "MAUN", "PALAPYE", "KASANE", "LOBATSE", "SEROWE", "MOLEPOLOLE"]
MALLS = ["GAME CITY", "RIVERWALK", "AIRPORT JUNCTION", "MAIN MALL", "BBS MALL"]
EMPLOYERS = ["MOTSWEDI HOLDINGS", "LESEDI LOGISTICS", "TAU ENGINEERING", "NARE RETAIL GROUP"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def fill(t, r):
    return t.format(town=r.choice(TOWNS), mall=r.choice(MALLS), employer=r.choice(EMPLOYERS),
                    phone=r.randint(1000000, 9999999), ref=f"REF{r.randint(10000, 99999)}",
                    plot=r.randint(1000, 79999))


def make_truth(r, ntx=(4, 12)):
    start = date(r.choice([2025, 2026]), r.randint(1, 12), 1)
    opening = round(r.uniform(-2000, 40000), 2)
    bal, d, txns = opening, start, []
    for _ in range(r.randint(*ntx)):
        d += timedelta(days=r.randint(0, 3))
        kind = r.random()
        if kind < 0.2:
            desc, amt = fill(r.choice(CREDITS), r), round(r.uniform(50, 25000), 2)
        elif kind < 0.3:
            desc, amt = r.choice(FEES), -round(r.uniform(5, 120), 2)
        else:
            desc, amt = fill(r.choice(MERCHANTS), r), -round(r.uniform(10, 9000), 2)
        bal = round(bal + amt, 2)
        txns.append({"date": d.isoformat(), "description": desc, "amount": amt, "balance": bal})
    return {"opening_balance": opening, "closing_balance": bal, "transactions": txns}, start


def n_en(x):  # 1,234.56
    return f"{abs(x):,.2f}"


def n_eu(x):  # 1 234,56
    return f"{abs(x):,.2f}".replace(",", " ").replace(".", ",")


def pad(cols, widths, r):
    # Text pulled from a PDF keeps rough columns, with uneven gaps.
    return "".join(c.ljust(w + r.randint(0, 2)) for c, w in zip(cols, widths)).rstrip()


def acct(r):
    return f"{r.randint(1000, 9999)}{r.randint(100000, 999999)}"


def layout_a(t, start, r):  # Debit / Credit columns, DD/MM/YYYY, brought-forward row
    out = ["KALAHARI BANK BOTSWANA", f"Account statement  Acc no {acct(r)}", ""]
    out.append(pad(["Date", "Description", "Debit", "Credit", "Balance"], [12, 38, 12, 12, 12], r))
    out.append(pad([start.strftime("%d/%m/%Y"), "BALANCE BROUGHT FORWARD", "", "", n_en(t["opening_balance"]) + ("-" if t["opening_balance"] < 0 else "")], [12, 38, 12, 12, 12], r))
    for x in t["transactions"]:
        d = date.fromisoformat(x["date"]).strftime("%d/%m/%Y")
        deb, cred = (n_en(x["amount"]), "") if x["amount"] < 0 else ("", n_en(x["amount"]))
        bal = n_en(x["balance"]) + ("-" if x["balance"] < 0 else "")
        out.append(pad([d, x["description"], deb, cred, bal], [12, 38, 12, 12, 12], r))
    out.append(f"Closing balance  {n_en(t['closing_balance'])}{'-' if t['closing_balance'] < 0 else ''}")
    return "\n".join(out)


def layout_b(t, start, r):  # one signed Amount column, "12 Nov 2026"
    out = ["MOPHANE SAVINGS BANK", f"Statement for account {acct(r)}",
           f"Opening balance: P{t['opening_balance']:,.2f}", ""]
    out.append(pad(["Date", "Transaction", "Amount (P)", "Balance (P)"], [14, 40, 14, 14], r))
    for x in t["transactions"]:
        d = date.fromisoformat(x["date"])
        out.append(pad([f"{d.day:02d} {MONTHS[d.month-1]} {d.year}", x["description"],
                        f"{x['amount']:,.2f}", f"{x['balance']:,.2f}"], [14, 40, 14, 14], r))
    out.append(f"Closing balance: P{t['closing_balance']:,.2f}")
    return "\n".join(out)


def layout_c(t, start, r):  # CR/DR suffixes, long descriptions wrap onto a second line
    out = ["OKAVANGO TRUST BANK LIMITED", f"Customer statement   Account: {acct(r)}", ""]
    out.append(pad(["Posted", "Narrative", "Amount", "Balance"], [11, 30, 14, 14], r))
    sfx = lambda v: f"{n_en(v)} {'CR' if v >= 0 else 'DR'}"
    out.append(pad(["", "OPENING BALANCE", "", sfx(t["opening_balance"])], [11, 30, 14, 14], r))
    for x in t["transactions"]:
        d = date.fromisoformat(x["date"]).strftime("%d.%m.%y")
        desc = x["description"]
        if len(desc) > 26:
            cut = desc.rfind(" ", 0, 26)
            out.append(pad([d, desc[:cut], sfx(x["amount"]), sfx(x["balance"])], [11, 30, 14, 14], r))
            out.append(" " * 11 + desc[cut + 1:])
        else:
            out.append(pad([d, desc, sfx(x["amount"]), sfx(x["balance"])], [11, 30, 14, 14], r))
    out.append(pad(["", "CLOSING BALANCE", "", sfx(t["closing_balance"])], [11, 30, 14, 14], r))
    return "\n".join(out)


def layout_d(t, start, r):  # ISO dates, "1 234,56" numbers, page header repeated mid-table
    head = [pad(["Datum/Date", "Omschrijving/Details", "Bedrag", "Saldo"], [12, 40, 14, 14], r)]
    out = ["TSWANA MUTUAL BANK", f"Rekening/Account {acct(r)}   Page 1 of 2",
           f"Opening balance {'-' if t['opening_balance'] < 0 else ''}{n_eu(t['opening_balance'])}", ""] + head
    half = len(t["transactions"]) // 2
    for i, x in enumerate(t["transactions"]):
        if i == half:
            out += ["", "TSWANA MUTUAL BANK", "Page 2 of 2", ""] + head
        sign = lambda v: ("-" if v < 0 else "") + n_eu(v)
        out.append(pad([x["date"], x["description"], sign(x["amount"]), sign(x["balance"])], [12, 40, 14, 14], r))
    out.append(f"Closing balance {'-' if t['closing_balance'] < 0 else ''}{n_eu(t['closing_balance'])}")
    return "\n".join(out)


def layout_e(t, start, r):  # HELD OUT: no year on rows, debits in parentheses, reference column
    end = date.fromisoformat(t["transactions"][-1]["date"])
    out = ["CHOBE CREDIT UNION", f"Member no {acct(r)}",
           f"Statement period: {start.day:02d} {MONTHS[start.month-1]} {start.year} - {end.day:02d} {MONTHS[end.month-1]} {end.year}",
           ""]
    par = lambda v: f"({n_en(v)})" if v < 0 else n_en(v)
    out.append(pad(["Date", "Ref", "Details", "Amount", "Balance"], [8, 9, 38, 13, 13], r))
    out.append(pad(["", "", "Balance b/f", "", par(t["opening_balance"])], [8, 9, 38, 13, 13], r))
    for x in t["transactions"]:
        d = date.fromisoformat(x["date"])
        out.append(pad([f"{MONTHS[d.month-1]} {d.day:02d}", str(r.randint(100000, 999999)), x["description"],
                        par(x["amount"]), par(x["balance"])], [8, 9, 38, 13, 13], r))
    out.append(pad(["", "", "Balance c/f", "", par(t["closing_balance"])], [8, 9, 38, 13, 13], r))
    return "\n".join(out)


def layout_f(t, start, r):  # HELD OUT, hard: newest first, unsigned amounts, carried-forward row mid-table
    end = date.fromisoformat(t["transactions"][-1]["date"])
    out = ["LIMPOPO COMMERCIAL BANK", f"Account {acct(r)}",
           f"Period {start.day:02d} {MONTHS[start.month-1]} {start.year} to {end.day:02d} {MONTHS[end.month-1]} {end.year}",
           "Most recent transactions first", ""]
    head = pad(["Date", "Description", "Amount", "Balance"], [9, 40, 13, 13], r)
    out.append(head)
    rows = list(reversed(t["transactions"]))
    half = len(rows) // 2
    for i, x in enumerate(rows):
        if i == half:
            out += [pad(["", "BALANCE CARRIED FORWARD", "", f"{x['balance']:,.2f}"], [9, 40, 13, 13], r), "",
                    "LIMPOPO COMMERCIAL BANK   continued", head,
                    pad(["", "BALANCE BROUGHT FORWARD", "", f"{x['balance']:,.2f}"], [9, 40, 13, 13], r)]
        d = date.fromisoformat(x["date"])
        out.append(pad([f"{d.day:02d}-{MONTHS[d.month-1]}", x["description"], n_en(x["amount"]),
                        f"{x['balance']:,.2f}"], [9, 40, 13, 13], r))
    out.append(f"Opening balance {t['opening_balance']:,.2f}   Closing balance {t['closing_balance']:,.2f}")
    return "\n".join(out)


LAYOUTS = {"A": layout_a, "B": layout_b, "C": layout_c, "D": layout_d, "E": layout_e, "F": layout_f}


def make(n, layouts, seed, ntx=(4, 12)):
    r = random.Random(seed)
    rows = []
    for i in range(n):
        lay = layouts[i % len(layouts)]
        truth, start = make_truth(r, ntx)
        rows.append({"id": f"{seed}-{i}", "layout": lay, "text": LAYOUTS[lay](truth, start, r), "truth": truth})
    return rows


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    splits = {"train": make(800, "ABCD", 1), "valid": make(60, "ABCD", 2),
              "test_in": make(100, "ABCD", 3), "test_ood": make(100, "E", 4),
              "test_hard": make(100, "F", 5, ntx=(12, 25))}
    for name, rows in splits.items():
        with open(f"data/{name}.jsonl", "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in rows)
        print(name, len(rows))
