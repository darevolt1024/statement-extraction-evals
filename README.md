# Bank statement extraction evals

Can a small model that runs on a laptop pull transactions out of bank statement text as well as a frontier API model?

Bank data is private, so the question matters to small lenders and accountants. This repo gives the full loop: synthetic data with exact labels, a LoRA fine-tune of a 0.5B model on an 8 GB Apple M1, an API baseline, and an eval harness with a label-free check.

## Short answer

- Claude Haiku 5.5 and Claude Sonnet 5.5 got every statement exactly right on all three test sets: 300 of 300 each.
- The fine-tuned Qwen2.5-0.5B got 96% exactly right on layouts it trained on, 15% on a new layout and 0% on the hard layout.
- So the small model learns the layouts it sees. It does not carry over to new ones. On this task, more layouts in training data is the next step, not a bigger model.
- The balance check (below) needs no labels. In these runs, no statement that failed it was right.

## The task

Input: text copied out of a statement PDF. Output: JSON with `opening_balance`, `closing_balance` and `transactions` (date, description, amount, balance), oldest first. The prompt is in `common.py`.

## Data

`gen.py` writes fictional statements from six made-up banks. Each statement has exact ground truth because the generator makes the numbers first and then prints them.

| Layout | Bank (fictional) | What makes it different | Used for |
|---|---|---|---|
| A | Kalahari Bank | Debit and Credit columns, DD/MM/YYYY, brought-forward row | train + test_in |
| B | Mophane Savings | One signed amount column, "12 Nov 2026" dates | train + test_in |
| C | Okavango Trust | CR/DR suffixes, descriptions wrap onto two lines | train + test_in |
| D | Tswana Mutual | ISO dates, "1 234,56" numbers, page header repeats mid-table | train + test_in |
| E | Chobe Credit Union | No year on rows, period header, debits in brackets, Ref column | test_ood only |
| F | Limpopo Commercial | Newest first, unsigned amounts (direction only from the balance change), carried/brought-forward rows mid-table, 12 to 25 rows | test_hard only |

Splits: 800 train, 60 valid, 100 test_in, 100 test_ood, 100 test_hard. The data is in `data/`.

## Metrics (`score.py`)

- **valid**: output parses as JSON with a transactions list.
- **txn_f1**: transactions matched on (date, amount), aligned in order.
- **acc_***: per-field accuracy on matched transactions.
- **balances**: opening and closing balance both right.
- **exact**: the whole statement is right.
- **check_pass**: the balance chain holds. Opening balance plus each amount must equal each printed balance, and end at the closing balance. This needs no labels, so it can run in production.
- **exact_if_pass / exact_if_fail**: how often a statement is right when the check passes or fails. This shows whether the check works as a verifier.

## Results

| Model | Set | valid | txn_f1 | exact | check_pass | exact_if_pass | sec per statement |
|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | test_in | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 3.5 |
| Claude Haiku 5.5 | test_ood | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 3.2 |
| Claude Haiku 5.5 | test_hard | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 9.8 |
| Claude Sonnet 5.5 | test_in | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 3.6 |
| Claude Sonnet 5.5 | test_ood | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 3.7 |
| Claude Sonnet 5.5 | test_hard | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10.2 |
| Qwen2.5-0.5B + LoRA | test_in | 1.00 | 0.996 | 0.96 | 0.98 | 0.98 | 8.2 |
| Qwen2.5-0.5B + LoRA | test_ood | 0.42 | 0.34 | 0.15 | 0.19 | 0.79 | 10.3 |
| Qwen2.5-0.5B + LoRA | test_hard (86 of 100) | 0.17 | 0.01 | 0.00 | 0.00 | n/a | 53 (median) |

Claude times are API calls with 6 in parallel. Local times are one at a time on the M1. The base Qwen model (no fine-tune) only ran as a 3-statement smoke test: valid JSON but the wrong schema, txn_f1 0.087. I stopped the full base run to save time, so it is not in the table. I stopped the LoRA run on test_hard after 86 of 100 statements, because most outputs ran on to the token limit and each took close to a minute. Its numbers cover those 86 only. Every statement that failed the balance check was wrong, for every model.

## What went wrong, and what I found

**The fine-tuned model on the new layout (E).** Layout E adds a Ref column the model never saw. Near the end of a statement the model starts to copy the reference number into the description and amount fields, for example `"description":"348967","amount":-747880`. Sometimes it writes text where a number goes, so the JSON breaks. That is why only 42% is valid.

**The fine-tuned model on the hard layout (F).** It keeps the newest-first order instead of turning it round, and it does not stop. It writes rows again and again until it reaches the token limit, so most outputs are cut off. Training statements had at most 12 rows, and these have up to 25.

**Two harness bugs that the evals caught.**
1. Haiku first scored 67% valid JSON on test_hard. The cause was not the model: these models think before they answer, and the thinking used up the 3,000 token limit before any JSON came out. I raised the limit to 16,000 and logged `stop_reason` for each call. After that, every call ended normally.
2. Claude "failed" on a few layout A statements. The model was right and my label was wrong: the generator printed a negative opening balance without its minus sign. I fixed `gen.py`, made the data again and trained the LoRA again from the start.

Both show the same point: before you blame the model, check the harness and the labels.

## Limits

- The data is synthetic. Real statements have scan noise, logos and broken text order. The results show how well each model generalises across layouts, not how it does on real PDFs.
- 100 statements per set, one run each. Claude models no longer accept a temperature setting, so the API runs may vary a little between runs.
- One small model and one LoRA setting (rank 8, 300 steps). Validation loss reached 0.001, so the model fits the training layouts well. The limit is the variety of the data.

## Next steps

1. Add more layouts to training and check if test_ood goes up.
2. Train on longer statements, or split long statements into pages, to stop the runaway output on layout F.
3. Use constrained JSON decoding locally so the output always parses.
4. Use the balance check as a router: keep the local result when it passes, send the statement to an API model when it fails.

## Run it

Needs Python 3.12, an Apple Silicon Mac for the local model, and `ANTHROPIC_API_KEY` for the API baseline.

```bash
uv venv --python 3.12 && source .venv/bin/activate && uv pip install mlx-lm anthropic
python gen.py                       # data/*.jsonl
python prep_sft.py                  # data/sft/
python -m mlx_lm lora -c lora.yaml  # adapters/ (about 1 hour on an M1)
python run_local.py test_in lora --adapter adapters
python run_claude.py test_in claude-haiku-5-5
python score.py preds/*.jsonl --fails 3
```

The trained adapter (`adapters/adapters.safetensors`, 4 MB) and all predictions (`preds/`) are in the repo, so you can score without training.

Built by Wesley Jorgensen with Claude Code as the coding agent, December 2026.
