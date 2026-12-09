# Document extraction pipeline

Built and measured by [Coreferent](https://www.coreferent.com): how many receipt fields an open vision language model reads right, and how many wrong ones the checks catch. Write-up: [coreferent.com/work/document-extraction-pipeline](https://www.coreferent.com/work/document-extraction-pipeline). Every result we have measured: [coreferent.com/results](https://www.coreferent.com/results).

This repository reads shop receipts into a fixed set of fields with an open-weight vision language model (a model that reads an image of a page), checks every field against arithmetic and format rules and against a second, independent reading, and sends only the doubtful fields to a person. On the 100 receipts of the public CORD v2 test split, one reading by Qwen3-VL-8B-Instruct (4-bit) got 78.3% of 521 fields right, against 55.5% for OCR text with keyword rules. With the checks switched on, 30.3% of fields went to review, 87.9% of the fields accepted without review were right, and 61.1% of the wrong fields were caught; 44 wrong fields still passed both checks.

## Results

<!-- results:start -->
Test split: 100 receipts, 521 scored fields for the model's first reading. A field counts when the label or the reading has a value, so each reader is scored on a slightly different number of fields; a value filled in where the label has none counts as wrong.

| Reader | Fields scored | Correct | Accuracy |
|---|---|---|---|
| OCR plus keyword rules (baseline) | 465 | 258 | 55.5% |
| Vision language model, reading A | 521 | 408 | 78.3% |
| Vision language model, reading B | 518 | 396 | 76.4% |

Routing the fields of reading A. A field sent to review is checked by a person; the rest pass unchecked.

| Policy | Fields sent to review | Auto-accepted fields that are right | Wrong fields let through | Wrong fields caught | Right fields sent to review |
|---|---|---|---|---|---|
| Accept every field of one reading | 0 (0.0%) | 408 of 521 (78.3%) | 113 of 113 | 0.0% | 0 |
| Accept when two readings agree | 77 (14.8%) | 378 of 444 (85.1%) | 66 of 113 | 41.6% | 30 |
| Accept unless a rule failed | 107 (20.5%) | 349 of 414 (84.3%) | 65 of 113 | 42.5% | 59 |
| Accept when no rule failed and two readings agree | 158 (30.3%) | 319 of 363 (87.9%) | 44 of 113 | 61.1% | 89 |
| Accept only when a rule confirmed it and two readings agree | 174 (33.4%) | 305 of 347 (87.9%) | 42 of 113 | 62.8% | 103 |

Accuracy per field. A field counts when the label or the reading has a value.

| Field | Fields scored (reading A) | Model, reading A | OCR plus keyword rules |
|---|---|---|---|
| Subtotal | 99 | 64.6% | 66.2% |
| Tax | 49 | 75.5% | 67.4% |
| Service charge | 17 | 47.1% | 66.7% |
| Discount | 15 | 40.0% | 20.0% |
| Total | 100 | 92.0% | 61.5% |
| Cash paid | 68 | 92.6% | 52.2% |
| Change | 57 | 94.7% | 48.2% |
| Card payment | 16 | 87.5% | 75.0% |
| Line items (all prices on the receipt) | 100 | 70.0% | 43.0% |

The 44 wrong fields that passed both checks, by field and kind of mistake.

| Field | Mistake | Fields |
|---|---|---|
| Subtotal | filled in where the label has none | 24 |
| Line items (all prices on the receipt) | wrong value | 10 |
| Total | filled in where the label has none | 3 |
| Service charge | filled in where the label has none | 2 |
| Discount | filled in where the label has none | 1 |
| Cash paid | left empty | 1 |
| Tax | left empty | 1 |
| Change | filled in where the label has none | 1 |
| Cash paid | wrong value | 1 |

Line items, reading A: 251 labelled items, 271 read; 223 prices matched a labelled price and 178 matched both name and price exactly.

How often each rule fails on the dataset's own labels (a false alarm, since the labels are taken as right) and on reading A.

| Rule | Applies to labels | Fails on labels | Fails on reading A | Applies to reading A |
|---|---|---|---|---|
| card_total | 15 | 0 | 1 | 16 |
| change | 51 | 3 | 6 | 55 |
| format | 5 | 5 | 18 | 18 |
| items_sum | 95 | 7 | 16 | 100 |
| tax_share | 41 | 0 | 0 | 46 |
| total_sum | 64 | 2 | 14 | 99 |

Run time on a shared Apple M3 Max laptop (the GPU was also running other jobs).

| Stage | Receipts | Wall-clock | Per receipt | Peak memory |
|---|---|---|---|---|
| Model reading A | 100 | 28.0 min | 16.8 s | 9.66 GB |
| Model reading B | 100 | 17.9 min | 10.7 s | 9.66 GB |
| OCR plus keyword rules | 100 | 13.0 min | 7.8 s | n/a |
<!-- results:end -->

The receipts are the CORD v2 test split (100 receipts); the 100-receipt validation split was used only to write the prompts and the rules, on its first 16 receipts. No setting was changed after the test readings were looked at. The validation readings in `results/readings/` are the development runs: reading B there used an earlier wording of its prompt, which made the model answer with a list followed by an object (the wording is kept in its `.meta.json`), and this is why prompt B was rewritten and the parser accepts that shape. One run, greedy decoding, no sampling, so there is no seed to vary.

## Run it yourself

You need a Mac with Apple silicon (MLX and the Apple Vision text recogniser only run there), about 12 GB of free memory and about 7 GB of disk.

```
uv sync
uv run hf download naver-clova-ix/cord-v2 data/test-00000-of-00001-9c204eb3f4e11791.parquet data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet --repo-type dataset --revision 7f0115a4b758a71d6473b8d085751692da2fef98 --local-dir data/cord-v2
uv run python scripts/extract.py --split test --reading A --batch 16
uv run python scripts/extract.py --split test --reading B --batch 16
uv run python scripts/ocr_baseline.py --split test
uv run python scripts/evaluate.py --split test
uv run python scripts/review_queue.py --split test
uv run python scripts/make_tables.py
uv run pytest
```

The model (about 5.8 GB) downloads on first use. On our shared laptop the two readings took 28 and 18 minutes for 100 receipts and the OCR baseline 13 minutes (see the last results table); on an idle machine expect less. The readings are saved in `results/readings/`, so `evaluate.py` and `make_tables.py` can be rerun in seconds without the model.

## How it works

1. **Two readings.** Each receipt is shrunk to fit a fixed white canvas (768 by 1024 pixels) so that 16 receipts can be read in one batch. Reading A shows the receipt at full canvas size with one prompt. Reading B shows it about 12% smaller, with a differently worded prompt that asks for the fields in the opposite order. Both must answer in one JSON object with the same fields: subtotal, tax, service charge, discount, total, cash paid, change, card payment and the line items. The answer is checked against a Pydantic schema; a field the model cannot find should be empty rather than guessed.
2. **Rules.** Each reading is checked: the line prices add up to the subtotal (or to the total when prices include tax); subtotal plus tax plus service minus discount equals the total; cash minus total equals the change; a card payment equals the total; tax is at most a quarter of the total; and every amount must read as an amount, not as words. A rule allows a difference of half a percent, at least one unit, for rounding. When a rule fails, every field in it is marked failed, because the rule cannot say which of them is wrong.
3. **Routing.** A field is accepted without review only if no rule it takes part in failed and the two readings agree on it. Everything else goes to the review queue (`results/review-queue-test.csv`), with both readings and the failed rules beside it.
4. **Scoring.** A field counts when the dataset's label or the reading has a value. Amounts are compared as numbers after reading the thousands separators (28.000, 28,000 and Rp 28.000 are the same); discounts are compared without their sign. Line items count as one unit per receipt, right when the list of line prices matches the labels exactly.

Design decisions and why:

- **Agreement and rules, not the model's own confidence.** A model can be sure and wrong. Both signals used here can be checked from outside the model. Each one alone caught about 42% of the wrong fields; together they caught 61.1%.
- **A failed rule sends every field in it to review.** This costs review time (89 right fields were sent to a person) but it never lets a field through on the strength of a sum it is part of breaking.
- **OCR plus keyword rules as the baseline, not a template.** CORD holds receipts from many shops, so a template per layout is not possible; keyword rules on OCR lines are the usual cheap alternative.
- **Docling was tried and dropped for receipts.** Its layout step groups text into blocks, which on a receipt separates the labels from the amounts ("TOTAL CASH CHANGE" in one block and "45,500 50,000 4,500" in the next), and it took 18 to 105 seconds a receipt on our busy machine. The baseline reads words with the Apple Vision recogniser and groups them into printed lines by position instead.

## What this does not show

- **The biggest remaining error passes both checks.** Of the 44 wrong fields that were accepted, 24 are a subtotal the model filled in where the dataset labels none (see the table of mistakes above). That value is consistent with the other numbers, so the rules hold, and both readings make the same mistake, so they agree. We saw this pattern on the validation receipts too, but did not add a rule for it before the test run, and adding one now would be tuning on the test set.
- **Receipts, not invoices.** CORD is Indonesian shop and restaurant receipts. Supplier invoices have other fields (supplier, invoice number, dates, purchase order, VAT identifiers), and none of those were tested.
- **No master-data or duplicate checks.** The full design checks suppliers and orders against a company's own records and catches duplicate documents. CORD has no such records, so these checks were not built.
- **No crops in the review queue and no correction store.** The queue lists the fields and both readings but does not cut out the region of the receipt, and no corrections were collected, because no person reviewed the queue.
- **No constrained decoding.** The model writes JSON freely and the answer is parsed afterwards; all 200 answers parsed. Constrained decoding (forcing the output to the schema token by token) does not work with the batched generation used here.
- **Small, one model, one run.** 100 test receipts, 521 field units, one 4-bit model, greedy decoding, one prompt pair written on 16 validation receipts and not refined. A different prompt, a larger model or a model tuned on these documents could change every number here.
- **Labels are taken as right.** The CORD labels have a few odd values (a tax labelled "-", an amount labelled "(0)") and the rules fail on some labelled receipts (see the last results table), so some "errors" and some reviews come from the labels, not the model.

## Built on

| Item | Licence | Link |
|---|---|---|
| Qwen/Qwen3-VL-8B-Instruct (model) | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct |
| mlx-community/Qwen3-VL-8B-Instruct-4bit (4-bit MLX copy, revision defcdea7) | Apache-2.0 | https://huggingface.co/mlx-community/Qwen3-VL-8B-Instruct-4bit |
| CORD v2 receipts (dataset, revision 7f0115a4) | CC BY 4.0 | https://github.com/clovaai/cord, https://huggingface.co/datasets/naver-clova-ix/cord-v2 |
| MLX | MIT | https://github.com/ml-explore/mlx |
| mlx-vlm | MIT | https://github.com/Neywa-Labs/mlx-vlm |
| ocrmac (Apple Vision text recogniser) | MIT | https://github.com/straussmaximilian/ocrmac |
| Pydantic | MIT | https://github.com/pydantic/pydantic |
| pandas | BSD-3-Clause | https://github.com/pandas-dev/pandas |
| Pillow | MIT-CMU | https://github.com/python-pillow/Pillow |

Full list with attribution in `NOTICE.md`. Licences were read on 9 December 2026.

## Licence

The code is MIT licensed, see `LICENSE`. The dataset and the model keep their own licences. The files in `results/` quote values read from CORD receipts, shared under CC BY 4.0 with the attribution in `NOTICE.md`.

Built by Coreferent, https://www.coreferent.com. Questions: hello@coreferent.com
