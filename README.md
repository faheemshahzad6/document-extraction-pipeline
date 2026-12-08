Status: placeholder. Nothing here has been run yet.

# Document extraction pipeline

A pipeline that reads invoices, forms and scanned PDFs into a fixed schema of fields with an open-weight vision language model, checks every field against business rules, and sends only the doubtful fields to a review queue.

The public description of this build is at https://www.coreferent.com/work/document-extraction-pipeline. This repository will hold the code, the scripts that produce every figure, and the results files. No figure will be published before a finished run of these scripts produces it.

## Design

- Input: PDF, scan or photo. Each page is rendered to an image; an existing PDF text layer is kept as a second signal.
- Layout: Docling parses pages into text blocks and tables so invoice line items are read as rows.
- Extraction: Qwen3-VL-8B-Instruct is prompted with the page image and a Pydantic schema and must return JSON in that schema (constrained decoding where the server supports it). A field it cannot find stays null.
- Checks: arithmetic (net + tax = total, line sums), formats (dates, IBAN-like ids, tax rates from an allow-list), lookups against master data (supplier, purchase order), duplicate detection on (supplier, invoice number, total).
- Confidence: a field is auto-accepted only if it passes every rule AND two independent readings agree (second pass with a different crop or prompt). The model's own confidence is not used alone.
- Review queue: failing fields are shown with the cropped page region; corrections are stored as (image, field, correct value) and become the regression test set and, later, LoRA training data.

## Planned stages

- [ ] Pydantic schema for receipts (CORD) and for a generic invoice
- [ ] Docling page and layout parsing
- [ ] Single-pass VLM extraction to JSON
- [ ] Rule checks module with tests
- [ ] Second reading and agreement check
- [ ] Review queue export (CSV or small web view) and correction store
- [ ] Measurement script and results file

## Datasets

| Name | Licence | Link |
|---|---|---|
| CORD (receipts, labelled fields) | CC BY 4.0 | https://github.com/clovaai/cord |
| naver-clova-ix/cord-v2 (Hugging Face copy) | CC BY 4.0 | https://huggingface.co/datasets/naver-clova-ix/cord-v2 |

## Models

| Name | Licence | Link |
|---|---|---|
| Qwen/Qwen3-VL-8B-Instruct | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct |

## Libraries

| Name | Licence | Link |
|---|---|---|
| Docling | MIT | https://github.com/docling-project/docling |
| Pydantic | MIT | https://github.com/pydantic/pydantic |

Licences were read on each repository, model card or dataset page on 8 December 2026. Check them again before any release, because they can change.

## Measurement plan

- Metric 1: field-level accuracy (exact match after normalising whitespace, case and number format) on the CORD test split, per field type.
- Metric 2: the review rate (share of fields sent to a person) and the accuracy of the auto-accepted fields at that rate. The target is high accuracy on auto-accepted fields, not zero review.
- Baseline: the same VLM in a single pass with every field accepted (no rules, no second reading). Second baseline: Docling text plus regular expressions.
- Every run writes its settings, versions and scores to `results/`, and the figures on the public page are copied from those files only.

## Layout

- `src/document_extraction_pipeline/`: the package.
- `scripts/`: one script per stage, runnable from the command line.
- `tests/`: unit tests for checks, graders and metrics.
- `results/`: results files from finished runs.

## Licence

MIT. See `LICENSE`. Datasets and models keep their own licences, listed above.
