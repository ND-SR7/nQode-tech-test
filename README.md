# nQode expense pipeline

A small Python CLI that processes employee expense claims and their attached PDF
documents. It uses Gemini to extract document facts, then applies the expense policy
deterministically in Python.

## Requirements

- Python 3.12
- The `pdftotext` command is not required
- Internet access for real Gemini requests

## Setup

Create a virtual environment and install dependencies:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Place the assignment inputs under `data/`:

```text
data/
  claims.csv
  documents/
    document_156.pdf
    ...
```

Create a Gemini API key at
[Google AI Studio](https://aistudio.google.com/api-keys) and set it in the environment:

```bash
export GEMINI_API_KEY="your-key"
```

For a persistent local setup, create `.env` in the repository root:

```text
GEMINI_API_KEY=your-key
```

Never commit the key or `.env` file.

## Run

Run the complete pipeline:

```bash
.venv/bin/python expense_pipeline.py
```

This reads `data/claims.csv`, processes PDFs from `data/documents/`, and writes
`results.csv`.

Custom paths are supported:

```bash
.venv/bin/python expense_pipeline.py \
  --claims data/claims.csv \
  --documents data/documents \
  --output results.csv
```

Offline/mock mode is useful for testing without API access:

```bash
.venv/bin/python expense_pipeline.py --mock-analysis --output results.csv
```

Diagnostics without writing a result:

```bash
.venv/bin/python expense_pipeline.py --extract-only
.venv/bin/python expense_pipeline.py --analyze-only --mock-analysis
```

Rate and retry options:

```bash
.venv/bin/python expense_pipeline.py \
  --requests-per-minute 5 \
  --max-retries 5
```

## AI model

The pipeline uses `gemini-flash-lite-latest`. It was chosen because it is a low-cost,
high-throughput Gemini model suitable for short PDF-analysis requests. The pipeline
also uses conservative request pacing and retries so it remains compatible with
provider rate limits.

The model receives the extracted PDF text and matching claim fields. It returns a JSON
analysis containing the category, document amount, line items, and expense facts needed
by the policy engine.

## How results are produced

1. `claims.csv` is validated for the required columns and unique claim IDs.
2. Each claim's PDF filename is checked, and PDF text is extracted locally.
3. Gemini extracts the document amount, line-item categories, and policy facts.
4. Python validates the JSON and selects the dominant category from line-item totals.
5. Python applies the expense policy deterministically:
   - duplicates and negative credit notes use `MANUAL_REVIEW`
   - amount mismatches use `MANUAL_REVIEW`
   - alcohol and personal expenses are `REJECTED`
   - missing business purpose uses `MANUAL_REVIEW`
   - meal, transport, accommodation, and purchase limits follow the assignment policy
6. The CSV is written with exactly:
   `id,category,amount_eur,decision,reasoning`

The document amount is rounded to two decimal places. If text cannot be extracted, the
claim is marked `MANUAL_REVIEW` and the original PDF should be checked.

Temporary HTTP 429 and 503 errors are retried with exponential backoff and jitter.
Requests are also paced at 5 requests per minute by default, with longer backoff for
HTTP 429 quota responses.

## Tests

Install dependencies, then run:

```bash
.venv/bin/python -m pytest -q
```

The tests cover policy limits, duplicate documents, negative amounts, mismatches,
alcohol, personal expenses, public transport, taxis, mixed line items, response
validation, and CSV formatting.

## Regression protection

A good no-cost regression check is to keep a small fixture set of representative PDFs,
claims, and expected JSON/CSV outputs. Before changing a prompt or model, run the
same fixtures in mock or real mode and compare categories, decisions, and amounts.
The CI check should fail on any unexpected change and store the previous result as a
baseline artifact for review.

For model output, validate the JSON schema and exact enum values independently of
Gemini. This prevents formatting drift from silently creating bad result rows.

## Improvements with more time

- OCR fallback for image-only PDFs
- PDF text and Gemini response caching
- End-to-end tests against real PDF fixtures
- Structured audit output showing which policy rule drove each decision
- Provider abstraction for replacing Gemini
- Batch/concurrent requests while preserving the rate limit
- Stronger accommodation handling when a document contains multiple nights

## Fun fact

While working on this project, the laptop's Linux filesystem locked itself into
read-only mode and required a 30-minute recovery.