#!/usr/bin/env python3

import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pypdf import PdfReader
from pypdf.errors import PdfReadError


REQUIRED_CLAIM_COLUMNS = {
    "id",
    "employee",
    "submitted_date",
    "amount_eur",
    "description",
    "document",
}

CATEGORIES = {
    "meal",
    "transport",
    "accommodation",
    "equipment",
    "software",
    "services",
    "other",
}

ANALYSIS_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "category": types.Schema(
            type=types.Type.STRING,
            enum=sorted(CATEGORIES),
        ),
        "document_amount_eur": types.Schema(type=types.Type.NUMBER),
        "line_items": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "description": types.Schema(type=types.Type.STRING),
                    "category": types.Schema(
                        type=types.Type.STRING,
                        enum=sorted(CATEGORIES),
                    ),
                    "amount_eur": types.Schema(type=types.Type.NUMBER),
                },
                required=["description", "category", "amount_eur"],
            ),
        ),
        "client_name": types.Schema(type=types.Type.STRING),
        "business_purpose": types.Schema(type=types.Type.STRING),
        "is_public_transport": types.Schema(type=types.Type.BOOLEAN),
        "is_taxi": types.Schema(type=types.Type.BOOLEAN),
        "taxi_business_related": types.Schema(type=types.Type.BOOLEAN),
        "contains_alcohol": types.Schema(type=types.Type.BOOLEAN),
        "contains_personal_expense": types.Schema(type=types.Type.BOOLEAN),
    },
    required=["category", "document_amount_eur", "line_items"],
)


def read_claims(claims_path: Path) -> list[dict[str, str]]:
    if not claims_path.is_file():
        raise ValueError(f"Claims CSV does not exist: {claims_path}")

    with claims_path.open("r", encoding="utf-8", newline="") as claims_file:
        reader = csv.DictReader(claims_file)
        fieldnames = set(reader.fieldnames or [])
        missing = REQUIRED_CLAIM_COLUMNS - fieldnames
        if missing:
            raise ValueError(
                "Claims CSV is missing required columns: " + ", ".join(sorted(missing))
            )

        claims = list(reader)

    if not claims:
        raise ValueError("Claims CSV contains no claims")

    return claims


def extract_pdf_text(pdf_path: Path) -> str:
    if not pdf_path.is_file():
        raise ValueError(f"PDF document does not exist: {pdf_path}")

    try:
        reader = PdfReader(str(pdf_path))
        text_parts = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    except (PdfReadError, OSError) as exc:
        raise ValueError(f"Could not read PDF {pdf_path.name}: {exc}") from exc

    return "\n".join(text_parts).strip()


def mock_analysis(claim: dict[str, str], pdf_text: str) -> dict[str, object]:
    claim_text = f"{claim['description']} {pdf_text}".lower()
    words = set(re.findall(r"[a-z]+", claim_text))

    category = "other"
    category_checks = [
        ("accommodation", ("hotel", "room", "accommodation", "night")),
        ("meal", ("lunch", "dinner", "breakfast", "restaurant", "meal")),
        (
            "equipment",
            ("laptop", "monitor", "keyboard", "mouse", "headset", "hardware"),
        ),
        ("software", ("license", "software", "icon pack", "app", "plan")),
        ("services", ("agency", "printing", "translation", "venue", "course")),
    ]
    transport_words = {
        "bus",
        "taxi",
        "train",
        "transport",
        "ticket",
        "pass",
    }
    if words & transport_words:
        category = "transport"

    for candidate, keywords in category_checks:
        if category == "transport":
            break
        if any(keyword in claim_text for keyword in keywords):
            category = candidate
            break

    try:
        claimed_amount = decimal_amount(claim["amount_eur"])
    except ValueError:
        claimed_amount = Decimal("0")

    is_public_transport = any(
        word in claim_text for word in ("bus", "train", "city pass", "public transport")
    )
    is_taxi = "taxi" in claim_text
    has_business_taxi = is_taxi and any(
        word in claim_text for word in ("business", "meeting", "client", "work")
    )
    client_name = ""
    for marker in ("with client", "client ", "client"):
        if marker in str(claim.get("description", "")).lower():
            description = str(claim.get("description", "")).strip()
            parts = description.split(",")
            if len(parts) > 1:
                client_name = parts[-1].strip()

    generic_purpose = {"misc", "expenses", "miscellaneous"}
    description = str(claim.get("description", "")).strip()
    business_purpose = (
        ""
        if description.lower().strip(".") in generic_purpose
        else description
    )

    return {
        "category": category,
        "document_amount_eur": str(claimed_amount),
        "line_items": [
            {
                "description": description,
                "category": category,
                "amount_eur": str(claimed_amount),
            }
        ],
        "client_name": client_name,
        "business_purpose": business_purpose,
        "is_public_transport": is_public_transport,
        "is_taxi": is_taxi,
        "taxi_business_related": has_business_taxi if is_taxi else None,
        "contains_alcohol": any(
            word in claim_text for word in ("beer", "wine", "vodka", "whiskey", "alcohol")
        ),
        "contains_personal_expense": any(
            word in claim_text for word in ("personal", "personal expense")
        ),
    }


def build_analysis_prompt(
    claim: dict[str, str], pdf_text: str
) -> str:
    return f"""Analyze the expense document and matching claim.

Extract only facts supported by the document and claim.
Do not invent a client name, business purpose, transport type, or expense type.

For line items, assign exactly one category:
meal, transport, accommodation, equipment, software, services, other.

Document text:
{pdf_text}

Claim fields:
id: {claim["id"]}
employee: {claim["employee"]}
submitted_date: {claim["submitted_date"]}
amount_eur: {claim["amount_eur"]}
description: {claim["description"]}
document: {claim["document"]}

Return JSON only."""


def parse_analysis_response(response_text: str) -> dict[str, object]:
    text = response_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        analysis = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("Gemini returned invalid JSON") from exc

    if not isinstance(analysis, dict):
        raise ValueError("Gemini analysis must be a JSON object")

    category = analysis.get("category")
    if category not in CATEGORIES:
        raise ValueError(f"Gemini returned invalid category: {category!r}")

    try:
        amount = Decimal(str(analysis["document_amount_eur"]))
    except (KeyError, InvalidOperation, ValueError) as exc:
        raise ValueError("Gemini returned an invalid document amount") from exc
    if not math.isfinite(float(amount)):
        raise ValueError("Gemini returned a non-finite document amount")

    line_items = analysis.get("line_items")
    if not isinstance(line_items, list):
        raise ValueError("Gemini returned invalid line items")

    for line_item in line_items:
        if not isinstance(line_item, dict):
            raise ValueError("Gemini returned an invalid line item")
        if line_item.get("category") not in CATEGORIES:
            raise ValueError("Gemini returned an invalid line-item category")
        try:
            line_amount = Decimal(str(line_item["amount_eur"]))
        except (KeyError, InvalidOperation, ValueError) as exc:
            raise ValueError("Gemini returned an invalid line-item amount") from exc
        if not math.isfinite(float(line_amount)):
            raise ValueError("Gemini returned a non-finite line-item amount")

    return analysis


def analyze_with_gemini(
    client: genai.Client,
    claim: dict[str, str],
    pdf_text: str,
    model: str,
) -> dict[str, object]:
    if not pdf_text:
        return {
            "category": "other",
            "document_amount_eur": claim["amount_eur"],
            "line_items": [],
            "business_purpose": claim["description"],
            "contains_alcohol": False,
            "contains_personal_expense": False,
            "is_public_transport": False,
            "is_taxi": False,
            "taxi_business_related": False,
            "manual_review_reason": "The PDF contains no extractable text.",
        }

    response = client.models.generate_content(
        model=model,
        contents=build_analysis_prompt(claim, pdf_text),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ANALYSIS_SCHEMA,
        ),
    )

    if response.parsed is not None:
        if isinstance(response.parsed, dict):
            analysis_text = json.dumps(response.parsed)
        else:
            analysis_text = str(response.parsed)
    else:
        analysis_text = response.text or ""

    return parse_analysis_response(analysis_text)


class RateLimiter:
    def __init__(self, requests_per_minute: int) -> None:
        if requests_per_minute < 1:
            raise ValueError("requests-per-minute must be at least 1")
        self.interval = 60.0 / requests_per_minute
        self.last_request: float | None = None

    def wait(self) -> None:
        if self.last_request is not None:
            elapsed = time.monotonic() - self.last_request
            if elapsed < self.interval:
                time.sleep(self.interval - elapsed)
        self.last_request = time.monotonic()


def analyze_with_retries(
    client: genai.Client,
    claim: dict[str, str],
    pdf_text: str,
    model: str,
    rate_limiter: RateLimiter,
    max_retries: int,
) -> dict[str, object]:
    for attempt in range(max_retries + 1):
        try:
            rate_limiter.wait()
            return analyze_with_gemini(client, claim, pdf_text, model)
        except genai_errors.APIError as exc:
            status = getattr(exc, "status_code", None)
            if status is None:
                status = getattr(exc, "code", None)
            if status is not None:
                status = str(status)
            if status in {"429", "503"}:
                status_code = int(status)
            else:
                status_code = None
                error_text = str(exc)
                if "429" in error_text:
                    status_code = 429
                elif "503" in error_text:
                    status_code = 503

            status = status_code
            if status not in {429, 503} or attempt >= max_retries:
                raise
            if status == 429:
                delay = (60 * (2**attempt)) + random.uniform(0.0, 5.0)
            else:
                delay = (2**attempt) + random.uniform(0.0, 1.0)
            print(
                f"Temporary Gemini error {status}; retrying in {delay:.1f}s "
                f"({attempt + 1}/{max_retries})",
                file=sys.stderr,
            )
            time.sleep(delay)
        except ValueError as exc:
            if attempt >= max_retries:
                raise
            delay = (2**attempt) + random.uniform(0.0, 1.0)
            print(
                f"Invalid Gemini response; retrying in {delay:.1f}s "
                f"({attempt + 1}/{max_retries})",
                file=sys.stderr,
            )
            time.sleep(delay)

    raise RuntimeError("Gemini analysis retries exhausted")


def decimal_amount(value: object) -> Decimal:
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid EUR amount: {value!r}") from exc
    if not amount.is_finite():
        raise ValueError(f"Invalid EUR amount: {value!r}")
    return amount


def duplicate_document_counts(
    claim_documents: list[tuple[dict[str, str], Path]],
) -> Counter[str]:
    return Counter(claim["document"].strip() for claim, _ in claim_documents)


def dominant_category(analysis: dict[str, object]) -> str:
    totals: dict[str, Decimal] = {}
    line_items = analysis.get("line_items")
    if isinstance(line_items, list):
        for line_item in line_items:
            if not isinstance(line_item, dict):
                continue
            category = line_item.get("category")
            if category not in CATEGORIES:
                continue
            try:
                amount = decimal_amount(line_item.get("amount_eur"))
            except ValueError:
                continue
            totals[category] = totals.get(category, Decimal("0")) + amount

    if totals:
        return max(totals, key=lambda category: (totals[category], category))

    category = analysis.get("category")
    return category if category in CATEGORIES else "other"


def has_clear_business_purpose(claim: dict[str, str], analysis: dict[str, object]) -> bool:
    candidates = [
        str(claim.get("description", "")).strip(),
        str(analysis.get("business_purpose", "")).strip(),
    ]
    generic = {
        "expenses",
        "expense",
        "misc",
        "miscellaneous",
        "work",
        "business",
    }
    for candidate in candidates:
        if len(candidate) >= 8 and candidate.lower().strip(".") not in generic:
            return True
    return False


def evaluate_policy(
    claim: dict[str, str],
    analysis: dict[str, object],
    duplicate_document: bool,
) -> tuple[str, str]:
    category = dominant_category(analysis)
    document_amount = decimal_amount(analysis["document_amount_eur"])
    claim_amount = decimal_amount(claim["amount_eur"])

    manual_review_reason = str(analysis.get("manual_review_reason") or "").strip()
    if manual_review_reason:
        return "MANUAL_REVIEW", f"{manual_review_reason} The reviewer should inspect the original PDF."

    if duplicate_document:
        return (
            "MANUAL_REVIEW",
            "This document is submitted more than once; the reviewer should verify "
            "which submission is valid.",
        )

    if document_amount < 0 or claim_amount < 0:
        return (
            "MANUAL_REVIEW",
            "This is a negative credit or refund; the reviewer should verify whether "
            "it should be linked to an earlier expense.",
        )

    if document_amount.quantize(Decimal("0.01")) != claim_amount.quantize(
        Decimal("0.01")
    ):
        return (
            "MANUAL_REVIEW",
            f"The claim states EUR {claim_amount:.2f}, but the document states "
            f"EUR {document_amount:.2f}; the reviewer should check the mismatch.",
        )

    if bool(analysis.get("contains_alcohol")):
        return "REJECTED", "Alcohol is not reimbursable under the expense policy."

    if bool(analysis.get("contains_personal_expense")):
        return "REJECTED", "Personal expenses are not reimbursable."

    if not has_clear_business_purpose(claim, analysis):
        return (
            "MANUAL_REVIEW",
            "The business purpose is unclear; the reviewer should confirm why this "
            "expense was necessary.",
        )

    if category == "meal":
        client_name = str(analysis.get("client_name") or "").strip()
        claim_text = str(claim.get("description") or "").lower()
        has_client = bool(client_name) or "with client" in claim_text
        limit = Decimal("80.00") if has_client else Decimal("30.00")
        if document_amount <= limit:
            if has_client:
                return (
                    "APPROVED",
                    f"The meal totals EUR {document_amount:.2f}, within the "
                    f"EUR {limit:.2f} client-meal limit.",
                )
            return (
                "APPROVED",
                f"The meal totals EUR {document_amount:.2f}, within the "
                "EUR 30.00 policy limit.",
            )
        return (
            "REJECTED",
            f"The meal totals EUR {document_amount:.2f}, above the "
            f"EUR {limit:.2f} policy limit.",
        )

    if category == "transport":
        if bool(analysis.get("is_public_transport")):
            return (
                "APPROVED",
                f"The document is public transport costing EUR "
                f"{document_amount:.2f}; public transport is always approved.",
            )
        if bool(analysis.get("is_taxi")):
            business_related = analysis.get("taxi_business_related")
            if business_related is True:
                return (
                    "APPROVED",
                    f"The taxi trip is documented as business-related and totals "
                    f"EUR {document_amount:.2f}.",
                )
            if business_related is False:
                return (
                    "REJECTED",
                    "The taxi trip is not documented as business-related.",
                )
            return (
                "MANUAL_REVIEW",
                "The reviewer should confirm whether the taxi trip was for business.",
            )
        return (
            "APPROVED",
            f"The transport expense totals EUR {document_amount:.2f}.",
        )

    if category == "accommodation":
        if document_amount <= Decimal("120.00"):
            return (
                "APPROVED",
                f"The accommodation totals EUR {document_amount:.2f} per night, "
                "within the EUR 120.00 limit.",
            )
        return (
            "REJECTED",
            f"The accommodation totals EUR {document_amount:.2f} per night, above "
            "the EUR 120.00 limit.",
        )

    if category in {"equipment", "software", "services"}:
        if document_amount <= Decimal("200.00"):
            return (
                "APPROVED",
                f"The {category} expense totals EUR {document_amount:.2f}, within "
                "the EUR 200.00 approval limit.",
            )
        return (
            "MANUAL_REVIEW",
            f"The {category} expense totals EUR {document_amount:.2f}; the "
            "reviewer should approve or reject the amount above EUR 200.00.",
        )

    return (
        "APPROVED",
        f"The other expense totals EUR {document_amount:.2f} and has a clear "
        "business purpose.",
    )


def write_results(
    output_path: Path,
    rows: list[dict[str, str]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "category",
        "amount_eur",
        "decision",
        "reasoning",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def validate_claim_documents(
    claims: list[dict[str, str]], documents_dir: Path
) -> list[tuple[dict[str, str], Path]]:
    if not documents_dir.is_dir():
        raise ValueError(f"Documents directory does not exist: {documents_dir}")

    claim_documents = []
    seen_ids: set[str] = set()

    for claim in claims:
        claim_id = claim["id"].strip()
        if not claim_id:
            raise ValueError("Claims CSV contains a claim with an empty id")
        if claim_id in seen_ids:
            raise ValueError(f"Claims CSV contains duplicate claim id: {claim_id}")
        seen_ids.add(claim_id)

        document_name = claim["document"].strip()
        if not document_name:
            raise ValueError(f"Claim {claim_id} has no document filename")

        pdf_path = documents_dir / document_name
        if not pdf_path.is_file():
            raise ValueError(
                f"Claim {claim_id} references missing document: {document_name}"
            )
        claim_documents.append((claim, pdf_path))

    return claim_documents


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Process expense claims and PDF documents with Gemini."
    )
    parser.add_argument(
        "--claims",
        type=Path,
        default=Path("data") / "claims.csv",
        help="Path to claims.csv",
    )
    parser.add_argument(
        "--documents",
        type=Path,
        default=Path("data") / "documents",
        help="Directory containing PDF documents",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Validate inputs and extract PDF text without calling Gemini",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Analyze each PDF with Gemini and print JSON without writing results.csv",
    )
    parser.add_argument(
        "--mock-analysis",
        action="store_true",
        help="Use fixture-style analysis without an API key or network request",
    )
    parser.add_argument(
        "--model",
        default="gemini-flash-lite-latest",
        help="Gemini model name",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results.csv"),
        help="Destination CSV file",
    )
    parser.add_argument(
        "--requests-per-minute",
        type=int,
        default=5,
        help="Maximum Gemini requests per minute",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Retries for temporary Gemini or response errors",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv()

    try:
        claims = read_claims(args.claims)
        claim_documents = validate_claim_documents(claims, args.documents)

        if args.extract_only:
            image_only_count = 0
            extracted_total = 0
            for _, pdf_path in claim_documents:
                text = extract_pdf_text(pdf_path)
                extracted_total += len(text)
                if not text:
                    image_only_count += 1

            print(
                f"Validated {len(claims)} claims and {len(claim_documents)} documents."
            )
            print(f"Extracted {extracted_total} characters.")
            print(
                f"Found {image_only_count} PDF(s) without extractable text."
            )
            return 0

        if args.analyze_only:
            client = None
            rate_limiter = RateLimiter(args.requests_per_minute)
            if not args.mock_analysis:
                api_key = os.getenv("GEMINI_API_KEY")
                if not api_key:
                    raise ValueError(
                        "GEMINI_API_KEY is not set. "
                        "Export it or use --mock-analysis."
                    )
                client = genai.Client(api_key=api_key)

            for index, (claim, pdf_path) in enumerate(claim_documents, start=1):
                print(
                    f"Analyzing claim {claim['id']} ({index}/{len(claim_documents)})",
                    file=sys.stderr,
                )
                pdf_text = extract_pdf_text(pdf_path)

                if args.mock_analysis:
                    analysis = mock_analysis(claim, pdf_text)
                else:
                    analysis = analyze_with_retries(
                        client,
                        claim,
                        pdf_text,
                        args.model,
                        rate_limiter,
                        args.max_retries,
                    )

                print(json.dumps({"id": claim["id"], **analysis}, ensure_ascii=False))
            return 0

        client = None
        rate_limiter = RateLimiter(args.requests_per_minute)
        if not args.mock_analysis:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError(
                    "GEMINI_API_KEY is not set. Export it or use --mock-analysis."
                )
            client = genai.Client(api_key=api_key)

        duplicate_counts = duplicate_document_counts(claim_documents)
        result_rows: list[dict[str, str]] = []

        for index, (claim, pdf_path) in enumerate(claim_documents, start=1):
            claim_id = claim["id"].strip()
            print(
                f"Processing claim {claim_id} ({index}/{len(claim_documents)})",
                file=sys.stderr,
            )
            pdf_text = extract_pdf_text(pdf_path)

            if args.mock_analysis:
                analysis = mock_analysis(claim, pdf_text)
            elif not pdf_text:
                analysis = {
                    "category": "other",
                    "document_amount_eur": claim["amount_eur"],
                    "line_items": [],
                    "business_purpose": claim["description"],
                    "contains_alcohol": False,
                    "contains_personal_expense": False,
                    "is_public_transport": False,
                    "is_taxi": False,
                    "taxi_business_related": None,
                    "manual_review_reason": "The PDF contains no extractable text.",
                }
            else:
                analysis = analyze_with_retries(
                    client,
                    claim,
                    pdf_text,
                    args.model,
                    rate_limiter,
                    args.max_retries,
                )

            category = dominant_category(analysis)
            document_amount = decimal_amount(analysis["document_amount_eur"])
            decision, reasoning = evaluate_policy(
                claim,
                analysis,
                duplicate_counts[claim["document"].strip()] > 1,
            )
            result_rows.append(
                {
                    "id": claim_id,
                    "category": category,
                    "amount_eur": f"{document_amount.quantize(Decimal('0.01')):.2f}",
                    "decision": decision,
                    "reasoning": reasoning,
                }
            )

        write_results(args.output, result_rows)
        print(f"Wrote {len(result_rows)} rows to {args.output}")
        return 0
    except (OSError, ValueError, genai_errors.APIError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
