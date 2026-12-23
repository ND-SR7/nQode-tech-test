#!/usr/bin/env python3

import argparse
import csv
import json
import math
import os
import sys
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
            if args.mock_analysis:
                client = None
            else:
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
                    analysis = {
                        "category": "other",
                        "document_amount_eur": claim["amount_eur"],
                        "line_items": [],
                        "client_name": "",
                        "business_purpose": claim["description"],
                        "is_public_transport": False,
                        "is_taxi": False,
                        "taxi_business_related": False,
                        "contains_alcohol": False,
                        "contains_personal_expense": False,
                    }
                else:
                    analysis = analyze_with_gemini(
                        client,
                        claim,
                        pdf_text,
                        args.model,
                    )

                print(json.dumps({"id": claim["id"], **analysis}, ensure_ascii=False))
            return 0

        print(
            "Full processing is not implemented yet. "
            "Use --extract-only for this foundation commit."
        )
        return 2
    except (OSError, ValueError, genai_errors.APIError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
