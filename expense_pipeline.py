#!/usr/bin/env python3

import argparse
import csv
import sys
from pathlib import Path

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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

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

        print(
            "Full processing is not implemented yet. "
            "Use --extract-only for this foundation commit."
        )
        return 2
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
