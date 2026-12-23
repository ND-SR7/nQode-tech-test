import csv
import tempfile
from decimal import Decimal
from pathlib import Path

import pytest

import expense_pipeline


def claim(amount="50.00", description="Client meeting in Amsterdam", document="document.pdf"):
    return {
        "id": "1",
        "employee": "Test",
        "submitted_date": "2026-12-12",
        "amount_eur": amount,
        "description": description,
        "document": document,
    }


def analysis(category="other", amount="50.00", **overrides):
    result = {
        "category": category,
        "document_amount_eur": amount,
        "line_items": [],
        "client_name": "",
        "business_purpose": "Client meeting",
        "is_public_transport": False,
        "is_taxi": False,
        "taxi_business_related": None,
        "contains_alcohol": False,
        "contains_personal_expense": False,
    }
    result.update(overrides)
    return result


@pytest.mark.parametrize(
    ("amount", "with_client", "expected"),
    [
        ("30.00", False, "APPROVED"),
        ("30.01", False, "REJECTED"),
        ("80.00", True, "APPROVED"),
        ("80.01", True, "REJECTED"),
    ],
)
def test_meal_limits(amount, with_client, expected):
    current_claim = claim(
        amount,
        "Lunch with client, Beta Ltd" if with_client else "Lunch during workday",
    )
    result = analysis(
        "meal",
        amount,
        client_name="Beta Ltd" if with_client else "",
    )
    decision, _ = expense_pipeline.evaluate_policy(
        current_claim,
        result,
        duplicate_document=False,
    )
    assert decision == expected


def test_duplicate_document_requires_manual_review():
    decision, reasoning = expense_pipeline.evaluate_policy(
        claim(),
        analysis(),
        duplicate_document=True,
    )
    assert decision == "MANUAL_REVIEW"
    assert "submitted more than once" in reasoning


def test_negative_amount_requires_manual_review():
    decision, _ = expense_pipeline.evaluate_policy(
        claim("-20.00", "Refund for returned mouse"),
        analysis("equipment", "-20.00"),
        duplicate_document=False,
    )
    assert decision == "MANUAL_REVIEW"


def test_claim_document_mismatch_requires_manual_review():
    decision, reasoning = expense_pipeline.evaluate_policy(
        claim("50.00"),
        analysis("other", "49.00"),
        duplicate_document=False,
    )
    assert decision == "MANUAL_REVIEW"
    assert "mismatch" in reasoning


def test_alcohol_is_rejected():
    decision, _ = expense_pipeline.evaluate_policy(
        claim("22.00", "Dinner with client"),
        analysis("meal", "22.00", contains_alcohol=True),
        duplicate_document=False,
    )
    assert decision == "REJECTED"


def test_personal_expense_is_rejected():
    decision, _ = expense_pipeline.evaluate_policy(
        claim("20.00", "Personal item"),
        analysis("other", "20.00", contains_personal_expense=True),
        duplicate_document=False,
    )
    assert decision == "REJECTED"


def test_public_transport_is_approved():
    decision, reasoning = expense_pipeline.evaluate_policy(
        claim("30.00", "Bus to the airport"),
        analysis("transport", "30.00", is_public_transport=True),
        duplicate_document=False,
    )
    assert decision == "APPROVED"
    assert "public transport" in reasoning


def test_taxi_requires_business_purpose():
    decision, _ = expense_pipeline.evaluate_policy(
        claim("12.00", "Taxi to airport"),
        analysis("transport", "12.00", is_taxi=True, taxi_business_related=False),
        duplicate_document=False,
    )
    assert decision == "REJECTED"


def test_accommodation_limit():
    decision, _ = expense_pipeline.evaluate_policy(
        claim("120.00", "Room for a team workshop"),
        analysis("accommodation", "120.00"),
        duplicate_document=False,
    )
    assert decision == "APPROVED"


def test_equipment_over_limit_requires_manual_review():
    decision, _ = expense_pipeline.evaluate_policy(
        claim("450.00", "Laptop for work"),
        analysis("equipment", "450.00"),
        duplicate_document=False,
    )
    assert decision == "MANUAL_REVIEW"


def test_dominant_category_uses_largest_line_item_total():
    result = analysis(
        "other",
        "300.00",
        line_items=[
            {"description": "Laptop", "category": "equipment", "amount_eur": "250.00"},
            {"description": "Meal", "category": "meal", "amount_eur": "50.00"},
        ],
    )
    assert expense_pipeline.dominant_category(result) == "equipment"


def test_parse_analysis_response_rejects_unknown_category():
    with pytest.raises(ValueError, match="invalid category"):
        expense_pipeline.parse_analysis_response(
            '{"category":"invalid","document_amount_eur":10,"line_items":[]}'
        )


def test_write_results_has_exact_columns_and_decimal_format():
    with tempfile.TemporaryDirectory() as temp_dir:
        output = Path(temp_dir) / "results.csv"
        expense_pipeline.write_results(
            output,
            [
                {
                    "id": "1",
                    "category": "meal",
                    "amount_eur": "22.00",
                    "decision": "APPROVED",
                    "reasoning": "Within the meal limit.",
                }
            ],
        )
        with output.open("r", encoding="utf-8", newline="") as result_file:
            reader = csv.DictReader(result_file)
            rows = list(reader)

    assert reader.fieldnames == [
        "id",
        "category",
        "amount_eur",
        "decision",
        "reasoning",
    ]
    assert rows[0]["amount_eur"] == "22.00"
    assert rows[0]["decision"] == "APPROVED"


def test_decimal_amount_rejects_non_finite_values():
    with pytest.raises(ValueError, match="Invalid EUR amount"):
        expense_pipeline.decimal_amount("NaN")
