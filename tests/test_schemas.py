import pytest
from pydantic import ValidationError

from serving.schemas import BatchRequest, CustomerFeatures

VALID = {"customerID": "t-1", "tenure": 12, "MonthlyCharges": 70.0, "Contract": "One year"}


def test_minimal_valid_record():
    rec = CustomerFeatures(**VALID)
    assert rec.TotalCharges is None and rec.Contract == "One year"


@pytest.mark.parametrize("field", ["tenure", "MonthlyCharges", "Contract"])
def test_required_fields(field):
    payload = {k: v for k, v in VALID.items() if k != field}
    with pytest.raises(ValidationError):
        CustomerFeatures(**payload)


@pytest.mark.parametrize("bad", [
    {"tenure": -1}, {"MonthlyCharges": -5}, {"MonthlyCharges": "abc"},
    {"SeniorCitizen": 2}, {"TotalCharges": float("nan")}, {"unexpected": 1},
])
def test_rejects_invalid_values(bad):
    with pytest.raises(ValidationError):
        CustomerFeatures(**(VALID | bad))


def test_numeric_string_is_coerced():
    assert CustomerFeatures(**(VALID | {"MonthlyCharges": "85.5"})).MonthlyCharges == 85.5


def test_batch_limits():
    with pytest.raises(ValidationError):
        BatchRequest(records=[])
    with pytest.raises(ValidationError):
        BatchRequest(records=[VALID] * 1001)
