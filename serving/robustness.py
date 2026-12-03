"""Edge-case robustness evaluation against the running API.

    python -m serving.robustness --url http://127.0.0.1:8000
Writes reports/robustness.json (one row per scenario with status + outcome).
"""
from __future__ import annotations

import argparse
import copy
import json

import httpx

from src.config import REPORT_DIR

BASE = {
    "customerID": "edge-0001", "tenure": 5, "MonthlyCharges": 85.5, "TotalCharges": 427.5,
    "SeniorCitizen": 0, "gender": "Male", "Partner": "No", "Dependents": "No",
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
}


def variant(**changes):
    p = copy.deepcopy(BASE)
    for k, v in changes.items():
        if v is ...:
            p.pop(k, None)
        else:
            p[k] = v
    return p


SCENARIOS = [
    ("Valid, typical high-risk customer", variant()),
    ("Missing numeric (TotalCharges=null)", variant(TotalCharges=None)),
    ("Only the 3 required fields provided",
     {"customerID": "edge-sparse", "tenure": 40, "MonthlyCharges": 70.0, "Contract": "Two year"}),
    ("Required field missing (no Contract)", variant(Contract=...)),
    ("Unseen category (PaymentMethod='UPI')", variant(PaymentMethod="UPI")),
    ("Unseen category (Contract='Weekly')", variant(Contract="Weekly")),
    ("Extreme outlier (MonthlyCharges=5000)", variant(MonthlyCharges=5000)),
    ("Extreme outlier (tenure=600 months)", variant(tenure=600)),
    ("Zero tenure, new customer", variant(tenure=0, TotalCharges=None)),
    ("Negative tenure (impossible)", variant(tenure=-3)),
    ("Wrong type (MonthlyCharges='abc')", variant(MonthlyCharges="abc")),
    ("Numeric string ('85.5')", variant(MonthlyCharges="85.5")),
    ("SeniorCitizen=2 (invalid flag)", variant(SeniorCitizen=2)),
    ("Unknown extra field", variant(favourite_colour="blue")),
    ("Empty JSON object", {}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--label", default="model")
    args = ap.parse_args()
    rows = []
    with httpx.Client(base_url=args.url, timeout=10) as c:
        for name, payload in SCENARIOS:
            r = c.post("/predict", json=payload)
            body = r.json()
            if r.status_code == 200:
                outcome = (f"scored p={body['churn_probability']:.3f} via {body['model_used']}; "
                           f"{len(body['warnings'])} warning(s)")
                detail = body["warnings"][:3]
            else:
                outcome = "rejected"
                detail = [f"{d['field']}: {d['error']}" for d in body.get("details", [])][:3]
            rows.append({"scenario": name, "status": r.status_code, "outcome": outcome, "detail": detail})
        r = c.post("/predict", content=b"{not json", headers={"content-type": "application/json"})
        rows.append({"scenario": "Malformed JSON body", "status": r.status_code, "outcome": "rejected",
                     "detail": [str(r.json().get("details", ""))[:120]]})
        r = c.post("/predict/batch", json={"records": []})
        rows.append({"scenario": "Empty batch", "status": r.status_code, "outcome": "rejected", "detail": []})
    for row in rows:
        print(f"{row['status']}  {row['scenario']:<42} {row['outcome']}")
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / f"robustness_{args.label}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
