"""Run the 11 sample questions from nimbus_sample_data against the live FastAPI /ask endpoint."""

import json
import sys
import httpx

QUESTIONS = [
    ("What is our refund policy?", None),
    ("What are our company policies on compliance?", None),
    ("How many earned leaves does an intern get?", None),
    ("What is the hotel limit for grade G7 in a Tier 2 city?", None),
    ("What should I do if I lose my laptop?", None),
    ("What does SOP-SEC-014 cover?", None),
    ("What is the annual learning budget?", None),
    ("What are the payment terms with Kaveri Logistics?", None),
    ("When are supplier deliveries?", None),
    ("What is the CEO's salary?", None),
    ("What is the CEO's salary?", {"exclude_folders": ["Restricted"]}),
    ("What is our stock option policy?", None),
]


def main() -> None:
    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    results = []
    with httpx.Client(base_url=base_url, timeout=60.0) as client:
        for q, flt in QUESTIONS:
            payload = {"query": q}
            if flt:
                payload["filters"] = flt
            r = client.post("/ask", json=payload)
            r.raise_for_status()
            data = r.json()
            print(f"\nQ: {q}" + (f" [filters={flt}]" if flt else ""))
            print(f"A: {data['answer']}")
            print(f"Sources: {data['sources']} | Grounded: {data['grounded']} | Cached: {data['cached']}")
            results.append({"query": q, "filters": flt, "response": data})

    with open("data/sample_query_outputs.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results to data/sample_query_outputs.json")


if __name__ == "__main__":
    main()
