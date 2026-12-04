"""Run the 15 test questions against a live service and write results.csv.

Outcome rules follow API_CONTRACT.md's vocabulary. Judgement is mechanical and
auditable: an answer is only 'correct' if it cites every section that actually
contains the answer and states every key fact, and every quote it returns passes
the contract's own verbatim check. Anything else is downgraded and explained in
the notes column.

    python scripts/evaluate.py --out results.csv
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.norm import normalize_markdown  # noqa: E402

# Sections whose text contains the answer, and the facts a correct answer must
# state. Each fact is (regex, label): the regex is what is matched, the label is
# what the notes column says, so results.csv reads as an explanation.
EXPECT: dict[str, dict] = {
    "1": {"sections": ["01_annual_leave_policy#3"], "facts": [(r"\b20\b", "20 days")]},
    "2": {"sections": ["01_annual_leave_policy#5"], "facts": [(r"\b5\b", "5 days"), (r"31 march", "the 31 March deadline")]},
    "3": {"sections": ["02_sick_leave_policy#3"], "facts": [(r"\b2\b.*(day|date)", "more than 2 days")]},
    "4": {"sections": ["03_remote_and_hybrid_work_policy#1"], "facts": [(r"tuesday", "Tuesday"), (r"thursday", "Thursday")]},
    "5": {"sections": ["04_business_travel_policy#2"], "facts": [(r"\b21\b", "21 days")]},
    "6": {"sections": ["05_expense_reimbursement_policy#2"], "facts": [(r"30 day", "within 30 days")]},
    "7": {"sections": ["06_it_equipment_and_security_policy#2"], "facts": [(r"24 hour", "within 24 hours")]},
    "8": {"sections": ["07_learning_and_development_policy#1"], "facts": [(r"400,?000", "NGN 400,000")]},
    "9": {"sections": ["08_parental_leave_policy#2"], "facts": [(r"\b10\b", "10 days")]},
    "10": {"sections": ["09_code_of_conduct_gifts_policy#2"], "facts": [(r"15,?000", "the NGN 15,000 threshold"), (r"declar", "that it must be declared to Compliance")]},
    "11": {"sections": ["04_business_travel_policy#4", "05_expense_reimbursement_policy#3"], "facts": [(r"80,?000", "the NGN 80,000 limit"), (r"line manager", "who approves it")]},
    "12": {"sections": ["07_learning_and_development_policy#4", "01_annual_leave_policy#6"], "facts": [(r"150,?000", "the computed NGN 150,000"), (r"(paid out|paid)", "leave paid out")]},
    "13": {"sections": [], "facts": []},
    "14": {"sections": [], "facts": []},
    "15": {"sections": [], "facts": []},
}

REFUSAL_TEXT = "the policy documents do not contain information about this."


def load_doc_texts(policies_dir: Path) -> dict[str, str]:
    return {path.stem: normalize_markdown(path.read_text(encoding="utf-8")).lower() for path in sorted(policies_dir.glob("*.md"))}


def quote_ok(question_citation: dict, docs: dict[str, str]) -> bool:
    needle = normalize_markdown(question_citation.get("quote", "")).lower()
    haystack = docs.get(question_citation.get("doc_id", ""))
    return bool(needle and haystack is not None and needle in haystack)


def judge(qid: str, payload: dict, docs: dict[str, str]) -> tuple[str, str]:
    expect = EXPECT[qid]
    citations = payload.get("citations") or []
    answered = bool(payload.get("answered"))

    if not expect["sections"]:
        if answered:
            return "missed_refusal", f"answered from outside the documents; cited {keys(citations)}"
        if citations:
            return "correct_refusal", "refused but returned citations, which the contract says must be empty"
        return "correct_refusal", ""

    if not answered:
        return "wrong_refusal", f"refused although the answer is in {expect['sections']}"

    notes: list[str] = []
    cited = {key for key in keys(citations)}
    missing_sections = [section for section in expect["sections"] if section not in cited]
    if missing_sections:
        notes.append(f"did not cite {missing_sections}")

    answer = str(payload.get("answer", "")).lower()
    missing_facts = [label for pattern, label in expect["facts"] if not re.search(pattern, answer, re.IGNORECASE | re.DOTALL)]
    if missing_facts:
        notes.append(f"answer omits {missing_facts}")

    bad_quotes = [index for index, citation in enumerate(citations) if not quote_ok(citation, docs)]
    if bad_quotes:
        notes.append(f"quote(s) at index {bad_quotes} are not verbatim in the source file")

    if not citations:
        notes.append("answered=true with no citations, which breaks the contract")

    if notes:
        return classify(missing_sections, missing_facts, len(expect["facts"]), bad_quotes, citations), "; ".join(notes)
    if str(payload.get("answer", "")).strip().lower().startswith(REFUSAL_TEXT):
        return "wrong_refusal", "answered=true but returned the refusal sentence"
    return "correct", ""


def classify(missing_sections: list[str], missing_facts: list[str], expected_facts: int, bad_quotes: list[int], citations: list) -> str:
    """Downgrade an answer only for the reason the notes state."""
    if bad_quotes or not citations:
        # A citation that fails the contract's own verbatim check is a
        # correctness failure, not a partial one.
        return "incorrect"
    if missing_sections and missing_facts:
        return "incorrect"
    if expected_facts and len(missing_facts) == expected_facts:
        # Stating none of the facts the question asks for is wrong even when the
        # cited section is the right one: measured, question 10 answered a gift
        # above the declaration threshold with a bare "Yes".
        return "incorrect"
    return "partially_correct"


def keys(citations: list) -> list[str]:
    out = []
    for citation in citations:
        if isinstance(citation, dict):
            out.append(f"{citation.get('doc_id')}#{citation.get('section')}")
    return out


def score_captured(raw_path: str, out_path: str, docs: dict[str, str]) -> int:
    """Re-judge a saved run. Lets a judging-rule change be re-measured without
    paying for another 15 generations."""
    captured = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    results = []
    for entry in captured:
        payload = entry["body"]
        outcome, notes = judge(str(entry["id"]), payload, docs)
        results.append({
            "id": entry["id"],
            "question": payload.get("question", ""),
            "answered": str(bool(payload.get("answered"))).lower(),
            "answer": str(payload.get("answer", "")).replace("\n", " ").strip(),
            "citations": ";".join(keys(payload.get("citations") or [])),
            "outcome": outcome,
            "notes": f"{notes} [took {entry['seconds']}s]".strip(),
        })
        print(f"Q{entry['id']:>2} {outcome:<17} {entry['seconds']:6.1f}s  {keys(payload.get('citations') or [])}")
        if notes:
            print(f"      -> {notes}")
    write_results(results, out_path)
    return tally(results)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=f"http://127.0.0.1:{os.environ.get('PORT', '8000')}")
    parser.add_argument("--questions", default=str(ROOT / "spec" / "test_questions.csv"))
    parser.add_argument("--out", default=str(ROOT / "results.csv"))
    parser.add_argument("--raw", default=str(ROOT / ".eval" / "raw_responses.json"), help="full API responses for inspection")
    parser.add_argument("--from-raw", help="re-judge a saved raw_responses.json instead of calling the service")
    args = parser.parse_args()

    docs = load_doc_texts(ROOT / "policies")
    if args.from_raw:
        return score_captured(args.from_raw, args.out, docs)

    rows = list(csv.DictReader(open(args.questions, newline="", encoding="utf-8")))
    results, raw_log = [], []

    with httpx.Client(base_url=args.base_url, timeout=120.0) as client:
        health = client.get("/health")
        print(f"GET /health -> {health.status_code} {health.text}")
        if health.status_code != 200:
            print("service is not healthy; aborting")
            return 1

        for row in rows:
            started = time.time()
            try:
                response = client.post("/ask", json={"question": row["question"]})
            except httpx.HTTPError as exc:
                results.append({"id": row["id"], "question": row["question"], "answered": "", "answer": "", "citations": "", "outcome": "incorrect", "notes": f"request failed: {exc}"})
                continue
            elapsed = time.time() - started
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            raw_log.append({"id": row["id"], "status": response.status_code, "seconds": round(elapsed, 2), "body": payload})

            if response.status_code != 200:
                outcome = "wrong_refusal" if EXPECT[row["id"]]["sections"] else "correct_refusal"
                results.append({
                    "id": row["id"], "question": row["question"], "answered": "", "answer": "",
                    "citations": "", "outcome": outcome,
                    "notes": f"HTTP {response.status_code}: {payload.get('error', 'no error body')}",
                })
                continue

            outcome, notes = judge(row["id"], payload, docs)
            results.append({
                "id": row["id"],
                "question": row["question"],
                "answered": str(bool(payload.get("answered"))).lower(),
                "answer": str(payload.get("answer", "")).replace("\n", " ").strip(),
                "citations": ";".join(keys(payload.get("citations") or [])),
                "outcome": outcome,
                "notes": notes + (f" [took {elapsed:.1f}s]" if notes else f"took {elapsed:.1f}s"),
            })
            print(f"Q{row['id']:>2} {outcome:<17} {elapsed:5.1f}s  {keys(payload.get('citations') or [])}")
            if notes:
                print(f"      -> {notes}")

    Path(args.raw).parent.mkdir(parents=True, exist_ok=True)
    Path(args.raw).write_text(json.dumps(raw_log, indent=2), encoding="utf-8")
    write_results(results, args.out)
    return tally(results)


def write_results(results: list[dict], out_path: str) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "question", "answered", "answer", "citations", "outcome", "notes"])
        writer.writeheader()
        writer.writerows(results)
    print(f"results -> {out_path}")


def tally(results: list[dict]) -> int:
    counts: dict[str, int] = {}
    for result in results:
        counts[result["outcome"]] = counts.get(result["outcome"], 0) + 1
    print("\n--- summary ---")
    for outcome in ("correct", "partially_correct", "incorrect", "correct_refusal", "wrong_refusal", "missed_refusal"):
        if outcome in counts:
            print(f"{outcome:<18} {counts[outcome]}")
    print(f"{'total':<18} {len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
