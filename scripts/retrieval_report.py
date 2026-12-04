"""Rank diagnostics for the 15 test questions, used to choose TOP_K, MIN_SCORE
and LEXICAL_WEIGHT from measurements rather than guesses.

    python scripts/retrieval_report.py --top 5
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.documents import load_corpus  # noqa: E402
from app.norm import norm_tokens  # noqa: E402
from app.store import VectorStore  # noqa: E402

# The sections that actually contain each answer, read off the corpus by hand.
# Questions 13-15 have no gold section: they must be refused.
GOLD: dict[str, list[str]] = {
    "1": ["01_annual_leave_policy#3"],
    "2": ["01_annual_leave_policy#5"],
    "3": ["02_sick_leave_policy#3"],
    "4": ["03_remote_and_hybrid_work_policy#1"],
    "5": ["04_business_travel_policy#2"],
    "6": ["05_expense_reimbursement_policy#2"],
    "7": ["06_it_equipment_and_security_policy#2"],
    "8": ["07_learning_and_development_policy#1"],
    "9": ["08_parental_leave_policy#2"],
    "10": ["09_code_of_conduct_gifts_policy#2"],
    "11": ["04_business_travel_policy#4", "05_expense_reimbursement_policy#3"],
    "12": ["07_learning_and_development_policy#4", "01_annual_leave_policy#6"],
    "13": [],
    "14": [],
    "15": [],
}


def blended(store: VectorStore, encoder, question: str) -> np.ndarray:
    vector = np.asarray(encoder.encode([question], convert_to_numpy=True, show_progress_bar=False)[0])
    return store.blended_scores(vector, norm_tokens(question), settings.lexical_weight)


def _covers(gold: list[str], chunks, scores: np.ndarray, k: int) -> bool:
    if not gold:
        return True
    order = np.argsort(scores)[::-1][:k]
    ranked = {f"{chunks[i].doc_id}#{chunks[i].section}" for i in order}
    return all(key in ranked for key in gold)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--sweep", default="", help="comma-separated k values, prints coverage only")
    parser.add_argument("--questions", default=str(Path(__file__).resolve().parent.parent / "spec" / "test_questions.csv"))
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    chunks = load_corpus(settings.policies_dir)
    encoder = SentenceTransformer(settings.embedding_model, device="cpu")
    matrix = np.asarray(encoder.encode([c.text for c in chunks], convert_to_numpy=True, show_progress_bar=False))
    store = VectorStore(chunks, matrix)

    rows = list(csv.DictReader(open(args.questions, newline="", encoding="utf-8")))
    scores_by_id = {row["id"]: blended(store, encoder, row["question"]) for row in rows}

    if args.sweep:
        for value in (int(part) for part in args.sweep.split(",")):
            need = sum(1 for row in rows if GOLD.get(row["id"]))
            good = sum(1 for row in rows if GOLD.get(row["id"]) and _covers(GOLD[row["id"]], chunks, scores_by_id[row["id"]], value))
            print(f"top_{value}: {good}/{need} answerable questions have all gold sections")
        return 0

    print(f"{len(chunks)} chunks | {settings.embedding_model} | lexical_weight={settings.lexical_weight} | top={args.top}\n")

    covered = 0
    answerable = 0
    refusal_scores: dict[str, float] = {}

    for row in rows:
        scores = scores_by_id[row["id"]]
        order = np.argsort(scores)[::-1][: args.top]
        ranked = [f"{chunks[i].doc_id}#{chunks[i].section}" for i in order]
        gold = GOLD.get(row["id"], [])
        missing = [key for key in gold if key not in ranked]
        if gold:
            answerable += 1
            covered += not missing
        else:
            refusal_scores[row["id"]] = float(scores.max())

        print(f"Q{row['id']}: {row['question'][:70]}")
        for position, index in enumerate(order, start=1):
            key = f"{chunks[index].doc_id}#{chunks[index].section}"
            marker = "GOLD" if key in gold else ("REF" if not gold else "  . ")
            print(f"   {position}. {marker} {key} {chunks[index].section_title[:28]:<28} score={scores[index]:.3f}")
        if missing:
            print(f"   MISSING GOLD: {missing}")
        print()

    print(f"gold sections fully inside top {args.top}: {covered}/{answerable} answerable questions")
    print("highest retrieval score for the must-refuse questions: " + ", ".join(f"Q{k}={v:.3f}" for k, v in refusal_scores.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
