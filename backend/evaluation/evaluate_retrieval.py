"""Evaluate whether the expected evidence passage appears in the top five."""
import json
import sys
from pathlib import Path

import mlflow
import pandas as pd

# Allow the documented `python evaluation/evaluate_retrieval.py` invocation
# from the backend directory to import the local `app` package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.rag import retrieve_many


def relevant_passage_rank(results: list[dict], row: dict) -> int | None:
    expected_title = row["expected_title_contains"].casefold()
    expected_terms = [term.casefold() for term in row.get("expected_terms", [])]
    accumulated_evidence = []
    for rank, item in enumerate(results, start=1):
        if expected_title in item["metadata"].get("title", "").casefold():
            accumulated_evidence.append(item.get("text", "").casefold())
        if expected_terms and all(term in "\n".join(accumulated_evidence) for term in expected_terms):
            return rank
    return None


def main() -> None:
    dataset = Path(__file__).with_name("golden_queries.jsonl")
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    result_groups = retrieve_many([row["query"] for row in rows], limit=5)
    passage_hits = []
    paper_hits = []
    reciprocal_ranks = []
    for row, results in zip(rows, result_groups):
        expected = row["expected_title_contains"].casefold()
        paper_rank = next((i for i, item in enumerate(results, start=1)
                           if expected in item["metadata"].get("title", "").casefold()), None)
        passage_rank = relevant_passage_rank(results, row)
        paper_hits.append(paper_rank is not None)
        passage_hits.append(passage_rank is not None)
        reciprocal_ranks.append(1 / passage_rank if passage_rank else 0.0)
        if passage_rank:
            detail = f"relevant passage rank={passage_rank}"
        elif paper_rank:
            detail = f"paper found at rank={paper_rank}, expected passage missed"
        else:
            detail = "miss"
        print(f"{row['query']}: {detail}")
        if not passage_rank:
            for rank, item in enumerate(results, start=1):
                title = item["metadata"].get("title", "Unknown paper")
                page = item["metadata"].get("page", "?")
                snippet = " ".join(item.get("text", "").split())[:120]
                print(f"  #{rank} {title}, p. {page}: {snippet}")

    scores = pd.DataFrame({"relevant_passage_at_5": passage_hits,
                           "expected_paper_at_5": paper_hits,
                           "reciprocal_rank": reciprocal_ranks})
    recall_at_5 = float(scores["relevant_passage_at_5"].mean()) if not scores.empty else 0.0
    paper_hit_at_5 = float(scores["expected_paper_at_5"].mean()) if not scores.empty else 0.0
    mrr = float(scores["reciprocal_rank"].mean()) if not scores.empty else 0.0
    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment("ai-research-assistant-evaluation")
    with mlflow.start_run(run_name="retrieval-golden-queries"):
        mlflow.log_metric("recall_at_5", recall_at_5)
        mlflow.log_metric("paper_hit_at_5", paper_hit_at_5)
        mlflow.log_metric("mrr", mrr)
        mlflow.log_param("query_count", len(rows))
    print(f"Passage Recall@5: {recall_at_5:.3f}; Paper Hit@5: {paper_hit_at_5:.3f}; MRR: {mrr:.3f}")


if __name__ == "__main__":
    main()
