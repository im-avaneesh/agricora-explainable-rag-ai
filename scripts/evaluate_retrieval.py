"""Compare retrieval methods on data/evaluation/questions.csv.

    python -m scripts.evaluate_retrieval

A result counts as correct when it comes from a page listed in gold_pages.
Questions without gold pages have no answer in the library.
"""
import argparse
import csv
import json
import statistics
import time

import numpy as np

from ml.data import class_names
from ml.data import write_json
from services import labels
from services.advice.engine import MIN_SCORE, POOL
from services.advice.retriever import Retriever

METHODS = {
    "vector, no crop filter": dict(method="vector", rerank=False, crop_filter=False),
    "vector": dict(method="vector", rerank=False),
    "BM25": dict(method="bm25", rerank=False),
    "hybrid": dict(method="hybrid", rerank=False),
    "vector + re-rank": dict(method="vector", rerank=True),
    "BM25 + re-rank": dict(method="bm25", rerank=True),
    "hybrid + re-rank": dict(method="hybrid", rerank=True),
}


def pages(chunks):
    """Unique pages in rank order."""
    return list(dict.fromkeys(f"{c['file']}#{c['page']}" for c in chunks))


def score(found, gold):
    """recall@5, hit@5 and reciprocal rank for one question."""
    top = found[:5]
    ranks = [i for i, page in enumerate(top, 1) if page in gold]
    return len(ranks) / min(len(gold), 5), float(bool(ranks)), 1 / ranks[0] if ranks else 0.0


def interval(values, seed=42):
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (2000, len(values))).mean(1)
    return [round(float(v), 3) for v in np.percentile(means, [2.5, 97.5])]


def evaluate(retriever, questions, method, rerank, crop_filter=True):
    recalls, hits, reciprocal, times = [], [], [], []
    for q in questions:
        start = time.perf_counter()
        found = retriever.search(q["question"], crop=q["crop"] if crop_filter else None, method=method,
                                 rerank=rerank, k=5, pool=POOL)
        times.append((time.perf_counter() - start) * 1000)
        recall, hit, rr = score(pages(found), q["gold"])
        recalls.append(recall)
        hits.append(hit)
        reciprocal.append(rr)
    return {"recall_at_5": round(statistics.mean(recalls), 3), "recall_at_5_ci95": interval(recalls),
            "hit_at_5": round(statistics.mean(hits), 3), "mrr": round(statistics.mean(reciprocal), 3),
            "median_ms": round(statistics.median(times)),
            "missed_questions": [int(q["id"]) for q, h in zip(questions, hits) if not h]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="data/knowledge_index_v2")
    ap.add_argument("--out", default="reports/retrieval.json")
    args = ap.parse_args()
    with open("data/evaluation/questions.csv", newline="") as f:
        questions = list(csv.DictReader(f))
    for q in questions:
        q["gold"] = set(filter(None, q["gold_pages"].split("; ")))
    answerable = [q for q in questions if q["gold"]]
    unanswerable = [q for q in questions if not q["gold"]]
    retriever = Retriever(args.index)
    retriever.search("warm up", crop="tomato")
    retriever.search("warm up", crop="tomato", method="bm25")
    report = {"index_chunks": len(retriever.chunks), "answerable": len(answerable), "unanswerable": len(unanswerable),
              "human_checked": sum(q["human_checked"] == "yes" for q in questions), "methods": {}}
    for name, options in METHODS.items():
        report["methods"][name] = evaluate(retriever, answerable, **options)
        row = report["methods"][name]
        print(f"{name:24} recall@5 {row['recall_at_5']:.3f} {row['recall_at_5_ci95']}  hit@5 {row['hit_at_5']:.3f}"
              f"  MRR {row['mrr']:.3f}  {row['median_ms']} ms", flush=True)

    # Best re-ranked score per question, to see whether a cutoff separates the two kinds.
    def best(q):
        found = retriever.search(q["question"], crop=q["crop"], pool=POOL)
        return round(found[0]["score"], 3) if found else 0.0
    report["best_scores"] = {"unanswerable": {q["id"]: best(q) for q in unanswerable},
                             "lowest_answerable": sorted(best(q) for q in answerable)[:8]}

    # The queries the app really sends, with and without the disease-name rule.
    report["app_queries"] = {}
    for label in class_names():
        crop, disease = label.split("___")
        if labels.is_healthy(disease):
            continue
        args_ = dict(query=labels.search_query(crop, disease), crop=labels.crop_key(crop), min_score=MIN_SCORE, pool=POOL)

        def named(chunks):
            return sum(labels.names_disease(disease, c["text"]) for c in chunks)
        before = retriever.search(**args_)
        after = retriever.search(**args_, accept=lambda text: labels.names_disease(disease, text))
        report["app_queries"][label] = {"without_rule": len(before), "without_rule_naming_disease": named(before),
                                        "with_rule": len(after)}
    write_json(args.out, report)
    print(json.dumps({k: report[k] for k in ("best_scores", "app_queries")}, indent=1))


if __name__ == "__main__":
    main()
