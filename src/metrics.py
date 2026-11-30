"""Ranking metrics for MovieFinder.

Rankings contain document IDs in score order. Repeated IDs retain their first occurrence.
"""

from collections.abc import Mapping, Sequence
from math import log2
from pathlib import Path


def read_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    qrels = {}
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                query_id, _, doc_id, label = line.split()
                grades = qrels.setdefault(query_id, {})
                relevance = int(label)
                grades[doc_id] = max(grades.get(doc_id, relevance), relevance)
    return qrels


def _ranked_ids(ranking: Sequence[str], k: int | None) -> list[str]:
    return list(dict.fromkeys(ranking))[:k]


def ndcg_at_k(ranking: Sequence[str], relevance: Mapping[str, int], k: int = 10) -> float:
    top = _ranked_ids(ranking, k)
    ideal = sorted((grade for grade in relevance.values() if grade > 0), reverse=True)[:k]
    idcg = sum((2**grade - 1) / log2(i + 1) for i, grade in enumerate(ideal, 1))
    dcg = sum(
        (2 ** max(0, relevance.get(doc_id, 0)) - 1) / log2(i + 1)
        for i, doc_id in enumerate(top, 1)
    )
    return dcg / idcg if idcg else 0.0


def average_precision(ranking: Sequence[str], relevance: Mapping[str, int], k: int | None = None) -> float:
    top = _ranked_ids(ranking, k)
    relevant_count = sum(grade > 0 for grade in relevance.values())
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(top, 1):
        if relevance.get(doc_id, 0) > 0:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / relevant_count if relevant_count else 0.0


def reciprocal_rank(ranking: Sequence[str], relevance: Mapping[str, int], k: int | None = None) -> float:
    for rank, doc_id in enumerate(_ranked_ids(ranking, k), 1):
        if relevance.get(doc_id, 0) > 0:
            return 1 / rank
    return 0.0


def hit_at_k( ranking: Sequence[str], relevance: Mapping[str, int], k: int = 10) -> int:
    return int(any(relevance.get(doc_id, 0) > 0 for doc_id in _ranked_ids(ranking, k)))


def ann_recall_at_k( approximate: Sequence[str], exact: Sequence[str], k: int = 10) -> float:
    exact_top = set(_ranked_ids(exact, k))
    found = exact_top.intersection(_ranked_ids(approximate, k))
    return len(found) / len(exact_top) if exact_top else 0.0


def evaluate(rankings: Mapping[str, Sequence[str]],qrels: Mapping[str, Mapping[str, int]],k: int = 10,) -> dict[str, float]:
    totals = dict.fromkeys((f"nDCG@{k}", "MAP", f"MAP@{k}", "MRR", f"MRR@{k}", "Hit@1", f"Hit@{k}"),0.0,)
    for query_id, relevance in qrels.items():
        ranking = rankings.get(query_id, ())
        values = {
            f"nDCG@{k}": ndcg_at_k(ranking, relevance, k),
            "MAP": average_precision(ranking, relevance),
            f"MAP@{k}": average_precision(ranking, relevance, k),
            "MRR": reciprocal_rank(ranking, relevance),
            f"MRR@{k}": reciprocal_rank(ranking, relevance, k),
            "Hit@1": hit_at_k(ranking, relevance, 1),
            f"Hit@{k}": hit_at_k(ranking, relevance, k),
        }
        for metric, value in values.items():
            totals[metric] += value
    return {metric: total / len(qrels) if qrels else 0.0 for metric, total in totals.items()}
