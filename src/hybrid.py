def rrf(rankings, c=60, top_k=100):
    scores = {}
    for ranking in rankings:
        seen = set()
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)

            if doc_id not in scores:
                scores[doc_id] = 0.0

            scores[doc_id] += 1 / (c + rank)

    results = list(scores.items())
    results.sort(key=lambda item: (-item[1], item[0]))
    return results[:top_k]