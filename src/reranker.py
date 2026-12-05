from sentence_transformers import CrossEncoder

from encoder import movie_text


def load_reranker(model_name, device):
    return CrossEncoder(model_name, device=device, max_length=512)


def rerank(model, query, candidates, movies, depth=100, batch_size=32):
    head = candidates[:depth]
    if not head:
        return []

    pairs = []
    for doc_id, _ in head:
        movie = movies.get(doc_id)
        if movie is None:
            raise ValueError("movie not found: " + doc_id)
        pairs.append([query, movie_text(movie)])

    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)

    results = []
    for i in range(len(head)):
        results.append((head[i][0], float(scores[i])))

    results.sort(key=lambda item: (-item[1], item[0]))
    results.extend(candidates[depth:])
    return results
