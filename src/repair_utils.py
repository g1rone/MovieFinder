import json
from operator import itemgetter
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from bm25 import read_jsonl
from metrics import evaluate
from full_search_utils import document_id, weighted_rrf


def ids_of(ranking):
    ids = []
    for doc_id, score in ranking:
        ids.append(doc_id)
    return ids


def quality(rankings, qrels, depth=1000):
    ids = {}
    recall = []
    hit = []
    for qid, relevance in qrels.items():
        ids[qid] = ids_of(rankings[qid])
        relevant = set()
        for doc_id, grade in relevance.items():
            if grade > 0:
                relevant.add(doc_id)
        found = relevant.intersection(ids[qid][:depth])
        recall.append(len(found) / len(relevant))
        hit.append(int(len(found) > 0))
    result = evaluate(ids, qrels, k=10)
    return {"nDCG@10": result["nDCG@10"], "MRR@10": result["MRR@10"], "Hit@10": result["Hit@10"], "Recall@" + str(depth): float(np.mean(recall)), "Hit@" + str(depth): float(np.mean(hit))}


def fuse(rankings, weights, c, depth, output_depth):
    scores = {}
    for i, ranking in enumerate(rankings):
        if weights[i] == 0:
            continue
        for rank, (doc_id, score) in enumerate(ranking[:depth], start=1):
            if doc_id not in scores:
                scores[doc_id] = 0.0
            scores[doc_id] += weights[i] / (c + rank)
    found = sorted(scores.items())
    found.sort(key=itemgetter(1), reverse=True)
    return found[:output_depth]


def fuse_queries(sources, weights, c, depth, output_depth):
    results = {}
    for qid in sources[0]:
        rankings = []
        for source in sources:
            rankings.append(source[qid])
        results[qid] = fuse(rankings, weights, c, depth, output_depth)
    return results


def query_head(query):
    lines = query.strip().splitlines()
    if len(lines) > 1:
        head = lines[0].strip()
        if len(head.split()) >= 5:
            return head
    return query


def prepare_wiki(corpus_path, output_path):
    # No relevance labels are used to select documents.
    output_path = Path(output_path)
    signature = {"path": str(corpus_path.resolve()), "bytes": corpus_path.stat().st_size, "mtime": corpus_path.stat().st_mtime_ns}
    meta_path = output_path.with_suffix(".json")
    if output_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["source"] == signature:
            wiki_ids = set()
            for movie in read_jsonl(output_path):
                wiki_ids.add(movie["doc_id"])
            if len(wiki_ids) == meta["wiki_movies"]:
                return wiki_ids, meta
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp = output_path.with_suffix(".tmp")
    wiki_ids = set()
    adult_count = 0
    adult_field_count = 0
    count = 0
    martian = []
    with temp.open("w", encoding="utf-8") as target:
        for movie in tqdm(read_jsonl(corpus_path), desc="checking corpus"):
            count += 1
            if "adult" in movie:
                adult_field_count += 1
                if str(movie["adult"]).lower() in ("true", "1"):
                    adult_count += 1
            if movie["title"].casefold() == "the martian" or movie["doc_id"] == "286217":
                martian.append(movie)
            if movie.get("wiki_plot"):
                wiki_ids.add(movie["doc_id"])
                target.write(json.dumps(movie, ensure_ascii=False) + "\n")
    temp.replace(output_path)
    meta = {"source": signature, "movies": count, "wiki_movies": len(wiki_ids), "adult_field_count": adult_field_count, "adult_count": adult_count, "martian": martian}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return wiki_ids, meta


def wiki_vectors(store, wiki_ids):
    rows = []
    ids = []
    for i, chunk_id in enumerate(store.ids):
        if document_id(chunk_id) in wiki_ids:
            rows.append(i)
            ids.append(chunk_id)
    return store.vectors[rows], ids


def cross_scores(model, query, candidates, movies, batch_size=16, max_length=1024):
    # Score all parts, then keep the best score for each movie.
    tokenizer = model.tokenizer
    query_tokens = tokenizer.encode(query, add_special_tokens=False, truncation=False)
    query_limit = min(384, max_length // 3)
    if len(query_tokens) > query_limit:
        query_tokens = query_tokens[:query_limit]
        query = tokenizer.decode(query_tokens, skip_special_tokens=True)
    pairs = []
    ids = []
    for doc_id, score in candidates:
        movie = movies.get(doc_id)
        title = movie["title"] + ". "
        title_ids = tokenizer.encode(title, add_special_tokens=False, truncation=False)
        title_limit = min(100, max_length // 8)
        if len(title_ids) > title_limit:
            title_ids = title_ids[:title_limit]
            title = tokenizer.decode(title_ids, skip_special_tokens=True) + ". "
        budget = max(1, max_length - len(query_tokens) - len(title_ids) - 16)
        tokens = tokenizer.encode(movie["text"], add_special_tokens=False, truncation=False)
        if len(tokens) <= budget:
            pairs.append([query, title + movie["text"]])
            ids.append(doc_id)
            continue
        stride = max(1, budget - 64)
        for start in range(0, len(tokens), stride):
            text = tokenizer.decode(tokens[start:start + budget], skip_special_tokens=True)
            pairs.append([query, title + text])
            ids.append(doc_id)
            if start + budget >= len(tokens):
                break
    if not pairs:
        return {}
    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    result = {}
    for i, doc_id in enumerate(ids):
        score = float(scores[i])
        if doc_id not in result or score > result[doc_id]:
            result[doc_id] = score
    return result


def rerank_scores(candidates, scores, depth, weight):
    head = candidates[:depth]
    cross = []
    for doc_id, score in head:
        cross.append((doc_id, scores[doc_id]))
    cross.sort(key=itemgetter(1), reverse=True)
    found = weighted_rrf(head, cross, 1 - weight, 30, depth)
    return found + candidates[depth:]
