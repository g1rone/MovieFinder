import json
from pathlib import Path
from operator import itemgetter
from time import perf_counter

import numpy as np
from tqdm.auto import tqdm

from bm25 import read_jsonl
from encoder import encode_texts
from storage import VectorStorage
from reranker import rerank


def movie_chunks(movie, model, overlap=64):
    tokenizer = model.tokenizer
    prefix = movie["title"] + ". "
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False, truncation=False)
    if len(prefix_ids) > model.max_seq_length // 4:
        prefix = tokenizer.decode(prefix_ids[:model.max_seq_length // 4]) + " "
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False, truncation=False)
    tokens = tokenizer.encode(movie["text"], add_special_tokens=False, truncation=False)
    budget = max(1, model.max_seq_length - len(prefix_ids) - 8)
    stride = max(1, budget - overlap)
    if len(tokens) <= budget:
        return [prefix + movie["text"]]

    chunks = []
    for start in range(0, len(tokens), stride):
        block = tokens[start:start + budget]
        text = tokenizer.decode(block, skip_special_tokens=True)
        chunks.append(prefix + text)
        if start + budget >= len(tokens):
            break
    return chunks


def save_shard(model, movies, path, overlap, batch_size):
    texts = []
    ids = []
    for movie in movies:
        chunks = movie_chunks(movie, model, overlap)
        for i in range(len(chunks)):
            texts.append(chunks[i])
            ids.append(movie["doc_id"] + ":" + str(i))
    vectors = encode_texts(model, texts, batch_size)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as target:
        np.savez(target, vectors=vectors, ids=np.asarray(ids), movies=len(movies))
    temp.replace(path)


def encode_chunks(model, model_name, corpus_path, directory, overlap=64,
                  batch_size=64, shard_size=4096):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    shards = directory / "shards"
    shards.mkdir(exist_ok=True)
    stat = corpus_path.stat()
    meta = {"model": model_name, "corpus": str(corpus_path.resolve()),
            "bytes": stat.st_size, "mtime": stat.st_mtime_ns,
            "max_seq_length": model.max_seq_length, "overlap": overlap,
            "dimension": model.get_sentence_embedding_dimension(),
            "shard_size": shard_size, "format": "title. text chunks v1"}
    meta_path = directory / "settings.json"
    if meta_path.exists():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved != meta:
            raise ValueError("chunk cache settings changed, use another cache directory")
    else:
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    done_path = directory / "complete.json"
    if done_path.exists():
        store = VectorStorage(directory).load()
        done = json.loads(done_path.read_text(encoding="utf-8"))
        if len(store.ids) != done["chunks"]:
            raise ValueError("chunk cache count mismatch")
        print("loaded cached chunks:", store.vectors.shape)
        return store

    files = sorted(shards.glob("*.npz"))
    completed = 0
    for i in range(len(files)):
        if files[i].name != f"{i:06d}.npz":
            raise ValueError("missing chunk shard")
        with np.load(files[i], allow_pickle=False) as block:
            completed += int(block["movies"])
    print("cached movies:", completed)
    movies = []
    shard = len(files)
    count = 0
    for movie in tqdm(read_jsonl(corpus_path), desc="encoding movies", unit="movie"):
        count += 1
        if count <= completed:
            continue
        movies.append(movie)
        if len(movies) == shard_size:
            save_shard(model, movies, shards / f"{shard:06d}.npz", overlap, batch_size)
            shard += 1
            movies.clear()
    if movies:
        save_shard(model, movies, shards / f"{shard:06d}.npz", overlap, batch_size)
    if count < completed or count == 0:
        raise ValueError("invalid corpus count")

    files = sorted(shards.glob("*.npz"))
    total = 0
    total_movies = 0
    for path in files:
        with np.load(path, allow_pickle=False) as block:
            total += len(block["ids"])
            total_movies += int(block["movies"])
    if total_movies != count:
        raise ValueError("shard movie count mismatch")

    temp_vectors = directory / "vectors.tmp.npy"
    temp_ids = directory / "ids.tmp.jsonl"
    out = np.lib.format.open_memmap(temp_vectors, mode="w+", dtype=np.float32,
                                    shape=(total, meta["dimension"]))
    start = 0
    with temp_ids.open("w", encoding="utf-8") as target:
        for path in tqdm(files, desc="merging chunks"):
            with np.load(path, allow_pickle=False) as block:
                vectors = block["vectors"]
                ids = block["ids"]
                out[start:start + len(ids)] = vectors
                start += len(ids)
                for chunk_id in ids:
                    target.write(json.dumps({"doc_id": str(chunk_id)}) + "\n")
    out.flush()
    del out
    temp_vectors.replace(directory / "vectors.npy")
    temp_ids.replace(directory / "ids.jsonl")
    store = VectorStorage(directory).load()
    done_path.write_text(json.dumps({"movies": count, "chunks": total}), encoding="utf-8")
    return store


def document_id(chunk_id):
    return chunk_id.rsplit(":", 1)[0]


def search_chunks(index, vector, depth):
    k = min(depth * 2, len(index.ids))
    while True:
        found = index.search(vector, k)
        results = []
        seen = set()
        for chunk_id, score in found:
            doc_id = document_id(chunk_id)
            if doc_id not in seen:
                seen.add(doc_id)
                results.append((doc_id, score))
        if len(results) >= depth or len(found) < k or k == len(index.ids):
            return results[:depth]
        k = min(k * 2, len(index.ids))


def weighted_rrf(first, second, weight, c, depth):
    scores = {}
    for i, (doc_id, score) in enumerate(first[:depth], start=1):
        scores[doc_id] = weight / (c + i)
    for i, (doc_id, score) in enumerate(second[:depth], start=1):
        if doc_id not in scores:
            scores[doc_id] = 0.0
        scores[doc_id] += (1 - weight) / (c + i)
    found = sorted(scores.items())
    found.sort(key=itemgetter(1), reverse=True)
    return found[:depth]


def rerank_weighted(model, query, candidates, movies, depth=10, weight=0.25):
    head = candidates[:depth]
    cross = rerank(model, query, head, movies, depth=depth, batch_size=32)
    head = weighted_rrf(head, cross, 1 - weight, 60, depth)
    return head + candidates[depth:]
