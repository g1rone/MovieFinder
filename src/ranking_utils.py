import json
import re
from pathlib import Path
from operator import itemgetter
from time import perf_counter

import numpy as np
import torch
from tqdm.auto import tqdm

from bm25 import read_jsonl
from encoder import encode_texts
from full_search_utils import document_id
from repair_utils import quality


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cached_queries(path, queries, search):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    output = {}
    for i, (qid, query) in enumerate(tqdm(queries.items(), desc=path.name)):
        file = path / (str(i) + ".json")
        if file.exists():
            record = load_json(file)
            if record["qid"] != qid or record["query"] != query:
                raise ValueError("cached query changed: " + qid)
        else:
            start = perf_counter()
            found = search(query)
            record = {"qid": qid, "query": query, "results": found, "seconds": perf_counter() - start}
            save_json(file, record)
        output[qid] = record["results"]
    return output


def cached_seconds(path):
    values = []
    for file in Path(path).glob("*.json"):
        values.append(load_json(file)["seconds"])
    return float(np.mean(values)) if values else 0.0


class ChunkSearch:
    def __init__(self, store, allowed=None):
        self.vectors = store.vectors
        self.ids = []
        starts = []
        rows = []
        previous = None
        for i, chunk_id in enumerate(store.ids):
            doc_id = document_id(chunk_id)
            if allowed is not None and doc_id not in allowed:
                continue
            if doc_id != previous:
                starts.append(len(rows) if allowed is not None else i)
                self.ids.append(doc_id)
                previous = doc_id
            if allowed is not None:
                rows.append(i)
        if not starts or len(set(self.ids)) != len(self.ids):
            raise ValueError("expected contiguous chunks for every movie")
        if allowed is not None:
            self.vectors = self.vectors[rows]
        self.starts = np.asarray(starts, dtype=np.int64)
        self.counts = np.diff(np.append(self.starts, len(self.vectors)))

    def aggregate(self, vector):
        # Stored vectors are already L2 normalized.
        scores = self.vectors @ np.asarray(vector, dtype=np.float32)
        best = np.maximum.reduceat(scores, self.starts)
        mean = np.add.reduceat(scores, self.starts) / self.counts
        return best, mean

    def top(self, scores, depth):
        k = min(depth, len(scores))
        rows = np.argpartition(scores, len(scores) - k)[-k:]
        order = np.lexsort((rows, -scores[rows]))
        found = []
        for row in rows[order]:
            found.append([self.ids[row], float(scores[row])])
        return found

    def search(self, vector, depth, all_modes=False):
        best, mean = self.aggregate(vector)
        result = {"max": self.top(best, depth)}
        if all_modes:
            result["mean"] = self.top(mean, depth)
            result["blend"] = self.top(0.7 * best + 0.3 * mean, depth)
            for penalty in [0.01, 0.03, 0.05]:
                result["penalty_" + str(penalty)] = self.top(best - penalty * np.log(self.counts), depth)
        return result

    def search_events(self, vectors, depth):
        scores = np.zeros(len(self.ids), dtype=np.float32)
        for vector in vectors:
            best, mean = self.aggregate(vector)
            scores += best
        scores /= len(vectors)
        return self.top(scores, depth)


def select_mode(results, mode):
    rankings = {}
    for qid in results:
        rankings[qid] = results[qid][mode]
    return rankings


def query_variants(model, tokenizer, query, device):
    prompt = ("Rewrite the user's movie recollection for search. Do not identify the movie, "
              "guess a title, add facts, or correct uncertain memories. Keep names and rare details. "
              "Return only lines in this format: SPELL: original with clear typos corrected; "
              "REWRITE: concise paraphrase of remembered facts; EVENT: one remembered event "
              "(repeat EVENT up to three times). Use English.\nUser recollection:\n" + query)
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=256, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    answer = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    spell = query
    rewrite = query
    events = []
    for line in answer.splitlines():
        line = line.strip()
        if line.startswith("SPELL:") and line[6:].strip():
            spell = line[6:].strip()
        if line.startswith("REWRITE:") and line[8:].strip():
            rewrite = line[8:].strip()
        if line.startswith("EVENT:") and line[6:].strip() and len(events) < 3:
            events.append(line[6:].strip())
    if not events:
        for part in re.split(r"[.!?\n]+", query):
            if len(part.split()) >= 5 and len(events) < 3:
                events.append(part.strip())
    if not events:
        events.append(query)
    return {"spell": spell, "rewrite": rewrite, "events": events, "raw": answer}


def fuse_one(rankings, weights, groups, c, depth, limit, mode):
    total = {}
    group_scores = {}
    for i, ranking in enumerate(rankings):
        if weights[i] <= 0 or not ranking:
            continue
        head = ranking[:depth]
        high = float(head[0][1])
        low = float(head[-1][1])
        for rank, (doc_id, score) in enumerate(head, start=1):
            if mode == "score":
                value = weights[i] * (float(score) - low) / max(high - low, 1e-8)
            else:
                value = weights[i] / (c + rank)
            if mode == "group max":
                key = (groups[i], doc_id)
                group_scores[key] = max(group_scores.get(key, 0.0), value)
            else:
                total[doc_id] = total.get(doc_id, 0.0) + value
    if mode == "group max":
        for (group, doc_id), score in group_scores.items():
            total[doc_id] = total.get(doc_id, 0.0) + score
    found = sorted(total.items())
    found.sort(key=itemgetter(1), reverse=True)
    return found[:limit]


def fuse_all(sources, weights, groups, c, depth, limit, mode):
    results = {}
    for qid in sources[0]:
        rankings = []
        for source in sources:
            rankings.append(source[qid])
        results[qid] = fuse_one(rankings, weights, groups, c, depth, limit, mode)
    return results


def quota_pool(sources, weights, fused, quota, limit):
    output = {}
    for qid in fused:
        seen = set()
        found = []
        for rank in range(quota):
            for i, source in enumerate(sources):
                if weights[i] <= 0 or rank >= len(source[qid]):
                    continue
                doc_id = source[qid][rank][0]
                if doc_id not in seen and len(found) < limit:
                    seen.add(doc_id)
                    found.append(doc_id)
        for doc_id, score in fused[qid]:
            if doc_id not in seen and len(found) < limit:
                seen.add(doc_id)
                found.append(doc_id)
        order = {}
        for rank, (doc_id, score) in enumerate(fused[qid]):
            order[doc_id] = rank
        found.sort(key=rank_key(order))
        output[qid] = []
        for rank, doc_id in enumerate(found):
            output[qid].append((doc_id, 1.0 / (rank + 1)))
    return output


def rank_key(order):
    def get_rank(doc_id):
        return order.get(doc_id, len(order))
    return get_rank


def make_subset(corpus_path, output_path, qrels, wiki_count, short_count, seed):
    import random
    relevant = set()
    for grades in qrels.values():
        for doc_id, grade in grades.items():
            if grade > 0:
                relevant.add(doc_id)
    rng = random.Random(seed)
    gold = []
    wiki = []
    short = []
    counts = [0, 0]
    for movie in tqdm(read_jsonl(corpus_path), desc="sample corpus"):
        if movie["doc_id"] in relevant:
            gold.append(movie)
            continue
        if movie.get("wiki_plot"):
            group = wiki
            size = wiki_count
            pos = 0
        else:
            group = short
            size = short_count
            pos = 1
        counts[pos] += 1
        if len(group) < size:
            group.append(movie)
        else:
            j = rng.randrange(counts[pos])
            if j < size:
                group[j] = movie
    if len(gold) != len(relevant):
        raise ValueError("missing judged movies")
    records = gold + wiki + short
    records.sort(key=itemgetter("doc_id"))
    text = ""
    lines = []
    for movie in records:
        lines.append(json.dumps(movie, ensure_ascii=False))
    text = "\n".join(lines) + "\n"
    output_path = Path(output_path)
    if not output_path.exists() or output_path.read_text(encoding="utf-8") != text:
        output_path.write_text(text, encoding="utf-8")
    return records


def subgroup_qrels(qrels, movies):
    result = {"short": {}, "medium": {}, "long": {}, "wiki": {}, "no wiki": {}}
    for qid, grades in qrels.items():
        flags = set()
        lengths = set()
        for doc_id, grade in grades.items():
            if grade <= 0:
                continue
            movie = movies.get(doc_id)
            flags.add(bool(movie.get("wiki_plot")))
            words = len(movie["text"].split())
            if words <= 100:
                lengths.add("short")
            elif words <= 500:
                lengths.add("medium")
            else:
                lengths.add("long")
        if len(lengths) == 1:
            result[lengths.pop()][qid] = grades
        if flags == {True}:
            result["wiki"][qid] = grades
        if flags == {False}:
            result["no wiki"][qid] = grades
    return result


def cross_parts(model, query, ids, movies, batch_size, max_length):
    tokenizer = model.tokenizer
    query_tokens = tokenizer.encode(query, add_special_tokens=False, truncation=False)
    query_limit = min(384, max_length // 3)
    if len(query_tokens) > query_limit:
        query_tokens = query_tokens[:query_limit]
        query = tokenizer.decode(query_tokens, skip_special_tokens=True)
    pairs = []
    owners = []
    for doc_id in ids:
        movie = movies.get(doc_id)
        title = movie["title"] + ". "
        title_tokens = tokenizer.encode(title, add_special_tokens=False, truncation=False)
        title_tokens = title_tokens[:max_length // 8]
        title = tokenizer.decode(title_tokens, skip_special_tokens=True) + " "
        budget = max(1, max_length - len(query_tokens) - len(title_tokens) - 16)
        tokens = tokenizer.encode(movie["text"], add_special_tokens=False, truncation=False)
        for start in range(0, max(1, len(tokens)), max(1, budget - 64)):
            text = tokenizer.decode(tokens[start:start + budget], skip_special_tokens=True)
            pairs.append([query, title + text])
            owners.append(doc_id)
            if start + budget >= len(tokens):
                break
    output = {}
    if pairs:
        values = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        for i, doc_id in enumerate(owners):
            if doc_id not in output:
                output[doc_id] = []
            output[doc_id].append(float(values[i]))
    return output


def rerank_parts(ranking, scores, depth, weight, mode):
    head = ranking[:depth]
    cross = []
    for doc_id, score in head:
        values = np.asarray(scores[doc_id])
        value = float(np.max(values))
        if mode == "mean":
            value = float(np.mean(values))
        if mode == "blend":
            value = float(0.7 * np.max(values) + 0.3 * np.mean(values))
        if mode == "penalty":
            value -= 0.5 * float(np.log(len(values)))
        cross.append((doc_id, value))
    cross.sort(key=itemgetter(1), reverse=True)
    found = fuse_one([head, cross], [1 - weight, weight], [0, 1], 30, depth, depth, "rrf")
    return found + ranking[depth:]
