import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .assets import read_jsonl, load_json, save_json, CONFIG


CATEGORIES = ["title", "plot", "scene", "actor", "theme"]
DEPTHS = [1, 5, 10, 30, 50, 100, 200, 500, 1000]


def normalize(value):
    value = unicodedata.normalize("NFKD", str(value or "").casefold())
    value = "".join(c for c in value if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", value))


def year_of(movie):
    value = str(movie.get("year") or movie.get("release_date") or "")
    match = re.search(r"\b(18\d{2}|19\d{2}|20\d{2})\b", value)
    if match:
        return int(match.group(1))
    return None


def imdb_of(value):
    match = re.search(r"tt\d+", str(value or "").lower())
    return match.group(0) if match else None


def title_value(value):
    if isinstance(value, dict):
        value = value.get("title") or value.get("name")
    return normalize(value)


def reference_keys(ref):
    keys = set()
    for title in [ref["title"]] + ref.get("aliases", []):
        value = title_value(title)
        if value:
            keys.add((value, int(ref["year"])))
    return keys


def resolve_test(rows, catalogue):
    wanted = set()
    wanted_imdb = set()
    for row in rows:
        for ref in row["expected"]:
            wanted.update(reference_keys(ref))
            value = imdb_of(ref.get("imdb_id"))
            if value:
                wanted_imdb.add(value)
    primary_matches = defaultdict(set)
    alias_matches = defaultdict(set)
    imdb_matches = defaultdict(set)
    for doc_id, movie in tqdm(catalogue.items(), total=len(catalogue), desc="match reference movies"):
        year = year_of(movie)
        imdb = imdb_of(movie.get("imdb_id"))
        if imdb in wanted_imdb:
            imdb_matches[imdb].add(doc_id)
        if year is None:
            continue
        for title in [movie.get("title"), movie.get("original_title")]:
            key = (title_value(title), year)
            if key in wanted:
                primary_matches[key].add(doc_id)
        aliases = movie.get("alternative_titles") or []
        if isinstance(aliases, str):
            aliases = aliases.split(";")
        if isinstance(aliases, list):
            for title in aliases:
                key = (title_value(title), year)
                if key in wanted:
                    alias_matches[key].add(doc_id)
    mapped = []
    audit = []
    for row in rows:
        gold = set()
        for ref in row["expected"]:
            imdb = imdb_of(ref.get("imdb_id"))
            primary = set()
            aliases = set()
            for key in reference_keys(ref):
                primary.update(primary_matches[key])
                aliases.update(alias_matches[key])
            # Exact ID wins. Otherwise only use a unique title/year match.
            # Canonical-title match takes precedence over a competing alias.
            if imdb:
                ids = imdb_matches[imdb]
                method = "imdb_id"
            elif primary:
                ids = primary
                method = "canonical_title_year"
            else:
                ids = aliases
                method = "alias_year"
            status = "unresolved"
            if len(ids) == 1:
                gold.update(ids)
                status = "matched"
            elif len(ids) > 1:
                status = "ambiguous"
            candidates = []
            for doc_id in sorted(ids | primary | aliases):
                movie = catalogue[doc_id]
                candidates.append({"doc_id": doc_id, "title": movie.get("title"), "year": year_of(movie), "imdb_id": movie.get("imdb_id")})
            audit.append({"qid": row["qid"], "category": row["category"], "test_set": row["test_set"], "reference": ref, "method": method, "status": status, "chosen_ids": sorted(ids) if status == "matched" else [], "candidates": candidates})
        item = dict(row)
        item["grades"] = {}
        for doc_id in sorted(gold):
            item["grades"][doc_id] = 1
        mapped.append(item)
    return mapped, audit


def load_test(path):
    rows = list(read_jsonl(path))
    if len(rows) != 1000 or len({row["qid"] for row in rows}) != 1000 or len({normalize(row["query"]) for row in rows}) != 1000:
        raise ValueError("expected 1000 distinct test queries")
    if Counter(row["category"] for row in rows) != dict.fromkeys(CATEGORIES, 200):
        raise ValueError("unexpected category sizes")
    if Counter(row["test_set"] for row in rows) != {"original200": 200, "new800": 800}:
        raise ValueError("unexpected test split sizes")
    return rows


def trec_rows(root, catalogue):
    """Existing TREC dev1/dev2, not an independent fresh test."""
    from metrics import read_qrels
    data = Path(root) / "data"
    if not (data / "queries.jsonl").is_file() or not (data / "qrels.txt").is_file():
        print("TREC files missing; skip TREC")
        return []
    qrels = read_qrels(data / "qrels.txt")
    rows = []
    for row in read_jsonl(data / "queries.jsonl"):
        qid = str(row["query_id"])
        split = row["split"]
        if split not in ["dev1", "dev2"] or qid not in qrels:
            continue
        grades = {}
        for doc_id, value in qrels[qid].items():
            if value > 0 and str(doc_id) in catalogue:
                grades[str(doc_id)] = int(value)
        if max(qrels[qid].values(), default=0) <= 0:
            continue
        rows.append({"qid": "trec_" + qid, "query": row["query"], "category": "trec", "test_set": "trec_" + split, "grades": grades, "judgment": "trec_qrels", "expected": []})
    return rows


def mark_overlap(rows, groups_path):
    if groups_path is None:
        for row in rows:
            row["train_query_overlap"] = None
            row["train_positive_overlap"] = None
        return
    queries = set()
    ids = set()
    for group in load_json(groups_path):
        queries.add(normalize(group["query"]))
        ids.add(str(group["ids"][0]))
    for row in rows:
        row["train_query_overlap"] = normalize(row["query"]) in queries
        row["train_positive_overlap"] = bool(ids & set(row["grades"]))


def summarize(details):
    n = len(details)
    if not n:
        return None
    covered = sum(row["covered"] for row in details)
    item = {"queries": n, "covered": covered, "coverage": covered / n}
    for k in DEPTHS:
        count = sum(row["rank"] is not None and row["rank"] <= k for row in details)
        item["Hit@" + str(k)] = count / n
        if k == 10:
            item["hits@10"] = count
            item["Hit@10_covered_only"] = count / covered if covered else None
    item["MRR@10"] = sum(1 / row["rank"] for row in details if row["rank"] is not None and row["rank"] <= 10) / n
    times = [row["ms"] for row in details]
    item["mean_ms"] = float(np.mean(times))
    item["p95_ms"] = float(np.percentile(times, 95))
    item["max_ms"] = float(max(times))
    item["over_1000ms"] = sum(ms >= 1000 for ms in times)
    item["target_met"] = item["Hit@10"] >= 0.8 and item["max_ms"] < 1000
    return item


def benchmark(engine, rows, out_dir, audit=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if audit is not None:
        save_json(out_dir / "reference_mapping.json", audit)
    save_json(out_dir / "mapped_queries.json", rows)
    mark_overlap(rows, engine.assets.get("groups"))
    save_json(out_dir / "mapped_queries.json", rows)
    for row in rows[:3]:
        engine.search(row["query"], k=10)
    details = []
    for row in tqdm(rows, desc="evaluate fixed v11"):
        gold = set(row["grades"])
        torch.cuda.synchronize()
        start = perf_counter()
        ranking = engine.rank(row["query"])
        # Include conversion of top-10 to the public API result format in timing.
        top = engine.format_results(ranking, 10)
        torch.cuda.synchronize()
        ms = (perf_counter() - start) * 1000
        ids = list(dict.fromkeys(str(doc_id) for doc_id, score in ranking))
        rank = next((i for i, doc_id in enumerate(ids, 1) if doc_id in gold), None)
        details.append({"qid": row["qid"], "query": row["query"], "category": row["category"], "test_set": row["test_set"], "expected": row["expected"], "gold_ids": sorted(gold), "covered": bool(gold), "rank": rank, "ms": ms, "top10": top, "judgment": row["judgment"], "train_query_overlap": row["train_query_overlap"], "train_positive_overlap": row["train_positive_overlap"]})
    summaries = []
    synthetic = [row for row in details if row["test_set"] in ["original200", "new800"]]
    sets = {"all1000": synthetic}
    for split in ["original200", "new800", "trec_dev1", "trec_dev2"]:
        sets[split] = [row for row in details if row["test_set"] == split]
    if any(row["train_positive_overlap"] is not None for row in sets["new800"]):
        sets["new800_unseen_train_positive"] = [row for row in sets["new800"] if row["covered"] and not row["train_query_overlap"] and not row["train_positive_overlap"]]
    for split, group in sets.items():
        for cat in ["all"] + CATEGORIES:
            subset = group if cat == "all" else [row for row in group if row["category"] == cat]
            item = summarize(subset)
            if item is not None:
                summaries.append({"test_set": split, "category": cat, **item})
    frame = pd.DataFrame(summaries)
    frame.to_csv(out_dir / "metrics.csv", index=False)
    save_json(out_dir / "details.json", details)
    save_json(out_dir / "config.json", {"config": CONFIG, "movies": len(engine.catalog), "index_mode": engine.index.mode, "startup_seconds": engine.startup_seconds, "timing": "warm single query, synchronized, includes top10 result formatting; excludes model load/UI/network", "new800_source": "LLM authored, 160 new target films, partial thematic judgments", "original200_already_seen": True, "trec_dev2_already_seen": True, "not_tuned_on_new800": True})
    with ZipFile(out_dir / "final_search_results.zip", "w", ZIP_DEFLATED) as file:
        for name in ["metrics.csv", "details.json", "config.json", "mapped_queries.json", "reference_mapping.json"]:
            path = out_dir / name
            if path.is_file():
                file.write(path, name)
    return frame, details
