"""Build and query the MovieFinder BM25 baseline."""

import argparse
import json
import math
import sqlite3
from array import array
from collections import Counter, defaultdict
from contextlib import closing
from heapq import nsmallest
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .text_preprocessing import tokenize
else:
    from text_preprocessing import tokenize

PROJECT_DIR = Path(__file__).resolve().parents[1]
K1 = 1.5
B = 0.75
DOCUMENT_BATCH_SIZE = 8_192


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def build_index(corpus: Path, index_path: Path) -> int:
    inverted_index = defaultdict(lambda: array("I"))
    documents = []
    document_count = 0
    insert_documents = "INSERT INTO documents VALUES (?, ?, ?, ?)"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=index_path.parent) as temp_dir:
        temporary_index = Path(temp_dir) / index_path.name
        with closing(sqlite3.connect(temporary_index)) as database, database:
            database.execute(
                "CREATE TABLE documents (ordinal INTEGER PRIMARY KEY, "
                "doc_id TEXT NOT NULL UNIQUE, title TEXT NOT NULL, length INTEGER NOT NULL)"
            )
            database.execute(
                "CREATE TABLE postings (term TEXT PRIMARY KEY, entries BLOB NOT NULL)"
            )
            for ordinal, movie in enumerate(read_jsonl(corpus)):
                terms = tokenize(movie["title"] + " " + movie["text"])
                documents.append((ordinal, movie["doc_id"], movie["title"], len(terms)))
                for term, frequency in Counter(terms).items():
                    inverted_index[term].extend((ordinal, frequency))

                document_count += 1
                if len(documents) == DOCUMENT_BATCH_SIZE:
                    database.executemany(insert_documents, documents)
                    documents.clear()
                if document_count % 100_000 == 0:
                    print(f"Indexed {document_count:,} movies", flush=True)

            database.executemany(insert_documents, documents)
            database.executemany(
                "INSERT INTO postings VALUES (?, ?)",
                ((term, entries.tobytes()) for term, entries in inverted_index.items()),
            )
        temporary_index.replace(index_path)
    return document_count


def load_bm25_stats(
    database: sqlite3.Connection, k1: float = K1, b: float = B
) -> tuple[list[str], array, float]:
    doc_ids = []
    doc_lengths = array("I")
    for doc_id, length in database.execute(
        "SELECT doc_id, length FROM documents ORDER BY ordinal"
    ):
        doc_ids.append(doc_id)
        doc_lengths.append(length)

    avgdl = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0
    length_norms = array(
        "d", (k1 * (1 - b + b * length / (avgdl or 1)) for length in doc_lengths)
    )
    return doc_ids, length_norms, k1


def search_bm25(
    database: sqlite3.Connection,
    stats: tuple[list[str], array, float],
    query: str,
    top_k: int = 10,
) -> list[dict]:
    doc_ids, length_norms, k1 = stats
    N = len(doc_ids)
    bm25_scores = defaultdict(float)
    for term in dict.fromkeys(tokenize(query)):
        row = database.execute(
            "SELECT entries FROM postings WHERE term = ?", (term,)
        ).fetchone()
        if row is None:
            continue

        entries = array("I")
        entries.frombytes(row[0])
        df = len(entries) // 2
        idf_bm25 = math.log1p((N - df + 0.5) / (df + 0.5))
        pairs = iter(entries)
        for ordinal, tf in zip(pairs, pairs):
            bm25_scores[ordinal] += idf_bm25 * (k1 + 1) * tf / (
                tf + length_norms[ordinal]
            )

    ranked = nsmallest(
        top_k, bm25_scores, key=lambda ordinal: (-bm25_scores[ordinal], doc_ids[ordinal])
    )
    results = []
    for ordinal in ranked:
        (title,) = database.execute(
            "SELECT title FROM documents WHERE ordinal = ?", (ordinal,)
        ).fetchone()
        results.append({"doc_id": doc_ids[ordinal], "title": title, "score": bm25_scores[ordinal]})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("sample", "full"), default="sample")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="build the local BM25 index")
    search = commands.add_parser("search", help="search an existing BM25 index")
    query_group = search.add_mutually_exclusive_group(required=True)
    query_group.add_argument("--query")
    query_group.add_argument("--query-id", help="query_id from queries.jsonl")
    search.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    data_dir = PROJECT_DIR / "data"
    if args.dataset == "sample":
        data_dir /= "sample"
    index_path = PROJECT_DIR / ".cache" / f"bm25_{args.dataset}.sqlite3"

    if args.command == "build":
        count = build_index(data_dir / "corpus.jsonl", index_path)
        print(f"Indexed {count:,} movies. Saved to {index_path}", flush=True)
        return

    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if not index_path.is_file():
        parser.error(f"Run build for the {args.dataset} dataset first")

    query = args.query
    if args.query_id is not None:
        query = next(
            (row["query"] for row in read_jsonl(data_dir / "queries.jsonl")
             if row["query_id"] == args.query_id),
            None,
        )
        if query is None:
            parser.error(f"Query {args.query_id} was not found")

    with closing(sqlite3.connect(index_path.as_uri() + "?mode=ro", uri=True)) as database:
        stats = load_bm25_stats(database)
        results = search_bm25(database, stats, query, top_k=args.top_k)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
