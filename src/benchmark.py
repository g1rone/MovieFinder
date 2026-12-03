from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import psutil

from metrics import evaluate, ann_recall_at_k


def ram_mb():
    return psutil.Process().memory_info().rss / 1024**2


def benchmark_build(index, vectors, ids):
    before = ram_mb()
    start = perf_counter()
    index.build(vectors, ids)
    build_sec = perf_counter() - start
    after = ram_mb()

    with TemporaryDirectory() as directory:
        index.save(directory)
        size = sum(p.stat().st_size for p in Path(directory).rglob('*') if p.is_file())

    return {
        'build_sec': build_sec,
        'index_bytes': size,
        'ram_mib': after,
        'ram_delta_mib': after - before,
    }


def benchmark_search(index, queries, qrels, k=10, exact=None, encoder=None, pca=None):
    if k < 10:
        raise ValueError('k must be >= 10 to measure quality at 10')
    qrels = {qid: grades for qid, grades in qrels.items()
             if qid in queries and any(r > 0 for r in grades.values())}
    if not qrels:
        raise ValueError('No judged queries to evaluate')

    rankings, durations = {}, []
    before = ram_mb()
    for qid in qrels:
        start = perf_counter()
        vector = encoder(queries[qid]) if encoder is not None else queries[qid]
        if pca is not None:
            vector = pca.transform_query(vector)
        results = index.search(vector, k)
        durations.append(perf_counter() - start)
        rankings[qid] = [doc_id for doc_id, _ in results]
    after = ram_mb()

    quality = evaluate(rankings, qrels, k=10)
    metrics = {name: quality[name] for name in ('MRR@10', 'nDCG@10', 'Hit@1', 'Hit@10')}
    metrics.update({
        'mean_ms': float(np.mean(durations) * 1000),
        'p95_ms': float(np.percentile(durations, 95) * 1000),
        'qps': len(durations) / sum(durations),
        'ram_mib': after,
        'ram_delta_mib': after - before,
    })
    if exact is not None:
        metrics[f'ANN Recall@{k}'] = float(np.mean([
            ann_recall_at_k(docs, exact[qid], k) for qid, docs in rankings.items()
        ]))
    return metrics, rankings
