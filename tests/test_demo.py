
import json
from pathlib import Path

import numpy as np

from index import VectorIndex
from pca_compression import PCACompressor
from benchmark import benchmark_build, benchmark_search


rng = np.random.default_rng(42)

vectors = rng.normal(size=(3000, 64)).astype(np.float32)
ids = [str(i) for i in range(len(vectors))]

queries = {
    str(i): vectors[i]
    for i in range(100)
}

qrels = {
    str(i): {ids[i]: 1}
    for i in range(100)
}

results = {}


# 1. Flat
flat = VectorIndex(kind="flat")

build = benchmark_build(flat, vectors, ids)

search, exact = benchmark_search(
    flat, queries, qrels
)

results["Flat"] = {**build, **search}


# 2. IVF
ivf = VectorIndex(
    kind="ivf",
    nlist=32,
    nprobe=4
)

build = benchmark_build(ivf, vectors, ids)

search, rankings = benchmark_search(
    ivf, queries, qrels, exact=exact
)

results["IVF"] = {**build, **search}


# 3. PCA + IVF
pca = PCACompressor(n_components=32).fit(vectors)
reduced = pca.transform(vectors)

# Exact baseline в пространстве PCA
pca_flat = VectorIndex(kind="flat")
pca_flat.build(reduced, ids)

_, pca_exact = benchmark_search(
    pca_flat, queries, qrels, pca=pca
)

pca_ivf = VectorIndex(
    kind="ivf",
    nlist=32,
    nprobe=4
)

build = benchmark_build(pca_ivf, reduced, ids)

search, rankings = benchmark_search(
    pca_ivf,
    queries,
    qrels,
    exact=pca_exact,
    pca=pca
)

results["PCA + IVF"] = {**build, **search}

# Вывод результатов
print(json.dumps(results, indent=4))

# Сохранение результатов
path = Path("results/demo_results.json")
path.parent.mkdir(parents=True, exist_ok=True)

path.write_text(
    json.dumps(results, indent=4),
    encoding="utf-8"
)
