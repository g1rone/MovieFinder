import math
import sqlite3
from pathlib import Path
import numpy as np
from bm25 import load_bm25_stats


class FastBM25:
    def __init__(self, path):
        from text_preprocessing import tokenize
        self.tokenize = tokenize
        self.db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
        self.ids, norms, self.k1 = load_bm25_stats(self.db)
        self.norms = np.asarray(norms, dtype=np.float32)

    def search(self, query, k):
        scores = np.zeros(len(self.ids), dtype=np.float32)
        for term in dict.fromkeys(self.tokenize(query)):
            row = self.db.execute("SELECT entries FROM postings WHERE term = ?", (term,)).fetchone()
            if row is None:
                continue
            pairs = np.frombuffer(row[0], dtype=np.uint32).reshape(-1, 2)
            ids = pairs[:, 0]
            tf = pairs[:, 1].astype(np.float32)
            df = len(ids)
            idf = math.log1p((len(self.ids) - df + 0.5) / (df + 0.5))
            scores[ids] += idf * (self.k1 + 1) * tf / (tf + self.norms[ids])
        k = min(k, int(np.count_nonzero(scores)))
        if not k:
            return []
        # Include ties at the cutoff, then apply deterministic ID tie-breaking.
        cutoff = np.partition(scores, len(scores) - k)[len(scores) - k]
        ids = np.flatnonzero(scores >= cutoff)
        result = [(self.ids[i], float(scores[i])) for i in ids]
        return sorted(result, key=lambda row: (-row[1], row[0]))[:k]

    def close(self):
        self.db.close()


def rank_fusion(rankings, weights, depth=1000, c=30):
    scores = {}
    for ranking, weight in zip(rankings, weights):
        for rank, (doc_id, score) in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (c + rank)
    return sorted(scores.items(), key=lambda row: (-row[1], row[0]))[:depth]

