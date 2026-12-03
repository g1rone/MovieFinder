"""Exact Flat and approximate IVF cosine search using NumPy and KMeans."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans

from storage import VectorStorage, read_ids, write_ids


def normalize(vectors):
    x = np.array(vectors, dtype=np.float32, order='C', copy=True)
    
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Expected finite 2D array')
    
    norms = np.linalg.norm(x.astype(np.float64), axis=1, keepdims=True)
    
    if np.any(norms == 0):
        raise ValueError('Cosine similarity is undefined for zero vectors')
    
    x /= norms
    return x


class VectorIndex:
    def __init__(self, kind='flat', nlist=64, nprobe=8, seed=42, train_size=50000, batch_size=8192):
        self.kind = kind.lower()
        if self.kind not in ('flat', 'ivf'):
            raise ValueError('Expected flat or ivf')
        self.nlist, self.nprobe, self.seed = int(nlist), int(nprobe), int(seed)
        self.train_size, self.batch_size = int(train_size), int(batch_size)
        
        if min(self.nlist, self.nprobe, self.train_size, self.batch_size) < 1:
            raise ValueError('Settings must be positive')
        
        if self.kind == 'ivf' and self.nprobe > self.nlist:
            raise ValueError('Require nprobe <= nlist')
        
        self.ids, self.dim = [], None
        self._vectors = self._centers = self._labels = self._lists = None

    def build(self, vectors, ids):
        vectors = np.asarray(vectors)
        ids = list(ids)
        if vectors.ndim != 2 or min(vectors.shape) == 0 or len(vectors) != len(ids):
            raise ValueError('Expected [N, D] and N IDs')
        if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
            raise ValueError('IDs must be unique nonempty strings')
        n, dim = vectors.shape
        if self.kind == 'ivf' and min(n, self.train_size) < self.nlist:
            raise ValueError('IVF requires at least nlist training vectors')

        normalized = np.empty((n, dim), dtype=np.float32)
        centers = labels = None
        if self.kind == 'ivf':
            rng = np.random.default_rng(self.seed)
            rows = rng.choice(n, min(n, self.train_size), replace=False)
            train = normalize(vectors[rows])
            km = KMeans(n_clusters=self.nlist, random_state=self.seed, n_init=3).fit(train)
            centers = km.cluster_centers_.copy()
            zero = np.linalg.norm(centers.astype(np.float64), axis=1) == 0
            centers[zero] = train[np.flatnonzero(zero)]
            centers = normalize(centers)
            labels = np.empty(n, dtype=np.int32)

        for i in range(0, n, self.batch_size):
            block = normalize(vectors[i:i + self.batch_size])
            normalized[i:i + len(block)] = block
            if self.kind == 'ivf':
                labels[i:i + len(block)] = np.argmax(block @ centers.T, axis=1)

        self.ids, self.dim = ids, dim
        self._vectors, self._centers, self._labels = normalized, centers, labels
        self._lists = None
        if self.kind == 'ivf':
            self._make_lists()
        return self

    def _make_lists(self):
        order = np.argsort(self._labels, kind='stable')
        boundaries = np.searchsorted(self._labels[order], np.arange(self.nlist + 1))
        self._lists = [order[boundaries[i]:boundaries[i + 1]] for i in range(self.nlist)]

    def set_nprobe(self, nprobe):
        if self.kind != 'ivf' or not isinstance(nprobe, (int, np.integer)) or not 1 <= nprobe <= self.nlist:
            raise ValueError('IVF requires 1 <= nprobe <= nlist')
        self.nprobe = int(nprobe)

    def search(self, vector, k):
        if self.dim is None:
            raise RuntimeError('Build or load the index first')
        
        if not isinstance(k, (int, np.integer)) or k < 0:
            raise ValueError('k must be a nonnegative integer')
        
        if k == 0:
            return []
        q = np.asarray(vector)
        if q.shape not in ((self.dim,), (1, self.dim)):
            raise ValueError('Wrong query dimension')
        
        q = normalize(q.reshape(1, -1))[0]

        if self.kind == 'ivf':
            # IVF
            cells = np.argsort(-(self._centers @ q), kind='stable')[:self.nprobe]
            candidates = np.concatenate([self._lists[cell] for cell in cells])
            scores = np.empty(len(candidates), dtype=np.float32)
            for i in range(0, len(candidates), self.batch_size):
                block = candidates[i:i + self.batch_size]
                scores[i:i + len(block)] = self._vectors[block] @ q
        else:
            # Flat
            candidates = np.arange(len(self.ids))
            scores = self._vectors @ q

        count = min(k, len(scores))
        if count == 0:
            return []
        # top-k
        boundary = np.partition(scores, len(scores) - count)[len(scores) - count]
        above = np.flatnonzero(scores > boundary)
        tied = np.flatnonzero(scores == boundary)
        tied = tied[np.argsort(candidates[tied], kind='stable')[:count - len(above)]]
        take = np.concatenate((above, tied))
        order = np.lexsort((candidates[take], -scores[take]))
        return [(self.ids[int(candidates[i])], float(scores[i])) for i in take[order]]

    def save(self, directory):
        if self.dim is None:
            raise RuntimeError('Nothing to save')
        p = Path(directory)
        p.mkdir(parents=True, exist_ok=True)
        keys = ('kind', 'nlist', 'nprobe', 'seed', 'train_size', 'batch_size', 'dim')
        meta = {key: getattr(self, key) for key in keys}
        np.save(p / 'index.npy', self._vectors, allow_pickle=False)
        if self.kind == 'ivf':
            np.save(p / 'centers.npy', self._centers, allow_pickle=False)
            np.save(p / 'labels.npy', self._labels, allow_pickle=False)
        write_ids(p / 'ids.jsonl', self.ids)
        (p / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    @classmethod
    def load(cls, directory):
        p = Path(directory)
        meta = json.loads((p / 'meta.json').read_text(encoding='utf-8'))
        dim = meta.pop('dim')
        obj = cls(**meta)
        obj.dim, obj.ids = dim, read_ids(p / 'ids.jsonl')
        obj._vectors = np.load(p / 'index.npy', mmap_mode='r', allow_pickle=False)
        if obj._vectors.shape != (len(obj.ids), dim) or obj._vectors.dtype != np.float32:
            raise ValueError('Index/IDs mismatch')
        
        if obj.kind == 'ivf':
            obj._centers = np.load(p / 'centers.npy', allow_pickle=False)
            obj._labels = np.load(p / 'labels.npy', allow_pickle=False)
            if (obj._centers.shape != (obj.nlist, dim)
                    or obj._labels.shape != (len(obj.ids),)
                    or not np.issubdtype(obj._labels.dtype, np.integer)
                    or np.any(obj._labels < 0) or np.any(obj._labels >= obj.nlist)):
                raise ValueError('Invalid IVF index')
            obj._make_lists()
        return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--kind', choices=['flat', 'ivf'], default='flat')
    parser.add_argument('--nlist', type=int)
    parser.add_argument('--nprobe', type=int)
    args = parser.parse_args()
    settings = json.loads(Path(args.config).read_text(encoding='utf-8'))['index']
    nlist = settings['nlist'][0] if args.nlist is None else args.nlist
    nprobe = settings['nprobe'][0] if args.nprobe is None else args.nprobe
    store = VectorStorage(args.store).load()
    idx = VectorIndex(args.kind, nlist, nprobe, seed=settings['seed'],
                      train_size=settings['train_size'], batch_size=settings['batch_size'])
    idx.build(store.vectors, store.ids).save(args.output)
    print(f'{idx.kind}: {len(idx.ids)} vectors -> {args.output}')


if __name__ == '__main__':
    main()
