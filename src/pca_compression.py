import argparse
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from index import normalize
from storage import VectorStorage
from storage import write_ids


class PCACompressor:
    def __init__(self, n_components, seed=42, train_size=50000):
        self.n_components, self.seed, self.train_size = map(int, (n_components, seed, train_size))
        if min(self.n_components, self.train_size) < 1:
            raise ValueError('Positive PCA settings required')
        self.mean = self.components = self.explained_variance_ratio = None

    def fit(self, vectors):
        vectors = np.asarray(vectors)
        if vectors.ndim != 2 or min(vectors.shape[1], min(len(vectors), self.train_size)-1) < self.n_components:
            raise ValueError('PCA requires d <= min(input dimension, training rows - 1)')
        rows = np.random.default_rng(self.seed).choice(len(vectors), min(len(vectors), self.train_size), replace=False)
        train = normalize(vectors[rows])
        pca = PCA(n_components=self.n_components, svd_solver='randomized', random_state=self.seed).fit(train)
        self.mean = pca.mean_.astype(np.float32)
        self.components = pca.components_.astype(np.float32)
        self.explained_variance_ratio = pca.explained_variance_ratio_.astype(np.float32)
        if not np.isfinite(self.explained_variance_ratio).all():
            raise ValueError('Degenerate PCA training set')
        return self

    def transform(self, vectors):
        if self.components is None:
            raise RuntimeError('Fit or load PCA first')
        x = np.asarray(vectors)
        if x.ndim != 2 or x.shape[1] != len(self.mean):
            raise ValueError('Wrong PCA input shape')
        reduced = (normalize(x) - self.mean) @ self.components.T
        return normalize(reduced)

    def transform_query(self, vector):
        x = np.asarray(vector)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or len(x) != 1:
            raise ValueError('Expected one query vector')
        return self.transform(x)[0]

    def transform_to_file(self, vectors, path, batch_size=8192):
        if batch_size < 1:
            raise ValueError('Positive batch size required')
        out = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(len(vectors), self.n_components))
        for i in range(0, len(vectors), batch_size):
            out[i:i+batch_size] = self.transform(vectors[i:i+batch_size])
        out.flush()
        return out

    def save(self, path):
        if self.components is None:
            raise RuntimeError('Nothing to save')
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            np.savez(f, mean=self.mean, components=self.components, explained_variance_ratio=self.explained_variance_ratio,
                     seed=self.seed, train_size=self.train_size)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            obj = cls(len(data['components']), int(data['seed']), int(data['train_size']))
            obj.mean, obj.components = data['mean'], data['components']
            obj.explained_variance_ratio = data['explained_variance_ratio']
        return obj


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--components', type=int, required=True)
    args = p.parse_args()
    store = VectorStorage(args.store).load()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model = PCACompressor(args.components).fit(store.vectors)
    model.save(out / 'pca.npz')
    model.transform_to_file(store.vectors, out / 'vectors.npy')
    
    write_ids(out / 'ids.jsonl', store.ids)


if __name__ == '__main__':
    main()
