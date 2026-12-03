import argparse
import json
from pathlib import Path
import numpy as np


def read_ids(path):
    ids = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            value = item.get('doc_id', item.get('query_id')) if isinstance(item, dict) else item
            if not isinstance(value, str) or not value:
                raise ValueError('IDs must not be empty')
            ids.append(value)
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate IDs')
    return ids


def write_ids(path, ids, id_field="doc_id"):
    with open(path, 'w', encoding='utf-8') as f:
        for doc_id in ids:
            f.write(json.dumps({id_field: doc_id}, ensure_ascii=False) + '\n')


class VectorStorage:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.vectors = None
        self.ids = None

    def build(self, vectors, ids, batch_size=8192):
        vectors = np.asarray(vectors)
        ids = list(ids)
        
        if vectors.ndim != 2 or min(vectors.shape) == 0 or len(ids) != len(vectors):
            raise ValueError('Expected nonempty [N, D] and N IDs')
        
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        
        if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
            raise ValueError('IDs must be unique nonempty strings')
        
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.directory / 'vectors.tmp.npy'
        tmp_ids = self.directory / 'ids.tmp.jsonl'
        
        try:
            out = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float32, shape=vectors.shape)
            try:
                for i in range(0, len(vectors), batch_size):
                    block = np.asarray(vectors[i:i+batch_size], dtype=np.float32)
                    if not np.isfinite(block).all():
                        raise ValueError('Nonfinite vector')
                    out[i:i+batch_size] = block
                out.flush()
                
            finally:
                del out
                
            write_ids(tmp_ids, ids)
            tmp.replace(self.directory / 'vectors.npy')
            tmp_ids.replace(self.directory / 'ids.jsonl')
            
        finally:
            tmp.unlink(missing_ok=True)
            tmp_ids.unlink(missing_ok=True)
        return self.load()

    def load(self):
        self.vectors = np.load(self.directory / 'vectors.npy', mmap_mode='r', allow_pickle=False)
        self.ids = read_ids(self.directory / 'ids.jsonl')
        if self.vectors.dtype != np.float32 or self.vectors.ndim != 2 or len(self.vectors) != len(self.ids):
            raise ValueError('Invalid vector store')
        return self


class MovieStorage:
    """Scan corpus once at startup; fetch a single JSONL record by byte offset."""

    def __init__(self, corpus):
        self.corpus = Path(corpus)
        self.offsets = None
        self.signature = None

    def _signature(self):
        stat = self.corpus.stat()
        return stat.st_size, stat.st_mtime_ns

    def build(self):
        offsets = {}
        signature = self._signature()
        with self.corpus.open('rb') as source:
            while True:
                offset = source.tell()
                line = source.readline()
                
                if not line: break
                if not line.strip(): continue
                
                doc_id = json.loads(line)['doc_id']
                if not isinstance(doc_id, str) or not doc_id or doc_id in offsets:
                    raise ValueError(f'Invalid or duplicate doc_id: {doc_id}')
                
                offsets[doc_id] = offset
        self.offsets, self.signature = offsets, signature
        return self

    def get(self, doc_id):
        if self.offsets is None:
            raise RuntimeError('Build movie offsets first')
        if self.signature != self._signature():
            raise ValueError('Corpus changed; rebuild movie offsets')
        offset = self.offsets.get(doc_id)
        if offset is None:
            return None
        
        with self.corpus.open('rb') as source:
            source.seek(offset)
            movie = json.loads(source.readline())
        if movie['doc_id'] != doc_id:
            raise ValueError('Stale offsets')
        return movie


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    
    for arg in ('vectors', 'ids', 'output'):
        parser.add_argument('--' + arg, required=True)
        
    args = parser.parse_args()
    store = VectorStorage(args.output).build(np.load(args.vectors, mmap_mode='r', allow_pickle=False), read_ids(args.ids))
    print(store.vectors.shape)


if __name__ == '__main__':
    main()
