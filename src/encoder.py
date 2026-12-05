import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

from bm25 import read_jsonl
from storage import VectorStorage, write_ids


def movie_text(movie):
    return movie["title"] + ". " + movie["text"]


def load_encoder(model_name, device):
    return SentenceTransformer(model_name, device=device)


def encode_texts(model, texts, batch_size=128):
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32, copy=False)


def encode_corpus(model, model_name, corpus_path, output_dir, batch_size=128, chunk_size=2048):
    corpus_path = Path(corpus_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stat = corpus_path.stat()
    metadata = {
        "model": model_name,
        "corpus": str(corpus_path.resolve()),
        "corpus_bytes": stat.st_size,
        "corpus_mtime_ns": stat.st_mtime_ns,
        "max_seq_length": model.max_seq_length,
        "dimension": model.get_sentence_embedding_dimension(),
        "text_format": "title. text",
        "normalized": True}

    meta_path = output_dir / "encoder_meta.json"
    if meta_path.exists():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved == metadata:
            try:
                store = VectorStorage(output_dir).load()
                if store.vectors.shape[1] == metadata["dimension"]:
                    print("loaded cached embeddings:", store.vectors.shape)
                    return store
            except (OSError, ValueError):
                pass
        meta_path.unlink()

    count = 0
    with corpus_path.open("rb") as source:
        for line in source:
            if line.strip():
                count += 1

    if count == 0:
        raise ValueError("empty corpus")

    temp_path = output_dir / "vectors.tmp.npy"
    vectors = np.lib.format.open_memmap(temp_path, mode="w+", dtype=np.float32, shape=(count, metadata["dimension"]))

    ids = []
    texts = []
    start = 0

    try:
        with tqdm(total=count, desc="encoding movies") as progress:
            for movie in read_jsonl(corpus_path):
                ids.append(movie["doc_id"])
                texts.append(movie_text(movie))

                if len(texts) == chunk_size:
                    block = encode_texts(model, texts, batch_size)
                    vectors[start:start + len(block)] = block
                    start += len(block)
                    progress.update(len(block))
                    texts.clear()

            if texts:
                block = encode_texts(model, texts, batch_size)
                vectors[start:start + len(block)] = block
                start += len(block)
                progress.update(len(block))

        if start != count or len(set(ids)) != count:
            raise ValueError("corpus count or ids mismatch")

        vectors.flush()
    finally:
        del vectors

    temp_path.replace(output_dir / "vectors.npy")
    write_ids(output_dir / "ids.jsonl", ids)
    store = VectorStorage(output_dir).load()
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return store
