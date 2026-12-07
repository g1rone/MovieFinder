import os
os.environ.setdefault("USE_HUB_KERNELS", "1")

import threading
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from .assets import CONFIG, PREFIX, TARGET, load_assets, read_jsonl
from .dense import ExactMovies, load_query_adapter, clean_gpu
from .lexical import FastBM25, rank_fusion
from .rerank import cross_rerank


class MovieSearch:
    def __init__(self, root, group_file=None, local_files_only=True):
        if not torch.cuda.is_available():
            raise RuntimeError("v11 inference needs CUDA; the 4B model is loaded in fp16")
        self.root = Path(root).resolve()
        self.assets = load_assets(self.root, group_file=group_file)
        self.config = CONFIG
        self.lock = threading.RLock()
        self.catalog = {}
        self.texts = {}
        self.model = None
        self.index = None
        self.lexical = None
        self.cross = None
        self.tokenizer = None
        self.closed = False
        start = perf_counter()
        try:
            for movie in tqdm(read_jsonl(self.assets["corpus"]), total=TARGET, desc="load films"):
                doc_id = str(movie["doc_id"])
                if doc_id in self.catalog:
                    raise ValueError("duplicate catalogue doc_id: " + doc_id)
                info = {}
                for name in ["title", "original_title", "alternative_titles", "year", "release_date", "imdb_id", "genres", "imdb_rating", "tmdb_rating", "poster_path", "overview"]:
                    if name in movie:
                        info[name] = movie[name]
                self.catalog[doc_id] = info
                self.texts[doc_id] = (str(movie.get("title") or ""), str(movie.get("text") or ""))
            if len(self.catalog) != TARGET:
                raise ValueError("expected 500000 distinct doc_ids")
            print("load trained query encoder:", self.assets["adapter"])
            self.model = load_query_adapter(self.assets["adapter"], self.assets["base_model"], local_files_only=local_files_only)
            self.lexical = FastBM25(self.assets["bm25"])
            if len(self.lexical.ids) != TARGET or set(map(str, self.lexical.ids)) != set(self.catalog):
                raise ValueError("BM25 IDs do not match catalogue")
            self.index = ExactMovies(self.assets["dense"], self.catalog)
            print("load trained cross-encoder:", self.assets["cross"])
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.assets["cross"]), local_files_only=True)
            self.cross = AutoModelForSequenceClassification.from_pretrained(str(self.assets["cross"]), torch_dtype=torch.float16, local_files_only=True).cuda().eval()
            self.rank("a movie about an astronaut lost in space")
            torch.cuda.synchronize()
            self.startup_seconds = perf_counter() - start
            print("ready, seconds:", round(self.startup_seconds, 2))
        except BaseException:
            self.close()
            raise

    def rank(self, query):
        """Full v11 ranking. Candidate lists: 1000 BM25 and 1000 dense."""
        query = str(query).strip()
        if not query:
            return []
        with self.lock:
            if self.closed:
                raise RuntimeError("search engine is closed")
            vector = self.model.encode([PREFIX + query], normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)
            dense = self.index.search(vector, 1000)
            lexical = self.lexical.search(query, 1000)
            base = rank_fusion([lexical, dense], [1, 2], depth=5000, c=30)
            return cross_rerank(query, base, self.cross, self.tokenizer, 30, 0.5, self.texts)

    def format_results(self, ranking, k=10):
        result = []
        for position, (doc_id, score) in enumerate(ranking[:k], 1):
            doc_id = str(doc_id)
            movie = self.catalog[doc_id]
            title, text = self.texts[doc_id]
            description = str(movie.get("overview") or text)
            result.append({"rank": position, "doc_id": doc_id, "title": title, "year": movie.get("year") or movie.get("release_date"), "imdb_id": movie.get("imdb_id"), "genres": movie.get("genres"), "imdb_rating": movie.get("imdb_rating"), "tmdb_rating": movie.get("tmdb_rating"), "poster_path": movie.get("poster_path"), "description": description[:1200], "score": float(score)})
        return result

    def search(self, query, k=10):
        """Public API; returns a JSON-serializable list of movie dictionaries."""
        if not isinstance(k, int) or not 1 <= k <= 1000:
            raise ValueError("k must be between 1 and 1000")
        with self.lock:
            ranking = self.rank(query)
            return self.format_results(ranking, k)

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            if self.lexical is not None:
                self.lexical.close()
            self.model = None
            self.index = None
            self.lexical = None
            self.cross = None
            self.tokenizer = None
            self.texts.clear()
            self.catalog.clear()
            clean_gpu()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
